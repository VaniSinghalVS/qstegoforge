param(
    [Parameter(Mandatory = $true)]
    [string]$DatasetsPath,

    [Parameter(Mandatory = $true)]
    [string]$BenchmarkImagesPath,

    [Parameter(Mandatory = $true)]
    [string]$DiffusionEditsPath,

    [string]$Python311 = "python",
    [string]$RepoUrl = "https://github.com/VaniSinghalVS/qstegoforge.git",
    [string]$Branch = "v2-work"
)

$ErrorActionPreference = "Stop"

$WorkingRepo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ParentDir = Split-Path $WorkingRepo -Parent
$TempDir = Join-Path $ParentDir ("qstegoforge_repro_" + (Get-Date -Format "yyyyMMdd_HHmmss"))

Write-Host "Cloning $RepoUrl (branch $Branch) into $TempDir ..."
git clone --branch $Branch --single-branch $RepoUrl $TempDir
if ($LASTEXITCODE -ne 0) { throw "git clone failed" }

Push-Location $TempDir
try {
    Write-Host "Creating fresh Python 3.11 venv ..."
    & $Python311 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "venv creation failed" }

    $VenvPy = Join-Path $TempDir ".venv\Scripts\python.exe"
    & $VenvPy -m pip install --upgrade pip
    & $VenvPy -m pip install -r requirements_v2.txt
    if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

    Write-Host "Copying datasets contents from $DatasetsPath ..."
    $DestDatasets = Join-Path $TempDir "datasets"
    New-Item -ItemType Directory -Path $DestDatasets -Force | Out-Null
    Copy-Item -Path (Join-Path $DatasetsPath "*") -Destination $DestDatasets -Recurse -Force

    Write-Host "Copying benchmark images contents from $BenchmarkImagesPath ..."
    $DestBenchImages = Join-Path $TempDir "results_v2\benchmark\images"
    New-Item -ItemType Directory -Path $DestBenchImages -Force | Out-Null
    Copy-Item -Path (Join-Path $BenchmarkImagesPath "*") -Destination $DestBenchImages -Recurse -Force

    Write-Host "Copying diffusion edits contents from $DiffusionEditsPath ..."
    $DestBenchDiff = Join-Path $TempDir "results_v2\benchmark\diffusion"
    New-Item -ItemType Directory -Path $DestBenchDiff -Force | Out-Null
    Copy-Item -Path (Join-Path $DiffusionEditsPath "*") -Destination $DestBenchDiff -Recurse -Force

    $DatasetFileCount = (Get-ChildItem -Path $DestDatasets -Recurse -File).Count
    $BenchImageCount = (Get-ChildItem -Path $DestBenchImages -Recurse -File).Count
    $EditsCsvPath = Join-Path $DestBenchDiff "edits_index.csv"
    $RawPngDir = Join-Path $DestBenchDiff "raw"
    $RawPngCount = if (Test-Path $RawPngDir) { (Get-ChildItem -Path $RawPngDir -Filter "*.png" -File).Count } else { 0 }

    Write-Host "Copy counts: datasets_files=$DatasetFileCount, benchmark_images_files=$BenchImageCount, diffusion_raw_pngs=$RawPngCount, edits_index_csv_exists=$(Test-Path $EditsCsvPath)"
    if ($DatasetFileCount -eq 0) { throw "datasets folder is empty after copy: $DestDatasets" }
    if (-not (Test-Path $EditsCsvPath)) { throw "Missing required file: $EditsCsvPath" }
    if ($RawPngCount -lt 40) { throw "Expected at least 40 raw PNGs in $RawPngDir, found $RawPngCount" }

    Write-Host "Running verify_locked.py ..."
    & $VenvPy verify_locked.py
    if ($LASTEXITCODE -ne 0) { throw "verify_locked.py failed" }

    Write-Host "Running full pytest tests_v2/ suite ..."
    & $VenvPy -m pytest tests_v2/ -v
    if ($LASTEXITCODE -ne 0) { throw "pytest tests_v2/ failed" }

    Write-Host "Running phase8/run_final_a3_benchmark.py ..."
    & $VenvPy phase8\run_final_a3_benchmark.py
    if ($LASTEXITCODE -ne 0) { throw "run_final_a3_benchmark.py failed" }

    Write-Host "Running phase8/report_numbers.py ..."
    & $VenvPy phase8\report_numbers.py
    if ($LASTEXITCODE -ne 0) { throw "report_numbers.py failed" }

    Write-Host "Comparing regenerated outputs against committed outputs ..."
    Write-Host "Explicit compared files: a3_16_32_benchmark.json, report_numbers.json, report_numbers.txt (byte-for-byte)"
    $CommittedFinal = Join-Path $WorkingRepo "results_v2\final"
    $RegenFinal = Join-Path $TempDir "results_v2\final"

    foreach ($JsonName in @("a3_16_32_benchmark.json", "report_numbers.json")) {
        $RegenJson = Join-Path $RegenFinal $JsonName
        $CommittedJson = Join-Path $CommittedFinal $JsonName
        Write-Host "Comparing JSON: $JsonName"
        & $VenvPy phase8\compare_json.py $RegenJson $CommittedJson
        if ($LASTEXITCODE -ne 0) { throw "compare_json.py detected differences in $JsonName" }
    }

    $RegenTxt = Join-Path $RegenFinal "report_numbers.txt"
    $CommittedTxt = Join-Path $CommittedFinal "report_numbers.txt"
    $RegenTxtSha = (Get-FileHash -Path $RegenTxt -Algorithm SHA256).Hash.ToLowerInvariant()
    $CommittedTxtSha = (Get-FileHash -Path $CommittedTxt -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Host "report_numbers.txt SHA-256 (regenerated): $RegenTxtSha"
    Write-Host "report_numbers.txt SHA-256 (committed):   $CommittedTxtSha"
    if ($RegenTxtSha -ne $CommittedTxtSha) {
        throw "report_numbers.txt SHA-256 mismatch: $RegenTxtSha != $CommittedTxtSha"
    }

    Write-Host "REPRODUCE_SUCCESS: all checks and JSON comparisons passed."
}
finally {
    Pop-Location
}

