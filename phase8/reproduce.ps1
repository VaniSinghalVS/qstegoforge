param(
    [Parameter(Mandatory = $true)]
    [string]$DatasetsPath,

    [Parameter(Mandatory = $true)]
    [string]$BenchmarkImagesPath,

    [Parameter(Mandatory = $true)]
    [string]$DiffusionEditsPath,

    [Parameter(Mandatory = $true)]
    [string]$ResultsPath,

    [Parameter(Mandatory = $true)]
    [string]$LockedBackupPath,

    [Parameter(Mandatory = $true)]
    [string]$AcvpVectorsPath,

    [switch]$StopAfterVerify,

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

    Write-Host "Copying locked results contents from $ResultsPath ..."
    $DestResults = Join-Path $TempDir "results"
    New-Item -ItemType Directory -Path $DestResults -Force | Out-Null
    Copy-Item -Path (Join-Path $ResultsPath "*") -Destination $DestResults -Recurse -Force

    Write-Host "Copying locked backup contents (excluding MANIFEST.json) from $LockedBackupPath ..."
    $DestBackup = Join-Path $TempDir "results_locked_backup"
    New-Item -ItemType Directory -Path $DestBackup -Force | Out-Null
    & robocopy $LockedBackupPath $DestBackup /E /XF MANIFEST.json | Out-Null
    if ($LASTEXITCODE -ge 8) { throw "robocopy failed for results_locked_backup with exit code $LASTEXITCODE" }

    Write-Host "Copying ACVP vectors contents from $AcvpVectorsPath ..."
    $DestAcvp = Join-Path $TempDir "liboqs\tests\ACVP_Vectors"
    New-Item -ItemType Directory -Path $DestAcvp -Force | Out-Null
    Copy-Item -Path (Join-Path $AcvpVectorsPath "*") -Destination $DestAcvp -Recurse -Force

    $DatasetFileCount = (Get-ChildItem -Path $DestDatasets -Recurse -File).Count
    $BenchImageCount = (Get-ChildItem -Path $DestBenchImages -Recurse -File).Count
    $EditsCsvPath = Join-Path $DestBenchDiff "edits_index.csv"
    $RawPngDir = Join-Path $DestBenchDiff "raw"
    $RawPngCount = if (Test-Path $RawPngDir) { (Get-ChildItem -Path $RawPngDir -Filter "*.png" -File).Count } else { 0 }

    $ManifestPath = Join-Path $DestBackup "MANIFEST.json"
    if (-not (Test-Path $ManifestPath)) { throw "Missing committed MANIFEST.json in $DestBackup" }
    $ManifestJson = Get-Content -Path $ManifestPath -Raw | ConvertFrom-Json
    $ExpectedLockedCount = @($ManifestJson.files.PSObject.Properties).Count
    $ResultsCount = (Get-ChildItem -Path $DestResults -Recurse -File).Count
    $BackupCount = (Get-ChildItem -Path $DestBackup -Recurse -File | Where-Object { $_.Name -ne "MANIFEST.json" }).Count

    $AcvpRequired = @(
        "ML-KEM-keyGen-FIPS203\internalProjection.json",
        "ML-KEM-encapDecap-FIPS203\internalProjection.json",
        "ML-DSA-keyGen-FIPS204\internalProjection.json"
    )
    foreach ($RelAcvp in $AcvpRequired) {
        $AcvpFile = Join-Path $DestAcvp $RelAcvp
        if (-not (Test-Path $AcvpFile)) { throw "Missing ACVP vector file: $AcvpFile" }
    }

    Write-Host "Copy counts: datasets_files=$DatasetFileCount, benchmark_images_files=$BenchImageCount, diffusion_raw_pngs=$RawPngCount, edits_index_csv_exists=$(Test-Path $EditsCsvPath)"
    Write-Host "Locked counts: expected_manifest=$ExpectedLockedCount, results_files=$ResultsCount, backup_files_excl_manifest=$BackupCount"

    if ($DatasetFileCount -eq 0) { throw "datasets folder is empty after copy: $DestDatasets" }
    if (-not (Test-Path $EditsCsvPath)) { throw "Missing required file: $EditsCsvPath" }
    if ($RawPngCount -lt 40) { throw "Expected at least 40 raw PNGs in $RawPngDir, found $RawPngCount" }
    if ($ResultsCount -ne $ExpectedLockedCount) { throw "results/ file count ($ResultsCount) != MANIFEST.json count ($ExpectedLockedCount)" }
    if ($BackupCount -ne $ExpectedLockedCount) { throw "results_locked_backup/ file count excl. MANIFEST.json ($BackupCount) != MANIFEST.json count ($ExpectedLockedCount)" }

    Write-Host "Running verify_locked.py ..."
    & $VenvPy verify_locked.py
    if ($LASTEXITCODE -ne 0) { throw "verify_locked.py failed" }

    if ($StopAfterVerify) {
        Write-Host "REPRODUCE_SETUP_OK"
        return
    }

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
