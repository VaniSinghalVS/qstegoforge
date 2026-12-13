RULES.md (applies to every phase)

1\. Never write, edit or delete anything under results/ or results\_locked\_backup/. All new outputs go under results\_v2/<phase>/.

2\. Every number that will appear in the paper must be written to a JSON file by code. No hand-typed, estimated or expected values anywhere in code, docs or summaries.

3\. Never tune parameters, thresholds, images or attacks to hit a target. If a check fails, stop, report the failure with the raw output, and wait. Do not weaken a test or change a threshold to make it pass.

4\. Never skip or silently drop an image or sample. Log failures into the JSON with the reason.

5\. All randomness is seeded and the seed is stored in each JSON record.

6\. Each JSON file carries run metadata: code fingerprint (SHA-256 over all .py files in the repo, sorted by path), UTC timestamp, Python and library versions, seed, mode. Do not read git history for this.

7\. Do not run any git command that changes anything (no init, add, commit, branch, tag, checkout, reset, push, pull, remote). There is no .git folder in this working copy and you must not create one. The user commits manually.

8\. At the end of each phase print a summary containing: the code fingerprint, the list of files created or modified in this phase with SHA-256, every acceptance check with PASS/FAIL and raw output, the JSON files written with SHA-256, and any deviation from the spec. Also write this summary to results\_v2/<phase>/phase\_summary.json.

9\. If something in the spec is ambiguous or impossible, stop and ask instead of choosing silently.

10\. Do not modify .gitignore. If you think it needs a change, say so in the phase summary and wait.

