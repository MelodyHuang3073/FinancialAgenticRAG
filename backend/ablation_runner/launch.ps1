# Starts the four shards of ONE ablation row as hidden background processes (two per question set).
#   powershell -File launch.ps1 -Row 5 -RunDir C:\...\financial_agentic_rag_runs\ablation_row5 -Python C:\...\python.exe
# The row is passed here and nowhere else: this script sets ABLATE_ROW for the child processes and writes
# <RunDir>\config.json, so a run cannot be started with a row typed by hand into a shell.
# Every row runs on the same model as the full-system comparison run: gpt-5.4-mini with reasoning effort medium.
# They are fixed here (not parameters), set as OPENAI_MODEL and OPENAI_REASONING_EFFORT for the child processes
# and written into config.json, so the .env file or a shell variable cannot change them.
# Running this again WITHOUT -Resume starts every shard from nothing and OVERWRITES its output file. To re-run
# only the failed questions: run ..\llm_runner\drop_failed.py --run-dir <RunDir> --apply first, then run this
# again with -Resume: the records still in the shard files are kept and only the questions without a record run.
# Shard i of a set writes <RunDir>\<set>_<i>.json, .log and, when it exits, .done.
param(
    [Parameter(Mandatory = $true)][ValidateSet("1", "2a", "2b", "3", "4", "5")][string]$Row,
    [Parameter(Mandatory = $true)][string]$RunDir,
    [Parameter(Mandatory = $true)][string]$Python,
    [int]$Limit = 0,         # smoke test: only the first N questions of each shard's list
    [switch]$Resume
)
$Model = "gpt-5.4-mini"
$ReasoningEffort = "medium"
$backend = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
New-Item -ItemType Directory -Force $RunDir | Out-Null
$commit = (git -C $backend rev-parse HEAD).Trim()
$dirty = (git -C $backend status --porcelain -- app tests/run_single_file_subset.py)
if ($dirty) { Write-Error "app/ or the runner has uncommitted changes; commit first (code is frozen during a run)"; exit 1 }
$cfgPath = Join-Path $RunDir "config.json"
if ($Resume) {
    if (-not (Test-Path $cfgPath)) { Write-Error "-Resume needs an earlier run in $RunDir"; exit 1 }
    $old = Get-Content $cfgPath -Raw | ConvertFrom-Json
    if ("$($old.ablate_row)" -ne $Row) { Write-Error "the earlier run in $RunDir was row $($old.ablate_row), not $Row"; exit 1 }
    if ($old.model -ne $Model -or "$($old.reasoning_effort)" -ne $ReasoningEffort) { Write-Error "the earlier run in $RunDir used $($old.model) / $($old.reasoning_effort)"; exit 1 }
    $resumed = @($old.resumed) + @((Get-Date).ToString("s")) | Where-Object { $_ }
    @{ ablate_row = $Row; model = $Model; reasoning_effort = $ReasoningEffort; code_commit = $old.code_commit; started = $old.started; limit = $old.limit; resumed = @($resumed); resume_code_commit = $commit } |
        ConvertTo-Json | Out-File -Encoding utf8 $cfgPath
} else {
    @{ ablate_row = $Row; model = $Model; reasoning_effort = $ReasoningEffort; code_commit = $commit; started = (Get-Date).ToString("s"); limit = $Limit } |
        ConvertTo-Json | Out-File -Encoding utf8 $cfgPath
}
$resumeArg = if ($Resume) { "--resume" } else { "" }
foreach ($set in @("train", "out")) {
    foreach ($i in @(0, 1)) {
        $tag = "${set}_${i}"
        $lim = if ($Limit -gt 0) { "--limit $Limit" } else { "" }
        $cmd = "Set-Location '$backend'; `$env:ABLATE_ROW='$Row'; `$env:OPENAI_MODEL='$Model'; `$env:OPENAI_REASONING_EFFORT='$ReasoningEffort'; `$env:PYTHONIOENCODING='utf-8'; Remove-Item Env:GOOGLE_API_KEY -ErrorAction SilentlyContinue; Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue; Remove-Item Env:ABLATE_POT -ErrorAction SilentlyContinue; & '$Python' tests/run_single_file_subset.py --set $set --candidates experiment_results/all_candidates_$set.json --shard $i/2 $lim $resumeArg --out '$RunDir\$tag.json' 2> '$RunDir\$tag.log' | Out-File -Encoding utf8 '$RunDir\$tag.out'; ('done ' + `$LASTEXITCODE) | Out-File '$RunDir\$tag.done'"
        Start-Process powershell -WindowStyle Hidden -ArgumentList @("-NoProfile", "-Command", $cmd)
    }
}
Write-Output "started 4 shards for ablation row $Row on $Model ($ReasoningEffort) in $RunDir (code $commit)$(if ($Resume) { ', resume' })"
