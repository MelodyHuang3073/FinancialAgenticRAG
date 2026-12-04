# Starts MySQL and runs the TableRAG runner with the paths of this machine. Arguments are passed on, for example:
#   run.ps1 --prepare-only                      (tables into MySQL + embeddings; no API key, no model API call)
#   run.ps1 --ids train-1 --out trial.json      (calls the OpenAI API)
$RunnerArgs = $args
. (Join-Path $PSScriptRoot 'common.ps1')
Start-LocalMySql
Set-RunEnvironment
$env:TABLERAG_HW_REQUIRE_GPU = if ($env:TABLERAG_HW_REQUIRE_GPU) { $env:TABLERAG_HW_REQUIRE_GPU } else { '1' }
$log = Join-Path $Runs ("run_{0:yyyyMMdd_HHmmss}.log" -f (Get-Date))
Write-Host "Log: $log"
Push-Location $Backend
try {
    $ErrorActionPreference = 'Continue'   # warnings written to stderr must not stop a long run
    & $Python -u -m baselines.tablerag_huawei.run_questions --data-dir $Data @RunnerArgs 2>&1 | ForEach-Object { if ($_ -is [Management.Automation.ErrorRecord]) { $_.TargetObject } else { $_ } } | Tee-Object -FilePath $log
    $code = $LASTEXITCODE
} finally { Pop-Location }
exit $code
