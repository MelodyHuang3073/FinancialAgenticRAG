# After the run: copy the results into the repository, check them for keys and passwords, commit them on the branch
# school/tablerag-huawei-54mini and push it. No model API call. Run it again after a later run: it adds a new commit.
#   powershell -ExecutionPolicy Bypass -File upload_results.ps1            (copy, check, commit, push)
#   powershell -ExecutionPolicy Bypass -File upload_results.ps1 -NoPush    (copy, check, commit only)
param([string]$Branch = 'school/tablerag-huawei-54mini', [switch]$NoPush)
. (Join-Path $PSScriptRoot 'common.ps1')

$run = Join-Path $Runs 'run_54mini.json'
if (-not (Test-Path $run)) { throw "no run_54mini.json in $Runs" }
$rel = 'school_results/tablerag_huawei_54mini'
$dest = Join-Path $Repo $rel
New-Item -ItemType Directory -Force $dest, (Join-Path $dest 'logs'), (Join-Path $dest 'llm_usage'), (Join-Path $dest 'ingested') | Out-Null

Write-Host '[1/4] Copying results'
foreach ($name in 'run_54mini.json', 'trial_54mini.json') {
    $p = Join-Path $Runs $name
    if (Test-Path $p) { Copy-Item $p $dest -Force }
}
# logs of this rerun only (the gpt-5-mini run of 2026-12-05 is already archived)
Get-ChildItem $Runs -Filter 'run_*.log' | Where-Object { $_.LastWriteTime -ge [datetime]'2026-12-14' } |
    Copy-Item -Destination (Join-Path $dest 'logs') -Force
$ledger = Join-Path $Backend '.llm_usage'
if (Test-Path $ledger) { Get-ChildItem $ledger -Filter '*.jsonl' | Copy-Item -Destination (Join-Path $dest 'llm_usage') -Force }
Get-ChildItem (Join-Path $Data 'filings') -Directory | ForEach-Object {
    $m = Join-Path $_.FullName 'ingested.json'
    if (Test-Path $m) { Copy-Item $m (Join-Path $dest "ingested\$($_.Name).json") -Force }
}
$freeze = & $Python -m pip freeze
[IO.File]::WriteAllLines((Join-Path $dest 'pip_freeze.txt'), [string[]]$freeze, (New-Object Text.UTF8Encoding $false))

Write-Host '[2/4] Checking for keys and passwords (their values are never printed)'
$secrets = @()
foreach ($file in @((Join-Path $Backend '.env'), $SecretFile)) {
    if (Test-Path $file) {
        foreach ($line in Get-Content $file) {
            if ($line -match '^\s*([A-Za-z_]*(KEY|PASSWORD|SECRET|TOKEN)[A-Za-z_]*)\s*=\s*(.+?)\s*$' -and $Matches[3].Length -ge 8) {
                $secrets += $Matches[3].Trim('"', "'")
            }
        }
    }
}
$bad = @()
foreach ($f in Get-ChildItem $dest -Recurse -File) {
    $text = [IO.File]::ReadAllText($f.FullName)
    if ($text -match 'sk-[A-Za-z0-9_-]{20,}') { $bad += $f.FullName; continue }
    foreach ($s in $secrets) { if ($text.Contains($s)) { $bad += $f.FullName; break } }
}
if ($bad.Count -gt 0) { throw "possible key or password in: $($bad -join ', '). Nothing was committed." }
Write-Host "  $((Get-ChildItem $dest -Recurse -File).Count) files, none contains a key or password"

Write-Host "[3/4] Commit on $Branch"
Push-Location $Repo
try {
    if ((git branch --show-current) -ne $Branch) {
        git rev-parse --verify --quiet "refs/heads/$Branch" | Out-Null
        if ($LASTEXITCODE -eq 0) { Invoke-Checked 'git checkout' { git checkout -q $Branch } }
        else { Invoke-Checked 'git checkout -b' { git checkout -q -b $Branch } }
    }
    Invoke-Checked 'git add' { git add -f -- $rel }
    git diff --cached --quiet
    if ($LASTEXITCODE -eq 0) { Write-Host '  nothing new to commit' }
    else {
        $records = Get-Content $run -Raw -Encoding UTF8 | ConvertFrom-Json
        $done = $records.Count
        Invoke-Checked 'git commit' { git commit -q -m "Huawei TableRAG gpt-5.4-mini raw results from the school GPU PC ($done of 300 questions, not graded)" }
    }
    if ($NoPush) { Write-Host '[4/4] Push skipped (-NoPush)' }
    else {
        Write-Host '[4/4] Push'
        Invoke-Checked 'git push' { git push -u origin $Branch }
    }
} finally { Pop-Location }
Write-Host 'Upload finished.'
