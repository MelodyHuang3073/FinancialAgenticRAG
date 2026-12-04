# Shared settings of the school-PC scripts. Everything lives in one folder next to the repository.
param()
$ErrorActionPreference = 'Stop'
$Backend = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$Repo = (Resolve-Path (Join-Path $Backend '..')).Path
$Runs = if ($env:TABLERAG_RUNS) { $env:TABLERAG_RUNS } else { Join-Path (Split-Path $Repo -Parent) 'tablerag_school' }
$Port = if ($env:TABLERAG_HW_MYSQL_PORT) { $env:TABLERAG_HW_MYSQL_PORT } else { '3307' }
$MySqlName = 'mysql-8.0.24-winx64'
$MySql = Join-Path $Runs $MySqlName
$MySqlData = Join-Path $Runs 'mysql_data'
$MySqlIni = Join-Path $Runs 'my.ini'
$SecretFile = Join-Path $Runs 'mysql_secret.env'
$Models = Join-Path $Runs 'models'
$Data = Join-Path $Runs 'data'
$Source = Join-Path $Runs 'TableRAG'
$Python = if ($env:TABLERAG_PYTHON) { $env:TABLERAG_PYTHON } else { Join-Path $Runs 'venv\Scripts\python.exe' }

function Test-MySqlPort {
    $client = New-Object Net.Sockets.TcpClient
    try { $client.Connect('127.0.0.1', [int]$Port); return $true } catch { return $false } finally { $client.Close() }
}

function Start-LocalMySql {
    if (Test-MySqlPort) { return }
    Start-Process -FilePath (Join-Path $MySql 'bin\mysqld.exe') -ArgumentList "--defaults-file=`"$MySqlIni`"" -WindowStyle Hidden
    foreach ($i in 1..120) { Start-Sleep -Seconds 1; if (Test-MySqlPort) { return } }
    throw "MySQL did not start; see $Runs\mysql_error.log"
}

function Set-RunEnvironment {
    $env:TABLERAG_HW_SRC = $Source
    $env:TABLERAG_HW_MODELS = $Models
    $env:TABLERAG_HW_MYSQL_ENV = $SecretFile
    $env:TABLERAG_HW_MYSQL_PORT = $Port
    $env:PYTHONUTF8 = '1'
    $env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
}

function Invoke-Checked([string]$What, [scriptblock]$Block) {
    & $Block
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}
