# One-time installation on the GPU machine. No API key is needed and no model API is called. Safe to run again.
. (Join-Path $PSScriptRoot 'common.ps1')
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
New-Item -ItemType Directory -Force $Runs | Out-Null
Write-Host "Folder: $Runs"

Write-Host '[1/6] Python environment'
if (-not $env:TABLERAG_PYTHON) {
    if (-not (Test-Path $Python)) { Invoke-Checked 'creating the venv (Python 3.13 is required)' { py -3.13 -m venv (Join-Path $Runs 'venv') } }
    Invoke-Checked 'pip upgrade' { & $Python -m pip install -q --upgrade pip }
    Invoke-Checked 'torch (CUDA 12.6)' { & $Python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu126 }
    Invoke-Checked 'packages' { & $Python -m pip install -q -r (Join-Path $PSScriptRoot 'requirements.txt') }
    Invoke-Checked 'GPU check' { & $Python -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print(torch.__version__, torch.cuda.get_device_name(0))" }
}

Write-Host '[2/6] Huawei TableRAG source (downloaded from the authors, not part of our repository)'
if (-not (Test-Path (Join-Path $Source 'online_inference'))) {
    Invoke-Checked 'git clone' { git clone -q https://github.com/yxh-y/TableRAG.git $Source }
}
Invoke-Checked 'git checkout' { git -C $Source -c advice.detachedHead=false checkout -q f8d798fc60fb44736d7285ca3ca1dbcb7b3e984d }

Write-Host '[3/6] Models (about 4.4 GB the first time)'
$download = "import sys; from huggingface_hub import snapshot_download; [snapshot_download('BAAI/'+n, local_dir=sys.argv[1]+'/'+n, ignore_patterns=['onnx/*','imgs/*'], allow_patterns=['*.json','*.model','*.txt','pytorch_model.bin','model.safetensors','sentencepiece.bpe.model']) for n in ('bge-m3','bge-reranker-v2-m3')]"
Invoke-Checked 'model download' { & $Python -c $download $Models }

Write-Host '[4/6] Input data (84 filings of the training set, 29 of the independent test set)'
if (-not (Test-Path (Join-Path $Data 'questions_train.jsonl'))) {
    New-Item -ItemType Directory -Force $Data | Out-Null
    $archive = Join-Path $Runs 'data.tar.gz'
    if (-not (Test-Path $archive)) {
        Invoke-WebRequest -UseBasicParsing -Uri 'https://raw.githubusercontent.com/MelodyHuang3073/FinancialAgenticRAG/ade87128dd3b4c06fc19f1361bdd22ef7eeb1374/data.tar.gz' -OutFile $archive
    }
    Invoke-Checked 'unpacking the data' { tar -xzf $archive -C $Data }
}
if (-not (Test-Path (Join-Path $Data 'questions_out.jsonl'))) {
    New-Item -ItemType Directory -Force $Data | Out-Null
    $archive = Join-Path $Runs 'data_out.tar.gz'
    if (-not (Test-Path $archive)) {
        Invoke-WebRequest -UseBasicParsing -Uri 'https://raw.githubusercontent.com/MelodyHuang3073/FinancialAgenticRAG/fb32b9499f26edf818c813601eff11d860051bd9/data_out.tar.gz' -OutFile $archive
    }
    Invoke-Checked 'unpacking the independent test set' { tar -xzf $archive -C $Data }
}

Write-Host '[5/6] MySQL 8.0.24 (portable zip, listens on 127.0.0.1 only)'
if (-not (Test-Path (Join-Path $MySql 'bin\mysqld.exe'))) {
    $zip = Join-Path $Runs "$MySqlName.zip"
    if (-not (Test-Path $zip)) {
        Invoke-WebRequest -UseBasicParsing -Uri "https://cdn.mysql.com/archives/mysql-8.0/$MySqlName.zip" -OutFile "$zip.part"
        Move-Item "$zip.part" $zip
    }
    Expand-Archive -Path $zip -DestinationPath $Runs -Force
}
$ini = @"
[mysqld]
basedir=$($MySql -replace '\\','/')
datadir=$($MySqlData -replace '\\','/')
port=$Port
bind-address=127.0.0.1
mysqlx=0
character-set-server=utf8mb4
log-error=$(($Runs -replace '\\','/'))/mysql_error.log
"@
[IO.File]::WriteAllText($MySqlIni, $ini, (New-Object Text.UTF8Encoding $false))
if (-not (Test-Path (Join-Path $MySqlData 'mysql'))) {
    Invoke-Checked 'MySQL initialisation (if it fails, install https://aka.ms/vs/17/release/vc_redist.x64.exe)' {
        & (Join-Path $MySql 'bin\mysqld.exe') "--defaults-file=$MySqlIni" --initialize-insecure
    }
}
Start-LocalMySql

Write-Host '[6/6] Database account (random password, kept in mysql_secret.env on this machine only)'
if (-not (Test-Path $SecretFile)) {
    $password = [guid]::NewGuid().ToString('N')
    $admin = [guid]::NewGuid().ToString('N')
    $sql = "CREATE DATABASE IF NOT EXISTS tablerag CHARACTER SET utf8mb4;" +
           "CREATE USER 'tablerag'@'localhost' IDENTIFIED BY '$password';" +
           "GRANT ALL PRIVILEGES ON tablerag.* TO 'tablerag'@'localhost';" +
           "ALTER USER 'root'@'localhost' IDENTIFIED BY '$admin';"
    Invoke-Checked 'creating the database account' { $sql | & (Join-Path $MySql 'bin\mysql.exe') -uroot "--host=127.0.0.1" "--port=$Port" }
    [IO.File]::WriteAllText($SecretFile, "MYSQL_USER=tablerag`nMYSQL_PASSWORD=$password`nMYSQL_DATABASE=tablerag`nMYSQL_ROOT_PASSWORD=$admin`n", (New-Object Text.UTF8Encoding $false))
}
Write-Host 'Setup finished.'
