# 在學校的 GPU 電腦上跑華為 TableRAG(訓練集與獨立測試集,共 300 題,gpt-5.4-mini)

**在這台用 Claude Code 的話,先讓它讀同資料夾的 [HANDOFF.md](HANDOFF.md)。** 可以直接貼這句:

> 請先讀 backend/baselines/tablerag_huawei/school/HANDOFF.md 和 README.md,照裡面的步驟協助我,從安裝開始。

向量、重新排序、MySQL 和題目全部在這台電腦上跑。只有最後兩步(試跑、正式跑)會呼叫 OpenAI API、需要金鑰。

## 需要

- Windows、NVIDIA 顯示卡(GTX 1080 已測過)、最新驅動
- Python 3.13、git
- 網路,約 20 GB 硬碟空間
- 先關掉睡眠:設定 → 系統 → 電源 → 睡眠設「永不」;Windows Update 暫停更新

## 1. 下載程式

**這台之前裝過的話**,不用重裝,在 `C:\FinancialAgenticRAG` 執行下面兩行換成新版程式,再從步驟 2 往下做(做完的步驟會自動跳過):

```
git fetch origin
git checkout -B experiment/baseline-tablerag-huawei origin/experiment/baseline-tablerag-huawei
```

開「命令提示字元」:

```
cd C:\
git clone -b experiment/baseline-tablerag-huawei https://github.com/MelodyHuang3073/FinancialAgenticRAG.git
```

所有下載的東西會放在 repo 旁邊的 `C:\tablerag_school\`。

## 2. 安裝(不需要金鑰)

先把作者電腦上的 `data_out.tar.gz`(獨立測試集 29 份財報的輸入資料)複製到 `C:\tablerag_school\`。

打開 `C:\FinancialAgenticRAG\backend\baselines\tablerag_huawei\school\`,點兩下 **setup.bat**。

會依序安裝 Python 套件(CUDA 版 torch)、下載華為 TableRAG 原始碼、兩個模型、輸入資料和免安裝版 MySQL。
看到 `Setup finished.` 才算完成。中途出錯修好後再點一次即可,做完的步驟不會重來。

- 之前測速資料夾的 `models` 還在的話,先搬到 `C:\tablerag_school\models` 可以省下載。
- MySQL 初始化失敗:安裝 <https://aka.ms/vs/17/release/vc_redist.x64.exe> 後再試。

## 3. 建索引(不需要金鑰;訓練集 84 份上次約 70 分鐘,已算過的會沿用,獨立測試集 29 份是新的)

點兩下 **prepare.bat**。把表格載入 MySQL,並用顯示卡計算每份財報的向量。
畫面一開始要顯示 `TableRAG models run on: NVIDIA GeForce GTX 1080`,之後每份財報一行 `[n/113] ...`。
中斷了再點一次,算好的會直接沿用。

## 4. 金鑰

建立檔案 `C:\FinancialAgenticRAG\backend\.env`,內容一行:

```
OPENAI_API_KEY=這裡放專用的新金鑰
```

- 用一把只給這次使用、設了花費上限的金鑰,跑完到 OpenAI 後台撤銷,並刪掉這個檔案。
- 不要把 `.env`、`mysql_secret.env` 提交或上傳。

## 5. 試跑 3 題(會花 token,開跑前先確認)

在 `school` 資料夾開命令提示字元:

```
powershell -ExecutionPolicy Bypass -File run.ps1 --ids train-75,train-51,train-81 --out C:\tablerag_school\trial_54mini.json
```

跑完把 `C:\tablerag_school\trial_54mini.json` 和同資料夾最新的 `run_*.log` 帶回來,看過答案與 token 用量再決定正式跑。

## 6. 正式跑 300 題(會花 token,開跑前先確認)

```
powershell -ExecutionPolicy Bypass -File run.ps1 --set all --resume --out C:\tablerag_school\run_54mini.json
```

中斷後接著跑:再執行同一行指令(出錯的題目會重做,完成的不重跑)。
這台當天的用量到 945 萬 token 就不再開新題,畫面會印 `STOP`;台灣早上 8 點後再執行同一行。免費額度是整個帳號共用的,**跑這個的時候不要在筆電上跑別的**。
跑完帶回 `run_54mini.json`、`run_*.log` 和 `C:\FinancialAgenticRAG\backend\.llm_usage\` 整個資料夾(token 帳本)。

## 在這台用 Claude Code 協助時

請照本說明執行。不要修改方法的程式;步驟 5、6 每次開跑前先說明要跑什麼並取得同意;不要為了讓數字好看而重跑;
不要印出或提交任何金鑰與密碼;提交訊息不要加 Co-Authored-By。
