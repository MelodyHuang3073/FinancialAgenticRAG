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

打開 `C:\FinancialAgenticRAG\backend\baselines\tablerag_huawei\school\`,點兩下 **setup.bat**。

會依序安裝 Python 套件(CUDA 版 torch)、下載華為 TableRAG 原始碼、兩個模型、輸入資料(訓練集 84 份與獨立測試集 29 份財報,從 GitHub 下載)和免安裝版 MySQL。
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

跑完把 `C:\tablerag_school\trial_54mini.json` 和同資料夾最新的 `run_*.log` 帶回來,看過答案與 token 用量再決定正式跑。試跑的結果另存,不算進正式結果與成本。

## 6. 正式跑 300 題(會花 token,開跑前先確認)

```
powershell -ExecutionPolicy Bypass -File run.ps1 --set all --resume --out C:\tablerag_school\run_54mini.json
```

中斷後接著跑:再執行同一行指令(出錯的題目會重做,完成的不重跑)。
這台當天的用量到 945 萬 token 就不再開新題,畫面會印 `STOP`;台灣早上 8 點後再執行同一行。
**這個上限只看這台電腦自己的 token 帳本,看不到筆電當天用掉多少。** 免費額度是整個帳號共用的:筆電當天跑過別的就不要開跑(或用 `--stop-at` 把上限調低),跑這個的時候也不要在筆電上跑別的。

訓練集與獨立測試集的成本分開記錄:`run_54mini.json` 每題一筆,`set` 欄標出訓練集(`original`)或獨立測試集(`outsample`),各自記呼叫次數、輸入、輸出與推理 token 和花的時間,回筆電後依 `set` 分開加總。出錯重做的題目只留成功那次的紀錄;試跑的 `trial_54mini.json` 不算進來。`.llm_usage` 帳本記的是每一次呼叫(含出錯的),只用來控制每天的上限。
## 7. 上傳結果(不花 token)

300 題都跑完後,在 `school` 資料夾執行:

```
powershell -ExecutionPolicy Bypass -File upload_results.ps1
```

它把結果檔(`run_54mini.json`、`trial_54mini.json`)、這次的 `run_*.log`、token 帳本(`backend\.llm_usage\`)、各財報的 `ingested.json` 和套件版本複製到 repo 的 `school_results/tablerag_huawei_54mini/`,檢查裡面沒有金鑰和密碼(有的話停下來,什麼都不提交),再提交並推到分支 `school/tablerag-huawei-54mini`。看到 `Upload finished.` 就完成,回筆電說一聲,在筆電上拉下來評分。

- 推送要這台登入 GitHub(第一次會跳出登入視窗)。
- 之後又跑了題目,再執行一次即可,會多一個提交。
- 不會上傳 `backend\.env`、`mysql_secret.env`。
- 這個分支只放原始紀錄。評分後,筆電在 `experiment/baseline-tablerag-huawei` 做一個和其他 baseline 分支相同格式的結果提交(`backend/experiment_results/baseline_tablerag_huawei/` 的 `answers.json`、`traces.json`、`labels.json`、`summary.json`、`usage_ledger/train.jsonl` 與 `out.jsonl`、`README.md`)。帳本每一行的 `caller` 帶題號,`run_54mini.json` 每題記了 `pid`,所以帳本能分成訓練集、獨立測試集和試跑,出錯重做前那次也能剔除。

## 在這台用 Claude Code 協助時

請照本說明執行。不要修改方法的程式;步驟 5、6 每次開跑前先說明要跑什麼並取得同意;不要為了讓數字好看而重跑;
不要印出或提交任何金鑰與密碼;提交訊息不要加 Co-Authored-By。
