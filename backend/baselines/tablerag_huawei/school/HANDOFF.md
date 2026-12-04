# 交接:給學校 GPU 電腦上的 Claude Code 對話

這份文件寫給**沒看過筆電那邊對話**的 Claude。先把本文件和同資料夾的 `README.md` 讀完再動手。一律用繁體中文回覆使用者,簡短、先講結論。

**2026-12-14 更新(先看這段,和下面不同的地方以這段為準)**:gpt-5-mini 已停用,訓練集和獨立測試集共 300 題改用 **gpt-5.4-mini(推理強度 medium)** 重跑,只用每天的免費額度。程式的改動:

- 預設模型與推理強度改好了;代理帶工具的呼叫改走 Responses API(gpt-5.4 系列在 chat completions 上不能同時送工具和推理強度),見 `../compat.py` 的 M1、M3。
- `--stop-at`(預設 945 萬 token)到了就不再開新題;`--set all` 一次跑兩組題目。
- 獨立測試集的輸入資料由 `setup.ps1` 從 GitHub 標籤 `archive/tablerag-huawei-data-out` 下載(2026-12-21 起),不用手動複製。
- 成本要分訓練集與獨立測試集:依 `run_54mini.json` 每題的 `set` 欄(`original` / `outsample`)加總,只留成功那次,試跑不算。每天 945 萬的上限只看這台的帳本,開跑前問使用者筆電當天用了多少。
- 輸出檔名用 `trial_54mini.json`、`run_54mini.json`,不要蓋掉上次的 `trial.json`、`train.json`。
- 步驟一樣是:setup → prepare → 3 題試跑 → 回報 → 正式跑。試跑要確認 `reasoning_tokens` 大於 0、帳本裡只有 gpt-5.4-mini。新程式只用假模型測過,還沒有真的呼叫過 OpenAI。

2026-12-06 更新:訓練集 150 題已在這台跑完、回筆電判分(結果在 `backend/experiment_results/baseline_tablerag_huawei/`)。原本的輔助分支已整理掉,只保留輸入資料標籤 `archive/tablerag-huawei-data`(`setup.ps1` 從那裡下載);原始執行紀錄與測速包另存在作者電腦,不放在 GitHub。下面是跑之前寫的交接內容。

## 這件事是什麼

碩士論文要跑一個對照方法:華為 TableRAG(<https://github.com/yxh-y/TableRAG>,固定在 commit `f8d798f`),用我們的 150 題訓練集,單檔設定(每題只看自己的那份財報),模型 gpt-5-mini。
筆電沒有可用的顯示卡,建索引要 19 到 31 小時,所以搬到這台 GTX 1080 的電腦,**向量、重新排序、MySQL、題目全部在這台跑**。判分、寫結果和論文文件回筆電做。

## 目前狀態(2026-12-04)

| 項目 | 狀態 |
|---|---|
| 這台的 GPU 測速 | 完成:每秒 5,977 token,重新排序 30 段 1.61 秒,顯存最高 2.7 GB |
| 轉接程式 | 完成,改動逐項列在 `../compat.py` 開頭;本次新增 H1(有 GPU 就用 GPU,fp32) |
| 學校版腳本 | 在筆電上測過:安裝流程(沿用現有 Python 環境與模型、另一個連接埠)與一份財報的建索引(CPU) |
| **還沒在任何地方測過** | CUDA 版 torch 的安裝步驟、GPU 上的建索引、**任何真的模型呼叫**(整個方法至今只用假模型跑通過) |
| LLM token 用量 | 沒量過,靠 3 題試跑量 |
| 150 題正式跑 | 未跑 |

## 要做的事,依序

每一步做完先回報,再做下一步。指令的細節在 `README.md`。

1. **安裝**:`setup.bat`。完成的標誌是 `Setup finished.`。步驟 1 結尾要印出 torch 版本和 `NVIDIA GeForce GTX 1080`。不需要金鑰。
2. **建索引**:`prepare.bat`。開頭要印 `TableRAG models run on: NVIDIA GeForce GTX 1080`。不需要金鑰、不呼叫模型。跑完回報:
   - 是否 `[84/84]`,總共花多久;
   - 有表格載入失敗的財報(`tables loaded X, failed Y`,明細在各財報資料夾的 `ingested.json`)。有失敗不要自己修方法程式,列出來給使用者。
   - 兩份 8-K 沒有任何表格,是已知的情況。
3. **金鑰**:請使用者自己建立 `backend/.env`。不要要求使用者把金鑰貼進對話,不要讀出或印出檔案內容。
4. **3 題試跑**(`train-75,train-51,train-81`):**開跑前**先講要跑什麼、會呼叫 gpt-5-mini、token 用量還不知道,等使用者在當下說好。跑完回報:
   - 每題:題目、系統答案、標準答案、花的時間、呼叫次數、輸入與輸出 token、SQL 成功與失敗次數(都在 `trial.json`);
   - 有沒有 `error`、有沒有沒給出最終答案的題(`final_answer: false`);
   - 用平均 token 推估 150 題的總量;
   - 讀 `trace` 確認流程正常(有檢索到段落、SQL 分支有執行、沒有一直重試)。流程不正常就停下來,不要直接正式跑。
5. **150 題正式跑**:同樣先講預估時間與 token,等使用者說好。中斷後用 `--resume`。
6. **交回結果**(2026-12-21 起,使用者已同意跑完就上傳):300 題跑完後執行 `upload_results.ps1`(見 `README.md` 第 7 步)。它複製結果檔、這次的 log、token 帳本、各財報的 `ingested.json` 和 `pip freeze` 到 `school_results/tablerag_huawei_54mini/`,檢查沒有金鑰和密碼後提交並推到分支 `school/tablerag-huawei-54mini`(repo 是公開的;檢查失敗就什麼都不提交,回報使用者)。評分在筆電做,結果提交的格式和其他 baseline 分支相同(見 `README.md` 第 7 步)。

## 額度

- OpenAI 的 mini 模型每天有免費額度上限(使用者的經驗約一千萬 token,以 UTC 日計,台灣早上 8 點重置;實際上限未證實,不要保證)。筆電和這台**共用同一個帳號額度**,但帳本是分開的,開跑前問使用者今天筆電有沒有用掉。
- 查這台的用量:在 `backend` 資料夾執行 `C:\tablerag_school\venv\Scripts\python.exe -m app.agent.usage_tracker`。開跑前後都查,把數字告訴使用者。
- 使用者說「跑完今天的額度就停」時,停下來等下一次指示,不要自己開下一輪。要停就把整個程序樹結束,並確認沒有殘留的 python 在跑。

## 必須遵守

- 任何會呼叫模型的執行(含重跑、續跑),都要先說明並在**當下**得到使用者同意。
- 不為了讓數字好看而重跑;奇怪的結果照實回報並解釋。
- 出錯、沒有答案的題目照紀錄保留。程式在 5 輪內沒有 `<Answer>` 的題目就是答錯,不補跑。
- **不要改方法本身**(華為的原始碼、提示詞、檢索參數、輪數)。只有讓腳本能在這台安裝或執行的問題可以修,先說明、取得同意,並把每一項改動記下來交回。
- 不要看著測試題的答案去調任何東西。
- 華為的原始碼沒有授權條款:不要放進我們的 repo,不要上傳。
- 不要提交、印出或上傳 `backend/.env`、`mysql_secret.env`、任何金鑰或密碼。
- 提交與推送只在使用者要求時做;提交訊息**不要**加 `Co-Authored-By`(測速結果那個提交加了,之後不要)。
- 判分不在這台做;不要把自己目測的對錯當成論文數字。

## 路徑

| 東西 | 位置 |
|---|---|
| 程式 | repo 的 `backend/baselines/tablerag_huawei/` |
| 下載的一切 | repo 旁邊的 `tablerag_school\`(例如 `C:\tablerag_school\`) |
| 華為原始碼 | `tablerag_school\TableRAG` |
| 模型 | `tablerag_school\models` |
| 輸入資料與向量快取 | `tablerag_school\data\filings\<財報>\` |
| MySQL | `tablerag_school\mysql-8.0.24-winx64`,資料在 `mysql_data`,只聽 127.0.0.1:3307 |
| MySQL 錯誤紀錄 | `tablerag_school\mysql_error.log` |

## 可能遇到的問題

| 現象 | 處理 |
|---|---|
| `py -3.13` 找不到 | 安裝 Python 3.13(測速時這台用的就是 3.13) |
| MySQL 初始化失敗 | 安裝 <https://aka.ms/vs/17/release/vc_redist.x64.exe>,刪掉未完成的 `mysql_data` 再跑 setup |
| 3307 已被占用 | 先確認是不是上次留下的 mysqld;真的被別的程式占用,就設環境變數 `TABLERAG_HW_MYSQL_PORT` 換一個埠,在同一個視窗重跑 setup(只會更新 `my.ini`),之後的指令也要帶著這個變數 |
| `TABLERAG_HW_REQUIRE_GPU=1 but torch finds no GPU` | 驅動或 torch 版本問題,不要改成用 CPU 硬跑 |
| 顯存不足 | 關掉其他吃顯卡的程式;仍不行就回報,不要自行改批次大小 |
| `setup` 中途失敗後重跑,資料不完整 | 下載中斷可能留下壞掉的 `data.tar.gz` 或不完整的 `data\`:刪掉後重跑 setup |
