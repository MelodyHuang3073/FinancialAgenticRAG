# 對照 baseline:Google TableRAG(gpt-5-mini,單檔 150 題訓練集)

方法:Chen 等,*TableRAG: Million-Token Table Understanding with Language Models*,NeurIPS 2024(arXiv 2410.04739);程式碼 google-research/table_rag(未放進本倉庫,轉接層在 `backend/baselines/tablerag_google/`)。
評分依 `EXPERIMENT_PLAN.md` 第 9 節,由 AI 助理逐題讀完答案判定,作者複核;沒有獨立的第二位評審。

## 結果(C / S / P / W)

| 範圍 | 題數 | C | S | P | W | 有最終答案 | 5 輪用完 |
|---|---|---|---|---|---|---|---|
| 訓練集 | 150 | **41** | 0 | 6 | 103 | 58 | 108 |

- 完整系統(基準)訓練集:144 / 0 / 3 / 3。
- 有最終答案的 58 題中,判 C 的有 41 題;沒有最終答案的題一律判 W(答案欄是最後一段想法,沒有結論)。
- 依題型:數值題 50 題 21 C;領域題 50 題 12 C;說明題 50 題 8 C。分組細節見 `summary.json`。
- 逐題標籤與判分依據在 `labels.json`(格式與規則編號見 `grading_check.py`),附註在 `answers.json` 的 `note`。

## 怎麼讀這個數字
這個方法照 Google 預設最多推理 5 輪(想法、動作、觀察)。gpt-5-mini 在這些財報長表上常常反覆查同樣的資料,5 輪用完仍沒寫出 Final Answer,原程式就把最後一段想法當作答案。所以 W 裡大多是「沒有答案」,不是「答錯」:
- 有最終答案的題,正確率 41/58 = 70.7%(有選擇偏差:容易的題比較容易收尾,不能單獨拿來和完整系統比);
- 同一個分母下的總正確率是 41/150 = 27.3%。
沒有為了讓數字好看而改輪數、提示詞或程式。

## 和原論文設定的差異(逐項如實列出)
1. **輸入**:Google 的方法只吃一張表、沒有文字。每份財報用我們解析器抽出的表格列合成一張長表(頁碼、科目、期間、數值、數字、單位),所以用到了我們的解析結果。文字段落完全不進來。
2. **模型**:gpt-5-mini(推理模型)。它不接受 `temperature`、`top_p`、`stop`、`max_tokens`:轉接層拿掉這些參數,改送 `max_completion_tokens = 4000`(推理 token 也算在內,原設定是 128),並自己在 "Observation:" 處截斷。
3. **回覆上限造成的空回覆**:12 次呼叫撞到 4,000 上限(約 1.2%),回覆是空的。這是我的設定造成,不是方法的限制;沒有補跑也沒有調高。
4. **提示詞**:Google 沒有財報任務的提示詞,用它的 wtq 提示詞加一段長表的欄位說明與「答案用題目要的單位與形式」一行。
5. **相依套件**:langchain 1.x、Vertex AI、transformers 的 import 在轉接層處理(原始碼沒改);pandas 必須是 2.x。逐項見 `compat.py` 檔頭。
6. **嵌入**:text-embedding-3-large(Google 預設),每份財報建一次欄位庫與儲存格庫(`build_index.py`),費用另計(約 0.4 美元,從付費餘額扣),不在用量紀錄裡。
7. 其他參數都用 Google 預設:top_k 5、最多 5 輪、儲存格庫上限 10,000、每題一次(沒有自我一致性投票)。

## 已知限制與邊界判斷
- 有 11 題所在財報抽出的表格列少於 300 列(我們解析器的限制)。
- 第一次執行有 3 題答案欄完全是空的(train-25、61、66):依第 9.1 節各補跑一次(設定相同),補跑後仍都判 W(train-66 這次給了最終答案「No production rate changes」,與標準答案相反)。這 3 題的 `answers.json` 記錄是補跑的結果,`traces.json` 的 `first_run_solution` 保留第一次的紀錄。
- 邊界判斷:train-1(答 -1577.0,金額與標準答案同、帶現金流量表的負號)判 C;train-106(Yes 並給股利總額)判 C;train-8 判 P。
- 和已判過的各組逐題比對,`grading_check.py` 無不符;沒有改到其他組的標籤。
- 和完整系統的逐題比對:TableRAG 判 C 但完整系統不是 C 的只有 train-135(完整系統取到不同數字)。

## 檔案
- `answers.json`:150 題的答案、標籤、判分依據、輪數、token。
- `traces.json`:每題的完整推理紀錄(想法、動作、觀察)與查詢擴展結果。
- `labels.json`、`summary.json`、`summarize.py`。
- `usage_ledger/train.jsonl`、`rerun.jsonl`:正式執行與 3 題補跑的模型呼叫紀錄(`trials.jsonl` 是正式執行前的試跑與除錯,含一次 gpt-4o-mini 的 5 題試跑,不計入結果)。

## 用量
- 正式執行:980 次呼叫、2,565,062 token;3 題補跑:21 次呼叫、86,474 token;合計 2,651,536 token(免費額度內)。
- 每題平均 82.1 秒(補跑後)。
