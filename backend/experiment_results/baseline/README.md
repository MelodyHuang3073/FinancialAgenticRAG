# 比較基準(完整系統,單檔 300 題)

疊加實驗的最後一步,也是所有消融的比較對象。規劃見上一層的 [EXPERIMENT_PLAN.md](../EXPERIMENT_PLAN.md),評分規則在其第 9 節。
之前以 gpt-5-mini 跑的結果已刪除;本組改以 gpt-5.4-mini(推理強度 medium)重跑,結果待補。

## 怎麼跑的

| 項目 | 內容 |
|---|---|
| 日期 | |
| 程式 | dev 分支(完整系統,沒有任何實驗開關) |
| 模型 | gpt-5.4-mini,推理強度 medium,每題只載入自己的財報,訓練集 150 題與獨立題組 150 題各跑一次 |
| 語料庫 | `tests/original_corpus_cache.pkl`、`tests/outsample_corpus_cache.pkl` |
| 跑法 | `llm_runner/launch.ps1`(預設 gpt-5.4-mini、medium),兩個題組各 2 個程序 |
| 檢查 | |
| 評分 | 依 EXPERIMENT_PLAN.md 第 9 節逐題判分,非 C 的標籤都記依據,通過 `grading_check.py` |

## 結果(C / S / P / W)

| | 題數 | C | S | P | W | 答對率 |
|---|---|---|---|---|---|---|
| 全部 | 300 | | | | | |
| 訓練集 | 150 | | | | | |
| 獨立題組 | 150 | | | | | |

## 題組的更正(判分時沿用)

- 獨立題組 88 Lockheed Martin 自由現金流:標準答案更正為 $6,908M(營業現金流 8,557 減資本支出 1,649)。
- 獨立題組 97 MGM 是否資本密集:標準答案更正為資產對營收約 2.36、資本支出 $1,069M 約占營收 6.1%。
- 獨立題組 60 Costco 毛利率是否穩定:標準答案更正為財報印的淨銷售口徑 11.1%、10.9%(總營收口徑也接受)。
- 獨立題組 134、135、136(Ulta)的題目補上「(ended January 31, 2026)」,標準答案不變。
- 獨立題組 81 Kraft Heinz 利息保障倍數:標準答案依訓練集 108 的慣例(EBIT 為負時倍數為零)。

## 用量與耗時(訓練集與獨立題組分開)

| | 訓練集 | 獨立題組 |
|---|---|---|
| 整段執行時間 | | |
| 每題耗時 平均 / 中位 / 最慢(秒) | | |
| 模型呼叫 | | |
| token 合計 | | |

## 檔案(重跑後補上)

| 檔案 | 內容 |
|---|---|
| `answers.json` | 300 題完整紀錄:題目、標準答案、模型答案、耗時、標籤、依據、說明 |
| `labels.json` | 逐題標籤與依據(給 `grading_check.py`) |
| `summary.json` | 統計與分集合的用量、耗時 |
| `summarize.py` | 由 `answers.json`、`usage_ledger/`、`run_windows.json` 重算 `summary.json` |
| `usage_ledger/` | 兩個題組的 token 用量原始帳本 |
| `run_windows.json` | 兩個題組的起訖時間與整段秒數 |
