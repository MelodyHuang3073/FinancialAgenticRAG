# Baseline: T-RAG on our 300 questions

Paper: Zou et al., *RAG over Tables: Hierarchical Memory Index, Multi-Stage Retrieval, and Benchmarking*, arXiv 2504.01346.
Code: <https://github.com/jiaruzouu/T-RAG>, commit `a156dc3` (MIT). It is **not copied into this repository**: clone it and point
`TRAG_SRC` at it.

T-RAG takes a corpus of tables and **no text**. In our single-file setting the corpus of a question is its own filing's tables.

| File | Role |
|---|---|
| `build_inputs.py` | one table corpus per filing from the rows our parser extracted, and the 300 questions as JSONL |
| `compat.py` | runs the released clustering, graph retrieval and prompt on our data and on gpt-5.4-mini (reasoning effort medium) without editing them; every difference is listed in its docstring |
| `retrieve.py` | the retrieval of all questions, on the local CPU, without API calls (5,796 tables, about two hours) |
| `run_questions.py` | one model call per question (`--ids`, `--resume`, `--stop-at` daily token limit, `--daily` goes on after the next 00:00 UTC; a `STOP` file pauses it) |

```
python -m venv venv && venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
venv/Scripts/python -m pip install -r backend/baselines/trag/requirements.txt
set TRAG_SRC=<path>\T-RAG
set TRAG_MODELS=<folder with contriever (facebook/contriever) and e5-large-v2 (intfloat/e5-large-v2)>
cd backend
python -m baselines.trag.build_inputs --out <data dir>
python -m baselines.trag.retrieve --data-dir <data dir>
python -m baselines.trag.run_questions --data-dir <data dir> --out <results.json> --ids train-1,train-2
```
Offline tests: `tests/test_trag.py`.

## Known limits (to report with the results)
- Text passages are not used, so questions whose evidence is narrative can only be answered from table numbers.
- The method retrieves by caption and column headers only. Our parser gives a table no printed title, so its caption is the filing,
  the page number and the unit. Adding the row labels to that text was tried on six training filings (retrieval only, no model
  call) and kept the financial statements less often, so the released form is used.
- The filings have 0 to 158 tables (median 49) and the method keeps up to 50, so for many filings the retrieval drops little.
