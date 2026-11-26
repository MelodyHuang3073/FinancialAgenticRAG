# Baseline: ReAcTable on our 300 questions

Paper: Zhang et al., *ReAcTable: Enhancing ReAct for Table Question Answering*, PVLDB 2024 (arXiv 2310.00815).
Code: <https://github.com/yunjiazhang/ReAcTable>, commit `aefc7a3` (setup.py says MIT). It is **not copied into this repository**:
clone it and pass its folder as `-Source` / `--source`.

| File | Role |
|---|---|
| `build_inputs.py` | one long table per filing from the rows our parser extracted, and the questions as JSONL |
| `compat.py` | makes the released code run on gpt-5.4-mini (reasoning effort medium) without editing it; every difference is listed in its docstring |
| `run_questions.py` | runs the questions inside the container (single-file, `--ids`, `--shard`, `--resume`) |
| `Dockerfile`, `run_docker.ps1` | the container: the method executes Python the model writes, so it sees only the folders it needs |
| `daily_run.py` | runs both sets in four containers within the free daily allowance and goes on after the next 00:00 UTC; a `STOP` file pauses it |

```
docker build -t reactable-baseline:1 backend/baselines/reactable
cd backend
python -m baselines.reactable.build_inputs --out <data dir> --set all
.\baselines\reactable\run_docker.ps1 -Source <ReAcTable> -Data <data dir> -Out <folder> -RunArgs "--ids train-1,train-3"
python -m baselines.reactable.daily_run --root <run folder> --source <ReAcTable> --train-data <data dir> --out-data <data dir>
```
`run_docker.ps1` by itself has no daily limit; the long runs go through `daily_run.py`. Offline tests: `tests/test_reactable.py`.
