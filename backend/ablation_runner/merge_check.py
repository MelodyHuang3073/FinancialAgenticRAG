"""Merge the four shard files of one ablation row and check the run is complete and really that row.

    python backend/ablation_runner/merge_check.py --row 5 --run-dir <RunDir> --out answers_raw.json

Stops (and writes nothing) when: a question is missing or appears twice; a record has an error, an empty
answer or a fallback-shaped answer (the system's own rule-based synthesis, which means a model call failed);
a record was produced with another ablation row than --row (every record carries the row it ran with, and
config.json carries the row and the code commit the run was started from); config.json carries another model
or reasoning effort than the full-system comparison run (gpt-5.4-mini, medium); or the usage ledger lines
written since the run started (backend/.llm_usage; --ledger-since overrides the start time) contain a call by
any other model. Prints the problems found and, when nothing is wrong, the number of calls and tokens per caller.
The failure test and the ledger check are the ones of the model-swap runner (backend/llm_runner).
"""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ABL = os.path.join(HERE, "..", "experiment_results")
LLM_RUNNER = os.path.join(HERE, "..", "llm_runner")
MODEL, REASONING_EFFORT = "gpt-5.4-mini", "medium"   # the same as launch.ps1 and the full-system run


def _load(name):
    spec = importlib.util.spec_from_file_location("llm_runner_" + name, os.path.join(LLM_RUNNER, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, LLM_RUNNER)
    spec.loader.exec_module(mod)
    return mod


failure = _load("failed").failure
ledger = _load("merge_check").ledger


def merge(run_dir, row):
    cfg = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8-sig"))
    problems = []
    if str(cfg["ablate_row"]) != row:
        problems.append(f"config.json says row {cfg['ablate_row']}, expected {row}")
    if cfg.get("model") != MODEL or str(cfg.get("reasoning_effort")) != REASONING_EFFORT:
        problems.append(f"config.json says {cfg.get('model')} / {cfg.get('reasoning_effort')}, expected {MODEL} / {REASONING_EFFORT}")
    out = {}
    for tag, cand_file in (("train", "all_candidates_train.json"), ("out", "all_candidates_out.json")):
        cands = json.load(open(os.path.join(ABL, cand_file), encoding="utf-8"))
        rows = []
        for i in (0, 1):
            path = os.path.join(run_dir, f"{tag}_{i}.json")
            rows += json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
        got = {(r["doc_name"], r["question"]): r for r in rows}
        if len(got) != len(rows):
            problems.append(f"{tag}: a question appears twice")
        if len(rows) != len(cands):
            problems.append(f"{tag}: {len(rows)} records, expected {len(cands)}")
        for r in rows:
            who = f"{tag} {r['doc_name']} / {r['question'][:50]}"
            why = failure(r)
            if why:
                problems.append(f"{who}: {why}")
            if str((r.get("ablation") or {}).get("ablate_row")) != row:
                problems.append(f"{who}: produced with {r.get('ablation')}")
        out[tag] = rows
    return cfg, out, problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", choices=["1", "2a", "2b", "3", "4", "5"], required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ledger-since", default="", help="'YYYY-MM-DD HH:MM:SS'; default = start time in config.json")
    a = ap.parse_args()
    cfg, merged, problems = merge(a.run_dir, a.row)
    since = a.ledger_since or cfg["started"].replace("T", " ")
    lp, calls, tokens = ledger(MODEL, since)
    problems += sorted(set(lp))
    for p in problems:
        print("PROBLEM", p)
    if problems:
        sys.exit(1)
    json.dump(merged, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"row {a.row} on {MODEL} ({REASONING_EFFORT}): {sum(len(v) for v in merged.values())} questions, complete -> {a.out}")
    print("calls", dict(calls), "tokens", dict(tokens), "total", sum(tokens.values()))
