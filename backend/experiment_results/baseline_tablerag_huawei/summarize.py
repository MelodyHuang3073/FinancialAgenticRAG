"""Tables for the Huawei TableRAG baseline (gpt-5.4-mini; training set and new independent set, 150 questions each) from
answers.json, index_summary.json and usage_ledger/.
    python backend/experiment_results/baseline_tablerag_huawei/summarize.py   (writes summary.json next to it)

The method makes several model calls per question (agent rounds, combine step, NL2SQL). answers.json holds what each
question used; the usage ledger holds every model call of the run, split by set (each line names its question)."""
import collections, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
ALL, INDEX = load("answers.json"), load("index_summary.json")
SETS = {"train": "original", "out": "outsample"}
LAB = "CSPW"


def tab(sel):
    c = collections.Counter(r["label"] for r in sel)
    return {"n": len(sel), **{k: c[k] for k in LAB}, "accuracy": round(c["C"] / len(sel), 3) if sel else None}


def stat(values):
    return {"mean": round(st.mean(values), 1), "median": round(st.median(values), 1), "max": round(max(values), 1)}


out = {"total": tab(ALL)}
for name, tag in SETS.items():
    rows = [r for r in ALL if r["set"] == tag]
    res = out[name] = tab(rows)
    res["by_type"] = {t: tab([r for r in rows if r["question_type"] == t]) for t in sorted({r["question_type"] for r in rows})}
    res["by_table_in_first_prompt"] = {str(f): tab([r for r in rows if r["table_in_prompt"] == f]) for f in (True, False)}
    res["rules_not_correct"] = {lab: dict(collections.Counter(str(r["rule"]) for r in rows if r["label"] == lab)) for lab in "SPW"}
    res["not_correct"] = [{"id": r["id"], "label": r["label"], "rule": r["rule"]} for r in rows if r["label"] != "C"]
    res["no_final_answer"] = [r["id"] for r in rows if not r["final_answer"]]
    tokens = [r["input_tokens"] + r["output_tokens"] for r in rows]
    res["records"] = {
        **{k: sum(r[k] for r in rows) for k in ("calls", "input_tokens", "output_tokens", "reasoning_tokens", "sql_ok", "sql_failed")},
        "tokens": sum(tokens), "tokens_per_question": stat(tokens), "calls_per_question": stat([r["calls"] for r in rows]),
        "seconds_per_question": stat([r["elapsed"] for r in rows]), "seconds_sum": round(sum(r["elapsed"] for r in rows)),
        "errors": sum(r["error"] is not None for r in rows),
    }
out["index"] = {"filings": len(INDEX), "tables_loaded": sum(v["tables_loaded"] for v in INDEX.values()),
                "tables_failed": sum(len(v["tables_failed"]) for v in INDEX.values()),
                "filings_without_tables": sorted(k for k, v in INDEX.items() if v["tables_loaded"] == 0)}
out["usage_ledger"] = {}
for name in (*SETS, "trials"):
    total, days, models = collections.Counter(), collections.defaultdict(collections.Counter), collections.Counter()
    for line in open(os.path.join(HERE, "usage_ledger", f"{name}.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        models[d["model"]] += 1
        for c in (total, days[d["date"]]):
            c["calls"] += 1
            for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
                c[k] += d.get(k) or 0
    out["usage_ledger"][name] = {**total, "models": dict(models), "by_day": {k: dict(v) for k, v in sorted(days.items())}}
for name in SETS:
    out[name]["ledger_minus_records_tokens"] = out["usage_ledger"][name]["total_tokens"] - out[name]["records"]["tokens"]
    out[name]["ledger_minus_records_calls"] = out["usage_ledger"][name]["calls"] - out[name]["records"]["calls"]
json.dump(out, open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
print(json.dumps({k: ({a: b for a, b in v.items() if a != "not_correct"} if k in SETS else v) for k, v in out.items()},
                 ensure_ascii=False, indent=1))
