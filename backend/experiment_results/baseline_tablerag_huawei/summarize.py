"""Tables for the Huawei TableRAG baseline (training set, 150 questions) from answers.json, index_summary.json and usage_ledger/.
    python backend/experiment_results/baseline_tablerag_huawei/summarize.py   (writes summary.json next to it)"""
import collections, json, os, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
load = lambda n: json.load(open(os.path.join(HERE, n), encoding="utf-8"))
rows, index = load("answers.json"), load("index_summary.json")


def tab(sel):
    c = collections.Counter(r["label"] for r in sel)
    return {"n": len(sel), **{k: c[k] for k in "CSPW"}}


out = {"train": tab(rows)}
out["by_type"] = {t: tab([r for r in rows if r["question_type"] == t]) for t in sorted({r["question_type"] for r in rows})}
out["by_table_in_first_prompt"] = {str(f): tab([r for r in rows if r["table_in_prompt"] == f]) for f in (True, False)}
out["not_correct"] = [{"id": r["id"], "label": r["label"], "rule": r["rule"]} for r in rows if r["label"] != "C"]
out["no_final_answer"] = [r["id"] for r in rows if not r["final_answer"]]
e = [r["elapsed"] for r in rows]
out["seconds_per_question"] = {"mean": round(st.mean(e), 1), "median": round(st.median(e), 1), "max": round(max(e), 1)}
out["questions"] = {k: sum(r[k] for r in rows) for k in ("calls", "input_tokens", "output_tokens", "sql_ok", "sql_failed")}
out["index"] = {"filings": len(index), **{k: sum(v[k] for v in index.values())
                for k in ("chunks", "tables_loaded", "tables_failed", "embed_seconds", "load_seconds")}}
use = {}
for name in ("train", "trials"):
    c = collections.Counter()
    for line in open(os.path.join(HERE, "usage_ledger", f"{name}.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        c["calls"] += 1
        for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
            c[k] += d.get(k) or 0
    use[name] = dict(c)
out["usage_ledger"] = use
json.dump(out, open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "not_correct"}, ensure_ascii=False, indent=1))
