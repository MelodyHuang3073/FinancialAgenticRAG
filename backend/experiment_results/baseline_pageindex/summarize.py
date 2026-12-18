"""Tables for the PageIndex baseline (gpt-5.4-mini, 300 questions) from answers.json, index_summary.json and usage_ledger/.
    python backend/experiment_results/baseline_pageindex/summarize.py   (writes summary.json next to it)

Cost has two parts: what each question used (calls / tokens in answers.json) and what building each filing's
index used (index_summary.json, one index per filing, shared by every question on that filing). The usage ledger
(every model call of the run) has no question id; its total is compared with the sum of the two parts."""
import collections
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(HERE, "answers.json"), encoding="utf-8"))
index = json.load(open(os.path.join(HERE, "index_summary.json"), encoding="utf-8"))
LAB = "CSPW"
SETS = {"train": "original", "out": "outsample"}


def tab(sel):
    c = collections.Counter(r["label"] for r in sel)
    return {"n": len(sel), **{k: c[k] for k in LAB}}


out = {"all": tab(rows)}
for name, s in SETS.items():
    sel = [r for r in rows if r["set"] == s]
    out[name] = tab(sel)
    out[f"{name}_by_type"] = {t: tab([r for r in sel if r["question_type"] == t]) for t in sorted({r["question_type"] for r in sel})}
out["not_correct"] = [{"id": r["id"], "label": r["label"], "rule": r["rule"], "note": r["note"]} for r in rows if r["label"] != "C"]
out["errors"] = [r["id"] for r in rows if r["error"]]


def cost(sel, idx):
    e, t, c = [r["elapsed"] for r in sel], [r["tokens"] for r in sel], [r["calls"] for r in sel]
    return {"questions": len(sel), "calls": sum(c), "tokens": sum(t), "tokens_mean": round(st.mean(t)),
            "tokens_median": round(st.median(t)), "tokens_max": max(t), "calls_mean": round(st.mean(c), 1),
            "seconds_mean": round(st.mean(e), 1), "seconds_median": round(st.median(e), 1),
            "index_filings": len(idx), "index_calls": sum(v["calls"] for v in idx.values()),
            "index_tokens": sum(v["tokens"] for v in idx.values()),
            "index_seconds": round(sum(v["seconds"] for v in idx.values()))}


for name, s in SETS.items():
    out[f"cost_{name}"] = cost([r for r in rows if r["set"] == s], {k: v for k, v in index.items() if v["set"] == name})
out["cost_all"] = cost(rows, index)
led = collections.Counter()
models = set()
for line in open(os.path.join(HERE, "usage_ledger", "usage.jsonl"), encoding="utf-8"):
    d = json.loads(line)
    models.add(d["model"])
    led["calls"] += 1
    for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
        led[k] += d.get(k) or 0
out["usage_ledger"] = {**led, "models": sorted(models)}
out["ledger_minus_records"] = led["total_tokens"] - out["cost_all"]["tokens"] - out["cost_all"]["index_tokens"]
json.dump(out, open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("all", "train", "out", "cost_all", "usage_ledger", "ledger_minus_records")}, ensure_ascii=False, indent=1))
