"""Tables for the Google TableRAG baseline (gpt-5.4-mini) from answers.json (label + rule per question) and usage_ledger/.
    python backend/experiment_results/baseline_tablerag_google/summarize.py   (writes summary.json next to it)"""
import collections, json, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(HERE, "answers.json"), encoding="utf-8"))
LAB = "CSPW"


def tab(sel):
    c = collections.Counter(r["label"] for r in sel)
    return {"n": len(sel), **{k: c[k] for k in LAB}, "accuracy": round(c["C"] / len(sel), 3),
            "with_final_answer": sum(r["final_answer"] for r in sel),
            "C_among_final_answers": sum(r["final_answer"] and r["label"] == "C" for r in sel),
            "used_all_5_rounds": sum(r["n_rounds"] >= 5 for r in sel),
            "empty_answer": sum(not r["answer"].strip() for r in sel)}


out = {"all": tab(rows)}
for name, key in (("train", "original"), ("out", "outsample")):
    out[name] = tab([r for r in rows if r["set"] == key])
types = sorted({r["question_type"] for r in rows})
out["by_type"] = {t: tab([r for r in rows if r["question_type"] == t]) for t in types}
out["by_type_and_set"] = {f"{s}/{t}": tab([r for r in rows if r["set"] == s and r["question_type"] == t])
                          for s in ("original", "outsample") for t in types}
out["not_correct_by_rule"] = dict(collections.Counter(f'{r["label"]} {r["rule"]}' for r in rows if r["label"] != "C").most_common())
out["not_correct"] = [{"id": r["id"], "label": r["label"], "rule": r["rule"], "final_answer": r["final_answer"]}
                      for r in rows if r["label"] != "C"]
out["rerun_once"] = [r["id"] for r in rows if r.get("rerun")]
out["errors"] = sum(bool(r["error"]) for r in rows)
for name, key in (("train", "original"), ("out", "outsample")):
    sel = [r for r in rows if r["set"] == key]
    e = [r["elapsed"] for r in sel]
    out[f"per_question_{name}"] = {"seconds_mean": round(st.mean(e), 1), "seconds_median": round(st.median(e), 1),
                                   "rounds_mean": round(st.mean(r["n_rounds"] for r in sel), 2)}
use = {}
for name in ("train", "out", "rerun"):
    c = collections.Counter()
    for line in open(os.path.join(HERE, "usage_ledger", f"{name}.jsonl"), encoding="utf-8"):
        d = json.loads(line)
        c["calls"] += 1
        for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
            c[k] += d.get(k, 0)
        c["capped_replies"] += d["completion_tokens"] >= 4000
    use[name] = dict(c)
use["total"] = {k: sum(use[n][k] for n in ("train", "out", "rerun")) for k in use["train"]}
out["usage"] = use
json.dump(out, open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ("all", "train", "out", "by_type", "not_correct_by_rule", "usage")}, ensure_ascii=False, indent=1))
