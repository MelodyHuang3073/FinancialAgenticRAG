"""Tables for stack step 3 (step 2 + the decomposer and formula library (C4); gpt-5.4-mini, reasoning effort medium) from answers.json (labels were read by hand, one answer at a time; run on 2026-12-24).
label = C/S/P/W by EXPERIMENT_PLAN.md section 9; rule = the decision-table row or 9.4 rule it was judged by; note = one-line reason.
The training set ran first, then the test set (2 processes each); run_windows.json holds the two windows.
Tokens come from each answer's own `tokens` field (the answer call) plus meta.decomposer_tokens (the planner's model calls); this runner does not use the usage ledger.
    python backend/experiment_results/stack_step3/summarize.py"""
import collections, json, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__))
rows = json.load(open(os.path.join(HERE, "answers.json"), encoding="utf-8"))
windows = json.load(open(os.path.join(HERE, "run_windows.json"), encoding="utf-8"))
def tab(sel):
    c = collections.Counter(r["label"] for r in sel)
    return {k: c[k] for k in "CSPW"}
PRICE_IN, PRICE_OUT = 0.75, 4.5  # gpt-5.4-mini list price, USD per 1M tokens
SETS = (("train", "original"), ("test", "outsample"))
out = {"all": {"n": len(rows), **tab(rows)}}
for name, key in SETS:
    sel = [r for r in rows if r["set"] == key]
    out[name] = {"n": len(sel), **tab(sel)}
out["by_type"] = {t: {"n": sum(r["question_type"] == t for r in rows), **tab([r for r in rows if r["question_type"] == t])} for t in sorted({r["question_type"] for r in rows})}
def wk(sel):
    c = collections.Counter(r.get("w_kind") for r in sel if r["label"] == "W")
    return {"W": c["lack"] + c["wrong"], "lack_or_ask_back": c["lack"], "gave_wrong_answer": c["wrong"]}
out["w_breakdown"] = {n: wk([r for r in rows if r["set"] == k]) for n, k in SETS}
out["per_set"] = {}
for name, key in SETS:
    sel = [r for r in rows if r["set"] == key]
    ap = sum(r["tokens"][0] for r in sel); ac = sum(r["tokens"][1] for r in sel); e = [r["elapsed"] for r in sel]
    dp = sum(r["meta"]["decomposer_tokens"][0] for r in sel); dc = sum(r["meta"]["decomposer_tokens"][1] for r in sel)
    p, c = ap + dp, ac + dc
    out["per_set"][name] = {"answer_calls": len(sel), "decomposer_calls": sum(r["meta"]["decomposer_calls"] for r in sel), "errors": sum(bool(r["error"]) for r in sel),
                            "answer_tokens": {"prompt": ap, "completion": ac}, "decomposer_tokens": {"prompt": dp, "completion": dc},
                            "prompt_tokens": p, "completion_tokens": c,
                            "total_tokens": p + c, "tokens_per_question": (p + c) // len(sel), "list_price_usd": round((p * PRICE_IN + c * PRICE_OUT) / 1e6, 3), "wall_seconds": windows[name]["wall_seconds"],
                            "seconds_per_question": {"mean": round(st.mean(e), 1), "median": round(st.median(e), 1), "max": max(e)}}
out["total_tokens"] = sum(v["total_tokens"] for v in out["per_set"].values())
out["list_price_usd"] = round(sum(v["list_price_usd"] for v in out["per_set"].values()), 2)
json.dump(out, open(os.path.join(HERE, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
