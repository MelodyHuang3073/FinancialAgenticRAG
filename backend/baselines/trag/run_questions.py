"""Ask the model T-RAG's final prompt for every question (one call per question; retrieve.py must have run before).

    python -m baselines.trag.run_questions --data-dir <built inputs> --out results.json
        [--set train|out|all] [--ids train-1,train-2] [--limit 3] [--resume] [--stop-at 9450000] [--daily]

No question is started once today's UTC ledger total (all callers) has reached --stop-at: the free allowance is 10M tokens
a day. With --daily the program then waits for the next 00:02 UTC and goes on by itself; a file named STOP next to --out
ends it. Records that failed are asked again by the next pass (at most two passes a day). A reply without <answer> has an
empty answer.
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BACKEND = os.environ.get("FARAG_BACKEND") or ROOT  # set when run from a copy: usage ledger and .env stay in the repo
for _p in (BACKEND, ROOT):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)
from baselines.trag import compat  # noqa: E402
from baselines.trag.retrieve import read_jsonl  # noqa: E402


def load_questions(data_dir, which):
    qs = []
    for name in ("train", "out"):
        if which not in (name, "all"):
            continue
        found = {r["id"]: r for r in read_jsonl(os.path.join(data_dir, f"retrieved_{name}.jsonl"))}
        for q in read_jsonl(os.path.join(data_dir, f"questions_{name}.jsonl")):
            if q["id"] not in found:
                raise SystemExit(f"{q['id']} has no retrieved tables; run retrieve.py first")
            qs.append({**q, "set": "original" if name == "train" else "outsample", "n": int(q["id"].split("-")[1]),
                       "retrieved": found[q["id"]]})
    return qs


def select(qs, ids="", limit=0):
    if ids:
        by_id = {q["id"]: q for q in qs}
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise SystemExit(f"unknown ids: {missing}")
        qs = [by_id[i] for i in wanted]
    return qs[:limit] if limit else qs


def save(path, results):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(results, fp, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def question_prompt(build_prompt, data_dir, q):
    corpus = {t["table_idx"]: t for t in read_jsonl(os.path.join(data_dir, "corpora", q["corpus"] + ".jsonl"))}
    return build_prompt(q["question"], [corpus[i] for i in q["retrieved"]["tables"]])


def run_pass(args, qs, results, client, build_prompt):
    """Ask what is left; False when the daily limit or the STOP file ended the pass."""
    from app.agent import usage_tracker
    results[:] = [r for r in results if not r.get("error")]
    done = {r["id"] for r in results}
    todo = [q for q in qs if q["id"] not in done]
    print(f"{dt.datetime.now():%m-%d %H:%M:%S} {len(qs)} selected, {len(done)} already done, {len(todo)} to run", flush=True)
    for i, q in enumerate(todo, 1):
        used = usage_tracker.today_total()
        if used >= args.stop_at or stopped(args):
            print(f"STOP: today's total {used:,} (limit {args.stop_at:,}); {len(todo) - i + 1} questions left", flush=True)
            return False
        rec = {"id": q["id"], "set": q["set"], "n": q["n"], "doc_name": q["doc_name"], "question_type": q["question_type"],
               "question": q["question"], "gold": q["label"], "answer": "", "elapsed": 0.0, "error": None,
               "n_tables": q["retrieved"]["n_tables"], "tables": q["retrieved"]["tables"]}
        t0 = time.time()
        try:
            rec["reply"], tokens = compat.ask(client, question_prompt(build_prompt, args.data_dir, q))
            rec.update(tokens, answer=compat.read_answer(rec["reply"]))
        except Exception as e:                    # keep going; the failure is part of the record
            rec["error"] = repr(e)[:600]
        rec["elapsed"] = time.time() - t0
        results.append(rec)
        save(args.out, results)
        print(f"[{i}/{len(todo)}] {q['id']} {rec['elapsed']:.0f}s {'ERROR ' + rec['error'] if rec['error'] else 'ok'}", flush=True)
    return True


def stopped(args):
    return os.path.exists(os.path.join(os.path.dirname(os.path.abspath(args.out)), "STOP"))


def left(qs, results):
    return len(qs) - len({r["id"] for r in results if not r.get("error")} & {q["id"] for q in qs})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="all", choices=["train", "out", "all"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-at", type=int, default=9_450_000)
    ap.add_argument("--daily", action="store_true", help="go on after the next 00:02 UTC until every question is answered")
    args = ap.parse_args()
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(BACKEND, ".env"))
    except ImportError:
        pass
    from openai import OpenAI
    client = OpenAI(max_retries=5, timeout=600)
    build_prompt = compat.load_prompt()
    qs = select(load_questions(args.data_dir, args.set), args.ids, args.limit)
    results = json.load(open(args.out, encoding="utf-8")) if args.resume and os.path.exists(args.out) else []
    while True:
        today = dt.datetime.now(dt.timezone.utc).date()
        for _ in range(2 if args.daily else 1):
            if not left(qs, results) or not run_pass(args, qs, results, client, build_prompt):
                break
        if not args.daily or not left(qs, results) or stopped(args):
            break
        nxt = dt.datetime.combine(today + dt.timedelta(days=1), dt.time(0, 2), dt.timezone.utc)
        while dt.datetime.now(dt.timezone.utc) < nxt and not stopped(args):
            time.sleep(30)
    print(f"end: {left(qs, results)} questions left", flush=True)


if __name__ == "__main__":
    main()
