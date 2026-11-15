"""Run Google TableRAG on both question sets within the free daily token allowance (it resets at 00:00 UTC).

    python daily_run.py --root <run folder> --data-dir <questions and tables> --db-dir <embedding databases>

Four processes answer the training set, then the outsample set, until today's ledger total reaches --stop-at; the rest waits
for the next 00:02 UTC. A set gets at most two passes a day (the second retries records that failed). It ends when every
question has an answer record, or when <root>/STOP exists. Progress goes to <root>/daily.log.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BACKEND = os.environ.get("FARAG_BACKEND") or ROOT  # set when run from a copy: usage ledger and .env stay in the repo
for _p in (BACKEND, ROOT):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)
from baselines.tablerag_google import run_questions as rq  # noqa: E402

SHARDS = 4


def left(root, data_dir, name):
    """Ids of a set that have no record yet, or only a failed one."""
    done = set()
    for k in range(SHARDS):
        p = os.path.join(root, f"{name}_run", f"results_{k}.json")
        if os.path.exists(p):
            done |= {r["id"] for r in json.load(open(p, encoding="utf-8")) if not r.get("error")}
    return [q["id"] for q in rq.load_questions(data_dir, name) if q["id"] not in done]


def command(args, name, k):
    out = os.path.join(args.root, f"{name}_run")
    return [sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "run_questions.py"), "--data-dir", args.data_dir,
            "--db-dir", args.db_dir, "--set", name, "--shard", f"{k}/{SHARDS}", "--resume", "--out", os.path.join(out, f"results_{k}.json"),
            "--log-dir", os.path.join(out, f"log_{k}"), "--query-cache", os.path.join(args.root, "query_vectors"), "--stop-at", str(args.stop_at)]


def run_set(args, name):
    out = os.path.join(args.root, f"{name}_run")
    os.makedirs(out, exist_ok=True)
    ps = []
    for k in range(SHARDS):
        log = open(os.path.join(out, f"run_{k}.log"), "a", encoding="utf-8")
        ps.append(subprocess.Popen(command(args, name, k), stdout=log, stderr=subprocess.STDOUT, cwd=BACKEND))
    return [p.wait() for p in ps]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--db-dir", required=True)
    ap.add_argument("--stop-at", type=int, default=9_450_000)
    args = ap.parse_args()
    from app.agent import usage_tracker
    os.makedirs(args.root, exist_ok=True)

    def log(*a):
        line = " ".join([dt.datetime.now().strftime("%m-%d %H:%M:%S")] + [str(x) for x in a])
        open(os.path.join(args.root, "daily.log"), "a", encoding="utf-8").write(line + "\n")

    def stopped():
        return os.path.exists(os.path.join(args.root, "STOP"))

    log("start pid", os.getpid(), rq.MODEL)
    while not stopped():
        today = dt.datetime.now(dt.timezone.utc).date()
        for name in ("train", "out"):
            for _ in range(2):
                n = len(left(args.root, args.data_dir, name))
                if not n or stopped() or usage_tracker.today_total() >= args.stop_at:
                    break
                log(name, "left", n, "used", usage_tracker.today_total())
                log("exit", run_set(args, name), "left", len(left(args.root, args.data_dir, name)), "used", usage_tracker.today_total())
        rest = {name: len(left(args.root, args.data_dir, name)) for name in ("train", "out")}
        log("day", today, "used", usage_tracker.today_total(), "left", rest)
        if not any(rest.values()):
            break
        nxt = dt.datetime.combine(today + dt.timedelta(days=1), dt.time(0, 2), dt.timezone.utc)
        while dt.datetime.now(dt.timezone.utc) < nxt and not stopped():
            time.sleep(30)
    log("end", "STOP file" if stopped() else "all done")


if __name__ == "__main__":
    main()
