"""Run PageIndex on both question sets over several days, within the free daily allowance (it resets at 00:00 UTC).

    python daily_run.py --root <run folder> [--offset-today 0]

Each UTC day: four shards answer and index until today's ledger total reaches --stop-at, then one shard at a time answers
questions on filings that are already indexed (and indexes a few more while 500k tokens remain) until --stop-hard. The training set comes first, then the outsample set. When
the day is used up it waits for the next 00:02 UTC. It ends when every question has a record, or when <root>/STOP exists.
--offset-today: tokens used today that are missing from the ledger folder. Progress goes to <root>/daily.log.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_questions import BACKEND, load_questions, resume_state  # noqa: E402  (also puts the backend on sys.path)

DATA = r"C:\Users\y9205\financial_agentic_rag_runs\tablerag_google"
SETS = [("train", "train_run", os.path.join(DATA, "data")), ("out", "out_run", os.path.join(DATA, "data_out1209"))]


def left(root, name, folder, data):
    done = set()
    for k in range(4):
        p = os.path.join(root, folder, f"results_{k}.json")
        if os.path.exists(p):
            done |= resume_state(json.load(open(p, encoding="utf-8")))[1]
    return len([q for q in load_questions(data, name) if q["id"] not in done])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--stop-at", type=int, default=8_200_000)
    ap.add_argument("--stop-hard", type=int, default=9_450_000)
    ap.add_argument("--offset-today", type=int, default=0)
    args = ap.parse_args()
    from app.agent import usage_tracker
    first_day = dt.datetime.now(dt.timezone.utc).date()

    def log(*a):
        line = " ".join([dt.datetime.now().strftime("%m-%d %H:%M:%S")] + [str(x) for x in a])
        open(os.path.join(args.root, "daily.log"), "a", encoding="utf-8").write(line + "\n")

    def stopped():
        return os.path.exists(os.path.join(args.root, "STOP"))

    def shard(name, folder, data, k, limit, *extra):
        out = os.path.join(args.root, folder)
        os.makedirs(out, exist_ok=True)
        f = open(os.path.join(out, f"run_{k}.log"), "a", encoding="utf-8")
        return subprocess.Popen([sys.executable, "-X", "utf8", "-u", os.path.join(HERE, "run_questions.py"), "--out", out, "--set", name,
                                 "--data-dir", data, "--shard", f"{k}/4", "--stop-at", str(limit), *extra],
                                stdout=f, stderr=subprocess.STDOUT, cwd=BACKEND)

    log("start pid", os.getpid())
    while not stopped():
        today = dt.datetime.now(dt.timezone.utc).date()
        off = args.offset_today if today == first_day else 0
        for name, folder, data in SETS:
            n = left(args.root, name, folder, data)
            if not n or stopped() or usage_tracker.today_total() + off >= args.stop_at:
                continue
            log(name, "left", n, "used", usage_tracker.today_total() + off, "-> 4 shards")
            ps = [shard(name, folder, data, k, args.stop_at - off) for k in range(4)]
            log("exit", [p.wait() for p in ps], "left", left(args.root, name, folder, data), "used", usage_tracker.today_total() + off)
        # what is left of the day: one process at a time, answer on indexed filings / index a few more / answer on those
        for limit, extra in ((args.stop_hard, ["--no-index"]), (args.stop_hard - 500_000, []), (args.stop_hard, ["--no-index"])):
            for name, folder, data in SETS:
                for k in range(4):
                    if not stopped() and left(args.root, name, folder, data) and usage_tracker.today_total() + off < limit:
                        shard(name, folder, data, k, limit - off, *extra).wait()
        rest = {name: left(args.root, name, folder, data) for name, folder, data in SETS}
        log("day", today, "used", usage_tracker.today_total() + off, "left", rest)
        if not any(rest.values()):
            break
        nxt = dt.datetime.combine(today + dt.timedelta(days=1), dt.time(0, 2), dt.timezone.utc)
        while dt.datetime.now(dt.timezone.utc) < nxt and not stopped():
            time.sleep(30)
    log("end", "STOP file" if stopped() else "all done")


if __name__ == "__main__":
    main()
