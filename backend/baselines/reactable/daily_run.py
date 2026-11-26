"""Run ReAcTable on both question sets within the free daily token allowance (it resets at 00:00 UTC). Runs on the host,
needs Docker Desktop; only the standard library is used.

    python daily_run.py --root <run folder> --source <ReAcTable> --train-data <inputs> --out-data <inputs>

Four containers answer the training set, then the outsample set. A container writes its own ledger and cannot see anybody
else's, so this program copies the container ledgers into backend/.llm_usage every few seconds and watches the total of the
day: at --drain-at no further question is started (a question takes about 150k tokens), at --stop-at the containers are
stopped (their unfinished questions are asked again next time). The rest waits for the next 00:02 UTC. A set gets at most
two passes a day (the second retries records that failed). It ends when every question has an answer record, or when
<root>/STOP exists (questions already started are finished first). Progress goes to <root>/daily.log.
"""
import argparse
import datetime as dt
import json
import os
import shutil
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
from app.agent import usage_tracker  # noqa: E402
from baselines.reactable import run_questions as rq  # noqa: E402

SHARDS = 4
SETS = ("train", "out")


def shard_dir(root, name, k):
    return os.path.join(root, f"{name}_run", f"shard{k}")


def container(name, k):
    return f"reactable-{name}{k}"


def left(args, name, k=None):
    """Ids of a set (or of one shard of it) that have no record yet, or only a failed one."""
    done = set()
    for j in range(SHARDS):
        p = os.path.join(shard_dir(args.root, name, j), "results.json")
        if os.path.exists(p):
            done |= {r["id"] for r in json.load(open(p, encoding="utf-8")) if not r.get("error")}
    qs = rq.select(rq.load_questions(getattr(args, f"{name}_data"), name), shard=f"{k}/{SHARDS}" if k is not None else "")
    return [q["id"] for q in qs if q["id"] not in done]


def sync_ledgers(root):
    """Copy every container ledger into the shared one, under a name that cannot meet a process id; return the day's total."""
    run = os.path.basename(os.path.abspath(root))
    os.makedirs(usage_tracker.USAGE_DIR, exist_ok=True)
    for name in SETS:
        for k in range(SHARDS):
            folder = os.path.join(shard_dir(root, name, k), "ledger")
            for f in os.listdir(folder) if os.path.isdir(folder) else []:
                if f.endswith(".jsonl"):
                    target = os.path.join(usage_tracker.USAGE_DIR, f"{f.split('_')[0]}_reactable-{run}-{name}{k}.jsonl")
                    shutil.copyfile(os.path.join(folder, f), target + ".tmp")
                    os.replace(target + ".tmp", target)
    return usage_tracker.today_total()


def command(args, name, k):
    return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(HERE, "run_docker.ps1"),
            "-Source", args.source, "-Data", getattr(args, f"{name}_data"), "-Out", shard_dir(args.root, name, k),
            "-Name", container(name, k), "-RunArgs", f"--set {name} --shard {k}/{SHARDS} --resume"]


def docker(*a):
    return subprocess.run(("docker",) + a, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def run_set(args, name, stopped, log, poll=5):
    ps = {}
    for k in range(SHARDS):
        if not left(args, name, k):
            continue
        out = shard_dir(args.root, name, k)
        os.makedirs(out, exist_ok=True)
        if os.path.exists(os.path.join(out, "STOP")):
            os.remove(os.path.join(out, "STOP"))
        docker("rm", "-f", container(name, k))          # left over when the computer or this program was stopped
        ps[k] = subprocess.Popen(command(args, name, k), stdout=open(os.path.join(out, "container.log"), "a", encoding="utf-8"),
                                 stderr=subprocess.STDOUT, cwd=BACKEND)
    draining = killed = False
    while any(p.poll() is None for p in ps.values()):
        time.sleep(poll)
        used = sync_ledgers(args.root)
        if not draining and (used >= args.drain_at or stopped()):
            draining = True
            log("no new questions, used", used)
            for k in ps:
                open(os.path.join(shard_dir(args.root, name, k), "STOP"), "w").close()
        if not killed and used >= args.stop_at:
            killed = True
            log("stopping the containers, used", used)
            for k in ps:
                docker("rm", "-f", container(name, k))
    sync_ledgers(args.root)
    return [p.returncode for p in ps.values()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--source", required=True, help="the cloned ReAcTable folder")
    ap.add_argument("--train-data", required=True)
    ap.add_argument("--out-data", required=True)
    ap.add_argument("--drain-at", type=int, default=9_000_000)
    ap.add_argument("--stop-at", type=int, default=9_450_000)
    args = ap.parse_args()
    os.makedirs(args.root, exist_ok=True)

    def log(*a):
        line = " ".join([dt.datetime.now().strftime("%m-%d %H:%M:%S")] + [str(x) for x in a])
        open(os.path.join(args.root, "daily.log"), "a", encoding="utf-8").write(line + "\n")

    def stopped():
        return os.path.exists(os.path.join(args.root, "STOP"))

    log("start pid", os.getpid(), os.environ.get("OPENAI_MODEL", "default model"))
    waiting = False
    while not stopped():
        if not docker("image", "inspect", "reactable-baseline:1"):
            if not waiting:
                log("Docker Desktop is not running (or the image reactable-baseline:1 is missing); trying again every minute")
            waiting = True
            time.sleep(60)
            continue
        waiting = False
        today = dt.datetime.now(dt.timezone.utc).date()
        for name in SETS:
            for _ in range(2):
                n = len(left(args, name))
                if not n or stopped() or sync_ledgers(args.root) >= args.drain_at:
                    break
                log(name, "left", n, "used", usage_tracker.today_total())
                log("exit", run_set(args, name, stopped, log), "left", len(left(args, name)), "used", usage_tracker.today_total())
        rest = {name: len(left(args, name)) for name in SETS}
        log("day", today, "used", sync_ledgers(args.root), "left", rest)
        if not any(rest.values()):
            break
        nxt = dt.datetime.combine(today + dt.timedelta(days=1), dt.time(0, 2), dt.timezone.utc)
        while dt.datetime.now(dt.timezone.utc) < nxt and not stopped():
            time.sleep(30)
    log("end", "STOP file" if stopped() else "all done")


if __name__ == "__main__":
    main()
