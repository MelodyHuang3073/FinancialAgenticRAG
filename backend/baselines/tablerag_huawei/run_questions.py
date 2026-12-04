"""Run the Huawei TableRAG code on our questions (single-file: each question sees only its own filing).

    python -m baselines.tablerag_huawei.run_questions --data-dir <built inputs> --prepare-only          (no LLM call)
    python -m baselines.tablerag_huawei.run_questions --data-dir <built inputs> --out results.json
        [--set train|out|all] [--ids train-1,train-2] [--limit 3] [--resume] [--stop-at 9450000]

Environment: TABLERAG_HW_SRC (cloned repository), TABLERAG_HW_MODELS (folder with bge-m3 and bge-reranker-v2-m3),
TABLERAG_HW_MYSQL_ENV (file with MYSQL_USER / MYSQL_PASSWORD / MYSQL_DATABASE), OPENAI_API_KEY (backend/.env is read).

Preparing a filing (no LLM call, no tokens): load its tables into MySQL with the released ingestion functions and
embed its chunks. Both are kept, so a later run only loads them. A question that ends without "<Answer>" within the
released limit of 5 iterations has an empty answer and is graded wrong (same rule as the other agent baselines).
No question is started once today's UTC total in the usage ledger OF THIS COMPUTER has reached --stop-at (the free allowance
is 10M tokens a day for the whole account); rerun with --resume after the next 00:00 UTC.
"""
import argparse
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(os.path.dirname(HERE))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

from baselines.tablerag_huawei import compat   # noqa: E402

MYSQL_PORT = int(os.environ.get("TABLERAG_HW_MYSQL_PORT", "3307"))


def read_env_file(path):
    values = {}
    for line in open(path, encoding="utf-8"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            values[k] = v
    return values


def load_questions(data_dir, name="train"):
    if name == "all":
        return load_questions(data_dir, "train") + load_questions(data_dir, "out")
    qs = []
    for line in open(os.path.join(data_dir, f"questions_{name}.jsonl"), encoding="utf-8"):
        q = json.loads(line)
        q["set"] = "original" if name == "train" else "outsample"
        q["n"] = int(q["id"].split("-")[1])
        qs.append(q)
    return qs


def select(qs, ids="", limit=0):
    if ids:
        wanted = [i.strip() for i in ids.split(",") if i.strip()]
        by_id = {q["id"]: q for q in qs}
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


class Runtime:
    def __init__(self, data_dir):
        data_dir = os.path.abspath(data_dir)
        env = read_env_file(os.environ["TABLERAG_HW_MYSQL_ENV"])
        self.data_dir = data_dir
        self.models = os.path.abspath(os.environ["TABLERAG_HW_MODELS"])
        schema_dir = os.path.join(data_dir, "schema")
        os.makedirs(schema_dir, exist_ok=True)
        db = {"host": "127.0.0.1", "port": MYSQL_PORT, "user": env["MYSQL_USER"], "password": env["MYSQL_PASSWORD"],
              "database": env["MYSQL_DATABASE"], "charset": "utf8mb4"}
        self.service, self.ingest, self.common = compat.load_offline(db, schema_dir)
        self.main, self.retriever_module = compat.load_online(self.service, self.models, os.path.join(data_dir, "work"))
        self.retrievers = {}

    def filing_dir(self, filing):
        return os.path.join(self.data_dir, "filings", filing)

    def load_tables(self, filing):
        """The released ingestion, one folder per filing; a marker file records the result."""
        marker = os.path.join(self.filing_dir(filing), "ingested.json")
        if os.path.exists(marker):
            return json.load(open(marker, encoding="utf-8"))
        excel = os.path.join(self.filing_dir(filing), "excel")
        failed, loaded = [], 0
        import shutil
        import tempfile
        for name in sorted(os.listdir(excel)):
            with tempfile.TemporaryDirectory() as one:        # the released function takes a folder; one bad table
                shutil.copy(os.path.join(excel, name), one)   # must not stop the others
                try:
                    self.ingest.parse_excel_file_and_insert_to_db(one)
                    loaded += 1
                except Exception as e:
                    failed.append({"table": name, "error": repr(e)[:300]})
        result = {"loaded": loaded, "failed": failed}
        save(marker, result)
        return result

    def retriever(self, filing):
        if filing not in self.retrievers:
            base = self.filing_dir(filing)
            self.retrievers[filing] = self.retriever_module.MixedDocRetriever(
                doc_dir_path=os.path.join(base, "doc"), excel_dir_path=os.path.join(base, "excel"),
                llm_path=os.path.join(self.models, "bge-m3"),
                reranker_path=os.path.join(self.models, "bge-reranker-v2-m3"),
                save_path=os.path.join(base, "embedding.pkl"))
        return self.retrievers[filing]

    def agent(self, filing):
        """main.TableRAG without its constructor, which builds one retriever over every document at once."""
        agent = self.main.TableRAG.__new__(self.main.TableRAG)
        agent.config = SimpleNamespace(excel_dir=os.path.join(self.filing_dir(filing), "csv"), max_iter=5)
        agent.max_iter, agent.cnt, agent.repo_id = self.main.MAX_ITER, 0, None
        agent.retriever, agent.function_lock = self.retriever(filing), threading.Lock()
        return agent


def plain(message):
    if isinstance(message, dict):
        return message
    return message.model_dump(exclude_none=True) if hasattr(message, "model_dump") else str(message)


def run_one(runtime, q):
    agent = runtime.agent(q["filing"])
    compat.reset_counters(q["id"])
    t0 = time.time()
    answer, messages = agent._run({"question": q["question"], "table_id": q["doc_name"]}, backbone="openai")
    tally = compat.counters()
    text = (answer or "").lstrip(": \n")
    return {"answer": text, "final_answer": answer is not None, "elapsed": time.time() - t0,
            "calls": tally["calls"], "input_tokens": tally["input_tokens"], "output_tokens": tally["output_tokens"],
            "reasoning_tokens": tally["reasoning_tokens"], "sql_ok": tally["sql_ok"], "sql_failed": tally["sql_failed"], "sql": tally["sql"],
            "trace": [plain(m) for m in messages]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--set", default="train", choices=["train", "out", "all"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--stop-at", type=int, default=9_450_000, help="start no question once today's ledger total reaches this")
    args = ap.parse_args()
    if not args.prepare_only and not args.out:
        raise SystemExit("--out is required unless --prepare-only")
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(BACKEND, ".env"))
    except ImportError:
        pass
    out = os.path.abspath(args.out) if args.out else ""
    qs = select(load_questions(os.path.abspath(args.data_dir), args.set), args.ids, args.limit)
    runtime = Runtime(args.data_dir)             # changes the working directory (the code writes relative log files)
    if args.prepare_only:
        filings = list(dict.fromkeys(q["filing"] for q in qs))
        for i, filing in enumerate(filings, 1):
            t0 = time.time()
            tables = runtime.load_tables(filing)
            t1 = time.time()
            chunks = len(runtime.retriever(filing).chunks)
            runtime.retrievers.clear()
            print(f"[{i}/{len(filings)}] {filing}: tables loaded {tables['loaded']}, failed {len(tables['failed'])} "
                  f"({t1 - t0:.0f}s); {chunks} chunks embedded ({time.time() - t1:.0f}s)", flush=True)
        return
    results = []
    if args.resume and os.path.exists(out):
        results = [r for r in json.load(open(out, encoding="utf-8")) if not r.get("error")]
    done = {r["id"] for r in results}
    todo = [q for q in qs if q["id"] not in done]
    print(f"{len(qs)} selected, {len(done)} already done, {len(todo)} to run", flush=True)
    from app.agent import usage_tracker
    for i, q in enumerate(todo, 1):
        used = usage_tracker.today_total()
        if used >= args.stop_at:
            print(f"STOP: today's total {used:,} >= {args.stop_at:,}; rerun with --resume after the next 00:00 UTC", flush=True)
            return
        rec = {"id": q["id"], "set": q["set"], "n": q["n"], "pid": os.getpid(), "started": time.strftime("%Y-%m-%d %H:%M:%S"), "doc_name": q["doc_name"], "question_type": q["question_type"],
               "question": q["question"], "gold": q["label"], "answer": "", "elapsed": 0.0, "error": None}
        t0 = time.time()
        try:
            runtime.load_tables(q["filing"])
            rec.update(run_one(runtime, q))
        except Exception as e:                    # keep going; the failure is part of the record
            rec["error"], rec["elapsed"] = repr(e), time.time() - t0
        results.append(rec)
        save(out, results)
        print(f"[{i}/{len(todo)}] {q['id']} {rec['elapsed']:.0f}s "
              f"{'ERROR ' + rec['error'] if rec['error'] else 'ok'}", flush=True)


if __name__ == "__main__":
    main()
