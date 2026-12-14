"""T-RAG's retrieval for every question, on this computer and without any API call (about a second per table on a CPU).

    python -m baselines.trag.retrieve --data-dir <built inputs> [--set train|out|all]

Writes <data dir>/retrieved_<set>.jsonl: per question the tables left after clustering and the ranked tables with their
scores. Filings already done are skipped, so it can be stopped and started again. Needs TRAG_SRC and TRAG_MODELS.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from baselines.trag import compat  # noqa: E402


def read_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if os.path.exists(path) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--set", default="all", choices=["train", "out", "all"])
    args = ap.parse_args()
    retriever = None
    for name in ("train", "out"):
        if args.set not in (name, "all"):
            continue
        path = os.path.join(args.data_dir, f"retrieved_{name}.jsonl")
        done = {r["id"] for r in read_jsonl(path)}
        filings = {}
        for q in read_jsonl(os.path.join(args.data_dir, f"questions_{name}.jsonl")):
            if q["id"] not in done:
                filings.setdefault(q["corpus"], []).append(q)
        for n, (corpus, qs) in enumerate(filings.items(), 1):
            t0 = time.time()
            tables = read_jsonl(os.path.join(args.data_dir, "corpora", corpus + ".jsonl"))
            if tables:
                retriever = retriever or compat.load_retriever()
                index = compat.index_filing(retriever, tables)
            lines = []
            for q in qs:
                kept, ranked = compat.retrieve(retriever, index, q["question"]) if tables else ([], [])
                lines.append(json.dumps({"id": q["id"], "corpus": corpus, "n_tables": len(tables), "after_clustering": kept,
                                         "tables": [i for i, _ in ranked], "scores": [round(s, 6) for _, s in ranked]}) + "\n")
            with open(path, "a", encoding="utf-8") as fp:
                fp.write("".join(lines))
            print(f"[{name} {n}/{len(filings)}] {corpus}: {len(tables)} tables, {len(qs)} questions, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
