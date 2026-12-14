"""Turn each filing into a T-RAG table corpus, and write the questions as JSONL.

T-RAG retrieves from a corpus of tables. In our single-file setting the corpus of a question is the tables of its own
filing: one node per (page, table name), in the layout of the authors' MultiTableQA files ({"table_idx", "caption",
"table": {"header", "rows"}}). The tables are the rows our own parser extracted from the PDF, as for the other table
baselines (state this in the thesis); values are the text as printed. Text passages are not used, because T-RAG has no
text input. The benchmark's table decomposition and its example queries are parts of its data set, not of the method.

    python -m baselines.trag.build_inputs --out <data dir> [--set train|out|all]      (run from backend/)
"""
import argparse
import ast
import json
import os
import pickle
import re
from collections import OrderedDict, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "tests")
SETS = {
    "train": ("financebench_qa_subset.json", "original_corpus_cache.pkl"),
    "out": ("financebench_outsample_qa.json", "outsample_corpus_cache.pkl"),
}


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower().replace("dated", ""))


def company_for(doc_name, companies):
    target = _norm(doc_name)
    by_norm = {_norm(c): c for c in companies}
    if target in by_norm:
        return by_norm[target]
    for n, c in by_norm.items():
        if target.startswith(n) or n.startswith(target):
            return c
    raise KeyError(f"no cached filing matches doc_name {doc_name!r}")


def raw(entry):
    r = entry.get("raw_data") or {}
    return ast.literal_eval(r) if isinstance(r, str) else r


def filing_tables(entries):
    groups = OrderedDict()
    for e in entries:
        if e.get("type") == "table_row" and str(raw(e).get("line_item", "")).strip():
            groups.setdefault((int(e["page_number"]), e.get("table_name", "")), []).append(raw(e))
    tables = []
    for (page, name), rows in sorted(groups.items(), key=lambda kv: kv[0][0]):
        periods = list(OrderedDict((k, None) for r in rows for k in r if k != "line_item"))
        body = [[str(r["line_item"]).strip()] + [str(r.get(p) or "").strip() for p in periods] for r in rows]
        tables.append({"table_idx": len(tables), "page": page, "caption": name,
                       "table": {"header": ["line_item"] + [str(p) for p in periods], "rows": body}})
    return tables


def build(out_dir, which="train", tests_dir=TESTS):
    os.makedirs(os.path.join(out_dir, "corpora"), exist_ok=True)
    stats = {}
    for name, (qa_file, cache_file) in SETS.items():
        if which not in (name, "all"):
            continue
        qa = json.load(open(os.path.join(tests_dir, qa_file), encoding="utf-8"))
        with open(os.path.join(tests_dir, cache_file), "rb") as fp:
            cache = pickle.load(fp)                       # our own parsed corpus
        companies = sorted({u["company"] for u in cache["uploaded_files"]})
        by_company = defaultdict(list)
        for e in cache["corpus"]:
            by_company[e.get("company")].append(e)
        with open(os.path.join(out_dir, f"questions_{name}.jsonl"), "w", encoding="utf-8") as out:
            for i, item in enumerate(qa, 1):
                company = company_for(item["doc_name"], companies)
                corpus = re.sub(r"[^A-Za-z0-9_]", "_", company)
                if corpus not in stats:
                    tables = filing_tables(by_company[company])
                    with open(os.path.join(out_dir, "corpora", corpus + ".jsonl"), "w", encoding="utf-8") as fp:
                        fp.writelines(json.dumps(t, ensure_ascii=False) + "\n" for t in tables)
                    stats[corpus] = len(tables)
                out.write(json.dumps({"id": f"{name}-{i}", "doc_name": item["doc_name"], "corpus": corpus,
                                      "question": item["question"], "label": item["answer"],
                                      "question_type": item["question_type"]}, ensure_ascii=False) + "\n")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="all", choices=["train", "out", "all"])
    args = ap.parse_args()
    stats = build(args.out, args.set)
    sizes = sorted(stats.values())
    print(f"{len(stats)} filings; tables min {sizes[0]}, median {sizes[len(sizes) // 2]}, max {sizes[-1]} (total {sum(sizes)})")
    print("filings without any table:", [c for c, v in stats.items() if not v])


if __name__ == "__main__":
    main()
