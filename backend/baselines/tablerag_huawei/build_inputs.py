"""Turn each filing into the two inputs the Huawei TableRAG code reads: Excel tables and JSON text documents.

The official method keeps every table as its own spreadsheet (loaded into MySQL for the SQL branch) and the
surrounding text as documents (for the retrieval branch); a table and its passages share one file name, so a
retrieved passage points at its table. We reproduce that layout from the rows our own parser already extracted:

  * one table per (page, table name):  excel/<filing>_p<page>_t<k>.xlsx  (plus the same table as .csv, which the
    code reads to show the chosen table in its first prompt); columns are line_item and the period columns,
    values are the text as printed, an empty cell is "-" (the official markdown export skips empty cells, which
    would shift the columns);
  * one document per page that has text:  doc/<name>.json = {"page": n, "text": ...}, named like the page's first
    table when it has one, otherwise <filing>_p<page>.

Using our parser's output (not a parse of the PDF by the method itself) must be stated in the thesis.

    python -m baselines.tablerag_huawei.build_inputs --out <data dir> [--set train|out|all]   (run from backend/)
"""
import argparse
import ast
import csv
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
_ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")   # characters a spreadsheet cell cannot hold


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


def safe_name(company):
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_]", "_", company)).strip("_")


def raw(entry):
    r = entry.get("raw_data") or {}
    return ast.literal_eval(r) if isinstance(r, str) else r


def cell(value):
    text = _ILLEGAL.sub(" ", "" if value is None else str(value)).strip()
    if text.startswith("="):                     # never let a printed value become a spreadsheet formula
        text = "'" + text
    return text or "-"


def filing_tables(entries, company):
    """{file name: [header, row, ...]} for every table of the filing, in page order."""
    groups = OrderedDict()
    for e in entries:
        if e.get("type") == "table_row" and str(raw(e).get("line_item", "")).strip():
            groups.setdefault((int(e["page_number"]), e.get("table_name", "")), []).append(raw(e))
    tables, per_page = OrderedDict(), defaultdict(int)
    for (page, _), rows in sorted(groups.items(), key=lambda kv: kv[0][0]):
        per_page[page] += 1
        periods = list(OrderedDict((k, None) for r in rows for k in r if k != "line_item"))
        header = ["line_item"] + [cell(p) for p in periods]
        body = [[cell(r.get("line_item"))] + [cell(r.get(p)) for p in periods] for r in rows]
        tables[f"{safe_name(company)}_p{page}_t{per_page[page]}"] = [header] + body
    return tables


def filing_docs(entries, company, table_names):
    pages = defaultdict(list)
    for e in entries:
        if e.get("type") == "text_note":
            text = str(raw(e).get("paragraph") or e.get("content") or "").strip()
            if text:
                pages[int(e["page_number"])].append(text)
    docs = OrderedDict()
    for page in sorted(pages):
        first = f"{safe_name(company)}_p{page}_t1"
        name = first if first in table_names else f"{safe_name(company)}_p{page}"
        docs[name] = {"page": page, "text": "\n".join(pages[page])}
    return docs


def write_filing(out_dir, entries, company):
    from openpyxl import Workbook
    base = os.path.join(out_dir, "filings", safe_name(company))
    for sub in ("excel", "csv", "doc"):
        os.makedirs(os.path.join(base, sub), exist_ok=True)
    tables = filing_tables(entries, company)
    for name, rows in tables.items():
        wb = Workbook()
        for row in rows:
            wb.active.append(row)
        wb.save(os.path.join(base, "excel", name + ".xlsx"))
        with open(os.path.join(base, "csv", name + ".csv"), "w", encoding="utf-8", newline="") as fp:
            csv.writer(fp).writerows(rows)
    docs = filing_docs(entries, company, set(tables))
    for name, doc in docs.items():
        with open(os.path.join(base, "doc", name + ".json"), "w", encoding="utf-8") as fp:
            json.dump(doc, fp, ensure_ascii=False)
    return {"tables": len(tables), "docs": len(docs)}


def build(out_dir, which="train", tests_dir=TESTS):
    os.makedirs(out_dir, exist_ok=True)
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
        with open(os.path.join(out_dir, f"questions_{name}.jsonl"), "w", encoding="utf-8") as fp:
            for i, item in enumerate(qa, 1):
                company = company_for(item["doc_name"], companies)
                if company not in stats:
                    stats[company] = write_filing(out_dir, by_company[company], company)
                fp.write(json.dumps({"id": f"{name}-{i}", "doc_name": item["doc_name"], "filing": safe_name(company),
                                     "question": item["question"], "label": item["answer"],
                                     "question_type": item["question_type"]}, ensure_ascii=False) + "\n")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", default="train", choices=["train", "out", "all"])
    args = ap.parse_args()
    stats = build(args.out, args.set)
    t = sorted(v["tables"] for v in stats.values())
    d = sorted(v["docs"] for v in stats.values())
    print(f"{len(stats)} filings; tables per filing min {t[0]}, median {t[len(t) // 2]}, max {t[-1]} (total {sum(t)})")
    print(f"documents per filing min {d[0]}, median {d[len(d) // 2]}, max {d[-1]} (total {sum(d)})")
    print("filings without any table:", [c for c, v in stats.items() if not v["tables"]])


if __name__ == "__main__":
    main()
