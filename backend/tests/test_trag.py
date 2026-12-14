"""Offline tests of the T-RAG adapter: no encoder, no API call. The prompt test needs the cloned source and pandas."""
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.agent import usage_tracker  # noqa: E402
from baselines.trag import build_inputs, compat, run_questions as rq  # noqa: E402


def _row(page, name, item, **values):
    return {"type": "table_row", "page_number": str(page), "table_name": name, "raw_data": str({"line_item": item, **values})}


def test_tables_keep_print_order_and_fill_missing_cells():
    tables = build_inputs.filing_tables([_row(7, "B", "Debt", FY21="5"), _row(3, "A", "Sales", FY21="1", FY20="2"),
                                         _row(3, "A", "Cost", FY20="3"), _row(3, "A", " ", FY20="9"), {"type": "text_note"}])
    assert [(t["table_idx"], t["page"], t["caption"]) for t in tables] == [(0, 3, "A"), (1, 7, "B")]
    assert tables[0]["table"] == {"header": ["line_item", "FY21", "FY20"], "rows": [["Sales", "1", "2"], ["Cost", "", "3"]]}


def test_answer_pattern():
    assert compat.read_answer("<reasoning>x</reasoning>\n<answer>No.\nIt fell.</answer>") == "No.\nIt fell."
    assert compat.read_answer("no tags") == ""


def _client(sent, replies):
    def create(**kw):
        sent.append(kw)
        text = next(replies)
        if isinstance(text, Exception):
            raise text
        usage = types.SimpleNamespace(prompt_tokens=9, completion_tokens=3, total_tokens=12,
                                      completion_tokens_details=types.SimpleNamespace(reasoning_tokens=2))
        return types.SimpleNamespace(usage=usage, choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))])
    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))


def test_call_sends_model_and_effort_only(monkeypatch):
    monkeypatch.setattr(usage_tracker, "record_usage", lambda *a, **k: None)
    sent = []
    text, tokens = compat.ask(_client(sent, iter(["hi"])), " p ")
    assert sent == [{"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "p"}], "reasoning_effort": "medium"}]
    assert text == "hi" and tokens == {"input_tokens": 9, "output_tokens": 3, "reasoning_tokens": 2}


def _data(tmp_path, n=3):
    (tmp_path / "corpora").mkdir()
    table = {"table_idx": 0, "page": 1, "caption": "Cap", "table": {"header": ["line_item", "FY21"], "rows": [["Sales", "1,234"]]}}
    (tmp_path / "corpora" / "X.jsonl").write_text(json.dumps(table) + "\n")
    with open(tmp_path / "questions_train.jsonl", "w") as q, open(tmp_path / "retrieved_train.jsonl", "w") as r:
        for i in range(1, n + 1):
            q.write(json.dumps({"id": f"train-{i}", "doc_name": "X", "corpus": "X", "question": f"Q{i}?", "label": "a", "question_type": "t"}) + "\n")
            r.write(json.dumps({"id": f"train-{i}", "n_tables": 1, "tables": [0]}) + "\n")
    return types.SimpleNamespace(data_dir=str(tmp_path), out=str(tmp_path / "r.json"), stop_at=100)


def test_daily_limit_resume_and_failed_records(tmp_path, monkeypatch):
    args = _data(tmp_path)
    monkeypatch.setattr(usage_tracker, "record_usage", lambda *a, **k: None)
    totals = iter([0, 0, 100, 0, 0])
    monkeypatch.setattr(usage_tracker, "today_total", lambda: next(totals))
    client = _client([], iter(["<answer>1</answer>", RuntimeError("down"), "<answer>2</answer>", "<answer>3</answer>"]))
    qs, results = rq.load_questions(args.data_dir, "train"), []
    prompt = lambda question, tables: question + tables[0]["caption"]
    assert rq.run_pass(args, qs, results, client, prompt) is False and rq.left(qs, results) == 2
    assert rq.run_pass(args, qs, results, client, prompt) is True and rq.left(qs, results) == 0
    saved = json.load(open(args.out))
    assert [(r["id"], r["answer"]) for r in saved] == [("train-1", "1"), ("train-2", "2"), ("train-3", "3")]


def test_missing_retrieval_is_refused(tmp_path):
    args = _data(tmp_path)
    (tmp_path / "retrieved_train.jsonl").write_text("")
    with pytest.raises(SystemExit):
        rq.load_questions(args.data_dir, "train")


def test_released_prompt_with_our_task(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    src = os.environ.get("TRAG_SRC", r"C:\Users\y9205\financial_agentic_rag_runs\trag\T-RAG")
    if not os.path.isdir(src):
        pytest.skip("T-RAG source not downloaded")
    monkeypatch.setenv("TRAG_SRC", src)
    args = _data(tmp_path)
    q = rq.load_questions(args.data_dir, "train")[0]
    text = rq.question_prompt(compat.load_prompt(), args.data_dir, q)
    for part in ("# Query: Q1?", "<h3>Cap</h3>", "<td>1,234</td>", compat.INSTRUCTION.strip(), compat.EXAMPLES.strip(), "<reasoning>"):
        assert part in text
