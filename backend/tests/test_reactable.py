"""Offline tests of the ReAcTable adapter and its daily driver: fake client, no Docker, no API call."""
import argparse
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.agent import usage_tracker  # noqa: E402
from baselines.reactable import compat, daily_run, run_questions as rq  # noqa: E402


def _client(sent, text):
    def create(**kw):
        sent.append(kw)
        usage = types.SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15,
                                      completion_tokens_details={"reasoning_tokens": 3})
        return types.SimpleNamespace(usage=usage, choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=text))])
    return types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))


def _completion(monkeypatch, text):
    monkeypatch.setattr(usage_tracker, "record_usage", lambda *a, **k: None)
    sent = []
    compat.reset_counters()
    return sent, compat.make_completion(lambda p: [{"role": "user", "content": p}], lambda: _client(sent, text))


def test_call_sends_model_and_effort_only(monkeypatch):
    sent, complete = _completion(monkeypatch, "I will query it.\n```sql\nSELECT 1\n```")
    reply = complete("x", "Question: q", temperature=0.6, stop=["```."], max_tokens=128)
    assert sent[0]["model"] == "gpt-5.4-mini" and sent[0]["extra_body"] == {"reasoning_effort": "medium"}
    assert set(sent[0]) == {"model", "messages", "extra_body"}
    assert reply["choices"][0]["text"] == "SQL: ```SELECT 1" == reply.choices[0].message.content
    assert compat.counters()["reasoning_tokens"] == 3


def test_forced_answer_gets_the_extra_message(monkeypatch):
    sent, complete = _completion(monkeypatch, "Yes, 5%")
    assert complete("x", "Question: q\nAnswer: ```")["choices"][0]["text"] == "Yes, 5%"
    assert sent[0]["messages"][-1]["content"] == compat.FORCED_INSTRUCTION


def _args(tmp_path, n=8):
    for name in daily_run.SETS:
        (tmp_path / name).mkdir()
        with open(tmp_path / name / f"questions_{name}.jsonl", "w") as fp:
            for i in range(1, n + 1):
                fp.write(json.dumps({"id": f"{name}-{i}", "doc_name": "X", "table": "X.csv", "rows": 1, "question": "q", "label": "a",
                                     "question_type": "t"}) + "\n")
    return argparse.Namespace(root=str(tmp_path / "run"), source="S", train_data=str(tmp_path / "train"),
                              out_data=str(tmp_path / "out"), drain_at=100, stop_at=200)


def _record(args, name, k, recs):
    d = daily_run.shard_dir(args.root, name, k)
    os.makedirs(d, exist_ok=True)
    json.dump(recs, open(os.path.join(d, "results.json"), "w"))


def test_left_counts_failed_records_again(tmp_path):
    args = _args(tmp_path)
    _record(args, "train", 0, [{"id": "train-1", "error": None}, {"id": "train-5", "error": "x"}])
    assert daily_run.left(args, "train", 0) == ["train-5"] and daily_run.left(args, "train", 1) == ["train-2", "train-6"]
    assert len(daily_run.left(args, "train")) == 7 and len(daily_run.left(args, "out")) == 8


def _ledger(args, name, k, tokens):
    d = os.path.join(daily_run.shard_dir(args.root, name, k), "ledger")
    os.makedirs(d, exist_ok=True)
    day = usage_tracker._today()
    with open(os.path.join(d, f"{day}_1.jsonl"), "a") as fp:
        fp.write(json.dumps({"date": day, "total_tokens": tokens, "caller": "reactable", "model": "m", "pid": 1}) + "\n")


def test_container_ledgers_join_the_shared_one_once(tmp_path, monkeypatch):
    args = _args(tmp_path)
    monkeypatch.setattr(usage_tracker, "USAGE_DIR", str(tmp_path / "usage"))
    _ledger(args, "train", 0, 10)
    _ledger(args, "train", 1, 5)
    assert daily_run.sync_ledgers(args.root) == 15 and daily_run.sync_ledgers(args.root) == 15
    _ledger(args, "train", 0, 7)
    assert daily_run.sync_ledgers(args.root) == 22


@pytest.mark.parametrize("tokens, drained, removed", [(50, False, False), (120, True, False), (250, True, True)])
def test_limits_drain_then_stop(tmp_path, monkeypatch, tokens, drained, removed):
    args = _args(tmp_path)
    monkeypatch.setattr(usage_tracker, "USAGE_DIR", str(tmp_path / "usage"))
    calls = []
    monkeypatch.setattr(daily_run, "docker", lambda *a: calls.append(a) or True)
    monkeypatch.setattr(daily_run, "command", lambda *a: [sys.executable, "-c", "import time; time.sleep(1.5)"])
    _ledger(args, "train", 0, tokens)
    daily_run.run_set(args, "train", lambda: False, lambda *a: None, poll=0.2)
    assert os.path.exists(os.path.join(daily_run.shard_dir(args.root, "train", 3), "STOP")) is drained
    assert len(calls) == (8 if removed else 4)          # four removals of left-over containers come first


def test_runner_starts_nothing_next_to_a_stop_file(tmp_path, monkeypatch, capsys):
    args = _args(tmp_path)
    out = tmp_path / "o"
    out.mkdir()
    (out / "STOP").write_text("")
    monkeypatch.setattr(compat, "load", lambda: None)
    monkeypatch.setenv("REACTABLE_SRC", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["x", "--data-dir", args.train_data, "--out", str(out / "results.json")])
    cwd = os.getcwd()
    try:
        rq.main()
    finally:
        os.chdir(cwd)
    assert "STOP file found" in capsys.readouterr().out and not (out / "results.json").exists()
