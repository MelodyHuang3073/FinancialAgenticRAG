"""Offline tests of the Huawei TableRAG adapter: fake client, no GPU, no MySQL, no API call."""
import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from app.agent import usage_tracker  # noqa: E402
from baselines.tablerag_huawei import compat, run_questions as rq  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "solve_subquery", "description": "d", "parameters": {"type": "object"}, "strict": True}}]
OUTPUT = [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "E"},
          {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "solve_subquery", "arguments": '{"subquery": "revenue?"}'}]


@pytest.fixture
def client(monkeypatch):
    recorded = []
    monkeypatch.setattr(usage_tracker, "record_usage", lambda *a, **k: recorded.append(a))
    compat.reset_counters()
    sent = []

    def responses_create(**kw):
        sent.append(("responses", kw))
        u = types.SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15,
                                  output_tokens_details=types.SimpleNamespace(reasoning_tokens=3))
        return types.SimpleNamespace(output=OUTPUT, usage=u)

    def chat_create(**kw):
        sent.append(("chat", kw))
        u = types.SimpleNamespace(prompt_tokens=7, completion_tokens=2, total_tokens=9, completion_tokens_details=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="hi"))], usage=u)

    return types.SimpleNamespace(sent=sent, recorded=recorded, responses=types.SimpleNamespace(create=responses_create),
                                 chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=chat_create)))


def test_ledger_lines_carry_the_question_id(client):
    compat.reset_counters("out-7")
    compat.chat([{"role": "user", "content": "q"}], client=client)
    compat.chat([{"role": "user", "content": "q"}], caller="tablerag_huawei_nl2sql", client=client)
    compat.reset_counters()
    compat.chat([{"role": "user", "content": "q"}], client=client)
    assert [r[1] for r in client.recorded] == ["tablerag_huawei:out-7", "tablerag_huawei_nl2sql:out-7", "tablerag_huawei"]


def test_a_call_with_a_tool_goes_to_responses_with_effort(client):
    reply = compat.chat([{"role": "user", "content": "q"}], tools=TOOLS, client=client)
    kind, kw = client.sent[0]
    assert kind == "responses" and kw["model"] == "gpt-5.4-mini" and kw["reasoning"] == {"effort": "medium"}
    assert kw["tools"] == [{"type": "function", "name": "solve_subquery", "description": "d", "parameters": {"type": "object"}, "strict": True}]
    assert reply.tool_calls[0].id == "call_1" and json.loads(reply.tool_calls[0].function.arguments) == {"subquery": "revenue?"}
    assert client.recorded[0][2].total_tokens == 15 and compat.counters()["reasoning_tokens"] == 3


def test_the_next_turn_sends_the_reply_and_the_tool_result_back(client):
    reply = compat.chat([{"role": "user", "content": "q"}], tools=TOOLS, client=client)
    turns = [{"role": "user", "content": "q"}, reply, {"role": "tool", "tool_call_id": "call_1", "content": "Subquery Answer: 5"}]
    compat.chat(turns, tools=TOOLS, client=client)
    assert client.sent[1][1]["input"] == [{"role": "user", "content": "q"}] + OUTPUT + [
        {"type": "function_call_output", "call_id": "call_1", "output": "Subquery Answer: 5"}]
    assert rq.plain(reply)["tool_calls"][0]["id"] == "call_1"


def test_a_text_reply_has_no_tool_calls():
    r = compat.ToolReply(types.SimpleNamespace(output=[{"type": "message", "content": [{"type": "output_text", "text": "<Answer> 5"}]}]))
    assert r.content == "<Answer> 5" and r.tool_calls is None


def test_a_call_without_a_tool_stays_on_chat_completions(client):
    assert compat.chat([{"role": "user", "content": "q"}], client=client).content == "hi"
    assert client.sent == [("chat", {"model": "gpt-5.4-mini", "messages": [{"role": "user", "content": "q"}], "reasoning_effort": "medium"})]


def test_runner_stops_at_the_daily_limit_and_resumes(tmp_path, monkeypatch, capsys):
    for name in ("train", "out"):
        with open(tmp_path / f"questions_{name}.jsonl", "w") as fp:
            for i in (1, 2):
                fp.write(json.dumps({"id": f"{name}-{i}", "doc_name": "X", "filing": "X", "question": "q", "label": "a", "question_type": "t"}) + "\n")
    monkeypatch.setattr(rq, "Runtime", lambda d: types.SimpleNamespace(load_tables=lambda f: None))
    monkeypatch.setattr(rq, "run_one", lambda rt, q: {"answer": "A " + q["id"]})
    totals = iter([0, 0, 100, 0, 0])
    monkeypatch.setattr(usage_tracker, "today_total", lambda: next(totals))
    out = tmp_path / "r.json"
    monkeypatch.setattr(sys, "argv", ["x", "--data-dir", str(tmp_path), "--set", "all", "--out", str(out), "--resume", "--stop-at", "100"])
    rq.main()
    assert [r["id"] for r in json.load(open(out))] == ["train-1", "train-2"] and "STOP" in capsys.readouterr().out
    rq.main()
    assert [r["id"] for r in json.load(open(out))] == ["train-1", "train-2", "out-1", "out-2"]
