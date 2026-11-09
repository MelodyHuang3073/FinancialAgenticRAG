"""Offline tests of the ablation merge check (no API call): a complete run of the right row on gpt-5.4-mini
(medium) passes; another row, another model or effort, a missing question, a failed answer or a ledger line by
another model is reported."""
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "ablation_merge_check", os.path.join(HERE, "..", "ablation_runner", "merge_check.py"))
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)


def _run(tmp_path, row="5", model="gpt-5.4-mini", effort="medium", answer="Revenue was $1.0 billion."):
    run = tmp_path / "run"
    run.mkdir(parents=True)
    json.dump({"ablate_row": row, "model": model, "reasoning_effort": effort, "code_commit": "x",
               "started": "2026-12-24T08:00:00", "limit": 0}, open(run / "config.json", "w", encoding="utf-8"))
    for tag, name in (("train", "all_candidates_train.json"), ("out", "all_candidates_out.json")):
        cands = json.load(open(os.path.join(mc.ABL, name), encoding="utf-8"))
        recs = [{"doc_name": c["doc"], "question": c["q"] + str(k), "model_answer": answer, "error": None,
                 "ablation": {"ablate_row": row, "components_off": []}} for k, c in enumerate(cands)]
        json.dump(recs[0::2], open(run / f"{tag}_0.json", "w", encoding="utf-8"))
        json.dump(recs[1::2], open(run / f"{tag}_1.json", "w", encoding="utf-8"))
    return run


def test_a_complete_run_on_the_fixed_model_passes(tmp_path):
    cfg, merged, problems = mc.merge(str(_run(tmp_path)), "5")
    assert problems == []
    assert len(merged["train"]) + len(merged["out"]) == 300


def test_another_row_model_or_effort_is_reported(tmp_path):
    run = _run(tmp_path)
    assert any("expected 2a" in p for p in mc.merge(str(run), "2a")[2])
    for i, (model, effort) in enumerate((("gpt-5.6-terra", "medium"), ("gpt-5.4-mini", "low"))):
        other = _run(tmp_path / str(i), model=model, effort=effort)
        assert any("expected gpt-5.4-mini / medium" in p for p in mc.merge(str(other), "5")[2])


def test_a_missing_question_or_a_fallback_answer_is_reported(tmp_path):
    run = _run(tmp_path, answer="According to the financial report disclosures, revenue was $1.0 billion.")
    assert any("fallback-shaped" in p for p in mc.merge(str(run), "5")[2])
    rows = json.load(open(run / "out_1.json", encoding="utf-8"))
    json.dump(rows[1:], open(run / "out_1.json", "w", encoding="utf-8"))
    assert any("records, expected" in p for p in mc.merge(str(run), "5")[2])


def test_ledger_lines_by_another_model_are_reported(tmp_path):
    d = tmp_path / "ledger"
    d.mkdir()
    lines = [{"ts": "2026-12-24 08:01:00", "model": "gpt-5.4-mini", "caller": "answer", "total_tokens": 100},
             {"ts": "2026-12-24 08:02:00", "model": "gpt-4o-mini", "caller": "answer", "total_tokens": 50},
             {"ts": "2026-12-23 08:00:00", "model": "gpt-4o-mini", "caller": "answer", "total_tokens": 50}]
    with open(d / "x.jsonl", "w", encoding="utf-8") as f:
        f.write("\n".join(json.dumps(r) for r in lines))
    problems, calls, tokens = mc.ledger(mc.MODEL, "2026-12-24 08:00:00", str(d))
    assert len(problems) == 1 and calls["answer"] == 1 and tokens["answer"] == 100
