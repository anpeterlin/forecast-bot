import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("check_forecast", Path(__file__).resolve().parent.parent / "tools" / "check_forecast.py")
cf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cf)


def _write(root: Path, qid: int, kind: str, passes, prompt: str = "") -> None:
    (root / "forecasts").mkdir(exist_ok=True)
    (root / "queue").mkdir(exist_ok=True)
    (root / "forecasts" / f"{qid}.json").write_text(json.dumps({"question_id": qid, "type": kind, "created_at": "2026-12-22T21:00:00Z", "passes": passes}))
    (root / "queue" / f"{qid}.json").write_text(json.dumps({"question_id": qid, "type": kind, "prompt": prompt}))


def test_good_files_pass(tmp_path):
    _write(tmp_path, 1, "binary", [{"probability_yes_percent": 12, "rationale": "r"}])
    prompt = "x\n\nOptions (use these names exactly):\n- A\n- B\n\nReturn a probability"
    _write(tmp_path, 2, "multiple_choice", [{"options": [{"option": "B", "probability_percent": 40}, {"option": "A", "probability_percent": 60}], "rationale": "r"}], prompt)
    rows = [{"percentile": p, "value": v} for p, v in ((5, 1), (25, 2), (50, 3), (75, 4), (95, 5))]
    _write(tmp_path, 3, "numeric", [{"percentiles": rows, "rationale": "r"}])
    dates = [{"percentile": p, "date": d} for p, d in ((5, "2027-01-01"), (25, "2027-02-01"), (50, "2027-03-01"), (75, "2027-04-01"), (95, "2027-05-01T12:00:00Z"))]
    _write(tmp_path, 4, "date", [{"percentiles": dates, "rationale": "r"}])
    for qid in (1, 2, 3, 4):
        assert cf.check(qid, tmp_path) == []


def test_bad_files_are_reported(tmp_path):
    _write(tmp_path, 1, "binary", [{"probability_yes_percent": 100, "rationale": "r"}])
    assert any("0.1 to 99.9" in e for e in cf.check(1, tmp_path))
    prompt = "Options (use these names exactly):\n- A\n- B\n"
    _write(tmp_path, 2, "multiple_choice", [{"options": [{"option": "A", "probability_percent": 60}, {"option": "C", "probability_percent": 40}], "rationale": "r"}], prompt)
    assert any("option names" in e for e in cf.check(2, tmp_path))
    rows = [{"percentile": p, "value": v} for p, v in ((5, 1), (25, 2), (50, 2), (75, 4), (95, 5))]
    _write(tmp_path, 3, "numeric", [{"percentiles": rows, "rationale": "r"}])
    assert any("strictly increase" in e for e in cf.check(3, tmp_path))
    _write(tmp_path, 4, "date", [])
    assert any("non-empty" in e for e in cf.check(4, tmp_path))
    assert cf.check(5, tmp_path)  # no file at all


def test_created_at_is_required(tmp_path):
    _write(tmp_path, 1, "binary", [{"probability_yes_percent": 12, "rationale": "r"}])
    path = tmp_path / "forecasts" / "1.json"
    data = json.loads(path.read_text())
    del data["created_at"]
    path.write_text(json.dumps(data))
    assert any("created_at" in e for e in cf.check(1, tmp_path))


def _queue_range(root: Path, qid: int, rng: dict) -> None:
    path = root / "queue" / f"{qid}.json"
    data = json.loads(path.read_text())
    data["range"] = rng
    path.write_text(json.dumps(data))


def test_values_are_checked_against_the_question_range(tmp_path):
    def rows(*pairs):
        return [{"percentiles": [{"percentile": p, "value": v} for p, v in pairs], "rationale": "r"}]
    rng = {"lower": 0, "upper": 10, "open_lower": False, "open_upper": True, "zero_point": None}
    _write(tmp_path, 1, "numeric", rows((1, 1), (25, 2), (50, 3), (75, 4), (99, 80)))     # a long tail is fine
    _queue_range(tmp_path, 1, rng)
    assert cf.check(1, tmp_path) == []
    _write(tmp_path, 2, "numeric", rows((5, 1.5e6), (25, 2e6), (50, 3e6), (75, 4e6), (95, 5e6)))   # millions on a 0 to 10 scale
    _queue_range(tmp_path, 2, rng)
    assert any("check the units and scale" in e and "0 to 10" in e for e in cf.check(2, tmp_path))
    _write(tmp_path, 3, "numeric", rows((5, -9), (25, -6), (50, -3), (75, 1), (95, 5)))     # the job can post this, so it passes
    _queue_range(tmp_path, 3, rng)
    assert cf.check(3, tmp_path) == []
    _write(tmp_path, 4, "numeric", rows((5, 1), (25, 2), (50, 3), (75, 4), (95, 5)))
    _queue_range(tmp_path, 4, {"lower": 2, "upper": 10, "open_lower": True, "open_upper": True, "zero_point": 1.5})
    assert any("below 1.5" in e for e in cf.check(4, tmp_path))
    dates = [{"percentiles": [{"percentile": p, "date": d} for p, d in ((5, "2031-01-01"), (25, "2031-02-01"), (50, "2031-03-01"), (75, "2031-04-01"), (95, "2031-05-01"))], "rationale": "r"}]
    _write(tmp_path, 5, "date", dates)
    _queue_range(tmp_path, 5, {"lower": "2027-01-01T00:00:00+00:00", "upper": "2028-01-01T00:00:00+00:00", "open_lower": False, "open_upper": True, "zero_point": None})
    assert any("2027-01-01 to 2028-01-01" in e for e in cf.check(5, tmp_path))
    _queue_range(tmp_path, 5, {"lower": "garbled", "upper": None})                     # an unreadable range is ignored
    assert cf.check(5, tmp_path) == []


def test_the_range_the_job_writes_is_the_range_the_checker_reads(tmp_path, monkeypatch):
    for key in ("CLAUDE_CODE_OAUTH_TOKEN", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    from datetime import datetime, timezone
    import main
    from forecasting_tools import BinaryQuestion, DateQuestion, NumericQuestion
    common = dict(background_info="", resolution_criteria="", fine_print="", page_url="https://example.org/q")
    number = NumericQuestion(question_text="How many?", lower_bound=0, upper_bound=10, open_lower_bound=False, open_upper_bound=True, **common)
    when = DateQuestion(question_text="When?", lower_bound=datetime(2027, 1, 1, tzinfo=timezone.utc), upper_bound=datetime(2028, 1, 1, tzinfo=timezone.utc),
                        open_lower_bound=False, open_upper_bound=True, **common)
    assert main.answer_range(BinaryQuestion(question_text="Will it?", **common)) is None

    millions = [{"percentiles": [{"percentile": p, "value": v} for p, v in ((5, 1.5e6), (25, 2e6), (50, 3e6), (75, 4e6), (95, 5e6))], "rationale": "r"}]
    _write(tmp_path, 1, "numeric", millions)
    _queue_range(tmp_path, 1, json.loads(json.dumps(main.answer_range(number), default=str)))   # as it passes through the queue file
    assert any("0 to 10" in e for e in cf.check(1, tmp_path))
    late = [{"percentiles": [{"percentile": p, "date": d} for p, d in ((5, "2031-01-01"), (25, "2031-02-01"), (50, "2031-03-01"), (75, "2031-04-01"), (95, "2031-05-01"))], "rationale": "r"}]
    _write(tmp_path, 2, "date", late)
    _queue_range(tmp_path, 2, json.loads(json.dumps(main.answer_range(when), default=str)))
    assert any("2027-01-01 to 2028-01-01" in e for e in cf.check(2, tmp_path))
    for qid, kind, output, question in ((1, "numeric", millions[0], number), (2, "date", late[0], when)):
        try:                                                          # and the job would indeed have refused each of these passes
            main.to_prediction(output, question)
            raise AssertionError(f"the job accepts the {kind} pass that the checker rejects")
        except ValueError:
            pass
