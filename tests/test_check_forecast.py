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
