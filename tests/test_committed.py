import json

import pytest

from forecaster import committed


@pytest.fixture(autouse=True)
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(committed, "FORECAST_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(committed, "QUEUE_DIR", tmp_path / "queue")
    committed._counters.clear()
    (tmp_path / "forecasts").mkdir()
    return tmp_path


def _write(question_id, payload):
    committed.forecast_path(question_id).write_text(json.dumps(payload), encoding="utf-8")


def test_passes_cycle_and_unusable_files_are_rejected():
    _write(7, {"type": "binary", "passes": [{"probability_yes_percent": 30}, {"probability_yes_percent": 40}, {"rationale": "no number"}]})
    got = [committed.next_pass(7)["output"]["probability_yes_percent"] for _ in range(3)]
    assert got == [30, 40, 30]
    assert not committed.has_forecast(8)
    _write(9, {"type": "numeric", "passes": [{"percentiles": []}]})
    assert not committed.has_forecast(9)
    committed.forecast_path(10).write_text("not json", encoding="utf-8")
    with pytest.raises(committed.NoCommittedForecast):
        committed.next_pass(10)


def test_queue_is_stable_and_only_removes_its_own_scope():
    entry = {"question_id": 1, "scope": "tournament", "prompt": committed.strip_clock("Now: 2026-12-22 10:00 UTC\n\nQuestion: x")}
    assert entry["prompt"] == "Question: x"
    assert committed.write_queue({1: entry}, "tournament") == (1, 0)
    assert committed.write_queue({1: entry}, "tournament") == (0, 0)
    assert committed.write_queue({2: {"question_id": 2, "scope": "test"}}, "test") == (1, 0)
    assert committed.write_queue({}, "tournament") == (0, 1)
    assert sorted(p.name for p in committed.QUEUE_DIR.glob("*.json")) == ["2.json"]
