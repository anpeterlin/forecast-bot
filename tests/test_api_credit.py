"""Spending the monthly API credit on purpose: the cycle, the pace, and the extra passes the job adds."""
import json
from datetime import datetime, timedelta, timezone

import pytest
from forecasting_tools import BinaryQuestion

import main
from forecaster import api_pass, committed, prompts, record

PASS = {"probability_yes_percent": 30, "rationale": "because", "sources": ["https://example.test/a"]}


def test_the_credit_cycle_runs_from_the_25th_to_the_25th():
    at = lambda *a: datetime(*a, tzinfo=timezone.utc)
    assert record.cycle_bounds(at(2026, 12, 25, 12), 25) == (at(2026, 12, 25), at(2027, 1, 25))
    assert record.cycle_bounds(at(2027, 1, 10), 25) == (at(2026, 12, 25), at(2027, 1, 25))
    assert record.cycle_bounds(at(2027, 1, 25), 25) == (at(2027, 1, 25), at(2027, 2, 25))
    assert record.cycle_bounds(at(2027, 3, 24, 23, 59), 25) == (at(2027, 2, 25), at(2027, 3, 25))


def test_the_pace_decides_how_freely_passes_are_added():
    start, end = datetime(2026, 12, 25, tzinfo=timezone.utc), datetime(2027, 1, 25, tzinfo=timezone.utc)
    tier = lambda spent, day: main.extra_tier(spent, start + timedelta(days=day), start, end, 100.0, 10.0)
    assert tier(0.64, 0.5) == 1          # the cycle has just begun: one pass per season question
    assert tier(30.0, 2) == 0            # far ahead of an even pace: wait
    assert tier(20.0, 10) == 2           # about $9 under the line: MiniBench and the rest too
    assert tier(10.0, 15) == 3           # $33 under: two passes each to catch up
    assert tier(90.0, 20) == 0           # the usable credit is spent; the reserve stays for last resorts
    assert tier(91.0, 30.2) == 1         # last two days: the reserve is released, bar a little for last resorts
    assert tier(97.5, 30.9) == 0


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(committed, "FORECAST_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(committed, "QUEUE_DIR", tmp_path / "queue")
    (tmp_path / "forecasts").mkdir(); (tmp_path / "queue").mkdir()
    monkeypatch.setenv("FB_RESCUE_API_KEY", "test-key")
    monkeypatch.setattr(main, "RESCUE", True)
    monkeypatch.setattr(main, "EXTRA_API", True)
    monkeypatch.setattr(main, "extra_tier", lambda *a, **k: 1)   # on pace, whatever today's date; the pace has its own test
    calls = []
    def fake(prompt, schema, cfg=None, post=None, sleep=None):
        calls.append((prompt, cfg.model))
        return {"output": dict(PASS, probability_yes_percent=40), "cost_usd": 0.64, "usage": {}, "model": cfg.model, "requests": 2}
    monkeypatch.setattr(api_pass, "run_pass", fake)
    return calls


def question(qid, minutes):
    now = datetime.now(timezone.utc)
    return BinaryQuestion(question_text=f"Q{qid}?", id_of_question=qid, id_of_post=qid, page_url=f"https://example.test/{qid}",
                          open_time=now - timedelta(hours=1), close_time=now + timedelta(minutes=minutes), api_json={})


def files(qid, passes, wanted=3, **entry):
    committed.forecast_path(qid).write_text(json.dumps({"question_id": qid, "type": "binary", "created_at": "2026-12-25T12:00:00+00:00", "passes": [PASS] * passes}))
    (committed.QUEUE_DIR / f"{qid}.json").write_text(json.dumps(dict({"question_id": qid, "prompt": "Question: q", "schema": prompts.BINARY_SCHEMA, "passes_wanted": wanted}, **entry)))


def test_the_job_adds_a_pass_of_its_own_to_a_season_forecast_and_records_the_cost(workspace):
    now = datetime.now(timezone.utc)
    q = question(1, 120)
    files(1, passes=3)
    assert main.run_extra_passes([("33121", q, None)], [q], set(), set(), now) == 1
    data = json.loads(committed.forecast_path(1).read_text())
    assert len(data["passes"]) == 4 and data["api_passes"] == 1 and data["pass_sources"] == ["session"] * 3 + ["api"]
    assert committed.pass_count(1) == 4                                   # so all four are pooled and posted
    assert workspace[0][0].startswith("Now: ") and "Question: q" in workspace[0][0] and workspace[0][1] == "claude-fable-5-2"
    spend = record.api_cycle_spend(record.load(), now)
    assert spend["extra_passes_usd"] == 0.64 and spend["extra_passes_used"] == 1 and spend["total_usd"] == 0.64
    assert main.run_extra_passes([("33121", q, None)], [q], set(), set(), now) == 0   # never twice on one file
    assert "API credit" in record.scorecard_text(record.summarise(record.load(), now))


def test_posting_comes_first_and_thin_contests_wait_for_a_surplus(workspace):
    now = datetime.now(timezone.utc)
    soon, later, mini, short = question(2, 30), question(3, 120), question(4, 120), question(5, 120)
    for qid in (2, 3, 4):
        files(qid, passes=2 if qid == 4 else 3, wanted=2 if qid == 4 else 3)
    files(5, passes=1)                                                    # a session that managed one pass of three
    # a forecast closing in 30 minutes is waiting: nothing is added to anything, it is posted at once
    assert main.run_extra_passes([("33121", soon, None), ("33121", later, None)], [soon, later], set(), set(), now) == 0
    # MiniBench with its passes complete gets nothing while the spend is on pace
    assert main.run_extra_passes([("minibench", mini, None)], [mini], set(), set(), now) == 0
    # a short file is filled up to what was asked
    assert main.run_extra_passes([("33121", short, None)], [short], set(), set(), now) == 2
    assert committed.pass_count(5) == 3
    # a last-resort file and a second look are left alone
    files(6, passes=2); data = json.loads(committed.forecast_path(6).read_text()); data["written_by"] = "last-resort forecaster in the posting job"
    committed.forecast_path(6).write_text(json.dumps(data))
    files(7, passes=1, wanted=1, second_look=True)
    q6, q7 = question(6, 120), question(7, 120)
    assert main.run_extra_passes([("33121", q6, None), ("33121", q7, now - timedelta(hours=1))], [q6, q7], set(), set(), now) == 0


def test_a_failed_pass_is_recorded_and_the_forecast_is_still_posted_as_written(workspace, monkeypatch):
    def broken(prompt, schema, cfg=None, post=None, sleep=None):
        raise api_pass.ApiPassError("no answer", spent_usd=0.21)
    monkeypatch.setattr(api_pass, "run_pass", broken)
    now = datetime.now(timezone.utc)
    q = question(8, 120)
    files(8, passes=3)
    assert main.run_extra_passes([("33121", q, None)], [q], set(), set(), now) == 0
    assert committed.pass_count(8) == 3 and "api_passes" not in json.loads(committed.forecast_path(8).read_text())
    assert record.api_cycle_spend(record.load(), now)["extra_passes_usd"] == 0.21


def test_the_season_is_quiet_only_in_the_cycle_where_it_stopped():
    at = lambda *a: datetime(*a, tzinfo=timezone.utc)
    ledger = {"questions": {"1": {"tournament": "33121", "first_seen": "2026-12-30T09:00:00+00:00"},
                            "2": {"tournament": "minibench", "first_seen": "2027-01-11T00:00:00+00:00"}}}
    others = {"minibench", "33131"}
    assert record.season_quiet(ledger, at(2027, 1, 11), others, 72)
    assert not record.season_quiet(ledger, at(2027, 1, 1), others, 72)     # seen recently enough
    assert not record.season_quiet(ledger, at(2027, 1, 26), others, 72)    # new cycle: the next season may start any day
    assert not record.season_quiet({"questions": {}}, at(2027, 1, 11), others, 72)


def test_between_seasons_minibench_gets_the_credit_the_season_will_not_use(workspace, monkeypatch):
    now = datetime.now(timezone.utc)
    monkeypatch.setattr(main, "extra_tier", lambda *a, **k: 0)           # the even pace alone would add nothing
    monkeypatch.setattr(record, "cycle_bounds", lambda *a, **k: (now - timedelta(days=10), now + timedelta(days=20)))
    ledger = record.load()
    ledger["questions"]["900"] = {"tournament": "33121", "first_seen": (now - timedelta(days=5)).isoformat(), "status": "posted"}
    record.save(ledger)
    mini, season = question(20, 120), question(21, 120)
    files(20, passes=1, wanted=1)
    files(21, passes=3)
    assert main.run_extra_passes([("33121", season, None), ("minibench", mini, None)], [season, mini], set(), set(), now) == 1
    assert committed.pass_count(20) == 2 and committed.pass_count(21) == 3
    ledger = record.load()                                                     # only the last-resort hold is left
    record.note_api_pass(ledger, 1, {"cost_usd": record.API_MONTHLY_USD - main.QUIET_HOLD_USD, "used": True}, now)
    record.save(ledger)
    later = question(22, 120)
    files(22, passes=1, wanted=1)
    assert main.run_extra_passes([("minibench", later, None)], [later], set(), set(), now) == 0
