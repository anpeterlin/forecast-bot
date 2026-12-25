"""Market Pulse support: finding the round, and refreshing a standing forecast once it is old."""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from forecaster import committed
from forecaster.season import pick_market_pulse_ids

NOW = datetime.now(timezone.utc)


def test_market_pulse_round_is_found_only_while_it_is_open():
    def project(pid, name, slug, start, end):
        return {"id": pid, "name": name, "slug": slug, "start_date": start.isoformat(), "forecasting_end_date": end.isoformat()}
    projects = [
        project(1, "Market Pulse Challenge 26Q4", "market-pulse-26q4", NOW - timedelta(days=80), NOW + timedelta(days=9)),
        project(2, "Market Pulse Challenge 26Q3", "market-pulse-26q3", NOW - timedelta(days=170), NOW - timedelta(days=80)),
        project(3, "Fall 2026 FutureEval Bot Tournament", "fall-futureeval-2026", NOW - timedelta(days=80), NOW + timedelta(days=9)),
        {"id": 4, "name": "Market Pulse Challenge 27Q1", "slug": "market-pulse-27q1"},  # no dates yet
    ]
    assert pick_market_pulse_ids(projects, NOW) == [1]


@pytest.fixture()
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(committed, "FORECAST_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(committed, "QUEUE_DIR", tmp_path / "queue")
    committed._counters.clear()
    (tmp_path / "forecasts").mkdir()
    return tmp_path


def _forecast(qid, made):
    committed.forecast_path(qid).write_text(
        json.dumps({"question_id": qid, "type": "binary", "created_at": made.isoformat(), "passes": [{"probability_yes_percent": 40, "rationale": "r"}]}),
        encoding="utf-8",
    )


def test_created_at_reads_the_file_time(dirs):
    made = NOW - timedelta(hours=3)
    _forecast(5, made)
    assert committed.created_at(5) == made
    committed.forecast_path(6).write_text(json.dumps({"type": "binary", "passes": []}), encoding="utf-8")
    assert committed.created_at(6) is None and committed.created_at(7) is None


def test_old_forecasts_are_queued_for_refresh_and_newer_files_are_posted(dirs, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    import main
    monkeypatch.setattr(main, "REFRESH_HOURS", 24.0)   # this test is about the queue; the age rule has its own test
    from forecasting_tools import BinaryQuestion

    def question(qid, forecast_age_hours=None):
        api_json = {}
        if forecast_age_hours is not None:
            api_json = {"question": {"my_forecasts": {"latest": {"start_time": (NOW - timedelta(hours=forecast_age_hours)).timestamp()}}}}
        return BinaryQuestion(
            question_text=f"Question {qid}?", id_of_question=qid, id_of_post=qid + 1000, page_url=f"https://example.org/q/{qid}",
            background_info="bg", resolution_criteria="rc", fine_print="fp", close_time=NOW + timedelta(days=5),
            already_forecasted=forecast_age_hours is not None, api_json=api_json,
        )

    by_tournament = {
        "season": [question(1), question(5, forecast_age_hours=30)],              # new; already answered in a normal tournament
        "pulse": [question(2, 30), question(3, 30), question(4, 2), question(1)],  # stale; stale with a newer file; fresh; duplicate
    }
    client = SimpleNamespace(get_all_open_questions_from_tournament=lambda tid: by_tournament[tid])
    _forecast(1, NOW - timedelta(hours=1))
    _forecast(2, NOW - timedelta(hours=40))   # written before the standing forecast: not good enough
    _forecast(3, NOW - timedelta(hours=1))    # written after it: post this one

    posted_ids = []

    class Bot:
        skip_previously_forecasted_questions = True

        async def forecast_questions(self, questions, return_exceptions=True):
            posted_ids.extend(q.id_of_question for q in questions)
            return [SimpleNamespace(question=q) for q in questions]

    bot = Bot()
    monkeypatch.setattr(main, "REFRESH_LIMIT", 1)   # only the first answered question of the refreshed tournament
    main.run_committed(bot, client, ["season", "pulse"], test=False, refresh_ids=["pulse"])
    assert sorted(posted_ids) == [1] and [p.stem for p in committed.QUEUE_DIR.glob("*.json")] == ["2"]
    assert not committed.forecast_path(2).exists()   # the used-up forecast was removed, so a session sees the question as waiting
    assert committed.forecast_path(3).exists()

    posted_ids.clear()
    committed._counters.clear()
    monkeypatch.setattr(main, "REFRESH_LIMIT", 0)
    main.run_committed(bot, client, ["season", "pulse"], test=False, refresh_ids=["pulse"])

    assert sorted(posted_ids) == [1, 3]
    assert bot.skip_previously_forecasted_questions is False
    queued = {p.stem: json.loads(p.read_text()) for p in committed.QUEUE_DIR.glob("*.json")}
    assert list(queued) == ["2"]
    entry = queued["2"]
    assert entry["refresh"] is True and entry["passes_wanted"] == 1 and entry["scope"] == "tournament"
    assert "This is an update." in entry["prompt"] and entry["last_forecast_time"]


def test_extra_tournaments_are_read_from_the_setting(monkeypatch):
    from forecaster.season import extra_tournaments
    monkeypatch.delenv("FB_EXTRA_TOURNAMENT_ID", raising=False)
    monkeypatch.setenv("FB_RUN_ACX", "false")  # the live lookup has its own test
    assert extra_tournaments() == []
    monkeypatch.setenv("FB_EXTRA_TOURNAMENT_ID", " ACX2027 , 12345 ,")
    assert extra_tournaments() == ["ACX2027", 12345]
