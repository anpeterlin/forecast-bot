"""The last-resort forecaster: the Claude API pass, which questions it takes, its budget, and the posting path."""
import asyncio, json
from datetime import datetime, timedelta, timezone

import pytest
from forecasting_tools import BinaryQuestion

import main
from forecaster import api_pass, committed, record
from forecaster.api_pass import ApiConfig, ApiPassError, ApiUnavailable, estimate_cost, run_pass
from forecaster import prompts

NOW = datetime.now(timezone.utc)
CFG = ApiConfig(api_key="test-key", model="claude-fable-5-2", deadline_s=300)
ANSWER = {"probability_yes_percent": 23, "rationale": "because", "sources": ["https://example.test/a"]}
USAGE = {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 40000, "cache_creation_input_tokens": 20000, "server_tool_use": {"web_search_requests": 3, "web_fetch_requests": 2}}


def reply(stop, content, usage=USAGE, status=200):
    return status, {}, {"stop_reason": stop, "content": content, "usage": usage}

def submit(answer=ANSWER):
    return {"type": "tool_use", "id": "toolu_1", "name": "submit_forecast", "input": answer}

class Server:
    """Stands in for the API: answers each request with the next canned reply and keeps what it was sent."""
    def __init__(self, *replies):
        self.replies, self.seen, self.slept = list(replies), [], []
    def post(self, url, headers, body, timeout):
        self.seen.append((url, headers, json.loads(json.dumps(body))))
        return self.replies.pop(0)
    def run(self, cfg=CFG, schema=prompts.BINARY_SCHEMA):
        return run_pass("Now: x\n\nQuestion: q", schema, cfg, post=self.post, sleep=self.slept.append)


# ---------------------------------------------------------------- the API pass
def test_pass_researches_on_the_server_and_returns_the_submitted_answer():
    search = [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}},
              {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}]
    server = Server(reply("pause_turn", search), reply("tool_use", [{"type": "text", "text": "done"}, submit()]))
    out = server.run()
    assert out["output"] == ANSWER and out["requests"] == 2 and out["model"] == "claude-fable-5-2"
    assert out["usage"]["web_search_requests"] == 6 and out["usage"]["cache_read_input_tokens"] == 80000
    url, headers, body = server.seen[0]
    assert url == "https://api.anthropic.com/v1/messages" and headers["x-api-key"] == "test-key" and headers["anthropic-version"]
    assert body["model"] == "claude-fable-5-2" and body["cache_control"] == {"type": "ephemeral"}
    kinds = {t.get("type") or t["name"]: t for t in body["tools"]}
    assert set(kinds) == {"web_search_20250305", "web_fetch_20250910", "submit_forecast"}
    assert kinds["web_search_20250305"]["blocked_domains"] == ["metaculus.com"] and kinds["web_fetch_20250910"]["max_content_tokens"] == 12000
    assert kinds["submit_forecast"]["input_schema"] is not None and "blocked_domains" not in kinds["submit_forecast"]
    # the paused turn is sent back exactly as it came, so the server carries on where it stopped
    assert server.seen[1][2]["messages"][1] == {"role": "assistant", "content": search}

def test_cost_is_worked_out_from_the_reported_usage():
    usage = {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 40000, "cache_creation_input_tokens": 20000, "web_search_requests": 3}
    fable = (1000 * 8 + 20000 * 8 * 1.25 + 40000 * 8 * 0.025 + 500 * 40) / 1e6 + 0.03
    assert estimate_cost("claude-fable-5-2", usage) == pytest.approx(fable)
    assert estimate_cost("claude-sonnet-5-6", usage) < estimate_cost("claude-opus-5-6", usage) < fable
    assert estimate_cost("some-new-model", usage) == pytest.approx(fable)      # unknown models are costed at the top price

def test_a_pass_that_forgets_to_submit_is_asked_once_and_a_written_answer_is_accepted():
    server = Server(reply("end_turn", [{"type": "text", "text": "I think 23%."}]), reply("tool_use", [submit()]))
    assert server.run()["output"] == ANSWER
    assert server.seen[1][2]["messages"][-1] == {"role": "user", "content": api_pass._NUDGE}
    written = Server(reply("end_turn", [{"type": "text", "text": 'Final: {"probability_yes_percent": 40, "rationale": "r {x}"}'}]))
    assert written.run()["output"]["probability_yes_percent"] == 40
    silent = Server(reply("end_turn", [{"type": "text", "text": "hm"}]), reply("end_turn", [{"type": "text", "text": "still nothing"}]))
    with pytest.raises(ApiPassError) as e:
        silent.run()
    assert e.value.spent_usd > 0 and not isinstance(e.value, ApiUnavailable)

def test_an_answer_missing_its_number_is_sent_back():
    bad = {"type": "tool_use", "id": "toolu_9", "name": "submit_forecast", "input": {"rationale": "no number"}}
    server = Server(reply("tool_use", [bad]), reply("tool_use", [submit()]))
    assert server.run()["output"] == ANSWER
    sent_back = server.seen[1][2]["messages"][-1]["content"][0]
    assert sent_back["type"] == "tool_result" and sent_back["tool_use_id"] == "toolu_9" and sent_back["is_error"] is True

def test_errors_that_mean_the_api_cannot_be_used_at_all():
    with pytest.raises(ApiUnavailable):
        run_pass("p", prompts.BINARY_SCHEMA, ApiConfig(api_key=""))
    for status, body in ((401, {"error": {"type": "authentication_error", "message": "invalid x-api-key"}}),
                         (400, {"error": {"type": "invalid_request_error", "message": "Your credit balance is too low to access the Anthropic API."}}),
                         (429, {"error": {"type": "rate_limit_error", "error_code": "enforced_spend_limit_reached", "message": "spend limit"}})):
        with pytest.raises(ApiUnavailable):
            Server((status, {}, body)).run()

def test_busy_answers_are_retried_and_a_disabled_fetch_tool_is_dropped():
    busy = Server((529, {"retry-after": "7"}, {"error": {"type": "overloaded_error", "message": "busy"}}), reply("tool_use", [submit()]))
    assert busy.run()["output"] == ANSWER and busy.slept == [7.0]
    off = Server((400, {}, {"error": {"type": "invalid_request_error", "message": "Web fetch is not enabled for this organization"}}), reply("tool_use", [submit()]))
    assert off.run()["output"] == ANSWER
    assert [t.get("type") for t in off.seen[1][2]["tools"]] == ["web_search_20250305", None]
    stuck = Server(*[(500, {}, {"error": {"type": "api_error", "message": "x"}})] * 4)
    with pytest.raises(ApiPassError):
        stuck.run()

def test_a_pass_stops_at_its_deadline():
    with pytest.raises(ApiPassError):
        Server().run(cfg=ApiConfig(api_key="k", deadline_s=5))


# ---------------------------------------------------------------- which questions the job takes on, and its budget
def binary(qid, minutes_left):
    return BinaryQuestion(question_text="Will it?", id_of_question=qid, id_of_post=qid + 1000, page_url=f"https://example.test/{qid}",
                          open_time=NOW - timedelta(hours=2), close_time=NOW + timedelta(minutes=minutes_left), api_json={})

@pytest.fixture()
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(committed, "FORECAST_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(committed, "QUEUE_DIR", tmp_path / "queue")
    committed._counters.clear()
    for key in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "FB_BACKEND"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("FB_RESCUE_API_KEY", "test-key")
    return tmp_path

def test_the_key_does_not_change_where_ordinary_forecasts_come_from(job, monkeypatch):
    assert main.backend() == "committed" and main.rescue_available()
    monkeypatch.delenv("FB_RESCUE_API_KEY")
    assert main.backend() == "committed" and not main.rescue_available()
    assert main.run_rescues([("t", binary(1, 30), None)], set(), set(), NOW) == {}

def test_only_questions_about_to_close_with_no_forecast_are_taken(job, monkeypatch):
    taken = []
    def fake(question, kind, left, cfg, publish=True, **_):
        taken.append((question.id_of_question, kind, round(left)))
        return {"posted": True, "unavailable": False, "cost_usd": 2.5, "passes": 2, "model": cfg.model, "error": None, "usage": []}
    monkeypatch.setattr(main, "rescue_one", fake)
    (job / "forecasts").mkdir()
    (job / "forecasts" / "5.json").write_text(json.dumps({"question_id": 5, "type": "binary", "created_at": NOW.isoformat(), "passes": [ANSWER]}))
    questions = [
        ("season", binary(1, 150), None),      # plenty of time: the research sessions get their chances first
        ("season", binary(2, 40), None),       # about to close, nothing committed: taken
        ("season", binary(3, 5), None),        # too late to research and post
        ("season", binary(4, 30), None),       # already posted in this run
        ("season", binary(5, 30), None),       # a research session's forecast is there: the normal path posts it
        ("pulse", binary(6, 30), None),        # a tournament whose forecasts are refreshed, not scored at close
        ("season", binary(7, 30), NOW),        # an update, not a first forecast
        ("minibench", binary(8, 20), None),    # taken, and first because it closes soonest
    ]
    done = main.run_rescues(questions, {4}, {"pulse"}, NOW)
    assert [t[0] for t in taken] == [8, 2] and set(done) == {8, 2} and taken[0][1] == "binary"
    ledger = record.load()
    assert [(a["question_id"], a["usd"], a["posted"]) for a in ledger["last_resort"]] == [(8, 2.5, True), (2, 2.5, True)]
    assert record.rescue_spend(ledger, datetime.now(timezone.utc)) == (5.0, 5.0)

def test_spending_stops_at_the_daily_limit_and_when_the_api_is_unavailable(job, monkeypatch, capsys):
    calls = []
    def fake(question, kind, left, cfg, publish=True, **_):
        calls.append(question.id_of_question)
        return {"posted": True, "unavailable": False, "cost_usd": 9.0, "passes": 2, "model": cfg.model, "error": None, "usage": []}
    monkeypatch.setattr(main, "rescue_one", fake)
    monkeypatch.setattr(main, "RESCUE_DAILY_USD", 15.0)
    questions = [("season", binary(q, 20 + q), None) for q in (1, 2, 3)]
    assert set(main.run_rescues(questions, set(), set(), NOW)) == {1, 2}        # 9 + 9 reaches the limit of 15: the third is left
    assert "Last-resort budget reached" in capsys.readouterr().out
    assert main.run_rescues(questions, set(), set(), NOW) == {} and calls == [1, 2]     # and nothing more today

    monkeypatch.setattr(record, "STATUS_DIR", job / "other-status")
    def down(question, kind, left, cfg, publish=True, **_):
        calls.append(question.id_of_question)
        return {"posted": False, "unavailable": True, "cost_usd": 0.0, "passes": 0, "model": cfg.model, "error": "no API credit is available", "usage": []}
    monkeypatch.setattr(main, "rescue_one", down)
    assert main.run_rescues(questions, set(), set(), NOW) == {} and calls == [1, 2, 1]   # one failed try, not three
    assert "Last-resort forecast failed" in capsys.readouterr().out


def test_minibench_gets_one_cheaper_pass_and_stops_at_its_ceiling(job, monkeypatch):
    seen = []
    def fake(question, kind, left, cfg, publish=True, runs=None):
        seen.append((question.id_of_question, runs, cfg.max_searches, cfg.max_fetches))
        return {"posted": True, "unavailable": False, "cost_usd": 6.0, "passes": runs or 2, "model": cfg.model, "error": None, "usage": []}
    monkeypatch.setattr(main, "rescue_one", fake)
    monkeypatch.setattr(main, "RESCUE_DAILY_USD", 100.0)
    monkeypatch.setattr(main, "RESCUE_MINIBENCH_CYCLE_USD", 10.0)
    questions = [("minibench", binary(1, 20), None), ("minibench", binary(2, 21), None),
                 ("minibench", binary(3, 22), None), ("season", binary(4, 30), None)]
    done = main.run_rescues(questions, set(), set(), NOW)
    assert set(done) == {1, 2, 4}                     # the third MiniBench question is over the ceiling; the season one is not
    full = ApiConfig()
    assert seen[0] == (1, 1, 5, 3) and seen[2] == (4, None, full.max_searches, full.max_fetches)


# ---------------------------------------------------------------- the whole path, with the framework in the loop
def test_a_last_resort_forecast_is_pooled_posted_filed_and_recorded(job, monkeypatch):
    answers = iter([{"probability_yes_percent": 20, "rationale": "first", "sources": ["https://example.test/1"]},
                    {"probability_yes_percent": 30, "rationale": "second", "sources": []}])
    seen_prompts = []
    def fake_run_pass(prompt, schema, cfg):
        seen_prompts.append(prompt)
        return {"output": next(answers), "cost_usd": 1.25, "usage": {"web_search_requests": 4}, "model": cfg.model, "requests": 3}
    monkeypatch.setattr(api_pass, "run_pass", fake_run_pass)
    q = binary(77, 40)
    info = main.rescue_one(q, "binary", 40.0, ApiConfig(api_key="k", model="claude-fable-5-2"), publish=False)
    assert info["posted"] and info["passes"] == 2 and info["cost_usd"] == 2.5 and not info["unavailable"]
    assert all(p.startswith("\n") or "Now: " in p for p in seen_prompts) and "Question: Will it?" in seen_prompts[0]
    saved = json.loads(committed.forecast_path(77).read_text())
    assert saved["written_by"] == "last-resort forecaster in the posting job" and saved["model"] == "claude-fable-5-2"
    assert sorted(p["probability_yes_percent"] for p in saved["passes"]) == [20, 30]
    from tools import check_forecast
    assert check_forecast.check(77, job) == []

    # the same thing through a whole run of the job: posted, kept out of the queue, and on the record
    monkeypatch.setattr(main, "rescue_one", lambda question, kind, left, cfg, publish=True: {**info, "cost_usd": 2.5})
    class Client:
        def get_all_open_questions_from_tournament(self, tournament_id):
            return [binary(78, 40)]
    class Bot:
        publish_reports_to_metaculus = True
        second_look_pools = {}
        async def forecast_questions(self, questions, return_exceptions=True):
            return []
    main.run_committed(Bot(), Client(), ["season"], test=False)
    entry = record.load()["questions"]["78"]
    assert entry["status"] == "posted" and entry["last_resort"] == {"model": "claude-fable-5-2", "passes": 2, "cost_usd": 2.5}
    assert not (committed.QUEUE_DIR / "78.json").exists()
    summary = record.summarise(record.load(), datetime.now(timezone.utc))
    assert summary["last_resort"]["forecasts_posted"] == 1 and "Last-resort forecasts" in record.scorecard_text(summary)

def test_a_failed_last_resort_says_why_and_still_counts_its_cost(job, monkeypatch):
    def broke(prompt, schema, cfg):
        raise ApiUnavailable("no API credit is available (balance too low)", 0.4)
    monkeypatch.setattr(api_pass, "run_pass", broke)
    info = main.rescue_one(binary(79, 40), "binary", 40.0, ApiConfig(api_key="k"), publish=False)
    assert not info["posted"] and info["unavailable"] and "no API credit" in info["error"] and info["cost_usd"] == 0.8
    assert not committed.forecast_path(79).exists()

def test_the_posted_comment_says_it_was_a_last_resort(job):
    shown = str(main.build_bot(publish=False, api_config=ApiConfig(api_key="k", model="claude-opus-5-6")).make_llm_dict())
    assert "claude-opus-5-6" in shown and "last-resort" in shown and "gpt-4o" not in shown and "k'" not in shown


def test_between_seasons_minibench_last_resorts_may_use_the_whole_credit(job, monkeypatch):
    def fake(question, kind, left, cfg, publish=True, runs=None):
        return {"posted": True, "unavailable": False, "cost_usd": 6.0, "passes": runs or 2, "model": cfg.model, "error": None, "usage": []}
    monkeypatch.setattr(main, "rescue_one", fake)
    monkeypatch.setattr(main, "RESCUE_DAILY_USD", 10.0)
    monkeypatch.setattr(main, "QUIET_DAILY_USD", 100.0)
    monkeypatch.setattr(main, "RESCUE_MINIBENCH_CYCLE_USD", 10.0)
    today = datetime.now(timezone.utc)
    monkeypatch.setattr(record, "cycle_bounds", lambda *a, **k: (NOW - timedelta(days=10), today + timedelta(days=20)))
    ledger = record.load()
    ledger["questions"]["900"] = {"tournament": "33121", "first_seen": (NOW - timedelta(days=5)).isoformat(), "status": "posted"}
    record.save(ledger)
    questions = [("minibench", binary(q, 19 + q), None) for q in (1, 2, 3)]
    assert set(main.run_rescues(questions, set(), set(), NOW)) == {1, 2, 3}
