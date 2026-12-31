"""The last-resort forecaster: the Claude API pass, which questions it takes, its budget, and the posting path."""
import asyncio, json, threading, time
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
    assert set(kinds) == {"web_search_20260318", "web_fetch_20260318", "submit_forecast"} and out["tools"] == "current"
    assert kinds["web_search_20260318"]["blocked_domains"] == ["metaculus.com"] and kinds["web_fetch_20260318"]["max_content_tokens"] == 12000
    assert kinds["submit_forecast"]["input_schema"] is not None and "blocked_domains" not in kinds["submit_forecast"]
    assert (kinds["web_search_20260318"]["max_uses"], kinds["web_fetch_20260318"]["max_uses"]) == (10, 8)
    # the paused turn is sent back exactly as it came, so the server carries on where it stopped
    assert server.seen[1][2]["messages"][1] == {"role": "assistant", "content": search}
    # the API counts max_uses per request, so the second request is handed only what the pass has left
    assert [t.get("max_uses") for t in server.seen[1][2]["tools"]] == [10 - 3, 8 - 2, None]

def test_tool_limits_hold_over_a_pass_that_is_continued_many_times():
    search = [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}}]
    server = Server(*[reply("pause_turn", search)] * 4, reply("tool_use", [submit()]))
    out = server.run(cfg=ApiConfig(api_key="k", deadline_s=300, max_searches=4, max_fetches=2))
    assert out["requests"] == 5
    assert [[t.get("max_uses") for t in body["tools"]][:2] for _, _, body in server.seen] == [[4, 2], [1, 1], [1, 1], [1, 1], [1, 1]]

def test_an_account_that_refuses_the_newer_tools_gets_the_first_versions():
    refused = (400, {}, {"error": {"type": "invalid_request_error", "message": "tools.0.type: Input tag 'web_search_20260318' does not match any of the expected tags"}})
    server = Server(refused, reply("tool_use", [submit()]))
    out = server.run()
    assert out["output"] == ANSWER and out["tools"] == "first"
    assert [t.get("type") for t in server.seen[0][2]["tools"]] == ["web_search_20260318", "web_fetch_20260318", None]
    assert [t.get("type") for t in server.seen[1][2]["tools"]] == ["web_search_20250305", "web_fetch_20250910", None]
    with pytest.raises(ApiPassError):                       # refused again: the tools were not the reason, so the pass fails as before
        Server(refused, refused).run()
    asked_for = ApiConfig(api_key="k", deadline_s=300, search_tool="web_search_20250305", fetch_tool="web_fetch_20250910")
    with pytest.raises(ApiPassError):                       # already on the first versions: nothing to fall back to
        Server(refused).run(cfg=asked_for)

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
    assert [t.get("type") for t in off.seen[1][2]["tools"]] == ["web_search_20260318", None]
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

def fake_rescues(monkeypatch, outcome):
    """Stand in for the research: every job is answered by `outcome(job)`. Returns the list the jobs are recorded in."""
    seen = []
    def fake(jobs, publish=True, on_done=None):
        infos = []
        for job in jobs:
            seen.append(job)
            info = {"posted": True, "unavailable": False, "cost_usd": 2.5, "passes": job.runs, "model": job.cfg.model, "size": job.size, "error": None, "usage": []}
            info.update(outcome(job) or {})
            if on_done:
                on_done(job, info)
            infos.append(info)
        return infos
    monkeypatch.setattr(main, "rescue_many", fake)
    return seen

def closed(ledger, qid, hours_ago, status="missed", tournament="minibench", **more):
    when = datetime.now(timezone.utc) - timedelta(hours=hours_ago)
    ledger["questions"][str(qid)] = dict({"status": status, "tournament": tournament, "first_seen": (when - timedelta(hours=3)).isoformat(),
                                          "close_time": when.isoformat()}, **more)

def test_only_questions_about_to_close_with_no_forecast_are_taken(job, monkeypatch):
    seen = fake_rescues(monkeypatch, lambda job: None)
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
        ("season", binary(9, 70), None),       # inside the wider window, which opens only when the sessions are down
    ]
    done = main.run_rescues(questions, {4}, {"pulse"}, NOW)
    assert [j.question.id_of_question for j in seen] == [8, 2] and set(done) == {8, 2} and seen[0].kind == "binary"
    ledger = record.load()
    assert [(a["question_id"], a["usd"], a["posted"]) for a in ledger["last_resort"]] == [(8, 2.5, True), (2, 2.5, True)]
    assert record.rescue_spend(ledger, datetime.now(timezone.utc)) == (5.0, 5.0)

def test_when_the_sessions_are_down_questions_are_taken_earlier(job, monkeypatch, capsys):
    seen = fake_rescues(monkeypatch, lambda job: None)
    ledger = record.load()
    closed(ledger, 101, 1.0); closed(ledger, 102, 0.5)          # the two latest questions closed with no session forecast
    record.save(ledger)
    questions = [("minibench", binary(1, 150), None), ("minibench", binary(2, 70), None), ("minibench", binary(3, 40), None)]
    main.run_rescues(questions, set(), set(), NOW)
    assert [j.question.id_of_question for j in seen] == [3, 2]   # 70 minutes left is now inside the window; 150 is not
    assert "no research session answered" in capsys.readouterr().out
    # one session answer among the latest closings and the ordinary window applies again
    ledger = record.load(); closed(ledger, 103, 0.2, status="posted"); record.save(ledger)
    seen.clear()
    main.run_rescues([("minibench", binary(4, 70), None)], set(), set(), NOW)
    assert seen == []

def test_the_size_of_a_last_resort_follows_the_credit_and_the_outage(job, monkeypatch):
    seen = fake_rescues(monkeypatch, lambda job: {"cost_usd": 0.5})
    quiet = [("minibench", binary(1, 20), None), ("season", binary(2, 30), None)]
    main.run_rescues(quiet, set(), set(), NOW)
    full = ApiConfig()
    # a healthy record and a full credit: a MiniBench question gets one full pass, a season question two
    assert [(j.size, j.runs, j.cfg.max_searches, j.cfg.max_fetches) for j in seen] == [("full", 1, full.max_searches, full.max_fetches)] + [("full", 2, full.max_searches, full.max_fetches)]

    # the record of 28 December 2026: a round opening while the sessions are down, and $20 of the credit gone
    ledger = record.load()
    for i in range(30):
        closed(ledger, 200 + i, 1 + i * 0.5)
    ledger["api_extra"] = [{"at": datetime.now(timezone.utc).isoformat(), "question_id": 1, "usd": 20.0, "used": False}]
    record.save(ledger)
    seen.clear()
    burst = [("minibench", binary(10 + i, 20 + i), None) for i in range(12)]
    done = main.run_rescues(burst, set(), set(), NOW)
    assert len(seen) == main.RESCUE_MAX_PER_RUN == 8 and len(done) == 8       # all that one run takes, not three
    assert {(j.size, j.runs, j.cfg.max_searches, j.cfg.max_fetches, j.cfg.max_fetch_tokens) for j in seen} == {("lean", 1, 4, 2, 6000)}
    assert all(a.get("size") == "lean" for a in record.load()["last_resort"][-8:])

def test_spending_stops_at_the_daily_stop_when_the_credit_is_gone_and_when_the_api_is_unavailable(job, monkeypatch, capsys):
    seen = fake_rescues(monkeypatch, lambda job: {"cost_usd": 9.0})
    monkeypatch.setattr(main, "RESCUE_DAILY_USD", 15.0)
    questions = [("season", binary(q, 20 + q), None) for q in (1, 2, 3)]
    assert set(main.run_rescues(questions, set(), set(), NOW)) == {1, 2, 3}     # planned at $1.60 each (two full passes), so all three fit under the stop
    assert main.run_rescues([("season", binary(4, 30), None)], set(), set(), NOW) == {}     # $27 on record today: over the stop
    assert "Last-resort daily stop" in capsys.readouterr().out and [j.question.id_of_question for j in seen] == [1, 2, 3]

    monkeypatch.setattr(record, "STATUS_DIR", job / "credit-gone")
    monkeypatch.setattr(main, "RESCUE_DAILY_USD", 1000.0)
    ledger = record.load()
    ledger["api_extra"] = [{"at": datetime.now(timezone.utc).isoformat(), "question_id": 1, "usd": 99.9, "used": True}]
    record.save(ledger)
    assert main.run_rescues(questions, set(), set(), NOW) == {}                 # nothing left in the cycle's credit
    assert "API credit used up" in capsys.readouterr().out

    monkeypatch.setattr(record, "STATUS_DIR", job / "other-status")
    seen = fake_rescues(monkeypatch, lambda job: {"posted": False, "unavailable": True, "cost_usd": 0.0, "passes": 0, "error": "no API credit is available"})
    for _ in range(3):                                                           # turned away at once: nothing spent, so it is tried again each run
        assert main.run_rescues(questions[:1], set(), set(), NOW) == {}
    assert "Last-resort forecast failed" in capsys.readouterr().out and len(seen) == 3

    monkeypatch.setattr(record, "STATUS_DIR", job / "paid-failures")
    seen = fake_rescues(monkeypatch, lambda job: {"posted": False, "cost_usd": 0.7, "passes": 0, "error": "the pass ended without submitting a forecast"})
    for _ in range(3):
        assert main.run_rescues(questions[:1], set(), set(), NOW) == {}
    assert len(seen) == 2 and "Last resort given up" in capsys.readouterr().out    # two paid tries on one question, then it is left


def test_last_resorts_are_researched_side_by_side_and_each_is_recorded_as_it_finishes(job, monkeypatch):
    lock, running, peak = threading.Lock(), [0], [0]
    def slow_pass(prompt, schema, cfg):
        with lock:
            running[0] += 1; peak[0] = max(peak[0], running[0])
        time.sleep(0.25)
        with lock:
            running[0] -= 1
        return {"output": dict(ANSWER), "cost_usd": 0.5, "usage": {"web_search_requests": 2, "cache_creation_input_tokens": 30000}, "model": cfg.model, "requests": 1, "tools": "current"}
    monkeypatch.setattr(api_pass, "run_pass", slow_pass)
    monkeypatch.setattr(main, "RESCUE_CONCURRENCY", 3)
    jobs = [main.RescueJob(binary(300 + i, 40), "binary", ApiConfig(api_key="k"), 1, "lean") for i in range(6)]
    order = []
    began = time.monotonic()
    infos = main.rescue_many(jobs, publish=False, on_done=lambda job, info: order.append(job.question.id_of_question))
    took = time.monotonic() - began
    assert [i["posted"] for i in infos] == [True] * 6 and sorted(order) == [300 + i for i in range(6)]
    assert peak[0] == 3 and took < 6 * 0.25                     # three at a time, never more, and faster than one after another
    assert all(i["size"] == "lean" and i["tools"] == ["current"] for i in infos)
    saved = json.loads(committed.forecast_path(303).read_text())
    assert saved["pass_size"] == "lean" and len(saved["passes"]) == 1
    late = main.rescue_many([main.RescueJob(binary(400, 3), "binary", ApiConfig(api_key="k"), 1, "lean")], publish=False)
    assert not late[0]["posted"] and "minutes were left" in late[0]["error"]    # nothing is spent on a question that cannot be posted in time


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
    fake_rescues(monkeypatch, lambda job: {**info, "cost_usd": 2.5})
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
    assert entry["status"] == "posted" and entry["last_resort"] == {"model": "claude-fable-5-2", "passes": 2, "cost_usd": 2.5, "size": "full"}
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
    seen = fake_rescues(monkeypatch, lambda job: {"cost_usd": 0.5})
    today = datetime.now(timezone.utc)
    monkeypatch.setattr(record, "cycle_bounds", lambda *a, **k: (NOW - timedelta(days=10), today + timedelta(days=20)))
    ledger = record.load()
    ledger["questions"]["900"] = {"tournament": "33121", "first_seen": (NOW - timedelta(days=5)).isoformat(), "status": "posted"}
    ledger["api_extra"] = [{"at": today.isoformat(), "question_id": 1, "usd": 70.0, "used": True}]   # far past any ceiling there used to be
    record.save(ledger)
    questions = [("minibench", binary(q, 19 + q), None) for q in (1, 2, 3)]
    assert set(main.run_rescues(questions, set(), set(), NOW, set())) == {1, 2, 3}
    assert [j.size for j in seen] == ["full"] * 3          # $28 left and no season to plan for: each gets a full pass
