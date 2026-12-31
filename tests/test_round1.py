"""Discrete questions answered per outcome, pooled forecasts posted as they are, the coverage record and the scorecard."""
import json, math
from datetime import datetime, timedelta, timezone

import pytest
from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericDistribution, NumericQuestion, Percentile
from forecasting_tools.data_models.questions import DiscreteQuestion

import main
from forecaster import committed, prompts, record
from forecaster.aggregation import discrete_grid, discrete_heights, postable
from tools import check_forecast

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def count_question(low=0, high=6, open_lower=False, open_upper=False, qid=901):
    n = high - low + 1
    return DiscreteQuestion(
        question_text="How many?", id_of_question=qid, id_of_post=qid + 1000, page_url=f"https://example.test/{qid}",
        lower_bound=low - 0.5, upper_bound=high + 0.5, open_lower_bound=open_lower, open_upper_bound=open_upper,
        zero_point=None, cdf_size=n + 1, nominal_lower_bound=low, nominal_upper_bound=high,
    )


def cpi_question():
    return DiscreteQuestion(
        question_text="CPI?", id_of_question=902, lower_bound=26.895, upper_bound=28.905, open_lower_bound=True,
        open_upper_bound=True, zero_point=None, cdf_size=202, nominal_lower_bound=26.9, nominal_upper_bound=28.9,
    )


def rate_question(open_lower=True, open_upper=True):
    return NumericQuestion(
        question_text="Rate?", id_of_question=903, page_url="https://example.test/903", lower_bound=0.0, upper_bound=100.0,
        open_lower_bound=open_lower, open_upper_bound=open_upper, zero_point=None,
    )


def pmf(distribution):
    heights = [pt.percentile for pt in distribution.get_cdf()]
    return [b - a for a, b in zip(heights, heights[1:])], heights


# ---------------------------------------------------------------- discrete maths
def test_grid_follows_the_questions_own_step():
    assert discrete_grid(-0.5, 6.5, 7) == [0, 1, 2, 3, 4, 5, 6]
    assert discrete_grid(26.895, 28.905, 201)[:3] == [26.9, 26.91, 26.92]
    assert discrete_grid(-2.5, 102.5, 21)[:3] == [0, 5, 10]
    with pytest.raises(ValueError):
        discrete_grid(1, 1, 3)

def test_heights_put_each_share_on_its_own_outcome():
    grid = discrete_grid(-0.5, 3.5, 4)
    h = discrete_heights([(1, 60), (2, 30), (0, 5), (3, 5)], grid)
    assert h == pytest.approx([0, 0.05, 0.65, 0.95, 1.0])
    # a value between two outcomes is dropped, not guessed; the rest is rescaled
    h = discrete_heights([(1, 50), (1.5, 25), (2, 25)], grid)
    assert h == pytest.approx([0, 0, 2 / 3, 1.0, 1.0])
    # shares outside the range count only where that end is open
    h = discrete_heights([(1, 80)], grid, below=10, above=10, open_lower=False, open_upper=True)
    assert h[0] == 0 and h[-1] == pytest.approx(1 - 10 / 90)
    with pytest.raises(ValueError):
        discrete_heights([(9, 100)], grid)

def test_postable_knows_the_metaculus_rules():
    ok = [0.0] + [0.25 * (i + 1) for i in range(4)]
    assert postable(ok, False, False) is None
    assert "below the minimum" in postable([0, 0.5, 0.5, 0.75, 1.0], False, False)
    assert "closed lower" in postable([0.01, 0.3, 0.6, 0.8, 1.0], False, False)
    assert "open upper" in postable([0.001, 0.3, 0.6, 0.8, 1.0], True, True)
    flat = [i / 200 for i in range(201)]
    assert postable(flat, False, False) is None
    tall = list(flat); tall[100:] = [min(1.0, v + 0.3) for v in tall[100:]]
    assert "above the maximum" in postable(tall, False, False)


# ---------------------------------------------------------------- discrete questions end to end
def test_short_lists_are_answered_per_outcome_and_long_ones_by_percentile():
    q = count_question()
    kind, prompt, schema = main.describe(q)
    assert kind == "discrete" and schema is prompts.DISCRETE_SCHEMA
    assert "one of these 7 outcomes (steps of 1): 0, 1, 2, 3, 4, 5, 6" in prompt
    assert main.answer_range(q)["outcomes"] == [0, 1, 2, 3, 4, 5, 6]
    kind, prompt, _ = main.describe(cpi_question())
    assert kind == "numeric" and "steps of 0.01" in prompt and "one of 201 values from 26.9 to 28.9" in prompt
    assert "whole number" not in prompt
    assert main.answer_range(cpi_question())["outcomes"] is None

def test_a_per_outcome_answer_is_posted_as_given():
    q = count_question()
    answer = {"outcomes": [{"value": v, "probability_percent": s} for v, s in [(0, 2), (1, 8), (2, 55), (3, 25), (4, 7), (5, 2), (6, 1)]], "rationale": "r"}
    shares, heights = pmf(main.distribution_from_outcomes(answer, q))
    assert postable(heights, False, False) is None
    wanted = [0.02, 0.08, 0.55, 0.25, 0.07, 0.02, 0.01]
    assert all(abs(got - want) < 0.012 for got, want in zip(shares, wanted))     # only the 1% minimum moves anything
    loss = 100 * sum(w * math.log(w / g) for w, g in zip(wanted, shares))
    assert loss < 0.5        # the percentile route lost 1 to 16 points on this same belief
    assert main.to_prediction(answer, q).get_cdf()[3].percentile == pytest.approx(heights[3])

def test_open_ends_and_missing_outcomes_get_only_the_minimum():
    q = count_question(open_upper=True)
    answer = {"outcomes": [{"value": 5, "probability_percent": 60}, {"value": 6, "probability_percent": 30}], "above_range_percent": 10, "rationale": "r"}
    shares, heights = pmf(main.distribution_from_outcomes(answer, q))
    assert postable(heights, False, True) is None
    assert 1 - heights[-1] == pytest.approx(0.1, abs=0.01)
    assert all(0.001 < s < 0.004 for s in shares[:5])        # never zero: a zero on the outcome that happens is an unbounded loss
    assert [label for label, _ in main.outcome_shares(answer, q)][-1] == "above 6"

def test_old_percentile_files_still_post_on_a_discrete_question():
    q = count_question()
    answer = {"percentiles": [{"percentile": p, "value": v} for p, v in [(5, 1), (25, 2), (50, 2.5), (75, 3), (95, 5)]], "rationale": "r"}
    assert not main.gives_outcomes(answer)
    assert isinstance(main.to_prediction(answer, q), NumericDistribution)


# ---------------------------------------------------------------- pooling without a second flattening
def test_pooled_forecast_is_the_plain_average_of_the_passes():
    q = rate_question()
    passes = [
        main.distribution([(p, v) for p, v in zip((0.05, 0.25, 0.5, 0.75, 0.95), values)], q)
        for values in ((30, 36, 40, 44, 50), (33, 38, 41, 45, 52), (28, 35, 39, 43, 49))
    ]
    curves = [[pt.percentile for pt in d.get_cdf()] for d in passes]
    average = [sum(c[i] for c in curves) / 3 for i in range(201)]
    pooled = main.pool_distributions(passes, q)
    posted = [pt.percentile for pt in pooled.get_cdf()]
    assert posted == pytest.approx(average, abs=1e-9)
    assert postable(posted, True, True) is None
    # the old route flattened the average again: less probability where the passes put it
    old = [pt.percentile for pt in NumericDistribution.from_question([Percentile(percentile=h, value=pt.value) for h, pt in zip(average, passes[0].get_cdf())], q).get_cdf()]
    peak = max(range(200), key=lambda i: average[i + 1] - average[i])
    assert (posted[peak + 1] - posted[peak]) > (old[peak + 1] - old[peak])
    assert posted[0] < old[0]            # and less pushed outside the range

def test_weighted_pool_of_discrete_passes():
    q = count_question()
    a = main.distribution_from_outcomes({"outcomes": [{"value": 2, "probability_percent": 100}]}, q)
    b = main.distribution_from_outcomes({"outcomes": [{"value": 4, "probability_percent": 100}]}, q)
    shares, heights = pmf(main.weighted_pool([a, b], [0.75, 0.25], q))
    assert shares[2] == pytest.approx(0.75, abs=0.01) and shares[4] == pytest.approx(0.25, abs=0.01)
    assert postable(heights, False, False) is None


# ---------------------------------------------------------------- comments describe the bot as it is
def test_posted_comment_names_the_real_model(monkeypatch):
    for key in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "FB_BACKEND"):
        monkeypatch.delenv(key, raising=False)
    shown = str(main.build_bot(publish=False).make_llm_dict())
    assert "claude-fable-5-2" in shown and "gpt-4o" not in shown
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "x")
    shown = str(main.build_bot(publish=False).make_llm_dict())
    assert "Claude Code CLI" in shown and "gpt-4o" not in shown


# ---------------------------------------------------------------- checker
def test_checker_accepts_and_rejects_per_outcome_answers(tmp_path):
    (tmp_path / "queue").mkdir(); (tmp_path / "forecasts").mkdir()
    rng = {"lower": -0.5, "upper": 3.5, "open_lower": False, "open_upper": True, "zero_point": None, "outcomes": [0, 1, 2, 3]}
    (tmp_path / "queue" / "7.json").write_text(json.dumps({"question_id": 7, "type": "discrete", "range": rng, "prompt": ""}))
    def write(one_pass):
        (tmp_path / "forecasts" / "7.json").write_text(json.dumps({"question_id": 7, "type": "discrete", "created_at": "2026-12-25T12:00:00Z", "passes": [one_pass]}))
        return check_forecast.check(7, tmp_path)
    good = {"outcomes": [{"value": 1, "probability_percent": 60}, {"value": 2, "probability_percent": 30}], "above_range_percent": 10, "rationale": "r"}
    assert write(good) == []
    assert "sum to 90" in write({**good, "above_range_percent": 0})[0]
    assert "not one of the question's outcomes" in write({**good, "outcomes": [{"value": 1.5, "probability_percent": 90}]})[0]
    assert "listed twice" in write({**good, "outcomes": [{"value": 1, "probability_percent": 45}, {"value": 1, "probability_percent": 45}]})[0]
    assert "closed" in write({"outcomes": [{"value": 1, "probability_percent": 90}], "below_range_percent": 10, "rationale": "r"})[0]
    assert "outcomes must be" in write({"percentiles": [], "rationale": "r"})[0]


# ---------------------------------------------------------------- the record
def test_record_marks_posted_and_missed(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(record, "STATUS_DIR", tmp_path / "status")
    monkeypatch.setattr(committed, "FORECAST_DIR", tmp_path / "forecasts")
    q1, q2 = count_question(qid=11), count_question(qid=12)
    for q in (q1, q2):
        q.open_time = NOW - timedelta(minutes=30); q.close_time = NOW + timedelta(minutes=150)
    main.record_run([("t", q1, None), ("t", q2, None)], set(), set(), NOW)
    ledger = record.load()
    assert {e["status"] for e in ledger["questions"].values()} == {"waiting"}
    assert ledger["questions"]["11"]["type"] == "discrete" and ledger["questions"]["11"]["post_id"] == 1011
    # an hour later question 11 is posted; question 12 is still waiting
    main.record_run([("t", q1, None), ("t", q2, None)], {11}, set(), NOW + timedelta(minutes=60))
    # after both close, 12 has no forecast and is no longer listed
    main.record_run([], set(), set(), NOW + timedelta(minutes=200))
    ledger = record.load()
    assert ledger["questions"]["11"]["status"] == "posted" and ledger["questions"]["12"]["status"] == "missed"
    assert "Question missed::Question 12" in capsys.readouterr().out
    summary = record.summarise(ledger, NOW + timedelta(minutes=200))
    assert summary["closed_answered"] == 1 and summary["closed_questions"] == 2 and summary["coverage_percent"] == 50.0
    assert summary["missed_ids"] == [12] and summary["minutes_from_open_to_posted"]["mean"] == 90.0
    # a later run says nothing more about it, and writes nothing if nothing changed
    main.record_run([], set(), set(), NOW + timedelta(minutes=220))
    assert "missed" not in capsys.readouterr().out
    assert record.save(record.load()) is False

def test_second_look_and_refresh_are_recorded_without_losing_the_first_post(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "STATUS_DIR", tmp_path / "status")
    q = count_question(qid=21); q.close_time = NOW + timedelta(hours=3)
    main.record_run([("t", q, None)], {21}, set(), NOW)
    main.record_run([("t", q, NOW)], {21}, {21}, NOW + timedelta(hours=1))
    entry = record.load()["questions"]["21"]
    assert entry["posted_at"].startswith("2026-12-25T12:00") and entry["second_look_at"].startswith("2026-12-25T13:00")
    main.record_run([("t", q, NOW)], {21}, set(), NOW + timedelta(hours=2))
    assert record.load()["questions"]["21"]["refreshes"] == 1


# ---------------------------------------------------------------- scoring
def test_score_maths():
    assert record.binary_points(0.5, True) == pytest.approx(0)
    assert record.binary_points(0.99, True) > 98 and record.binary_points(0.99, False) < -500
    assert record.option_points(0.25, 4) == pytest.approx(0) and record.option_points(1.0, 4) == pytest.approx(100)
    assert record.bucket_points(1 / 200, 200) == pytest.approx(0)
    assert record.resolved_bucket("27.5", 0, 100, 200) == 55
    assert record.resolved_bucket("above_upper_bound", 0, 100, 200) == 200 and record.resolved_bucket("-3", 0, 100, 200) == -1
    assert record.resolved_bucket("n/a", 0, 100, 200) is None
    assert record.resolved_bucket("10", 1, 100, 200, zero_point=0) == 100          # halfway on a log scale from 1 to 100
    heights = [0.1, 0.4, 0.9]
    assert record.bucket_probability(heights, -1) == 0.1 and record.bucket_probability(heights, 1) == pytest.approx(0.5)
    assert record.bucket_probability(heights, 2) == pytest.approx(0.1) and record.cumulative_at(heights, 0) == pytest.approx(0.25)

def _write_forecast(folder, qid, kind, passes):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{qid}.json").write_text(json.dumps({"question_id": qid, "type": kind, "created_at": "2026-12-25T12:00:00Z", "passes": passes}))

def test_resolved_questions_are_scored_per_pass_and_pooled(tmp_path, monkeypatch):
    monkeypatch.setattr(committed, "FORECAST_DIR", tmp_path / "forecasts")
    yes_no = BinaryQuestion(question_text="b", id_of_question=31, resolution_string="yes",
                            api_json={"question": {"my_forecasts": {"latest": {"forecast_values": [0.2, 0.8]}, "score_data": {"spot_peer_score": 12.5, "coverage": 1.0, "note": "x"}}}})
    _write_forecast(tmp_path / "forecasts", 31, "binary", [{"probability_yes_percent": v, "rationale": "r"} for v in (90, 70, 60)])
    s = main.score_question(yes_no)
    assert s["happened"] is True and s["p_yes"] == 0.8 and s["posted"] == pytest.approx(record.binary_points(0.8, True), abs=0.1)
    assert len(s["passes"]) == 3 and s["passes"][0] > s["passes"][2]
    assert s["first_pool"] > s["passes"][2] and "first_two" in s and "second_look" not in s
    assert s["metaculus"] == {"spot_peer_score": 12.5, "coverage": 1.0}
    assert s["pool_p_yes"] == pytest.approx(0.7595, abs=0.0005)        # the passes' own pooled answer, kept apart from what was posted

    # a second look: the first passes are in forecasts/first/, the second look in forecasts/
    _write_forecast(tmp_path / "forecasts" / "first", 32, "binary", [{"probability_yes_percent": v, "rationale": "r"} for v in (20, 90)])
    _write_forecast(tmp_path / "forecasts", 32, "binary", [{"probability_yes_percent": 85, "rationale": "r"}])
    looked = BinaryQuestion(question_text="b", id_of_question=32, resolution_string="no", api_json={})
    s = main.score_question(looked)
    assert len(s["passes"]) == 2 and s["second_look"] == pytest.approx(record.binary_points(0.85, False), abs=0.1) and "posted" not in s

    choice = MultipleChoiceQuestion(question_text="m", id_of_question=33, options=["A", "B", "C"], resolution_string="B",
                                    api_json={"question": {"my_forecasts": {"latest": {"forecast_values": [0.2, 0.7, 0.1]}}}})
    _write_forecast(tmp_path / "forecasts", 33, "multiple_choice", [{"options": [{"option": o, "probability_percent": v} for o, v in zip("ABC", row)], "rationale": "r"} for row in ((10, 80, 10), (30, 60, 10))])
    s = main.score_question(choice)
    assert s["posted"] == pytest.approx(record.option_points(0.7, 3), abs=0.1) and s["passes"][0] > s["passes"][1]

    number = rate_question(); number.id_of_question = 34; number.resolution_string = "41.2"
    rows = [{"percentiles": [{"percentile": p, "value": v} for p, v in zip((5, 25, 50, 75, 95), values)], "rationale": "r"} for values in ((30, 36, 40, 44, 50), (60, 66, 70, 74, 80))]
    _write_forecast(tmp_path / "forecasts", 34, "numeric", rows)
    posted = [pt.percentile for pt in main.to_prediction(rows[0], number).get_cdf()]
    number.api_json = {"question": {"my_forecasts": {"latest": {"forecast_values": posted}}}}
    s = main.score_question(number)
    assert s["passes"][0] > 50 > 0 > s["passes"][1] and s["posted"] == s["passes"][0] and 0.5 < s["cumulative"] < 0.7
    assert 0.25 < s["pool_cumulative"] < 0.45 and s["pool_cumulative"] != s["cumulative"]     # where the result fell in the two passes pooled

    annulled = BinaryQuestion(question_text="b", id_of_question=35, resolution_string="annulled", api_json={})
    assert main.score_question(annulled) is None

def test_scorecard_totals_and_text():
    ledger = {"questions": {
        "1": {"status": "posted", "type": "binary", "close_time": "2026-12-24T00:00:00+00:00", "open_time": "2026-12-23T21:00:00+00:00", "posted_at": "2026-12-23T22:00:00+00:00",
              "score": {"posted": 60.0, "passes": [50.0, 70.0, 40.0], "first_two": 61.0, "first_pool": 58.0, "p_yes": 0.8, "happened": True, "metaculus": {"spot_peer_score": 10.0}}},
        "2": {"status": "posted", "type": "binary", "close_time": "2026-12-24T03:00:00+00:00",
              "score": {"posted": -40.0, "passes": [-30.0, -50.0], "first_two": -41.0, "first_pool": -41.0, "second_look": 10.0, "p_yes": 0.75, "happened": False, "metaculus": {"spot_peer_score": -20.0}}},
        "3": {"status": "posted", "type": "numeric", "close_time": "2026-12-24T06:00:00+00:00", "score": {"posted": 80.0, "passes": [70.0], "first_pool": 70.0, "cumulative": 0.95}},
        "4": {"status": "missed", "type": "numeric", "close_time": "2026-12-25T03:00:00+00:00"},
        "5": {"status": "waiting", "type": "binary", "close_time": "2026-12-25T15:00:00+00:00"},
    }}
    s = record.summarise(ledger, NOW)
    assert s["closed_questions"] == 4 and s["closed_answered"] == 3 and s["coverage_percent"] == 75.0 and s["missed_ids"] == [4]
    b = s["baseline_points_by_type"]["binary"]
    assert b["count"] == 2 and b["posted"] == 10.0 and b["single_pass"] == 16.0 and b["second_look"]["count"] == 1
    assert b["calibration"][0]["count"] == 2 and b["calibration"][0]["share_yes"] == 0.5
    assert b["by_outcome"] == {"yes": {"count": 1, "posted": 60.0, "mean_p_yes": 0.8}, "no": {"count": 1, "posted": -40.0, "mean_p_yes": 0.75}}
    assert s["baseline_points_by_type"]["numeric"]["result_inside_10_to_90"].startswith("0 of 1")
    assert s["metaculus_scores"]["spot_peer_score"] == {"count": 2, "mean": -5.0, "sum": -10.0}
    text = record.scorecard_text(s)
    assert "Closed questions answered: 3 of 4 (75.0%)" in text and "| binary | 2 | 10.0 |" in text and "spot_peer_score" in text
    assert "Yes/no questions that resolved No: 1, mean posted 75% Yes, mean score -40.0." in text
    assert "No question the bot answered has resolved yet." in record.scorecard_text(record.summarise({"questions": {}}, NOW))


# ---------------------------------------------------------------- the whole posting path, with the framework in the loop
def test_committed_discrete_and_numeric_forecasts_go_through_the_framework(tmp_path, monkeypatch):
    import asyncio
    for key in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "FB_BACKEND"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(committed, "FORECAST_DIR", tmp_path / "forecasts")
    committed._counters.clear()
    count = count_question(open_upper=True, qid=41)
    rate = rate_question(); rate.id_of_question = 42; rate.id_of_post = 1042
    outcome_rows = [
        [(1, 10), (2, 60), (3, 25), (4, 5)],
        [(1, 15), (2, 50), (3, 25), (4, 8), (5, 2)],
        [(2, 45), (3, 40), (4, 10)],
    ]
    _write_forecast(tmp_path / "forecasts", 41, "discrete", [
        {"outcomes": [{"value": v, "probability_percent": s} for v, s in rows], "above_range_percent": 100 - sum(s for _, s in rows), "rationale": "why", "sources": ["https://example.test/a"]}
        for rows in outcome_rows
    ])
    _write_forecast(tmp_path / "forecasts", 42, "numeric", [
        {"percentiles": [{"percentile": p, "value": v} for p, v in zip((5, 25, 50, 75, 95), values)], "rationale": "why"}
        for values in ((30, 36, 40, 44, 50), (33, 38, 41, 45, 52), (28, 35, 39, 43, 49))
    ])
    bot = main.build_bot(publish=False)
    bot.skip_previously_forecasted_questions = False
    bot.required_successful_predictions = 0.0
    reports = asyncio.run(main.post_committed(bot, [count, rate]))
    assert not any(isinstance(r, BaseException) for r in reports), reports
    by_id = {r.question.id_of_question: r for r in reports}

    shares, heights = pmf(by_id[41].prediction)
    assert postable(heights, False, True) is None
    expected_two = (0.60 + 0.50 + 0.45) / 3
    assert shares[2] == pytest.approx(expected_two, abs=0.012)          # the mean of the three passes, less only the minimum
    assert shares[0] < 0.005 and 1 - heights[-1] == pytest.approx((0 + 0 + 0.05) / 3, abs=0.005)
    text = by_id[41].explanation
    assert "claude-fable-5-2" in text and "gpt-4o" not in text and "This pass: 1 10%, 2 60%, 3 25%, 4 5%" in text

    posted = [pt.percentile for pt in by_id[42].prediction.get_cdf()]
    assert postable(posted, True, True) is None and len(posted) == 201
    assert 39 < next(pt.value for pt in by_id[42].prediction.get_cdf() if pt.percentile >= 0.5) < 41.5


def test_minibench_asks_for_fewer_passes(monkeypatch):
    assert main.passes_wanted(33121) == main.RUNS_PER_QUESTION == 3
    assert main.passes_wanted("minibench") == 1
    monkeypatch.setattr(main, "MINIBENCH_RUNS", 5)
    assert main.passes_wanted("MiniBench") == 3          # never more than the main setting

def test_numeric_prompt_asks_for_the_three_anchor_numbers():
    text = prompts.numeric_prompt(rate_question())
    assert "the date that value refers to" in text and "Do not pad either" in text


# ---------------------------------------------------------------- the ACX yearly contest
def test_the_yearly_contest_is_found_only_while_it_is_open(monkeypatch):
    from forecaster import season
    projects = [
        {"id": 40001, "name": "ACX 2027 Prediction Contest", "slug": "ACX2027", "start_date": "2027-01-08T00:00:00Z", "forecasting_end_date": "2027-02-01T00:00:00Z", "bot_leaderboard_status": "include", "prize_pool": "10000.00"},
        {"id": 39001, "name": "ACX 2026 Prediction Contest", "slug": "ACX2026", "start_date": "2026-01-10T00:00:00Z", "forecasting_end_date": "2026-02-01T00:00:00Z", "bot_leaderboard_status": "include", "prize_pool": "10000.00"},
        {"id": 39002, "name": "ACX 2027 Human Track", "slug": "ACX2027-humans", "start_date": "2027-01-08T00:00:00Z", "forecasting_end_date": "2027-02-01T00:00:00Z", "bot_leaderboard_status": "exclude_and_show", "prize_pool": "5000.00"},
        {"id": 33121, "name": "Fall 2026 FutureEval", "slug": "fall-aib-2026", "start_date": "2026-09-01T00:00:00Z", "forecasting_end_date": "2027-01-16T00:00:00Z", "bot_leaderboard_status": "bots_only", "prize_pool": "50000.00"},
        {"id": 33016, "name": "Animal Futures Tournament", "slug": None, "start_date": "2026-06-12T00:00:00Z", "forecasting_end_date": "2027-07-01T00:00:00Z", "bot_leaderboard_status": "include", "prize_pool": "3400.00", "questions_count": 21},
        {"id": 50000, "name": "Practical tactics", "slug": "tactics", "start_date": "2027-01-01T00:00:00Z", "forecasting_end_date": "2027-03-01T00:00:00Z", "bot_leaderboard_status": "exclude_and_show", "prize_pool": "5000.00"},
    ]
    during, before = datetime(2027, 1, 15, tzinfo=timezone.utc), datetime(2026, 12, 25, tzinfo=timezone.utc)
    assert season.pick_yearly_contest_ids(projects, during) == [40001]
    assert season.pick_yearly_contest_ids(projects, before) == []
    # the notice: prize tournaments that rank bots and are not entered, and an ACX contest that does not rank them
    listed = season.prize_tournaments_to_review(projects, during, [33121, "minibench", 40001])
    assert [(r["id"], r["bots_ranked"]) for r in listed] == [(39002, False), (33016, True)]
    assert listed[1]["share_of_window_gone"] == 0.57 and listed[1]["forecasting_ends"] == "2027-07-01"
    page = record.scorecard_text({"prize_tournaments_not_entered": listed})
    assert "| 33016 | Animal Futures Tournament | $3,400 | yes | 2027-07-01 | 57% | 21 |" in page
    monkeypatch.setattr(season, "fetch_projects", lambda token: projects)
    monkeypatch.setenv("FB_EXTRA_TOURNAMENT_ID", "777, some-slug")
    class Fixed(datetime):
        @classmethod
        def now(cls, tz=None):
            return during
    monkeypatch.setattr(season, "datetime", Fixed)
    assert season.extra_tournaments() == [777, "some-slug", 40001]
    monkeypatch.setenv("FB_RUN_ACX", "false")
    assert season.extra_tournaments() == [777, "some-slug"]

def test_a_one_off_contest_enters_the_queue_a_few_questions_at_a_time(tmp_path, monkeypatch):
    monkeypatch.setattr(committed, "FORECAST_DIR", tmp_path / "forecasts")
    monkeypatch.setattr(committed, "QUEUE_DIR", tmp_path / "queue")
    for key in ("CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "FB_BACKEND", "FB_RESCUE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    from forecasting_tools import BinaryQuestion
    def question(qid, days):
        return BinaryQuestion(question_text=f"Q{qid}?", id_of_question=qid, id_of_post=qid, page_url=f"https://example.test/{qid}",
                              open_time=NOW - timedelta(days=1), close_time=datetime.now(timezone.utc) + timedelta(days=days), api_json={})
    yearly = [question(100 + i, 30 - i) for i in range(10)]          # ten open at once, all for weeks
    season_question = question(1, 0.1)
    class Client:
        def get_all_open_questions_from_tournament(self, tournament_id):
            return [season_question] if tournament_id == "season" else yearly
    class Bot:
        publish_reports_to_metaculus = True
        second_look_pools = {}
        async def forecast_questions(self, questions, return_exceptions=True):
            return []
    main.run_committed(Bot(), Client(), ["season", "acx"], test=False, optional_ids=["acx"])
    queued = sorted(int(p.stem) for p in (tmp_path / "queue").glob("*.json"))
    assert queued == [1, 107, 108, 109]            # the season question and the three soonest to close
    waiting_ids = [k for k, e in record.load()["questions"].items() if e["status"] == "waiting"]
    assert sorted(waiting_ids) == ["1", "107", "108", "109"]


# ---------------------------------------------------------------- refreshing nearer the close
def test_a_standing_forecast_is_refreshed_once_in_each_window_before_the_close():
    class Q:
        already_forecasted = True
        def __init__(self, close_in_hours, age_hours):
            self.close_time = NOW + timedelta(hours=close_in_hours) if close_in_hours is not None else None
            self.timestamp_of_my_last_forecast = NOW - timedelta(hours=age_hours)
    cap = 168.0
    due = lambda close_in, age: main.refresh_due(Q(close_in, age), NOW, cap) is not None
    assert not due(30 * 24, 100)            # a month out, 100 hours old: leave it
    assert due(30 * 24, 170)                # a month out, a week old: refresh
    assert due(70, 10)                      # just inside 72 hours, made before that window: refresh
    assert not due(60, 5)                   # made inside the 72-hour window: wait for the next one
    assert due(23, 5)                       # inside 24 hours, made before it: refresh
    assert not due(20, 2)                   # made inside the 24-hour window
    assert due(4.5, 2)                      # inside the last 5 hours, made before them: the forecast that is scored
    assert not due(3, 1)                    # already refreshed in the last window: no more
    assert not due(None, 100) and due(None, 200)   # no close time known: the plain age rule
    # a question that opened 20 hours before its close gets one refresh, in the last window
    assert not due(10, 9.9) and due(4.9, 15)


def test_one_off_contests_and_minibench_ask_for_fewer_passes():
    assert main.passes_wanted(33121) == main.RUNS_PER_QUESTION
    assert main.passes_wanted("minibench") == min(main.RUNS_PER_QUESTION, main.MINIBENCH_RUNS)
    assert main.passes_wanted(40001, one_off=True) == min(main.RUNS_PER_QUESTION, main.EXTRA_RUNS) == 2
