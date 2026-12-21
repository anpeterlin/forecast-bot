"""Offline end-to-end: real framework flow, fake agent binary, nothing posted, no network."""
import asyncio, os
from datetime import datetime, timezone

import pytest

FAKE = os.path.join(os.path.dirname(__file__), "fake_claude.py")


@pytest.fixture()
def bot(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "test-credential")
    monkeypatch.setenv("FB_CLAUDE_BIN", FAKE)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    from forecaster import agent as agent_mod
    agent_mod.reset_state()
    import main
    b = main.build_bot(publish=False)
    b.skip_previously_forecasted_questions = False
    return b


def test_all_question_types_flow_through_to_a_pooled_forecast(bot):
    from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion, DateQuestion
    common = dict(background_info="bg", resolution_criteria="rc", fine_print="fp")
    questions = [
        BinaryQuestion(question_text="Will X happen by March?", page_url="https://example.org/q/1", **common),
        MultipleChoiceQuestion(question_text="Which colour?", options=["Red", "Blue", "Green"], page_url="https://example.org/q/2", **common),
        NumericQuestion(question_text="How many?", lower_bound=0, upper_bound=100, open_lower_bound=False, open_upper_bound=True, page_url="https://example.org/q/3", **common),
        DateQuestion(question_text="When?", lower_bound=datetime(2027, 1, 1, tzinfo=timezone.utc), upper_bound=datetime(2028, 1, 1, tzinfo=timezone.utc), open_lower_bound=False, open_upper_bound=True, page_url="https://example.org/q/4", **common),
    ]
    reports = asyncio.run(bot.forecast_questions(questions, return_exceptions=True))
    for r in reports:
        assert not isinstance(r, BaseException), repr(r)
    binary, mc, numeric, date = reports
    assert abs(binary.prediction - 0.30) < 1e-6                      # three identical passes pool to the same value
    probs = {o.option_name: o.probability for o in mc.prediction.predicted_options}
    assert abs(sum(probs.values()) - 1) < 1e-6 and probs["Red"] > probs["Blue"] > probs["Green"] > 0
    cdf = [p.percentile for p in numeric.prediction.get_cdf()]
    assert len(cdf) == 201 and all(b >= a for a, b in zip(cdf, cdf[1:]))
    assert len(date.prediction.get_cdf()) == 201
    for r in reports:                                                # the comment that would be posted
        assert "This pass:" in r.explanation and "https://example.org/a" in r.explanation


def test_plan_limit_without_fallback_fails_loudly_and_with_fallback_uses_template(bot, monkeypatch):
    from forecasting_tools import BinaryQuestion, ReasonedPrediction
    import main
    from forecaster import agent as agent_mod
    q = BinaryQuestion(question_text="FAKE_LIMIT question", page_url="https://example.org/q/9", background_info="", resolution_criteria="", fine_print="")
    reports = asyncio.run(bot.forecast_questions([q], return_exceptions=True))
    assert isinstance(reports[0], BaseException)                     # no silent junk forecast

    agent_mod.reset_state()
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    async def fake_research(self, question): return "template research"
    async def fake_binary(self, question, research): return ReasonedPrediction(prediction_value=0.42, reasoning=f"template used: {research}")
    monkeypatch.setattr(main.FallTemplateBot2026, "run_research", fake_research)
    monkeypatch.setattr(main.FallTemplateBot2026, "_run_forecast_on_binary", fake_binary)
    report = asyncio.run(bot.forecast_questions([q], return_exceptions=True))[0]
    assert not isinstance(report, BaseException), repr(report)
    assert abs(report.prediction - 0.42) < 1e-6 and "fallback path" in report.explanation
