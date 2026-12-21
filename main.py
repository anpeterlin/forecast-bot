"""Forecasting bot for the Metaculus FutureEval bot tournaments.

How it works, in one paragraph: every 20 minutes a scheduled job lists the open
tournament questions this bot has not answered yet. For each one it starts several
independent research-and-forecast passes with the Claude Code CLI in headless
mode (web search and page reading only). Each pass returns a structured forecast
and its reasoning. The passes are pooled (log-odds mean for yes/no questions,
averaged distributions for numeric ones), and the forecast plus the reasoning of
every pass is posted to Metaculus. No person sees or edits a forecast.

If the agent path is unavailable (no Claude credential, plan limit reached) and an
OpenRouter key is set, the bot falls back to the official Metaculus template
forecaster so questions are still covered.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

import dotenv

from bot_helpers import print_run_summary_banner, print_startup_banner, silence_noisy_dependencies

silence_noisy_dependencies()

from forecasting_tools import (  # noqa: E402
    BinaryQuestion,
    DateQuestion,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    PredictionTypes,
    ReasonedPrediction,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption  # noqa: E402

from forecaster import prompts  # noqa: E402
from forecaster.agent import AgentConfig, AgentUnavailable, agent_credentials_present, run_agent  # noqa: E402
from forecaster.aggregation import aggregate_binary, clamp, clean_percentiles, normalize_options  # noqa: E402
from forecaster.season import current_tournaments  # noqa: E402
from template_bot import FallTemplateBot2026  # noqa: E402

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

MIN_P = float(os.getenv("FB_MIN_PROB", "0.01"))
MAX_P = float(os.getenv("FB_MAX_PROB", "0.99"))
EXTREMIZE = float(os.getenv("FB_EXTREMIZE", "1.0"))
RUNS_PER_QUESTION = int(os.getenv("FB_RUNS_PER_QUESTION", "3"))
OPTION_FLOOR = float(os.getenv("FB_OPTION_FLOOR", "0.005"))


def has_fallback_llm() -> bool:
    return any(os.getenv(k) for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"))


class AgentForecaster(FallTemplateBot2026):
    """Agent-first forecaster. The parent class is used only as the fallback path."""

    def __init__(self, *args: Any, agent_config: AgentConfig | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._agent_cfg = agent_config or AgentConfig()
        self._fallback_research_cache: dict[str, str] = {}
        self._fallback_lock = asyncio.Lock()

    # ------------------------------------------------------------------ research
    async def run_research(self, question: MetaculusQuestion) -> str:
        # Each agent pass researches for itself, so there is no shared research step.
        return "Each forecast pass below ran its own independent web research (see its sources)."

    async def _fallback_research(self, question: MetaculusQuestion) -> str:
        key = str(question.page_url or question.question_text)
        async with self._fallback_lock:
            if key not in self._fallback_research_cache:
                self._fallback_research_cache[key] = await FallTemplateBot2026.run_research(self, question)
            return self._fallback_research_cache[key]

    async def _fallback(
        self,
        question: MetaculusQuestion,
        reason: Exception,
        template_method: Callable[[Any, str], Awaitable[ReasonedPrediction[Any]]],
    ) -> ReasonedPrediction[Any]:
        if not has_fallback_llm():
            raise reason
        logger.warning(f"Agent path unavailable ({reason}); using template fallback for {question.page_url}")
        research = await self._fallback_research(question)
        result = await template_method(question, research)
        result.reasoning = f"[fallback path: {reason}]\n\n{result.reasoning}"
        return result

    @staticmethod
    def _explain(headline: str, out: dict[str, Any]) -> str:
        parts = [f"**{headline}**", str(out.get("rationale") or "").strip()]
        evidence = [str(e) for e in (out.get("key_evidence") or [])][:6]
        if evidence:
            parts.append("Key evidence:\n" + "\n".join(f"- {e}" for e in evidence))
        sources = [str(s) for s in (out.get("sources") or [])][:12]
        if sources:
            parts.append("Sources:\n" + "\n".join(f"- {s}" for s in sources))
        return "\n\n".join(p for p in parts if p)

    # ------------------------------------------------------------------ binary
    async def _run_forecast_on_binary(self, question: BinaryQuestion, research: str) -> ReasonedPrediction[float]:
        try:
            res = await run_agent(prompts.binary_prompt(question), prompts.BINARY_SCHEMA, self._agent_cfg)
        except AgentUnavailable as e:
            return await self._fallback(question, e, super()._run_forecast_on_binary)
        p = clamp(float(res["output"]["probability_yes_percent"]) / 100.0, MIN_P, MAX_P)
        logger.info(f"Agent pass for {question.page_url}: {p:.3f}")
        return ReasonedPrediction(prediction_value=p, reasoning=self._explain(f"This pass: {p:.1%} Yes", res["output"]))

    # ------------------------------------------------------------------ multiple choice
    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        try:
            res = await run_agent(prompts.multiple_choice_prompt(question), prompts.MULTIPLE_CHOICE_SCHEMA, self._agent_cfg)
        except AgentUnavailable as e:
            return await self._fallback(question, e, super()._run_forecast_on_multiple_choice)
        raw = {str(o.get("option")): float(o.get("probability_percent") or 0.0) for o in res["output"].get("options", [])}
        probs = normalize_options(raw, list(question.options), floor=OPTION_FLOOR)
        prediction = PredictedOptionList(
            predicted_options=[PredictedOption(option_name=o, probability=probs[o]) for o in question.options]
        )
        headline = "This pass: " + ", ".join(f"{o} {probs[o]:.0%}" for o in question.options)
        return ReasonedPrediction(prediction_value=prediction, reasoning=self._explain(headline, res["output"]))

    # ------------------------------------------------------------------ numeric
    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        try:
            res = await run_agent(prompts.numeric_prompt(question), prompts.NUMERIC_SCHEMA, self._agent_cfg)
        except AgentUnavailable as e:
            return await self._fallback(question, e, super()._run_forecast_on_numeric)
        pairs = clean_percentiles((r.get("percentile"), r.get("value")) for r in res["output"].get("percentiles", []))
        prediction = NumericDistribution.from_question([Percentile(percentile=p, value=v) for p, v in pairs], question)
        headline = "This pass: " + ", ".join(f"p{round(p * 100)}={v:g}" for p, v in pairs)
        return ReasonedPrediction(prediction_value=prediction, reasoning=self._explain(headline, res["output"]))

    # ------------------------------------------------------------------ date
    async def _run_forecast_on_date(self, question: DateQuestion, research: str) -> ReasonedPrediction[NumericDistribution]:
        try:
            res = await run_agent(prompts.date_prompt(question), prompts.DATE_SCHEMA, self._agent_cfg)
        except AgentUnavailable as e:
            return await self._fallback(question, e, super()._run_forecast_on_date)
        rows = []
        for r in res["output"].get("percentiles", []):
            try:
                rows.append((r.get("percentile"), _parse_date(str(r.get("date"))).timestamp()))
            except ValueError:
                continue
        pairs = clean_percentiles(rows)
        prediction = NumericDistribution.from_question([Percentile(percentile=p, value=v) for p, v in pairs], question)
        headline = "This pass: " + ", ".join(
            f"p{round(p * 100)}={datetime.fromtimestamp(v, timezone.utc).date().isoformat()}" for p, v in pairs
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=self._explain(headline, res["output"]))

    # ------------------------------------------------------------------ pooling
    async def _aggregate_predictions(self, predictions: list[PredictionTypes], question: MetaculusQuestion) -> PredictionTypes:
        if isinstance(question, BinaryQuestion) and predictions and all(isinstance(p, (int, float)) for p in predictions):
            return aggregate_binary([float(p) for p in predictions], MIN_P, MAX_P, EXTREMIZE)  # type: ignore[arg-type]
        return await super()._aggregate_predictions(predictions, question)


def _parse_date(text: str) -> datetime:
    text = text.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def build_bot(publish: bool) -> AgentForecaster:
    llms: dict[str, Any] | None = None
    if os.getenv("OPENROUTER_API_KEY"):  # fallback path only
        has_asknews = bool(os.getenv("ASKNEWS_CLIENT_ID") and os.getenv("ASKNEWS_SECRET"))
        llms = {
            "default": GeneralLlm(model=os.getenv("FB_FALLBACK_FORECASTER", "openrouter/anthropic/claude-sonnet-5.5"), temperature=0.3, timeout=180, allowed_tries=2),
            "parser": GeneralLlm(model=os.getenv("FB_FALLBACK_PARSER", "openrouter/anthropic/claude-haiku-5.5"), temperature=0.0, timeout=60, allowed_tries=2),
            "summarizer": GeneralLlm(model=os.getenv("FB_FALLBACK_PARSER", "openrouter/anthropic/claude-haiku-5.5"), temperature=0.0, timeout=60, allowed_tries=2),
            "researcher": "asknews/news-summaries" if has_asknews else GeneralLlm(model=os.getenv("FB_FALLBACK_RESEARCHER", "openrouter/openai/gpt-6.1-terra:online"), temperature=0.1, timeout=180, allowed_tries=2),
        }
    return AgentForecaster(
        research_reports_per_question=1,
        predictions_per_research_report=RUNS_PER_QUESTION,
        use_research_summary_to_forecast=False,
        enable_summarize_research=False,
        publish_reports_to_metaculus=publish,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms=llms,
    )


def check_setup() -> None:
    problems = []
    if not os.getenv("METACULUS_TOKEN"):
        problems.append("METACULUS_TOKEN is not set.")
    if not agent_credentials_present() and not has_fallback_llm():
        problems.append("Set CLAUDE_CODE_OAUTH_TOKEN (preferred) or OPENROUTER_API_KEY.")
    if problems:
        raise SystemExit("Setup problems:\n  - " + "\n  - ".join(problems))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description="Forecasting bot")
    parser.add_argument("--mode", choices=["tournament", "test_questions"], default="tournament")
    parser.add_argument("--dry-run", action="store_true", help="Forecast but do not post to Metaculus")
    args = parser.parse_args()

    check_setup()
    publish = not args.dry_run
    print_startup_banner(args.mode, will_publish=publish)
    bot = build_bot(publish)
    client = MetaculusClient()

    reports: list[Any] = []
    if args.mode == "tournament":
        targets = current_tournaments(client.CURRENT_AI_COMPETITION_ID)
        print(f"Forecasting on: {targets}")
        for tournament_id in targets:
            reports += asyncio.run(bot.forecast_on_tournament(tournament_id, return_exceptions=True))
    else:
        bot.skip_previously_forecasted_questions = False
        reports = asyncio.run(bot.forecast_on_tournament("bot-testing-area", return_exceptions=True))

    bot.log_report_summary(reports)
    print_run_summary_banner(reports, will_publish=publish, tournament_url="https://www.metaculus.com/futureeval/")
