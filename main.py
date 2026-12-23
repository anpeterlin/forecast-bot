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

from forecaster import committed, prompts  # noqa: E402
from forecaster.agent import AgentConfig, AgentUnavailable, agent_credentials_present, run_agent  # noqa: E402
from forecaster.aggregation import aggregate_binary, clamp, clean_percentiles, normalize_options  # noqa: E402
from forecaster.season import current_tournaments, extra_tournaments, refresh_tournaments  # noqa: E402
from template_bot import FallTemplateBot2026  # noqa: E402

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

MIN_P = float(os.getenv("FB_MIN_PROB", "0.01"))
MAX_P = float(os.getenv("FB_MAX_PROB", "0.99"))
EXTREMIZE = float(os.getenv("FB_EXTREMIZE", "1.0"))
RUNS_PER_QUESTION = int(os.getenv("FB_RUNS_PER_QUESTION", "3"))
OPTION_FLOOR = float(os.getenv("FB_OPTION_FLOOR", "0.005"))
REFRESH_HOURS = float(os.getenv("FB_REFRESH_HOURS", "24"))
REFRESH_LIMIT = int(os.getenv("FB_REFRESH_LIMIT", "0") or 0)  # most questions to take on per refreshed tournament; 0 = all


def has_fallback_llm() -> bool:
    return any(os.getenv(k) for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"))


def backend() -> str:
    """'agent': this job calls a model itself. 'committed': it posts forecasts a research session wrote to the repo."""
    chosen = os.getenv("FB_BACKEND", "").strip().lower()
    if chosen in ("agent", "committed"):
        return chosen
    return "agent" if (agent_credentials_present() or has_fallback_llm()) else "committed"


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

    async def _pass(self, question: MetaculusQuestion, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        if backend() == "committed":
            try:
                return committed.next_pass(int(question.id_of_question or 0))
            except committed.NoCommittedForecast as e:
                raise AgentUnavailable(str(e)) from e
        return await run_agent(prompt, schema, self._agent_cfg)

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
            res = await self._pass(question, prompts.binary_prompt(question), prompts.BINARY_SCHEMA)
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
            res = await self._pass(question, prompts.multiple_choice_prompt(question), prompts.MULTIPLE_CHOICE_SCHEMA)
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
            res = await self._pass(question, prompts.numeric_prompt(question), prompts.NUMERIC_SCHEMA)
        except AgentUnavailable as e:
            return await self._fallback(question, e, super()._run_forecast_on_numeric)
        pairs = clean_percentiles((r.get("percentile"), r.get("value")) for r in res["output"].get("percentiles", []))
        prediction = NumericDistribution.from_question([Percentile(percentile=p, value=v) for p, v in pairs], question)
        headline = "This pass: " + ", ".join(f"p{round(p * 100)}={v:g}" for p, v in pairs)
        return ReasonedPrediction(prediction_value=prediction, reasoning=self._explain(headline, res["output"]))

    # ------------------------------------------------------------------ date
    async def _run_forecast_on_date(self, question: DateQuestion, research: str) -> ReasonedPrediction[NumericDistribution]:
        try:
            res = await self._pass(question, prompts.date_prompt(question), prompts.DATE_SCHEMA)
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


def describe(question: MetaculusQuestion) -> tuple[str, str, dict[str, Any]] | None:
    """Question type, research prompt and answer schema for one question."""
    if isinstance(question, BinaryQuestion):
        return "binary", prompts.binary_prompt(question), prompts.BINARY_SCHEMA
    if isinstance(question, MultipleChoiceQuestion):
        return "multiple_choice", prompts.multiple_choice_prompt(question), prompts.MULTIPLE_CHOICE_SCHEMA
    if isinstance(question, DateQuestion):
        return "date", prompts.date_prompt(question), prompts.DATE_SCHEMA
    if isinstance(question, NumericQuestion):
        return "numeric", prompts.numeric_prompt(question), prompts.NUMERIC_SCHEMA
    return None


def refresh_due(question: MetaculusQuestion, now: datetime, hours: float) -> datetime | None:
    """Time of this bot's standing forecast if it is old enough to refresh, otherwise None."""
    if not question.already_forecasted:
        return None
    try:
        last = question.timestamp_of_my_last_forecast
    except Exception:
        last = None
    if last is None:
        return None
    last = last if last.tzinfo else last.replace(tzinfo=timezone.utc)
    return last if (now - last).total_seconds() >= hours * 3600 else None


def forecast_ready(question_id: int, stale_since: datetime | None) -> bool:
    """A committed forecast exists and, for a refresh, was written after the standing forecast."""
    if not committed.has_forecast(question_id):
        return False
    if stale_since is None:
        return True
    made = committed.created_at(question_id)
    return made is not None and made > stale_since


def run_committed(
    bot: "AgentForecaster",
    client: MetaculusClient,
    tournaments: list[Any],
    test: bool,
    refresh_ids: list[Any] | None = None,
    optional_ids: list[Any] | None = None,
) -> list[Any]:
    """Post forecasts that a research session committed, then rewrite the queue of questions still waiting.

    Questions in `refresh_ids` tournaments come back into the queue once their standing forecast is
    REFRESH_HOURS old. The used-up forecast file is removed here, so a research session sees the
    question as waiting and writes a new file; that file is posted because it is newer than the
    standing forecast.
    """
    scope = "test" if test else "tournament"
    refresh = set(refresh_ids or [])
    optional = refresh | set(optional_ids or [])  # a tournament that fails to list is skipped, not fatal
    now = datetime.now(timezone.utc)
    open_questions: list[tuple[Any, MetaculusQuestion, datetime | None]] = []
    seen_ids: set[int] = set()
    for tournament_id in tournaments:
        try:
            found = client.get_all_open_questions_from_tournament(tournament_id)
        except Exception as e:
            if tournament_id not in optional:
                raise
            print(f"Could not list tournament {tournament_id}: {type(e).__name__}: {str(e)[:200]}")
            continue
        if tournament_id in refresh and REFRESH_LIMIT > 0:  # keep the ones already answered, then the soonest to close
            far = datetime.max.replace(tzinfo=timezone.utc)
            found = sorted(found, key=lambda q: (not q.already_forecasted, q.close_time or far, q.id_of_question or 0))[:REFRESH_LIMIT]
        for q in found:
            if q.id_of_question is None or int(q.id_of_question) in seen_ids:
                continue
            if test or not q.already_forecasted:
                stale_since = None
            elif tournament_id in refresh and (stale_since := refresh_due(q, now, REFRESH_HOURS)) is not None:
                pass
            else:
                continue
            seen_ids.add(int(q.id_of_question))
            open_questions.append((tournament_id, q, stale_since))
    if test:  # a few questions, one per type where possible
        limit = int(os.getenv("FB_TEST_QUEUE_LIMIT", "3"))
        seen: set[str] = set()
        open_questions.sort(key=lambda tq: (type(tq[1]).__name__ in seen or seen.add(type(tq[1]).__name__) or False, tq[1].id_of_question))
        with_forecast = [tq for tq in open_questions if committed.has_forecast(tq[1].id_of_question)]
        open_questions = (with_forecast + [tq for tq in open_questions if tq not in with_forecast])[: max(limit, len(with_forecast))]

    targets = [q for _, q, stale_since in open_questions if forecast_ready(int(q.id_of_question), stale_since)]  # type: ignore[arg-type]
    refreshes = retired = 0
    for _, q, stale_since in open_questions:
        if stale_since is None:
            continue
        refreshes += 1
        path = committed.forecast_path(int(q.id_of_question))  # type: ignore[arg-type]
        if path.exists() and not forecast_ready(int(q.id_of_question), stale_since):  # type: ignore[arg-type]
            path.unlink()  # the old forecast is used up; a research session writes the next one
            retired += 1
    print(
        f"Committed forecasts ready to post: {len(targets)} of {len(open_questions)} open questions "
        f"({refreshes} due a refresh, {retired} old forecast files removed)"
    )
    bot.skip_previously_forecasted_questions = False  # the list above is already filtered
    reports: list[Any] = asyncio.run(bot.forecast_questions(targets, return_exceptions=True)) if targets else []
    posted = {int(r.question.id_of_question) for r in reports if not isinstance(r, BaseException) and r.question.id_of_question}

    entries: dict[int, dict[str, Any]] = {}
    for tournament_id, q, stale_since in open_questions:
        qid = int(q.id_of_question)  # type: ignore[arg-type]
        described = describe(q)
        if described is None or (qid in posted and not test):
            continue
        kind, prompt, schema = described
        prompt = committed.strip_clock(prompt)
        label = getattr(q, "group_question_option", None)
        if label:
            prompt += f"\n\nThis question is one part of a group of related questions. This part: {label}."
        if stale_since is not None:
            prompt += (
                f"\n\nThis is an update. The bot last forecast this question at {stale_since.isoformat(timespec='minutes')}. "
                "Find the latest published value and what has changed since then before you forecast."
            )
        entries[qid] = {
            "question_id": qid,
            "post_id": q.id_of_post,
            "page_url": q.page_url,
            "tournament": str(tournament_id),
            "scope": scope,
            "type": kind,
            "title": q.question_text,
            "group_label": getattr(q, "group_question_option", None),
            "close_time": q.close_time.isoformat() if q.close_time else None,
            "passes_wanted": 1 if stale_since is not None else RUNS_PER_QUESTION,
            "refresh": stale_since is not None,
            "last_forecast_time": stale_since.isoformat() if stale_since is not None else None,
            "prompt": prompt,
            "schema": schema,
        }
    written, removed = committed.write_queue(entries, scope)
    print(f"Queue ({scope}): {len(entries)} waiting, {written} files written, {removed} removed")
    return reports


def check_setup() -> None:
    problems = []
    if not os.getenv("METACULUS_TOKEN"):
        problems.append("METACULUS_TOKEN is not set.")
    if backend() == "agent" and not agent_credentials_present() and not has_fallback_llm():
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
    use_committed = backend() == "committed"
    print(f"Forecast source: {'forecasts committed by a research session' if use_committed else 'model calls from this job'}")
    if args.mode == "tournament":
        targets = current_tournaments(client.CURRENT_AI_COMPETITION_ID)
        extras = [t for t in extra_tournaments() if t not in targets]
        targets = targets + extras
        kept_fresh = [t for t in refresh_tournaments() if t not in targets] if use_committed else []
        print(f"Forecasting on: {targets + kept_fresh}" + (f" (kept up to date: {kept_fresh})" if kept_fresh else ""))
        if use_committed:
            reports = run_committed(bot, client, targets + kept_fresh, test=False, refresh_ids=kept_fresh, optional_ids=extras)
        else:
            for tournament_id in targets:
                reports += asyncio.run(bot.forecast_on_tournament(tournament_id, return_exceptions=True))
    else:
        bot.skip_previously_forecasted_questions = False
        if use_committed:
            reports = run_committed(bot, client, ["bot-testing-area"], test=True)
        else:
            reports = asyncio.run(bot.forecast_on_tournament("bot-testing-area", return_exceptions=True))

    for r in reports:
        if isinstance(r, BaseException):
            print(f"Question failed: {type(r).__name__}: {str(r)[:300]}")
    bot.log_report_summary(reports, raise_errors=not use_committed)
    print_run_summary_banner(reports, will_publish=publish, tournament_url="https://www.metaculus.com/futureeval/")
