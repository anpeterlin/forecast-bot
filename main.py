"""Forecasting bot for the Metaculus FutureEval bot tournaments.

How it works, in one paragraph: every 20 minutes a scheduled job lists the open
tournament questions this bot has not answered yet. For each one it starts several
independent research-and-forecast passes with the Claude Code CLI in headless
mode (web search and page reading only). Each pass returns a structured forecast
and its reasoning. The passes are pooled (log-odds mean for yes/no questions,
averaged distributions for numeric ones), and the forecast plus the reasoning of
every pass is posted to Metaculus. No person sees or edits a forecast.

When the job has no model credential it posts forecasts that a separate research
session committed to forecasts/ instead (see forecaster/committed.py). In that mode,
when the passes of a question disagree widely, one more pass is asked to settle the
point they differ on, and the posted forecast is updated with that pass given half
the weight (see forecaster/second_look.py).

Last resort: if a question is close to closing and no research session has committed a forecast
for it, and the job has a Claude API key of its own, the job researches and forecasts the
question itself through the Claude API (see forecaster/api_pass.py) so that it is not missed.
What each such forecast may cost is worked out from the credit left in the cycle and from how
often the sessions have been failing (see forecaster/budget.py), so that a question is left
unanswered only when the credit itself is used up.

The job also keeps the bot's own record in status/ (see forecaster/record.py): every question
it has seen, whether it was answered or missed, and how the answers scored once resolved.

If the agent path is unavailable (no Claude credential, plan limit reached) and an
OpenRouter key is set, the bot falls back to the official Metaculus template
forecaster so questions are still covered.
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Sequence

import dotenv

from bot_helpers import print_run_summary_banner, print_startup_banner, silence_noisy_dependencies

silence_noisy_dependencies()

from forecasting_tools import (  # noqa: E402
    ApiFilter,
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

from forecaster import api_pass, budget, committed, prompts, record, second_look  # noqa: E402
from forecaster.agent import AgentConfig, AgentUnavailable, agent_credentials_present, run_agent  # noqa: E402
from forecaster.aggregation import (  # noqa: E402
    aggregate_binary,
    clamp,
    clean_percentiles,
    discrete_heights,
    mean_cdf,
    normalize_options,
    postable,
    within_reach,
)
from forecaster.season import current_tournaments, extra_tournaments, refresh_tournaments  # noqa: E402
from forecaster import season  # noqa: E402
from template_bot import FallTemplateBot2026  # noqa: E402

dotenv.load_dotenv()
logger = logging.getLogger(__name__)

# No yes/no forecast is posted outside 2% to 98%. Under a log score, saying 99% instead of 98% earns
# one point in a hundred when right and costs 69 when wrong, so it pays only if such calls are wrong
# less than once in 70. A pass is that sure only when it reads the outcome as already settled, and
# what goes wrong then is the reading (a window, a source, a definition), not the odds. Bot makers
# who placed in Summer 2026 report the same and clamp at 2%-98% or 3%-97% (Metaculus, "Strategy
# advice from AI forecasting bot makers", 15 Dec 2026). It was 1%-99% until 28 December 2026.
MIN_P = float(os.getenv("FB_MIN_PROB", "0.02"))
MAX_P = float(os.getenv("FB_MAX_PROB", "0.98"))
EXTREMIZE = float(os.getenv("FB_EXTREMIZE", "1.0"))
RUNS_PER_QUESTION = int(os.getenv("FB_RUNS_PER_QUESTION", "3"))
# MiniBench sends about 60 questions in a few days, each open about three hours, and there
# coverage decides the ranking before accuracy does. Two passes a question keeps the research
# sessions inside their time and usage, so fewer questions close unanswered.
MINIBENCH_RUNS = max(1, int(os.getenv("FB_MINIBENCH_RUNS", "1") or 1))
OPTION_FLOOR = float(os.getenv("FB_OPTION_FLOOR", "0.005"))
REFRESH_HOURS = float(os.getenv("FB_REFRESH_HOURS", "168"))  # the oldest a standing forecast may get, far from the close
# Market Pulse counts only the forecast standing when a question closes (its own page: "only your
# predictions standing at the close time of each question matter"). So a standing forecast is
# refreshed rarely while the close is far off (every FB_REFRESH_HOURS, as cover against an early
# resolution) and once inside each of these windows before the close, in hours. The last window is
# what gets scored: it leaves the research sessions a few tries to land a fresh forecast.
REFRESH_CHECKPOINTS = sorted((float(x) for x in os.getenv("FB_REFRESH_CHECKPOINTS", "72,24,5").split(",") if x.strip()), reverse=True)
EXTRA_RUNS = max(1, int(os.getenv("FB_EXTRA_RUNS", "2") or 2))  # passes per question of a one-off contest such as ACX
REFRESH_LIMIT = int(os.getenv("FB_REFRESH_LIMIT", "0") or 0)  # most questions to take on per refreshed tournament; 0 = all
# A one-off contest such as the ACX yearly contest opens dozens of questions at once, all open for
# weeks. Only this many of its unanswered questions wait in the queue at a time, so the research
# sessions still give every question its full set of passes and the three-hour tournament
# questions are never crowded out. 0 = no limit.
EXTRA_QUEUE_LIMIT = int(os.getenv("FB_EXTRA_QUEUE_LIMIT", "3") or 0)
SECOND_LOOK = os.getenv("FB_SECOND_LOOK", "true").strip().lower() != "false"  # one more pass when the passes disagree
# A second look is asked for only if the question stays open this long: the wait for the next
# hourly research session, the research itself, and the posting run.
SECOND_LOOK_MIN_MINUTES = float(os.getenv("FB_SECOND_LOOK_MIN_MINUTES", "70") or 70)
# Share of the posted forecast that a second look gets; the passes it reconciles keep the rest.
# Half is the cautious setting while there are no resolved questions to judge second looks by.
SECOND_LOOK_WEIGHT = max(0.0, min(1.0, float(os.getenv("FB_SECOND_LOOK_WEIGHT", "0.5") or 0.5)))
# The model that writes the committed forecasts. It is named in every posted comment, which the
# tournament requires to describe the bot truthfully.
COMMITTED_MODEL = os.getenv("FB_COMMITTED_MODEL", "claude-fable-5-2").strip() or "claude-fable-5-2"
SCORE_HOURS = float(os.getenv("FB_SCORE_HOURS", "6") or 6)  # how often resolved questions are looked up and scored
# Last-resort forecasts. A question is taken on when this many minutes or fewer remain and no
# research session has answered it. 55 leaves both hourly sessions their chance first. When the
# sessions look to be down (forecaster/budget.py: sessions_down) nothing is gained by waiting for
# them, so the window opens at RESCUE_OUTAGE_AT_MINUTES instead: the job then gets four runs at a
# question, not two, and a late or skipped run of the schedule no longer costs the question.
# Below RESCUE_MIN_MINUTES there is no time left to research and post.
RESCUE = os.getenv("FB_RESCUE", "true").strip().lower() != "false"
RESCUE_AT_MINUTES = float(os.getenv("FB_RESCUE_AT_MINUTES", "55") or 55)
RESCUE_OUTAGE_AT_MINUTES = max(RESCUE_AT_MINUTES, float(os.getenv("FB_RESCUE_OUTAGE_AT_MINUTES", "80") or 80))
RESCUE_MIN_MINUTES = float(os.getenv("FB_RESCUE_MIN_MINUTES", "8") or 8)
RESCUE_RUNS = max(1, int(os.getenv("FB_RESCUE_RUNS", "2") or 2))  # passes when a caller does not say (the check workflow)
RESCUE_MAX_PER_RUN = max(1, int(os.getenv("FB_RESCUE_MAX_PER_RUN", "8") or 8))
RESCUE_CONCURRENCY = max(1, int(os.getenv("FB_RESCUE_CONCURRENCY", "4") or 4))  # last resorts researched side by side
RESCUE_MAX_ATTEMPTS = max(1, int(os.getenv("FB_RESCUE_MAX_ATTEMPTS", "2") or 2))  # failed tries on one question before it is left
# What a last-resort forecast may cost is set by forecaster/budget.py from the credit left in the
# cycle. This daily figure is only a stop against a fault that keeps spending: the busiest day on
# record (28 December 2026, 29 questions needing a last resort) comes to about $13 to $23 at the
# estimated cost of a lean and of a full pass.
RESCUE_DAILY_USD = float(os.getenv("FB_RESCUE_DAILY_USD", "45") or 45)
# Between seasons no season question will need the credit, and what is not used by the 25th expires.
# Once none has appeared for FB_SEASON_QUIET_HOURS in a cycle, the season stops counting in the credit plan
# and every MiniBench question gets extra passes, down to what is held for last resorts: enough to answer
# every question still expected this cycle by last resort, and at most FB_API_QUIET_HOLD_USD.
SEASON_QUIET_HOURS = float(os.getenv("FB_SEASON_QUIET_HOURS", "72") or 72)
QUIET_HOLD_USD = float(os.getenv("FB_API_QUIET_HOLD_USD", "30") or 30)
# The Claude plan's included API credit renews each cycle and what is unused is lost, so the job
# spends it on purpose: besides last-resort forecasts it adds passes of its own to forecasts the
# research sessions wrote, paced so the whole credit is used by the end of the cycle
# (forecaster/record.py: FB_API_MONTHLY_USD, FB_API_CYCLE_DAY). What the fallback is expected to need
# for the rest of the cycle is held back first (forecaster/budget.py: rescue_reserve), and never less
# than FB_API_RESERVE_USD until the last two days.
EXTRA_API = os.getenv("FB_API_EXTRA", "true").lower() != "false"
API_RESERVE_USD = float(os.getenv("FB_API_RESERVE_USD", "10") or 10)
EXTRA_MAX_PER_RUN = max(1, int(os.getenv("FB_API_EXTRA_MAX_PER_RUN", "4") or 4))      # passes started in one job run
EXTRA_MIN_MINUTES = float(os.getenv("FB_API_EXTRA_MIN_MINUTES", "40") or 40)        # leave questions closing sooner alone
EXTRA_RUN_SECONDS = float(os.getenv("FB_API_EXTRA_RUN_SECONDS", "480") or 480)      # stop starting passes after this long
EXTRA_PASS_SECONDS = float(os.getenv("FB_API_EXTRA_PASS_SECONDS", "300") or 300)    # one pass may take this long
EXTRA_FINAL_HOURS = float(os.getenv("FB_API_EXTRA_FINAL_HOURS", "6") or 6)          # a refresh this close to the close is the scored one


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

    def __init__(
        self, *args: Any, agent_config: AgentConfig | None = None, api_config: api_pass.ApiConfig | None = None, **kwargs: Any
    ) -> None:
        self._api_cfg = api_config  # set before the framework's own __init__, which already asks for make_llm_dict()
        super().__init__(*args, **kwargs)
        self._agent_cfg = agent_config or AgentConfig()
        self.api_results: dict[int, list[dict[str, Any]]] = {}  # question id -> the passes this job ran itself through the Claude API
        self.api_spent_usd = 0.0  # including passes that failed
        self.api_unavailable: str | None = None  # why the API could not be used at all, if that happened
        self._fallback_research_cache: dict[str, str] = {}
        self._fallback_lock = asyncio.Lock()
        self.second_look_pools: dict[int, list[dict[str, Any]]] = {}  # question id -> the earlier passes its second look is pooled with

    def make_llm_dict(self) -> dict[str, Any]:
        """What goes on the "LLMs" line of every posted comment.

        The framework's own version lists the template's default models, which this bot does not
        use. The comment has to describe the bot as it is.
        """
        api_cfg = getattr(self, "_api_cfg", None)
        if api_cfg is not None:
            return {
                "forecaster": api_cfg.model,
                "method": "last-resort passes run by the posting job through the Claude API, each with its own web search and "
                "page reading, because no research session answered this question in time; pooled by this job",
            }
        if backend() == "committed":
            return {
                "forecaster": COMMITTED_MODEL,
                "method": "independent passes, each with its own web research, written by scheduled Claude sessions; on some questions the "
                "posting job adds passes of its own through the Claude API, each with its own web search; all pooled by this job",
            }
        if agent_credentials_present():
            cfg = getattr(self, "_agent_cfg", None) or AgentConfig()  # the framework asks before __init__ has finished
            return {
                "forecaster": f"Claude Code CLI, model {cfg.model} (then {cfg.fallback_model} if unavailable)",
                "method": "independent passes, each with its own web research, pooled by this job",
            }
        return super().make_llm_dict()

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
        if self._api_cfg is not None:
            try:
                result = await asyncio.to_thread(api_pass.run_pass, prompt, schema, self._api_cfg)
            except api_pass.ApiPassError as e:
                self.api_spent_usd += e.spent_usd
                if isinstance(e, api_pass.ApiUnavailable):
                    self.api_unavailable = str(e)
                raise
            self.api_spent_usd += float(result.get("cost_usd") or 0.0)
            self.api_results.setdefault(int(question.id_of_question or 0), []).append(result)
            return result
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

    def _earlier_predictions(self, question: MetaculusQuestion) -> list[PredictionTypes]:
        """The earlier passes a second look on this question is pooled with, as predictions; empty for any other forecast."""
        found = self.second_look_pools.get(int(question.id_of_question or 0))
        usable: list[PredictionTypes] = []
        for output in found if isinstance(found, list) else []:
            try:
                usable.append(to_prediction(output, question))
            except Exception:  # an earlier pass that cannot be read is left out
                continue
        return usable

    def _reasoning(self, question: MetaculusQuestion, headline: str, out: dict[str, Any]) -> str:
        text = self._explain(headline, out)
        earlier = len(self._earlier_predictions(question))
        if earlier:
            text += (
                f"\n\nThis pass is a second look. The {earlier} earlier {'passes' if earlier > 1 else 'pass'} disagreed, and it was asked "
                f"to settle the point they differ on. The posted forecast gives it {SECOND_LOOK_WEIGHT:.0%} of the weight and the earlier "
                f"{'passes' if earlier > 1 else 'pass'} the rest."
            )
        return text

    # ------------------------------------------------------------------ binary
    async def _run_forecast_on_binary(self, question: BinaryQuestion, research: str) -> ReasonedPrediction[float]:
        try:
            res = await self._pass(question, prompts.binary_prompt(question), prompts.BINARY_SCHEMA)
        except AgentUnavailable as e:
            return await self._fallback(question, e, super()._run_forecast_on_binary)
        p = read_binary(res["output"])
        logger.info(f"Agent pass for {question.page_url}: {p:.3f}")
        return ReasonedPrediction(prediction_value=p, reasoning=self._reasoning(question, f"This pass: {p:.1%} Yes", res["output"]))

    # ------------------------------------------------------------------ multiple choice
    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        try:
            res = await self._pass(question, prompts.multiple_choice_prompt(question), prompts.MULTIPLE_CHOICE_SCHEMA)
        except AgentUnavailable as e:
            return await self._fallback(question, e, super()._run_forecast_on_multiple_choice)
        probs = read_options(res["output"], question)
        headline = "This pass: " + ", ".join(f"{o} {probs[o]:.0%}" for o in question.options)
        return ReasonedPrediction(prediction_value=option_list(probs, question), reasoning=self._reasoning(question, headline, res["output"]))

    # ------------------------------------------------------------------ numeric
    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        listed = prompts.listed_outcomes(question)
        prompt, schema = (
            (prompts.discrete_prompt(question), prompts.DISCRETE_SCHEMA) if listed else (prompts.numeric_prompt(question), prompts.NUMERIC_SCHEMA)
        )
        try:
            res = await self._pass(question, prompt, schema)
        except AgentUnavailable as e:
            return await self._fallback(question, e, super()._run_forecast_on_numeric)
        if gives_outcomes(res["output"]):
            shares = outcome_shares(res["output"], question)
            keep = set(sorted((row for row in shares if row[1] >= 0.005), key=lambda row: -row[1])[:10])  # the outcomes that carry the forecast
            headline = "This pass: " + ", ".join(f"{label} {share:.0%}" for label, share in shares if (label, share) in keep)
            return ReasonedPrediction(
                prediction_value=distribution_from_outcomes(res["output"], question), reasoning=self._reasoning(question, headline, res["output"])
            )
        pairs = read_percentiles(res["output"], question)
        headline = "This pass: " + ", ".join(f"p{round(p * 100)}={v:g}" for p, v in pairs)
        return ReasonedPrediction(prediction_value=distribution(pairs, question), reasoning=self._reasoning(question, headline, res["output"]))

    # ------------------------------------------------------------------ date
    async def _run_forecast_on_date(self, question: DateQuestion, research: str) -> ReasonedPrediction[NumericDistribution]:
        try:
            res = await self._pass(question, prompts.date_prompt(question), prompts.DATE_SCHEMA)
        except AgentUnavailable as e:
            return await self._fallback(question, e, super()._run_forecast_on_date)
        pairs = read_percentiles(res["output"], question)
        headline = "This pass: " + ", ".join(
            f"p{round(p * 100)}={datetime.fromtimestamp(v, timezone.utc).date().isoformat()}" for p, v in pairs
        )
        return ReasonedPrediction(prediction_value=distribution(pairs, question), reasoning=self._reasoning(question, headline, res["output"]))

    # ------------------------------------------------------------------ pooling
    async def _pool(self, predictions: list[PredictionTypes], question: MetaculusQuestion) -> PredictionTypes:
        if isinstance(question, BinaryQuestion) and predictions and all(isinstance(p, (int, float)) for p in predictions):
            return aggregate_binary([float(p) for p in predictions], MIN_P, MAX_P, EXTREMIZE)  # type: ignore[arg-type]
        if (
            isinstance(question, (NumericQuestion, DateQuestion))
            and predictions
            and all(isinstance(p, NumericDistribution) for p in predictions)
        ):
            try:
                return pool_distributions(predictions, question)  # type: ignore[arg-type]
            except ValueError as e:  # keep the question: the framework's own pooling is the fallback
                logger.warning(f"Could not average the distributions for {question.page_url} ({e}); using the median instead.")
        return await super()._aggregate_predictions(predictions, question)

    async def _aggregate_predictions(self, predictions: list[PredictionTypes], question: MetaculusQuestion) -> PredictionTypes:
        earlier = self._earlier_predictions(question)
        if not earlier:
            return await self._pool(predictions, question)
        # A second look: pool it with the passes it was asked to reconcile, so that one pass cannot
        # overturn three on its own. All passes go into one weighted pool. If that fails the error
        # is raised, nothing is posted, and the forecast pooled from the earlier passes stands.
        weights = [SECOND_LOOK_WEIGHT / len(predictions)] * len(predictions)
        weights += [(1.0 - SECOND_LOOK_WEIGHT) / len(earlier)] * len(earlier)
        return weighted_pool(list(predictions) + earlier, weights, question)


def read_binary(output: dict[str, Any]) -> float:
    return clamp(float(output["probability_yes_percent"]) / 100.0, MIN_P, MAX_P)


def read_options(output: dict[str, Any], question: MultipleChoiceQuestion) -> dict[str, float]:
    raw = {str(o.get("option")): float(o.get("probability_percent") or 0.0) for o in output.get("options", [])}
    return normalize_options(raw, list(question.options), floor=OPTION_FLOOR)


def option_list(probs: dict[str, float], question: MultipleChoiceQuestion) -> PredictedOptionList:
    return PredictedOptionList(predicted_options=[PredictedOption(option_name=o, probability=probs[o]) for o in question.options])


def read_percentiles(output: dict[str, Any], question: NumericQuestion | DateQuestion) -> list[tuple[float, float]]:
    """A pass's (fraction, value) pairs, cleaned and kept within reach of the question's range; dates become timestamps."""
    if isinstance(question, DateQuestion):
        rows = []
        for r in output.get("percentiles", []):
            try:
                rows.append((r.get("percentile"), _parse_date(str(r.get("date"))).timestamp()))
            except ValueError:
                continue
        lower, upper = question.lower_bound.timestamp(), question.upper_bound.timestamp()
    else:
        rows = [(r.get("percentile"), r.get("value")) for r in output.get("percentiles", [])]
        lower, upper = question.lower_bound, question.upper_bound
    return within_reach(clean_percentiles(rows), lower, upper)


def distribution(pairs: list[tuple[float, float]], question: NumericQuestion | DateQuestion) -> NumericDistribution:
    return NumericDistribution.from_question([Percentile(percentile=p, value=v) for p, v in pairs], question)


def gives_outcomes(output: dict[str, Any]) -> bool:
    """True if a pass answered with a probability per outcome rather than with percentiles."""
    return bool(output.get("outcomes")) and not output.get("percentiles")


def _raw_outcome_heights(output: dict[str, Any], question: NumericQuestion) -> list[float]:
    grid = prompts.outcome_values(question)
    if not grid:
        raise ValueError("a probability per outcome was given for a question that has no list of outcomes")
    rows = [(r.get("value"), r.get("probability_percent")) for r in (output.get("outcomes") or []) if isinstance(r, dict)]
    return discrete_heights(
        rows,
        grid,
        below=output.get("below_range_percent") or 0.0,
        above=output.get("above_range_percent") or 0.0,
        open_lower=bool(question.open_lower_bound),
        open_upper=bool(question.open_upper_bound),
    )


def outcome_shares(output: dict[str, Any], question: NumericQuestion) -> list[tuple[str, float]]:
    """(label, share) for each outcome and for the open ends, in order, as the pass gave them."""
    heights = _raw_outcome_heights(output, question)
    grid = prompts.outcome_values(question) or []
    rows = [(f"{v:g}", b - a) for v, a, b in zip(grid, heights, heights[1:])]
    if question.open_lower_bound:
        rows.insert(0, (f"below {grid[0]:g}", heights[0]))
    if question.open_upper_bound:
        rows.append((f"above {grid[-1]:g}", 1.0 - heights[-1]))
    return rows


def with_minimums(heights: Sequence[float], question: NumericQuestion | DateQuestion) -> list[float]:
    """Apply the tournament's minimum probability per outcome and beyond open bounds, using the framework's own routine."""
    shell = NumericDistribution.model_construct(
        open_lower_bound=bool(question.open_lower_bound), open_upper_bound=bool(question.open_upper_bound)
    )
    return [float(h) for h in shell._standardize_cdf([float(h) for h in heights])]


def from_heights(heights: Sequence[float], points: Sequence[float], question: NumericQuestion | DateQuestion) -> NumericDistribution:
    """A distribution posted exactly as these cumulative probabilities, which must already meet Metaculus's rules."""
    problem = postable(heights, bool(question.open_lower_bound), bool(question.open_upper_bound))
    if problem:
        raise ValueError(f"these cumulative probabilities cannot be posted as they are: {problem}")
    return NumericDistribution.from_question(
        [Percentile(percentile=min(1.0, max(0.0, float(h))), value=float(v)) for v, h in zip(points, heights)], question, standardize_cdf=False
    )


def distribution_from_outcomes(output: dict[str, Any], question: NumericQuestion) -> NumericDistribution:
    """A pass's probability per outcome as the distribution to post."""
    heights = with_minimums(_raw_outcome_heights(output, question), question)
    count = len(heights) - 1
    lower, upper = float(question.lower_bound), float(question.upper_bound)
    edges = [lower + (upper - lower) * i / count for i in range(count + 1)]
    return from_heights(heights, edges, question)


def to_prediction(output: dict[str, Any], question: MetaculusQuestion) -> PredictionTypes:
    """One pass's answer as the value the framework posts for this type of question."""
    if isinstance(question, BinaryQuestion):
        return read_binary(output)
    if isinstance(question, MultipleChoiceQuestion):
        return option_list(read_options(output, question), question)
    if isinstance(question, NumericQuestion) and gives_outcomes(output):
        return distribution_from_outcomes(output, question)
    if isinstance(question, (NumericQuestion, DateQuestion)):
        return distribution(read_percentiles(output, question), question)
    raise ValueError(f"unsupported question type {type(question).__name__}")


def pool_distributions(
    predictions: list[NumericDistribution],
    question: NumericQuestion | DateQuestion,
    weights: list[float] | None = None,
) -> NumericDistribution:
    """Average the passes' distributions point by point (a mixture of the passes, equal parts by default).

    The framework's default is a pointwise median, which follows the middle pass and drops the
    probability the other passes put elsewhere.
    """
    curves = [p.get_cdf() for p in predictions]
    points = [pt.value for pt in curves[0]]
    if any([pt.value for pt in curve] != points for curve in curves[1:]):
        raise ValueError("the distributions are not on the same points")
    heights = mean_cdf([[pt.percentile for pt in curve] for curve in curves], weights)
    try:
        # Each pass already carries the tournament's minimum probability everywhere, so their
        # average does too. Posting it as it is avoids adding that minimum a second time, which
        # would move about 1% more of the forecast away from where the passes put it.
        return from_heights(heights, points, question)
    except ValueError as e:
        logger.info(f"Pooled distribution for {question.page_url} goes through the framework's adjustment ({str(e)[:160]})")
    return NumericDistribution.from_question(
        [Percentile(percentile=h, value=v) for v, h in zip(points, heights)], question
    )


def weighted_pool(predictions: list[PredictionTypes], weights: list[float], question: MetaculusQuestion) -> PredictionTypes:
    """Pool predictions of one kind with unequal weights: log-odds for yes/no, plain averages for the rest."""
    if all(isinstance(p, (int, float)) for p in predictions):
        return aggregate_binary([float(p) for p in predictions], MIN_P, MAX_P, EXTREMIZE, weights)  # type: ignore[arg-type]
    if all(isinstance(p, PredictedOptionList) for p in predictions):
        total = float(sum(weights))
        names = [o.option_name for o in predictions[0].predicted_options]  # type: ignore[union-attr]
        tables = [{o.option_name: o.probability for o in p.predicted_options} for p in predictions]  # type: ignore[union-attr]
        return PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name=name, probability=sum(w * t[name] for w, t in zip(weights, tables)) / total)
                for name in names
            ]
        )
    if all(isinstance(p, NumericDistribution) for p in predictions):
        return pool_distributions(predictions, question, weights)  # type: ignore[arg-type]
    raise ValueError("the predictions are not all of one kind")


def _parse_date(text: str) -> datetime:
    text = text.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(text)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def build_bot(publish: bool, api_config: api_pass.ApiConfig | None = None) -> AgentForecaster:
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
        api_config=api_config,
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
        if prompts.listed_outcomes(question):  # a short list of outcomes: one probability each
            return "discrete", prompts.discrete_prompt(question), prompts.DISCRETE_SCHEMA
        return "numeric", prompts.numeric_prompt(question), prompts.NUMERIC_SCHEMA
    return None


def passes_wanted(tournament_id: Any, one_off: bool = False) -> int:
    """How many independent passes a research session is asked for on a question of this tournament.

    Fewer where the prize is small and thinly spread: MiniBench paid 14 of 653 bots ($51 to $116) in
    the round of 30 Nov 2026, and ACX 2025 paid 146 of 2,988 entrants at most $125 each.
    """
    if str(tournament_id).lower() == "minibench":
        return min(RUNS_PER_QUESTION, MINIBENCH_RUNS)
    return min(RUNS_PER_QUESTION, EXTRA_RUNS) if one_off else RUNS_PER_QUESTION


def answer_range(question: MetaculusQuestion) -> dict[str, Any] | None:
    """The range a numeric or date question accepts, for tools/check_forecast.py; None for other types."""
    if not isinstance(question, (NumericQuestion, DateQuestion)):
        return None
    lower, upper = question.lower_bound, question.upper_bound
    if isinstance(question, DateQuestion):
        lower, upper = lower.isoformat(), upper.isoformat()
    zero_point = getattr(question, "zero_point", None)
    return {
        "lower": lower,
        "upper": upper,
        "open_lower": bool(question.open_lower_bound),
        "open_upper": bool(question.open_upper_bound),
        "zero_point": zero_point if isinstance(zero_point, (int, float)) else None,
        "outcomes": prompts.listed_outcomes(question),  # the allowed values when the answer is a probability per outcome
    }


def minutes_left(question: MetaculusQuestion, now: datetime) -> float | None:
    """Minutes until the question closes to forecasts, or None if it has no close time."""
    close = question.close_time
    if close is None:
        return None
    close = close if close.tzinfo else close.replace(tzinfo=timezone.utc)
    return (close - now).total_seconds() / 60.0


async def post_committed(bot: Any, targets: list[MetaculusQuestion]) -> list[Any]:
    """Post each question with as many predictions as its forecast file has passes.

    A file with one pass (a refresh or a second look) then posts that pass once, and a file
    with two passes weighs them equally, instead of repeating passes to make up three.
    """
    groups: dict[int, list[MetaculusQuestion]] = {}
    for q in targets:
        groups.setdefault(max(1, committed.pass_count(q.id_of_question)), []).append(q)
    reports: list[Any] = []
    for count in sorted(groups):
        bot.predictions_per_research_report = count
        reports += await bot.forecast_questions(groups[count], return_exceptions=True)
    return reports


def refresh_due(question: MetaculusQuestion, now: datetime, hours: float) -> datetime | None:
    """Time of this bot's standing forecast if it should be refreshed now, otherwise None.

    Due when the forecast is `hours` old, or when the question has come inside one of the
    REFRESH_CHECKPOINTS windows before its close and the forecast was made before that window began.
    """
    if not question.already_forecasted:
        return None
    try:
        last = question.timestamp_of_my_last_forecast
    except Exception:
        last = None
    if last is None:
        return None
    last = last if last.tzinfo else last.replace(tzinfo=timezone.utc)
    if (now - last).total_seconds() >= hours * 3600:
        return last
    close = getattr(question, "close_time", None)
    if close is not None:
        close = close if close.tzinfo else close.replace(tzinfo=timezone.utc)
        left = (close - now).total_seconds() / 3600
        if left > 0 and any(left <= window and last < close - timedelta(hours=window) for window in REFRESH_CHECKPOINTS):
            return last
    return None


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

    A question whose passes disagree widely takes the same route once, straight after its pooled
    forecast is posted: it is queued for a second look (see forecaster/second_look.py).
    """
    scope = "test" if test else "tournament"
    refresh = set(refresh_ids or [])
    one_off = set(optional_ids or [])  # contests forecast once, a few questions at a time
    optional = refresh | one_off  # a tournament that fails to list is skipped, not fatal
    now = datetime.now(timezone.utc)
    second_looks = {} if test else committed.queued_second_looks(scope)  # question id -> its queue entry, still waiting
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
        far = datetime.max.replace(tzinfo=timezone.utc)
        if tournament_id in refresh and REFRESH_LIMIT > 0:  # keep the ones already answered, then the soonest to close
            found = sorted(found, key=lambda q: (not q.already_forecasted, q.close_time or far, q.id_of_question or 0))[:REFRESH_LIMIT]
        if tournament_id in one_off and EXTRA_QUEUE_LIMIT > 0 and not test:  # a few at a time, soonest to close first
            unanswered = sorted((q for q in found if not q.already_forecasted), key=lambda q: (q.close_time or far, q.id_of_question or 0))
            ready = [q for q in unanswered if q.id_of_question is not None and committed.has_forecast(int(q.id_of_question))]
            waiting_ones = [q for q in unanswered if q not in ready][:EXTRA_QUEUE_LIMIT]
            found = [q for q in found if q.already_forecasted] + ready + waiting_ones
        for q in found:
            if q.id_of_question is None or int(q.id_of_question) in seen_ids:
                continue
            qid = int(q.id_of_question)
            waiting = second_looks.get(qid)
            if test or (not q.already_forecasted and waiting is None):
                stale_since = None  # a first forecast
            elif tournament_id in refresh and (stale_since := refresh_due(q, now, REFRESH_HOURS)) is not None:
                second_looks.pop(qid, None)  # a refresh that has fallen due replaces an unanswered second look
            elif waiting is not None:
                # The entry decides, not Metaculus's "already forecast" flag: the entry holds the only
                # copy of the earlier passes, so one odd listing must not reset it.
                stale_since = committed.parse_time(waiting.get("last_forecast_time"))
                if second_look_posted(q, stale_since):
                    del second_looks[qid]  # posted by a run whose queue update never reached main
                    continue
            else:
                continue
            seen_ids.add(qid)
            open_questions.append((tournament_id, q, stale_since))
    if test:  # a few questions, one per type where possible
        limit = int(os.getenv("FB_TEST_QUEUE_LIMIT", "3"))
        seen: set[str] = set()
        open_questions.sort(key=lambda tq: (type(tq[1]).__name__ in seen or seen.add(type(tq[1]).__name__) or False, tq[1].id_of_question))
        with_forecast = [tq for tq in open_questions if committed.has_forecast(tq[1].id_of_question)]
        open_questions = (with_forecast + [tq for tq in open_questions if tq not in with_forecast])[: max(limit, len(with_forecast))]

    targets = [q for _, q, stale_since in open_questions if forecast_ready(int(q.id_of_question), stale_since)]  # type: ignore[arg-type]
    updates = retired = 0
    for _, q, stale_since in open_questions:
        if stale_since is None:
            continue
        updates += 1
        path = committed.forecast_path(int(q.id_of_question))  # type: ignore[arg-type]
        if path.exists() and not forecast_ready(int(q.id_of_question), stale_since):  # type: ignore[arg-type]
            path.unlink()  # the old forecast is used up; a research session writes the next one
            retired += 1
    print(
        f"Committed forecasts ready to post: {len(targets)} of {len(open_questions)} open questions "
        f"({updates} due a refresh or second look, {retired} old forecast files removed)"
    )
    bot.skip_previously_forecasted_questions = False  # the list above is already filtered
    bot.required_successful_predictions = 0.0  # a file is not rewritten, so post whichever of its passes can be used
    bot.second_look_pools = {qid: entry.get("earlier_passes") for qid, entry in second_looks.items()}
    if not test and bool(getattr(bot, "publish_reports_to_metaculus", True)):
        try:  # an extra pass that fails must never cost a forecast that is ready to post
            run_extra_passes(open_questions, targets, refresh, one_off, now)
        except Exception as e:
            print(f"::warning title=Extra passes failed::{type(e).__name__}: {str(e)[:200]}")
    reports: list[Any] = asyncio.run(post_committed(bot, targets)) if targets else []
    posted = {int(r.question.id_of_question) for r in reports if not isinstance(r, BaseException) and r.question.id_of_question}
    for q in targets:
        if int(q.id_of_question) not in posted:  # type: ignore[arg-type]
            # shown on the run's summary page; the file stays, so the next run tries again
            print(f"::warning title=Forecast not posted::Question {q.id_of_question} ({q.page_url}): its forecast file could not be posted in this run.")
    rescued: dict[int, dict[str, Any]] = {}
    if not test and bool(getattr(bot, "publish_reports_to_metaculus", True)):
        try:  # a failed last resort must never cost the queue or the record
            rescued = run_rescues(open_questions, posted, refresh, now, one_off)
        except Exception as e:
            print(f"::warning title=Last-resort forecast failed::{type(e).__name__}: {str(e)[:200]}")
        posted |= set(rescued)
        try:  # the record must never cost a forecast or the queue
            record_run(open_questions, posted, set(bot.second_look_pools), now, rescued)
        except Exception as e:
            print(f"::warning title=Record not updated::{type(e).__name__}: {str(e)[:200]}")

    publishing = bool(getattr(bot, "publish_reports_to_metaculus", True))
    entries: dict[int, dict[str, Any]] = {}
    asked = 0
    for tournament_id, q, stale_since in open_questions:
        qid = int(q.id_of_question)  # type: ignore[arg-type]
        described = describe(q)
        if described is None:
            continue
        kind, prompt, schema = described
        prompt = committed.strip_clock(prompt)
        label = getattr(q, "group_question_option", None)
        if label:
            prompt += f"\n\nThis question is one part of a group of related questions. This part: {label}."
        entry = {
            "question_id": qid,
            "post_id": q.id_of_post,
            "page_url": q.page_url,
            "tournament": str(tournament_id),
            "scope": scope,
            "type": kind,
            "title": q.question_text,
            "group_label": label,
            "open_time": q.open_time.isoformat() if q.open_time else None,
            "close_time": q.close_time.isoformat() if q.close_time else None,
            "range": answer_range(q),
            "passes_wanted": passes_wanted(tournament_id, one_off=tournament_id in one_off),
            "refresh": False,
            "second_look": False,
            "earlier_passes": None,
            "last_forecast_time": None,
            "prompt": prompt,
            "schema": schema,
        }
        if qid in posted and not test:
            if second_looks.pop(qid, None) is not None or not (SECOND_LOOK and publishing):
                continue  # done: this was the second look, or second looks are off
            try:
                wanted = second_look_request(q, kind, now)
            except Exception as e:  # never lose the queue over an optional step
                print(f"Second look skipped for question {qid}: {type(e).__name__}: {str(e)[:200]}")
                wanted = None
            if wanted is None:
                continue
            note, passes = wanted
            entry.update(
                passes_wanted=1,
                refresh=True,
                second_look=True,
                earlier_passes=passes,  # the second look is pooled with these when it is posted
                last_forecast_time=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                prompt=prompt + "\n\n" + note,
            )
            entries[qid] = entry
            committed.set_aside(qid)  # used up; the second look arrives as a new file
            asked += 1
            continue
        if qid in second_looks:
            entries[qid] = second_looks[qid]  # still waiting: leave the entry exactly as it was written
            continue
        if stale_since is not None:
            entry.update(
                passes_wanted=1,
                refresh=True,
                last_forecast_time=stale_since.isoformat(),
                prompt=prompt
                + f"\n\nThis is an update. The bot last forecast this question at {stale_since.isoformat(timespec='minutes')}. "
                "Find the latest published value and what has changed since then before you forecast.",
            )
        entries[qid] = entry
    for qid, waiting in second_looks.items():
        # A second look whose question was not listed in this run (its tournament failed to list, or
        # the refresh limit left it out). The entry cannot be rebuilt, so it is kept until the
        # question's own close time.
        closes = committed.parse_time(waiting.get("close_time"))
        if qid not in seen_ids and closes is not None and closes > now:
            entries[qid] = waiting
    written, removed = committed.write_queue(entries, scope)
    print(f"Queue ({scope}): {len(entries)} waiting ({asked} newly sent for a second look), {written} files written, {removed} removed")
    return reports


def second_look_posted(question: MetaculusQuestion, asked_at: datetime | None) -> bool:
    """True if the second look committed for this question is already the standing forecast on Metaculus.

    That is the case when a run posted it but its queue update did not reach main, or when a run
    works from an older copy of the repository. Posting again would only repeat the comment.
    """
    made = committed.created_at(question.id_of_question)
    if made is None or asked_at is None or made <= asked_at or not committed.has_forecast(question.id_of_question):
        return False
    try:
        last = question.timestamp_of_my_last_forecast
    except Exception:
        return False
    if last is None:
        return False
    last = last if last.tzinfo else last.replace(tzinfo=timezone.utc)
    return last > made


def second_look_request(question: MetaculusQuestion, kind: str, now: datetime) -> tuple[str, list[dict[str, Any]]] | None:
    """For a just-posted question that should get a second look: the text to add to its prompt and the passes that disagreed. Otherwise None."""
    left = minutes_left(question, now)
    if left is not None and left < SECOND_LOOK_MIN_MINUTES:
        return None  # too little time for another research session; the pooled forecast stands
    qid = int(question.id_of_question)  # type: ignore[arg-type]
    try:
        passes = committed.load_passes(qid)
    except committed.NoCommittedForecast:
        return None
    summary = second_look.disagreement(kind, passes, getattr(question, "options", None))
    if summary is None:
        return None
    made = committed.created_at(qid) or now
    return second_look.note(kind, passes, summary, made.strftime("%Y-%m-%d %H:%M UTC")), passes


def credit_outlook(ledger: dict[str, Any], now: datetime, refresh: Any = (), one_off: Any = ()) -> tuple[budget.Outlook, bool]:
    """What the rest of the cycle is expected to ask of the API credit, and whether the season has gone quiet.

    When the season is quiet its questions stay in the record as evidence of how reliable the
    sessions are, but they are not expected to come again this cycle.
    """
    others = {budget.MINIBENCH} | {str(t).lower() for t in set(refresh or ()) | set(one_off or ())}
    quiet = record.season_quiet(ledger, now, others, SEASON_QUIET_HOURS)
    ended = {str(e.get("tournament")).lower() for e in (ledger.get("questions") or {}).values()} - others if quiet else set()
    return budget.outlook(ledger, now, record.cycle_bounds(now)[1], skip=refresh or (), ended=ended), quiet


def quiet_hold(ledger: dict[str, Any], look: budget.Outlook) -> float:
    """Between seasons, the credit kept back from extra passes for last resorts.

    Enough to answer by last resort every question still expected this cycle, and at most
    QUIET_HOLD_USD. It shrinks as the cycle runs out, so the credit is used and not left to expire.
    With no questions on record to go by, the whole of QUIET_HOLD_USD is kept.
    """
    if look.units_per_day <= 0:
        return QUIET_HOLD_USD
    return min(QUIET_HOLD_USD, round(look.units_per_day * look.days_left * budget.expected_cost(ledger, budget.LEAN), 2))


def extra_tier(spent: float, now: datetime, start: datetime, end: datetime, credit: float, reserve: float,
               late_reserve: float = 3.0) -> int:
    """How freely the job may add passes of its own, from the credit used so far against an even pace.

    0: none (ahead of pace, or the usable credit is spent). 1: one pass on each new season question.
    2: also MiniBench, one-off contests and the last refresh before a Market Pulse close.
    3: two passes each, to catch up. In the last two days of the cycle the reserve comes down to
    `late_reserve`: what the fallback may still need, and never less than room for a couple of last resorts.
    """
    total = (end - start).total_seconds()
    left = (end - now).total_seconds()
    usable = credit - (reserve if left > 2 * 86400 else min(reserve, max(3.0, late_reserve)))
    if total <= 0 or spent >= usable:
        return 0
    behind = usable * (1.0 - left / total) - spent  # dollars under the even-pace line
    day = usable * 86400 / total
    if behind < -day:
        return 0
    if behind < 5.0:
        return 1
    return 2 if behind < 15.0 else 3


def run_extra_passes(
    open_questions: list[tuple[Any, MetaculusQuestion, datetime | None]],
    targets: list[MetaculusQuestion],
    refresh: set[Any],
    one_off: set[Any],
    now: datetime,
) -> int:
    """Before posting, add passes run through the Claude API to forecast files the sessions wrote. Returns how many were added.

    Each pass uses the question's own prompt and answer shape from its queue file and is appended
    to the file's passes, so it is pooled, posted and later scored like the others. Nothing is
    added when any forecast waiting to be posted closes within EXTRA_MIN_MINUTES: posting comes first.
    """
    if not (EXTRA_API and rescue_available()) or not targets:
        return 0
    waiting = {int(q.id_of_question): q for q in targets if q.id_of_question is not None}
    lefts = [minutes_left(q, now) for q in waiting.values()]
    if any(left is not None and left < EXTRA_MIN_MINUTES for left in lefts):
        return 0
    ledger = record.load()
    start, end = record.cycle_bounds(now)
    began = datetime.now(timezone.utc)
    size = budget.FULL  # an independent pass through another search service; measured, a full pass costs about what a lean one does
    cfg = api_pass.ApiConfig()
    cfg = dataclasses.replace(cfg, deadline_s=min(cfg.deadline_s, EXTRA_PASS_SECONDS), max_searches=size.searches,
                              max_fetches=size.fetches, max_fetch_tokens=size.fetch_tokens)
    added = started = 0
    look, quiet = credit_outlook(ledger, now, refresh, one_off)
    for tournament_id, q, stale_since in open_questions:
        qid = int(q.id_of_question or 0)
        if qid not in waiting or started >= EXTRA_MAX_PER_RUN:
            continue
        clock = datetime.now(timezone.utc)
        if (clock - began).total_seconds() > EXTRA_RUN_SECONDS:
            break
        spent = record.api_cycle_spend(ledger, clock)["total_usd"]
        needed = budget.rescue_reserve(ledger, look)  # what the fallback may still need
        tier = extra_tier(spent, clock, start, end, record.API_MONTHLY_USD, max(API_RESERVE_USD, needed), late_reserve=needed)
        if quiet and str(tournament_id).lower() == "minibench" and spent < record.API_MONTHLY_USD - max(needed, quiet_hold(ledger, look)):
            tier = max(tier, 2)  # between seasons: a pass on every MiniBench question, two when the spend is far under an even pace
        if tier == 0:
            continue
        path = committed.forecast_path(qid)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            entry = json.loads((committed.QUEUE_DIR / f"{qid}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # no queue file to take the prompt from: post the forecast as it is
        if not isinstance(data, dict) or data.get("api_passes") is not None or str(data.get("written_by") or "").startswith("last-resort"):
            continue
        prompt, schema = entry.get("prompt"), entry.get("schema")
        if not prompt or not isinstance(schema, dict) or entry.get("second_look"):
            continue
        left = minutes_left(q, clock)
        have = len(data.get("passes") or [])
        if stale_since is None and tournament_id not in refresh:
            season = tournament_id not in one_off and str(tournament_id).lower() != "minibench"
            wanted = (1 if tier >= (1 if season else 2) else 0) + (1 if tier >= 3 else 0)
            wanted = max(wanted, int(entry.get("passes_wanted") or 0) - have)  # a session that wrote fewer passes than asked
        elif tournament_id in refresh and left is not None and left <= EXTRA_FINAL_HOURS * 60:
            wanted = 1 if tier >= 2 else 0  # the forecast that will be scored
        else:
            wanted = 0
        wanted = min(2, wanted, EXTRA_MAX_PER_RUN - started)
        if wanted <= 0:
            continue
        outputs: list[dict[str, Any]] = []
        for _ in range(wanted):
            started += 1
            info: dict[str, Any] = {"model": cfg.model, "used": False, "cost_usd": 0.0, "error": None, "size": size.name}
            try:
                result = api_pass.run_pass(f"Now: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC\n\n{prompt}", schema, cfg)
                info.update(cost_usd=float(result.get("cost_usd") or 0.0), used=True, usage=result.get("usage"), tools=result.get("tools"))
                outputs.append(result["output"])
            except api_pass.ApiPassError as e:
                info.update(cost_usd=float(e.spent_usd or 0.0), error=f"{type(e).__name__}: {str(e)[:200]}")
            record.note_api_pass(ledger, qid, info, datetime.now(timezone.utc))
            record.save(ledger)  # after every pass, so the spend is on record even if a later step fails
            if info["error"]:
                print(f"Extra pass for question {qid} failed: {info['error']} (estimated cost ${info['cost_usd']:.2f}).")
                if "ApiUnavailable" in info["error"]:
                    return added  # key rejected, no credit or a spend limit: stop for this run
                break
        if outputs:
            data["passes"] = list(data.get("passes") or []) + outputs
            data["api_passes"] = len(outputs)
            data["api_model"] = cfg.model
            data["pass_sources"] = ["session"] * have + ["api"] * len(outputs)
            path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            added += len(outputs)
            print(f"Extra passes: question {qid} now has {have + len(outputs)} passes ({len(outputs)} added here with {cfg.model}).")
    return added


def rescue_available() -> bool:
    return RESCUE and api_pass.key_present()


@dataclasses.dataclass
class RescueJob:
    """One last-resort forecast to make: the question, and the size of pass the credit affords it."""

    question: MetaculusQuestion
    kind: str
    cfg: api_pass.ApiConfig
    runs: int
    size: str = budget.FULL.name
    tournament: Any = None


async def _rescue(job: RescueJob, publish: bool) -> dict[str, Any]:
    """Research, forecast and post one question from inside the job. Returns what happened and what it cost."""
    question, cfg, runs = job.question, job.cfg, job.runs
    qid = int(question.id_of_question)  # type: ignore[arg-type]
    error = None
    bot = None
    try:
        left = minutes_left(question, datetime.now(timezone.utc))
        left = 30.0 if left is None else left
        if left < RESCUE_MIN_MINUTES - 2.0:
            raise TimeoutError(f"only {left:.0f} minutes were left when its turn came")
        limit = max(90.0, min(cfg.deadline_s, (left - 4.0) * 60.0))  # leave four minutes to pool and post
        bot = build_bot(publish, api_config=dataclasses.replace(cfg, deadline_s=limit))
        bot.predictions_per_research_report = runs
        bot.skip_previously_forecasted_questions = False
        bot.required_successful_predictions = 0.5 / runs  # one good pass is enough to post; none is a failure
        reports = await bot.forecast_questions([question], return_exceptions=True)
        failed = [r for r in reports if isinstance(r, BaseException)]
        if failed or not reports:
            error = f"{type(failed[0]).__name__}: {str(failed[0])[:300]}" if failed else "no report"
    except Exception as e:
        error = f"{type(e).__name__}: {str(e)[:300]}"
    results = bot.api_results.get(qid, []) if bot is not None else []
    unavailable = bot.api_unavailable if bot is not None else None
    if unavailable:
        error = f"the Claude API could not be used: {unavailable}"
    info = {
        "unavailable": bool(unavailable),
        "posted": error is None and bool(results),
        "cost_usd": round(bot.api_spent_usd, 4) if bot is not None else 0.0,
        "passes": len(results),
        "model": cfg.model,
        "size": job.size,
        "error": error,
        "usage": [r.get("usage") for r in results],
        "tools": sorted({str(r.get("tools")) for r in results if r.get("tools")}),
    }
    if info["posted"]:
        # Kept like any other forecast file, so the scorecard can score each pass once the question resolves.
        payload = {
            "question_id": qid,
            "type": job.kind,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "written_by": "last-resort forecaster in the posting job",
            "model": cfg.model,
            "pass_size": job.size,
            "passes": [r["output"] for r in results],
        }
        committed.FORECAST_DIR.mkdir(parents=True, exist_ok=True)
        committed.forecast_path(qid).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return info


def rescue_many(
    jobs: Sequence[RescueJob], publish: bool = True, on_done: Callable[[RescueJob, dict[str, Any]], None] | None = None
) -> list[dict[str, Any]]:
    """Make several last-resort forecasts side by side, at most RESCUE_CONCURRENCY at a time. Results are in the order given.

    `on_done` is called as each one finishes, so its cost can be put on record at once.
    """

    async def one(job: RescueJob, gate: asyncio.Semaphore) -> dict[str, Any]:
        async with gate:  # the time a question has left is read once its turn comes
            info = await _rescue(job, publish)
        if on_done is not None:
            on_done(job, info)
        return info

    async def everything() -> list[dict[str, Any]]:
        gate = asyncio.Semaphore(RESCUE_CONCURRENCY)
        return list(await asyncio.gather(*(one(job, gate) for job in jobs)))

    return asyncio.run(everything()) if jobs else []


def rescue_one(question: MetaculusQuestion, kind: str, left: float, cfg: api_pass.ApiConfig, publish: bool = True,
               runs: int | None = None, size: str = budget.FULL.name) -> dict[str, Any]:
    """One last-resort forecast on its own. `left` is kept for callers; the time left is read from the question itself."""
    return rescue_many([RescueJob(question, kind, cfg, runs or RESCUE_RUNS, size)], publish)[0]


def sized(cfg: api_pass.ApiConfig, size: budget.Size) -> api_pass.ApiConfig:
    """The API settings for a pass of this size."""
    return dataclasses.replace(cfg, max_searches=size.searches, max_fetches=size.fetches, max_fetch_tokens=size.fetch_tokens)


def run_rescues(
    open_questions: list[tuple[Any, MetaculusQuestion, datetime | None]],
    posted: set[int],
    refresh: set[Any],
    now: datetime,
    one_off: set[Any] | None = None,
) -> dict[int, dict[str, Any]]:
    """Forecast, from inside the job, the questions about to close with no forecast. Returns the ones posted, by id.

    Only first forecasts on tournaments that score the forecast standing at close. A question
    with a committed forecast file is left to the normal path. Every question in the window is
    taken, soonest to close first and several at a time. The size of each forecast comes from
    forecaster/budget.py: the credit left in the cycle, shared over the questions the fallback is
    expected to have to answer. The hard limit is the API credit itself, because the API answers
    nothing once the credit is used up.
    """
    if not rescue_available():
        return {}
    ledger = record.load()
    down = budget.sessions_down(ledger, now, skip=refresh)
    window = RESCUE_OUTAGE_AT_MINUTES if down else RESCUE_AT_MINUTES
    candidates: list[tuple[float, MetaculusQuestion, str, Any]] = []
    for tournament_id, q, stale_since in open_questions:
        qid = int(q.id_of_question)  # type: ignore[arg-type]
        if stale_since is not None or qid in posted or tournament_id in refresh or committed.has_forecast(qid):
            continue
        described = describe(q)
        left = minutes_left(q, now)
        if described is None or left is None or not (RESCUE_MIN_MINUTES <= left <= window):
            continue
        candidates.append((left, q, described[0], tournament_id))
    if not candidates:
        return {}
    candidates.sort(key=lambda c: c[0])
    cfg = api_pass.ApiConfig()
    clock = datetime.now(timezone.utc)
    look, _ = credit_outlook(ledger, clock, refresh, one_off)
    spent_today = record.rescue_spend(ledger, clock)[0]
    credit_left = record.API_MONTHLY_USD - record.api_cycle_spend(ledger, clock)["total_usd"]
    waiting_units = sum(budget.weight(tournament_id) for _, _, _, tournament_id in candidates)
    if down:
        print(f"Last resort: no research session answered the questions that closed most recently, so questions are taken with {window:.0f} minutes left.")
    print(
        f"Last resort: {len(candidates)} waiting; estimated credit left ${credit_left:.2f}; the sessions failed on about {look.share:.0%} of "
        f"recent questions and about {look.units_left:.0f} more last resorts are expected this cycle."
    )
    jobs: list[RescueJob] = []
    promised = 0.0
    for left, q, kind, tournament_id in candidates[:RESCUE_MAX_PER_RUN]:
        qid = int(q.id_of_question)  # type: ignore[arg-type]
        # Failed tries that cost money (research done, no usable answer). A try the API turned away at once costs
        # nothing and is not counted, so a question is tried again on the next run once the API is back.
        tried = sum(1 for a in ledger.get("last_resort") or [] if a.get("question_id") == qid and not a.get("posted") and float(a.get("usd") or 0.0) >= 0.05)
        if tried >= RESCUE_MAX_ATTEMPTS:
            print(f"::warning title=Last resort given up::Question {qid}: {tried} paid attempts failed; it is not tried again.")
            continue
        if spent_today + promised >= RESCUE_DAILY_USD:
            print(f"::warning title=Last-resort daily stop::Estimated spend is ${spent_today + promised:.2f} today, over the stop of ${RESCUE_DAILY_USD:.0f}; question {qid} is left unanswered.")
            break
        plan = budget.plan_rescue(ledger, credit_left - promised, look, tournament_id, waiting_units)
        if plan is None:
            print(f"::warning title=API credit used up::Estimated credit left is ${credit_left - promised:.2f}; question {qid} is left unanswered.")
            break
        promised += plan.usd
        print(
            f"Last resort: question {qid} ({q.page_url}) closes in {left:.0f} minutes with no forecast; forecasting it here with {cfg.model} "
            f"({plan.passes} {plan.size.name} {'passes' if plan.passes > 1 else 'pass'}, about ${plan.usd:.2f})."
        )
        jobs.append(RescueJob(q, kind, sized(cfg, plan.size), plan.passes, plan.size.name, tournament_id))

    done: dict[int, dict[str, Any]] = {}

    def finished(job: RescueJob, info: dict[str, Any]) -> None:
        qid = int(job.question.id_of_question)  # type: ignore[arg-type]
        record.note_rescue(ledger, qid, info, datetime.now(timezone.utc))
        record.save(ledger)  # after every attempt, so the spend is on record even if a later step fails
        if info["posted"]:
            done[qid] = info
            print(f"Last resort: question {qid} posted from {info['passes']} {info.get('size')} passes, estimated cost ${info['cost_usd']:.2f}.")
        else:
            print(f"::warning title=Last-resort forecast failed::Question {qid}: {info['error']} (estimated cost ${info['cost_usd']:.2f}).")

    rescue_many(jobs, on_done=finished)
    return done


def rescue_check(client: MetaculusClient, publish: bool) -> None:
    """One last-resort pass on a test-area question, to prove the key, the model, web search and posting all work."""
    cfg = api_pass.ApiConfig()
    if not cfg.api_key:
        raise SystemExit("LAST-RESORT CHECK: NOT READY. The repository secret ANTHROPIC_API_KEY is not set (or is empty).")
    questions = client.get_all_open_questions_from_tournament("bot-testing-area")
    question = next((q for q in sorted(questions, key=lambda q: q.id_of_question or 0) if isinstance(q, BinaryQuestion)), None)
    if question is None:
        raise SystemExit("LAST-RESORT CHECK: no yes/no question is open in the bot testing area.")
    size = budget.SIZES.get(os.getenv("FB_RESCUE_CHECK_SIZE", "").strip().lower(), budget.FULL)
    print(f"Last-resort check: one {size.name} pass with {cfg.model} on test question {question.id_of_question} ({question.page_url})")
    info = rescue_one(question, "binary", 30.0, sized(cfg, size), publish=publish, runs=1, size=size.name)
    print(f"Tool versions used: {info.get('tools')}")
    for usage in info["usage"]:
        print(f"Usage: {usage}")
    if not info["posted"]:
        raise SystemExit(f"LAST-RESORT CHECK: FAILED. {info['error']} (estimated cost ${info['cost_usd']:.2f})")
    answer = json.loads(committed.forecast_path(int(question.id_of_question)).read_text(encoding="utf-8"))["passes"][0]
    print(f"Forecast: {answer.get('probability_yes_percent')}% Yes; sources read: {len(answer.get('sources') or [])}")
    print(f"LAST-RESORT CHECK: OK. Estimated cost of this pass: ${info['cost_usd']:.2f}")


def question_facts(tournament_id: Any, question: MetaculusQuestion) -> dict[str, Any]:
    """What the record keeps about a question."""
    described = describe(question)
    resolves = getattr(question, "scheduled_resolution_time", None)
    return {
        "post_id": question.id_of_post,
        "url": question.page_url,
        "tournament": str(tournament_id),
        "type": described[0] if described else type(question).__name__,
        "title": question.question_text,
        "group_label": getattr(question, "group_question_option", None),
        "open_time": question.open_time.isoformat() if question.open_time else None,
        "close_time": question.close_time.isoformat() if question.close_time else None,
        "resolve_time": resolves.isoformat() if resolves else None,
    }


def record_run(
    open_questions: list[tuple[Any, MetaculusQuestion, datetime | None]],
    posted: set[int],
    second_look_ids: set[int],
    now: datetime,
    rescued: dict[int, dict[str, Any]] | None = None,
) -> None:
    """Bring status/coverage.json up to date with this run and flag any question that closed unanswered."""
    ledger = record.load()
    known = set(ledger["questions"])
    for tournament_id, q, stale_since in open_questions:
        qid = int(q.id_of_question)  # type: ignore[arg-type]
        facts = question_facts(tournament_id, q)
        if qid in posted:
            kind = "second_look" if qid in second_look_ids else ("refresh" if stale_since is not None else "first")
            record.note_seen(ledger, qid, facts, now)
            record.note_posted(ledger, qid, now, committed.pass_count(qid), kind)
            if rescued and qid in rescued:  # answered by the job itself, not by a research session
                ledger["questions"][str(qid)]["last_resort"] = {k: rescued[qid].get(k) for k in ("model", "passes", "cost_usd", "size") if k in rescued[qid]}
        elif stale_since is None:  # a first forecast is still wanted
            supported = describe(q) is not None
            record.note_seen(ledger, qid, facts, now, status=record.WAITING if supported else record.UNSUPPORTED)
            if not supported and str(qid) not in known:
                print(f"::warning title=Question type not supported::Question {qid} ({q.page_url}) is a {type(q).__name__}; the bot cannot answer it.")
    for qid, entry in record.close_out(ledger, now):
        print(
            f"::warning title=Question missed::Question {qid} ({entry.get('url')}) closed at {entry.get('close_time')} with no forecast. "
            f"It was first queued at {entry.get('first_seen')}; no research session committed a forecast for it."
        )
    record.save(ledger)


def _resolved_questions(client: MetaculusClient, tournament_id: Any) -> list[MetaculusQuestion]:
    api_filter = ApiFilter(allowed_tournaments=[tournament_id], allowed_statuses=["resolved"], group_question_mode="unpack_subquestions")
    return asyncio.run(client.get_questions_matching_filter(api_filter, num_questions=5000, error_if_question_target_missed=False))


def _pooled(predictions: list[PredictionTypes], question: MetaculusQuestion) -> PredictionTypes:
    return weighted_pool(predictions, [1.0] * len(predictions), question)


def score_question(question: MetaculusQuestion) -> dict[str, Any] | None:
    """Scores for one resolved question: the posted forecast, each pass alone, and the pools. None if it cannot be scored."""
    qid = int(question.id_of_question)  # type: ignore[arg-type]
    resolution = question.resolution_string
    if resolution is None or str(resolution).lower() in ("annulled", "ambiguous"):
        return None
    mine = ((question.api_json or {}).get("question") or {}).get("my_forecasts") or {}
    values = (mine.get("latest") or {}).get("forecast_values")
    first_file = committed.FORECAST_DIR / "first" / f"{qid}.json"
    try:
        later = committed.load_passes(qid)
    except committed.NoCommittedForecast:
        later = []
    if first_file.exists():
        try:
            firsts = [p for p in json.loads(first_file.read_text(encoding="utf-8")).get("passes") or [] if isinstance(p, dict)]
        except (OSError, ValueError):
            firsts = []
        second = later[:1]
    else:
        firsts, second = later, []
    predictions: list[PredictionTypes] = []
    for one in firsts:
        try:
            predictions.append(to_prediction(one, question))
        except Exception:
            continue
    second_prediction = None
    if second:
        try:
            second_prediction = to_prediction(second[0], question)
        except Exception:
            second_prediction = None

    out: dict[str, Any] = {}
    if isinstance(question, BinaryQuestion):
        if str(resolution).lower() not in ("yes", "no"):
            return None
        happened = str(resolution).lower() == "yes"
        out["happened"] = happened

        def points(prediction: Any) -> float:
            return round(record.binary_points(float(prediction), happened), 1)

        if isinstance(values, list) and len(values) == 2 and values[1] is not None:
            out["p_yes"] = round(float(values[1]), 4)
            out["posted"] = points(values[1])
    elif isinstance(question, MultipleChoiceQuestion):
        options = list(question.options)
        if str(resolution) not in options:
            return None
        winner = str(resolution)

        def points(prediction: Any) -> float:
            share = {o.option_name: o.probability for o in prediction.predicted_options}[winner]
            return round(record.option_points(share, len(options)), 1)

        if isinstance(values, list) and len(values) == len(options) and values[options.index(winner)] is not None:
            out["posted"] = round(record.option_points(float(values[options.index(winner)]), len(options)), 1)
    elif isinstance(question, (NumericQuestion, DateQuestion)):
        buckets = int(question.cdf_size) - 1
        if isinstance(question, DateQuestion):
            lower, upper = question.lower_bound.timestamp(), question.upper_bound.timestamp()
            try:
                resolution = _parse_date(str(resolution)).timestamp()
            except ValueError:
                pass
        else:
            lower, upper = float(question.lower_bound), float(question.upper_bound)
        bucket = record.resolved_bucket(resolution, lower, upper, buckets, getattr(question, "zero_point", None))
        if bucket is None:
            return None

        def points(prediction: Any) -> float:
            heights = [pt.percentile for pt in prediction.get_cdf()]
            return round(record.bucket_points(record.bucket_probability(heights, bucket), buckets), 1)

        if isinstance(values, list) and len(values) == buckets + 1:
            out["posted"] = round(record.bucket_points(record.bucket_probability(values, bucket), buckets), 1)
            out["cumulative"] = round(record.cumulative_at(values, bucket), 4)
    else:
        return None
    out["passes"] = [points(p) for p in predictions]
    if len(predictions) >= 2:
        out["first_two"] = points(_pooled(predictions[:2], question))
    if predictions:
        pooled = _pooled(predictions, question)
        out["first_pool"] = points(pooled)
        # The pooled forecast itself, before any later adjustment: what a calibration check has to be run on.
        if isinstance(question, BinaryQuestion):
            out["pool_p_yes"] = round(float(pooled), 4)  # type: ignore[arg-type]
        elif isinstance(question, (NumericQuestion, DateQuestion)):
            out["pool_cumulative"] = round(record.cumulative_at([pt.percentile for pt in pooled.get_cdf()], bucket), 4)  # type: ignore[union-attr]
    if second_prediction is not None:
        out["second_look"] = points(second_prediction)
    site = mine.get("score_data")
    if isinstance(site, dict):
        out["metaculus"] = {k: round(float(v), 2) for k, v in site.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return out


def update_scores(client: MetaculusClient, tournaments: list[Any], now: datetime | None = None, refresh_ids: Sequence[Any] = (),
                  one_off_ids: Sequence[Any] = ()) -> None:
    """Every SCORE_HOURS, look up resolved questions, score the ones the bot answered, and rewrite the scorecard."""
    now = now or datetime.now(timezone.utc)
    card = record.load(record.SCORECARD)
    last = committed.parse_time(card.get("checked"))
    if last is not None and (now - last).total_seconds() < SCORE_HOURS * 3600:
        return
    ledger = record.load()
    scored = 0
    for tournament_id in tournaments:
        try:
            resolved = _resolved_questions(client, tournament_id)
        except Exception as e:
            print(f"Could not list resolved questions of {tournament_id}: {type(e).__name__}: {str(e)[:200]}")
            continue
        mine = [q for q in resolved if str(q.id_of_question) in ledger["questions"]]
        shape = next((((q.api_json or {}).get("question") or {}).get("my_forecasts") for q in mine), None) or {}
        print(
            f"Resolved questions in {tournament_id}: {len(resolved)} listed, {len(mine)} in the bot's record; "
            f"score fields from Metaculus: {sorted((shape.get('score_data') or {}).keys()) or 'none'}"
        )
        for q in mine:
            entry = ledger["questions"].get(str(q.id_of_question))
            if entry is None or entry.get("resolution") is not None:
                continue
            entry["resolution"] = str(q.resolution_string)
            if q.actual_resolution_time:
                entry["resolved_at"] = q.actual_resolution_time.isoformat()
            if entry.get("status") != record.POSTED:
                continue
            try:
                entry["score"] = score_question(q)
            except Exception as e:
                print(f"Could not score question {q.id_of_question}: {type(e).__name__}: {str(e)[:200]}")
                entry["score"] = None
            scored += 1
    look, quiet = credit_outlook(ledger, now, refresh_ids, one_off_ids)
    summary = record.summarise(ledger, now, skip=refresh_ids, look=look)
    if quiet and isinstance(summary.get("fallback"), dict):
        summary["fallback"]["season_quiet"] = True
    summary["checked"] = now.isoformat(timespec="seconds")
    try:  # prize tournaments the bot is not in, for a work session to read the rules of
        summary["prize_tournaments_not_entered"] = season.prize_tournaments_to_review(
            season.fetch_projects(os.getenv("METACULUS_TOKEN")), now, list(tournaments))
    except Exception as e:  # a notice only: never fail the scorecard over it
        print(f"Could not list prize tournaments: {type(e).__name__}: {str(e)[:200]}")
    record.save(ledger)
    record.save(summary, record.SCORECARD)
    record.save_text(record.scorecard_text(summary))
    print(f"Scorecard: {scored} newly resolved questions scored; {summary['resolved_and_scored']} scored in all; coverage {summary['coverage_percent']}%")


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
    parser.add_argument("--mode", choices=["tournament", "test_questions", "rescue_check"], default="tournament")
    parser.add_argument("--dry-run", action="store_true", help="Forecast but do not post to Metaculus")
    args = parser.parse_args()

    check_setup()
    publish = not args.dry_run
    print_startup_banner(args.mode, will_publish=publish)
    bot = build_bot(publish)
    client = MetaculusClient()

    if args.mode == "rescue_check":
        rescue_check(client, publish)
        raise SystemExit(0)

    reports: list[Any] = []
    use_committed = backend() == "committed"
    print(f"Forecast source: {'forecasts committed by a research session' if use_committed else 'model calls from this job'}")
    if use_committed:
        print(f"Last-resort forecaster: {'ready (' + api_pass.ApiConfig().model + ')' if rescue_available() else 'off (no Claude API key in this job)'}")
    if args.mode == "tournament":
        targets = current_tournaments(client.CURRENT_AI_COMPETITION_ID)
        extras = [t for t in extra_tournaments() if t not in targets]
        targets = targets + extras
        kept_fresh = [t for t in refresh_tournaments() if t not in targets] if use_committed else []
        print(f"Forecasting on: {targets + kept_fresh}" + (f" (kept up to date: {kept_fresh})" if kept_fresh else ""))
        if use_committed:
            reports = run_committed(bot, client, targets + kept_fresh, test=False, refresh_ids=kept_fresh, optional_ids=extras)
            if publish:
                try:  # the scorecard must never fail the run that posts forecasts
                    update_scores(client, targets + kept_fresh, refresh_ids=kept_fresh, one_off_ids=extras)
                except Exception as e:
                    print(f"::warning title=Scorecard not updated::{type(e).__name__}: {str(e)[:200]}")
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
