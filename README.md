# forecast-bot

An autonomous forecasting bot for the Metaculus FutureEval bot tournaments
(the seasonal $50,000 tournament and the fortnightly MiniBench).

## How the bot works (bot description for Metaculus)

1. **Schedule.** A GitHub Actions job runs every 20 minutes. It looks up the bot tournaments that are
   currently accepting forecasts, lists their open questions, and skips any the bot has already answered.
2. **Independent passes.** For each question it starts several separate research-and-forecast passes
   (three by default). Each pass is a headless Claude Code agent with two tools only: web search and
   web page reading. A pass follows a fixed method: read the resolution criteria, find the current
   state of the resolving source, check recent news, find a reference-class rate, list scheduled
   events before the deadline, look for matching market or analyst forecasts, then forecast.
3. **Structured output.** Each pass returns schema-validated JSON: a probability, option
   probabilities, or percentile values, plus its rationale, key evidence and sources.
4. **Pooling.** Yes/no forecasts are pooled as the mean of log-odds and clamped to 1%–99%.
   Multiple-choice forecasts get a 0.5% floor per option and are renormalised. Numeric and date
   forecasts are converted to 201-point distributions and averaged.
5. **Posting.** The pooled forecast is submitted with a comment containing every pass's reasoning
   and sources.
6. **Fallback.** If the agent cannot run (no credential, plan limit reached) and an OpenRouter key is
   present, the official Metaculus template forecaster answers instead, so coverage is not lost.

No person sees or edits a forecast before it is submitted. The bot does not read or copy the
Metaculus community prediction.

## Safety properties

- The agent has no shell and no file access, so text on a web page cannot make it reveal a secret.
- The agent process gets a scrubbed environment: its own Claude credential and nothing else.
- Workflows run with a read-only repository token and only on a schedule, a manual trigger or a push.

## Settings

Secrets (repository → Settings → Secrets and variables → Actions → Secrets):

| Name | Needed | Purpose |
|---|---|---|
| `METACULUS_TOKEN` | yes | The bot account's Metaculus API token |
| `CLAUDE_CODE_OAUTH_TOKEN` | yes | Claude subscription token from `claude setup-token` |
| `OPENROUTER_API_KEY` | optional | Enables the fallback forecaster |
| `ASKNEWS_CLIENT_ID`, `ASKNEWS_SECRET` | optional | News search for the fallback forecaster |

Variables (same page → Variables tab), all optional:

| Name | Default | Meaning |
|---|---|---|
| `FB_MODEL` | `fable` | Model for the agent passes |
| `FB_FALLBACK_MODEL` | `opus,sonnet` | Models tried if the first is unavailable |
| `FB_EFFORT` | `high` | Reasoning effort |
| `FB_RUNS_PER_QUESTION` | `3` | Independent passes per question |
| `FB_AGENT_CONCURRENCY` | `3` | Passes running at once |
| `FB_RUN_MINIBENCH` | `true` | Also forecast on MiniBench |
| `AIB_TOURNAMENT_ID` | (auto) | Force specific tournament ids, comma-separated |

## Run and test

```
uv sync --locked
uv run --with pytest pytest -q          # offline tests, no keys needed
uv run python main.py --mode test_questions --dry-run
uv run python main.py --mode tournament
```

## Files

- `main.py`: the bot.
- `forecaster/agent.py`: runs one headless agent pass. `forecaster/prompts.py`: method and schemas.
  `forecaster/aggregation.py`: pooling maths. `forecaster/season.py`: finds the current season.
- `template_bot.py`, `bot_helpers.py`, `integrations/`: from the official
  [Metaculus bot template](https://github.com/Metaculus/metac-bot-template), used for the fallback path.
- `tests/`: unit tests and an offline end-to-end test with a stand-in agent.

## Licence

MIT for the code written for this bot. Template files remain under the terms of the Metaculus template repository.
