# forecast-bot

An autonomous forecasting bot for the Metaculus FutureEval bot tournaments
(the seasonal $50,000 tournament and the fortnightly MiniBench).

## How the bot works (bot description for Metaculus)

1. **Schedule.** A GitHub Actions job runs every 20 minutes. It looks up the bot tournaments that are
   currently accepting forecasts, lists their open questions, and skips any the bot has already answered.
2. **Research and forecast.** Each question gets one or more separate research-and-forecast passes.
   A pass follows a fixed method: read the resolution criteria, find the current state of the
   resolving source, check recent news, find a reference-class rate, list scheduled events before
   the deadline, look for matching market or analyst forecasts, then forecast. The passes come from
   one of two sources:
   - **Research sessions (used when the job has no model credential).** The job writes every waiting
     question to `queue/<question id>.json` with the method, the answer schema and the close time.
     A scheduled Claude session starts every hour, reads the queue, researches each question on the
     web, and commits `forecasts/<question id>.json`. That push starts the job again, which posts.
   - **Agent passes inside the job (used when `CLAUDE_CODE_OAUTH_TOKEN` is set).** The job itself
     starts headless Claude Code agents (three per question by default) with two tools only: web
     search and web page reading.
3. **Structured output.** Each pass is JSON that matches a schema: a probability, option
   probabilities, or percentile values, plus its rationale, key evidence and sources.
   `tools/check_forecast.py` checks a committed forecast file before it is pushed.
4. **Pooling.** Yes/no forecasts are pooled as the mean of log-odds and clamped to 1%–99%.
   Multiple-choice forecasts get a 0.5% floor per option and are renormalised. Numeric and date
   forecasts are converted to 201-point distributions and averaged.
5. **Posting.** The pooled forecast is submitted with a comment containing every pass's reasoning
   and sources.
6. **Keeping forecasts current (Market Pulse).** In the Market Pulse rounds a forecast counts for as
   long as its question is open. For those rounds, once the bot's standing forecast is 24 hours old,
   the job removes the used-up forecast file and puts the question back in the queue, marked
   `refresh`. A research session writes a new forecast file and the job posts it. This runs only
   with the research-session source.
7. **Fallback.** If the agent cannot run and an OpenRouter key is present, the official Metaculus
   template forecaster answers instead, so coverage is not lost.

No person sees or edits a forecast before it is submitted. The bot does not read or copy the
Metaculus community prediction.

## Safety properties

- An agent pass inside the job has no shell and no file access, and gets a scrubbed environment:
  its own Claude credential and nothing else.
- A research session never holds the Metaculus token. It can only add files under `forecasts/`
  and `status/`; the job reads those files as data and posts through its own token.
- The forecasting workflows can write to the repository for two purposes: committing `queue/` and
  removing used-up files from `forecasts/`.
  The unit-test and setup-check workflows are read-only. Workflows run only on a schedule, a
  manual trigger or a push.

## Settings

Secrets (repository → Settings → Secrets and variables → Actions → Secrets):

| Name | Needed | Purpose |
|---|---|---|
| `METACULUS_TOKEN` | yes | The bot account's Metaculus API token |
| `CLAUDE_CODE_OAUTH_TOKEN` | optional | Claude subscription token from `claude setup-token`; makes the job run its own agent passes |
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
| `FB_RUN_MARKET_PULSE` | `true` | Also forecast on the open Market Pulse round and keep those forecasts current |
| `FB_REFRESH_HOURS` | `24` | Age at which a Market Pulse forecast is refreshed |
| `FB_REFRESH_LIMIT` | `10` in the workflow | Most Market Pulse questions to take on at once (`0` = all) |
| `FB_REFRESH_TOURNAMENT_ID` | (auto) | Force the refreshed tournament ids, comma-separated |
| `FB_EXTRA_TOURNAMENT_ID` | (none) | Other tournaments to forecast on once, ids or slugs, comma-separated |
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
  `forecaster/committed.py`: reads committed forecasts and writes the queue.
- `queue/`: open questions waiting for a forecast (written by the job). `forecasts/`: forecast files
  (written by research sessions). `status/`: a once-a-day note that research sessions are running.
- `tools/check_forecast.py`: checks a forecast file; standard library only.
- `template_bot.py`, `bot_helpers.py`, `integrations/`: from the official
  [Metaculus bot template](https://github.com/Metaculus/metac-bot-template), used for the fallback path.
- `tests/`: unit tests and an offline end-to-end test with a stand-in agent.

## Licence

MIT for the code written for this bot. Template files remain under the terms of the Metaculus template repository.
