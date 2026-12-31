# forecast-bot

An autonomous forecasting bot for the Metaculus FutureEval bot tournaments
(the seasonal $50,000 tournament and the fortnightly MiniBench).

## How the bot works (bot description for Metaculus)

1. **Schedule.** A GitHub Actions job runs every 20 minutes. It looks up the bot tournaments that are
   currently accepting forecasts, lists their open questions, and skips any the bot has already answered.
2. **Research and forecast.** Each question gets one or more separate research-and-forecast passes.
   A pass follows a fixed method: read the resolution criteria, find the current state of the
   resolving source, check recent news, find a reference-class rate, list scheduled events before
   the deadline, look for matching market or analyst forecasts, then forecast. Each pass is told
   when the question opened, when forecasting closes and when it is due to resolve, because many
   questions count only what happens after they open. The passes come from one of two sources:
   - **Research sessions (used when the job has no model credential).** The job writes every waiting
     question to `queue/<question id>.json` with the method, the answer schema and the close time.
     A scheduled Claude session starts every hour, reads the queue, researches each question on the
     web, and commits `forecasts/<question id>.json`. That push starts the job again, which posts.
   - **Agent passes inside the job (used when `CLAUDE_CODE_OAUTH_TOKEN` is set).** The job itself
     starts headless Claude Code agents (three per question by default) with two tools only: web
     search and web page reading.
3. **Structured output.** Each pass is JSON that matches a schema: a probability, option
   probabilities, percentile values (1st to 99th, so the pass sets its own tails), or, for a
   discrete question with 40 outcomes or fewer, a probability for each outcome. Each pass also
   gives its rationale, key evidence and sources. `tools/check_forecast.py` checks a committed forecast file
   before it is pushed, including that numeric answers are on the question's scale.
4. **Pooling.** Yes/no forecasts are pooled as the mean of log-odds and clamped to 2%–98%.
   Multiple-choice forecasts get a 0.5% floor per option and are renormalised. Numeric and date
   forecasts are converted to 201-point distributions and averaged point by point, so the pooled
   distribution keeps the probability each pass put on its own answer. The average is posted as it
   is: each pass already carries the minimum probability Metaculus requires everywhere, so it is
   not added a second time. A forecast file is pooled over exactly the passes it holds.
5. **Posting.** The pooled forecast is submitted with a comment containing every pass's reasoning
   and sources, and naming the model that produced the passes.
6. **Second look.** If the passes of a question land far apart (yes/no: 1.5 or more in log-odds,
   such as 20% against 53%; multiple choice: 35% or more of the probability on different options;
   numeric and date: one pass's median outside the range another pass gave 80% to), the job posts
   the pooled forecast and then puts the question back in the queue, marked `second_look`, with
   every pass's answer and reasoning added to the prompt. One more pass finds the point the
   earlier ones differ on, checks it, and forecasts. The job then posts an updated forecast that
   gives the second look half the weight and the earlier passes the other half, so one pass
   cannot overturn three on its own. The first passes are kept in `forecasts/first/`, so second
   looks can be judged once questions resolve. If no second look arrives before the question
   closes, the pooled forecast stands. This runs only with the research-session source, and only
   when the question stays open for at least 70 more minutes.
7. **Keeping forecasts current (Market Pulse).** In the Market Pulse rounds a forecast counts for as
   long as its question is open. For those rounds, once the bot's standing forecast is 24 hours old,
   the job removes the used-up forecast file and puts the question back in the queue, marked
   `refresh`. A research session writes a new forecast file and the job posts it. This runs only
   with the research-session source.
8. **Fallback.** If the agent cannot run and an OpenRouter key is present, the official Metaculus
   template forecaster answers instead, so coverage is not lost.
9. **Last resort.** Research sessions share one Claude plan allowance with everything else on the
   account, and when it is used up none of them can work. So if a question has 55 minutes or less
   left and no forecast has been committed for it, and the repository has a Claude API key
   (`ANTHROPIC_API_KEY`), the job forecasts the question itself through the Claude API, with the
   same research method, Anthropic's web search and web fetch tools, and the same pooling. When no
   session answered the questions that closed most recently, the sessions are taken to be down and
   the job steps in with 80 minutes left. All the questions in the window are taken, several at a
   time. What each forecast may cost is worked out by `forecaster/budget.py` from the credit left
   in the cycle, the number of questions the tournaments have been asking, and the share of them
   the sessions failed to answer lately: one or two full passes when last resorts are rare, a
   standard or lean pass (fewer searches and pages) when they are many, so that a question is left
   unanswered only when the credit itself is used up. The passes are kept in `forecasts/` like any
   others, and the posted comment says it was a last resort and names the model. The API answers
   nothing once the account's API credit is used up, so it cannot overspend.

10. **The bot's own record.** The job keeps `status/coverage.json`: every question it has seen, when
   it was queued and posted, and any question that closed with no forecast (also shown as a warning
   on the run's page). Every six hours it looks up resolved questions and writes
   `status/scorecard.md`: coverage, the score of the posted forecast, of each pass alone and of the
   first two passes pooled, how second looks did, calibration, and the scores Metaculus reports.

No person sees or edits a forecast before it is submitted. The bot does not read or copy the
Metaculus community prediction.

## Safety properties

- An agent pass inside the job has no shell and no file access, and gets a scrubbed environment:
  its own Claude credential and nothing else.
- A research session never holds the Metaculus token. It can only add files under `forecasts/`
  and `status/`; the job reads those files as data and posts through its own token. For a second
  look, the earlier passes' answers and reasoning are copied into that question's prompt, cut to
  length and labelled as earlier research that is not an instruction.
- The forecasting workflows can write to the repository for two purposes: committing `queue/`, and
  removing used-up files from `forecasts/` or moving them to `forecasts/first/`.
  The unit-test and setup-check workflows are read-only. Workflows run only on a schedule, a
  manual trigger or a push.

## Settings

Secrets (repository → Settings → Secrets and variables → Actions → Secrets):

| Name | Needed | Purpose |
|---|---|---|
| `METACULUS_TOKEN` | yes | The bot account's Metaculus API token |
| `ANTHROPIC_API_KEY` | optional | Claude API key for last-resort forecasts only (the job receives it as `FB_RESCUE_API_KEY`, so nothing else uses it) |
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
| `FB_MINIBENCH_RUNS` | `1` | Independent passes per MiniBench question (about 60 questions arrive in a few days, each open about three hours) |
| `FB_AGENT_CONCURRENCY` | `3` | Passes running at once |
| `FB_RUN_MINIBENCH` | `true` | Also forecast on MiniBench |
| `FB_RUN_MARKET_PULSE` | `true` | Also forecast on the open Market Pulse round and keep those forecasts current |
| `FB_REFRESH_HOURS` | `168` | Oldest a standing forecast may get in a refreshed tournament while its close is far off |
| `FB_REFRESH_CHECKPOINTS` | `72,24,5` | Hours before a question's close at which its standing forecast is refreshed once more, because only the forecast standing at the close is scored |
| `FB_EXTRA_RUNS` | `2` | Passes per question of a one-off contest such as ACX |
| `FB_API_EXTRA` | `true` | The posting job adds passes of its own, through the Claude API, to forecasts the sessions wrote, so the plan's monthly API credit is used and not lost |
| `FB_API_MONTHLY_USD` / `FB_API_CYCLE_DAY` | `100` / `25` | The credit and the day of the month it renews. Spending is paced evenly over the cycle: one pass per new season question when on pace, more kinds of question and two passes each when behind |
| `FB_API_RESERVE_USD` | `10` | Least held back for last-resort forecasts until the last two days of the cycle; the job holds back more when the record says the fallback will need it |
| `FB_REFRESH_LIMIT` | `10` in the workflow | Most Market Pulse questions to take on at once (`0` = all) |
| `FB_REFRESH_TOURNAMENT_ID` | (auto) | Force the refreshed tournament ids, comma-separated |
| `FB_SECOND_LOOK` | `true` | Ask for one more pass when the passes of a question disagree widely |
| `FB_SECOND_LOOK_MIN_MINUTES` | `70` | Least time a question must stay open for a second look to be asked for |
| `FB_SECOND_LOOK_WEIGHT` | `0.5` | Share of the updated forecast given to the second look (`1` = the second look alone) |
| `FB_EXTRA_TOURNAMENT_ID` | (none) | Other tournaments to forecast on once, ids or slugs, comma-separated |
| `FB_RUN_ACX` | `true` | Enter the ACX yearly prediction contest by itself while it is open (AI agents can win prizes there) |
| `FB_EXTRA_QUEUE_LIMIT` | `3` | How many unanswered questions of a one-off contest wait in the queue at once |
| `FB_DISCRETE_LIST_MAX` | `40` | Largest number of outcomes a discrete question may have and still be answered one outcome at a time |
| `FB_COMMITTED_MODEL` | `claude-fable-5-2` | The model of the research sessions, named in posted comments |
| `FB_SCORE_HOURS` | `6` | How often resolved questions are looked up and scored |
| `FB_RESCUE` | `true` | Make last-resort forecasts when an API key is set |
| `FB_RESCUE_MODEL` | `claude-fable-5-2` | Model for last-resort passes |
| `FB_RESCUE_AT_MINUTES` | `55` | A question with this many minutes or fewer left and no forecast is taken on |
| `FB_RESCUE_OUTAGE_AT_MINUTES` | `80` | The same, while no research session is answering |
| `FB_RESCUE_MIN_MINUTES` | `8` | With fewer minutes left than this a question is not started |
| `FB_RESCUE_MAX_PER_RUN`, `FB_RESCUE_CONCURRENCY` | `8`, `4` | Most last resorts started in one run, and how many are researched side by side |
| `FB_RESCUE_MAX_ATTEMPTS` | `2` | Paid tries on one question that may fail before it is left |
| `FB_RESCUE_DAILY_USD` | `45` | A stop against a fault that keeps spending; the size of each forecast is set by `forecaster/budget.py` |
| `FB_SEASON_QUIET_HOURS`, `FB_API_QUIET_HOLD_USD` | `72`, `30` | Between seasons: after this many hours with no season question in a cycle, MiniBench questions get extra passes down to the hold kept for last resorts (at most this much) |
| `FB_BUDGET_SEASON_WEIGHT` | `2` | A season question may cost this many MiniBench questions |
| `FB_BUDGET_MIN_SHARE` | `0.15` | The smallest share of questions the plan assumes the sessions will fail to answer |
| `FB_BUDGET_HALF_LIFE_DAYS` | `3` | How fast a past outage stops counting |
| `FB_API_SEARCH_TOOL`, `FB_API_FETCH_TOOL` | `web_search_20260318`, `web_fetch_20260318` | Tool versions for API passes; a refused request falls back to the first versions |
| `FB_MIN_PROB`, `FB_MAX_PROB` | `0.02`, `0.98` | No yes/no forecast is posted outside these |
| `AIB_TOURNAMENT_ID` | (auto) | Force specific tournament ids, comma-separated |

## Run and test

```
uv sync --locked
uv run --with pytest pytest -q          # offline tests, no keys needed
uv run python main.py --mode test_questions --dry-run
uv run python main.py --mode tournament
uv run python main.py --mode rescue_check   # one last-resort pass on a test-area question; needs FB_RESCUE_API_KEY
```

The workflow "Check last-resort forecaster" runs that last command with the repository's secrets.

## Files

- `main.py`: the bot.
- `forecaster/agent.py`: runs one headless agent pass. `forecaster/prompts.py`: method and schemas.
  `forecaster/aggregation.py`: pooling maths. `forecaster/season.py`: finds the current season.
  `forecaster/committed.py`: reads committed forecasts and writes the queue.
  `forecaster/second_look.py`: decides when passes disagree and writes the second-look prompt.
  `forecaster/record.py`: the coverage record and the scorecard.
  `forecaster/api_pass.py`: one research pass through the Claude API, for last-resort forecasts.
  `forecaster/budget.py`: what a last-resort forecast may cost, from the credit left and the record.
- `queue/`: open questions waiting for a forecast (written by the job). `forecasts/`: forecast files
  (written by research sessions); `forecasts/first/`: the first passes of questions that got a
  second look (moved there by the job). `status/`: the coverage record and scorecard (written by the
  job) and a once-a-day note that research sessions are running.
- `tools/check_forecast.py`: checks a forecast file; standard library only.
- `template_bot.py`, `bot_helpers.py`, `integrations/`: from the official
  [Metaculus bot template](https://github.com/Metaculus/metac-bot-template), used for the fallback path.
- `tests/`: unit tests and an offline end-to-end test with a stand-in agent.

## Licence

MIT for the code written for this bot. Template files remain under the terms of the Metaculus template repository.
