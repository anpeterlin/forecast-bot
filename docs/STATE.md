# Working state of the bot

Kept for whoever works on the bot next. Updated 31 December 2026 after the second review (first review: 25 December).

## Where things stand

- Account: Torquinox-bot on Metaculus. Tournaments: FutureEval Fall 2026 (id 33121, questions
  stop opening about 6 January 2027), MiniBench (two-week rounds, next one starts 28 December 2026),
  Market Pulse 26Q4 (id 33131).
- Source of forecasts: an hourly scheduled Claude session (minute 44, model claude-fable-5-2)
  reads `queue/`, researches, and commits `forecasts/<id>.json`. This job posts them.
- Record so far: 19 tournament questions seen, 18 answered, 1 missed (47501). No answered
  question has resolved yet. `status/scorecard.md` is rewritten every six hours.

**Between seasons (31 December 2026).** When the latest season question appeared in this credit cycle and more
than 72 hours ago, the job stops planning credit for the season: every MiniBench question gets an extra pass (two
when the spend is far under an even pace), down to what is held for last resorts. That hold is what it would cost
to answer by last resort every question still expected this cycle, at most $30, so it shrinks as the cycle runs
out. Last resorts may always use the whole credit (see the second review below). It returns to normal when a
season question appears or a new cycle starts.

## What the first review changed (pull requests 8 and 9)

1. Discrete questions with 40 outcomes or fewer are answered one outcome at a time. Percentiles
   on a short list lost 0.1 to 21 baseline points a question in tests, depending on how a pass
   rounded its values.
2. The prompt no longer tells every discrete question that the outcome is a whole number.
   Question 47503 was discrete in steps of 0.01.
3. Pooled numeric forecasts are posted as the plain average of the passes. The framework's
   minimum-probability adjustment used to be applied twice. Worth 0.2 to 0.35 points a question
   in the middle of the forecast, measured on 47502 and 47503.
4. Posted comments name the model actually used. They used to say `metaculus/gpt-4o`.
5. `status/coverage.json` records every question and flags misses; `status/scorecard.md` scores
   resolved questions per pass, pooled, and with and without second looks.
6. MiniBench questions ask for one pass (two until 28 Dec 2026). What a last resort may cost is set by the credit plan (see the second review below).
7. Prompt: named markets to check, work out the underlying number on threshold questions,
   neighbouring ranges in multiple choice, three anchor numbers for numeric spreads.

Verified on live runs on 25 December 2026: the new posting path (test area questions 43326,
46450, 47482), the comment line, the record and the scorecard step.

## Known weak points, most important first

1. **Coverage depends on one shared Claude plan allowance.** The one missed question had no
   research session finish for three hours (00:44 to 02:44 UTC on 25 December). The likely cause,
   not proven, is that other work on the same plan used the allowance up. Metaculus's own analysis
   of the Summer 2026 season found missed questions to be significantly linked to lower scores.
   Built on 25 December (pull request 10): the job now forecasts a question itself when 55 minutes
   or less remain and nothing has been committed, through the Claude API with a key of its own
   (`forecaster/api_pass.py`). ON since 25 December 2026, 20:09 UTC: the repository secret
   `ANTHROPIC_API_KEY` exists and the job log says "Last-resort forecaster: ready".
   Verified live at 20:12 UTC with the workflow "Check last-resort forecaster": one pass with
   claude-fable-5-2 on a test-area question ran in about 30 seconds, used 3 searches and 1 page
   fetch, returned a structured answer, and was posted with its comment. Reported usage: 51,107
   cache-write tokens, 40,072 cache-read tokens, 2,352 output tokens; cost by the code's price
   table $0.64, so a two-pass last resort is about $1.30. The key is paid from the Max plan's
   included API credit ($100 a month, no card charged, API stops when it is used up).
   Not yet checked: the amount the Claude Console itself shows for that pass, and a last resort
   on a real tournament question (the first one will appear in `status/scorecard.md`).
2. **Research runs hourly; questions are open about three hours.** A question gets two real
   attempts. A second scheduled session at minute 14 would double that. It needs the account
   owner's approval to create.
3. **No resolved questions yet,** so no setting has evidence behind it. Decide these from the
   scorecard once about 40 questions have resolved:
   - Passes per question: go from three to two if "first two pooled" is within one point of
     "first passes pooled".
   - Second looks: keep only if "posted" beats "without it".
   - Clamp: tighten from 1%-99% to 2%-98% or 3%-97% if questions posted under 10% resolve Yes
     clearly more often than posted, or the reverse above 90%.
   - Numeric width: widen the prompt's guidance if results fall inside the 10-to-90 range much
     less than 80% of the time; narrow it if much more.
4. **Season paperwork.** A bot has to complete Metaculus's end-of-season survey to be paid a prize.

## Rules worth remembering

- A missed question scores zero; an uninformed forecast scores below zero on average. Never post
  a filler forecast to avoid a miss.
- The tournament scores the forecast standing when the question closes. Posting earlier earns nothing.
- Do not test the bot on open tournament questions and then change it for those questions.
- Never extremize without resolved-question evidence. In two seasons of Metaculus survey data
  extremizing went with lower scores.

## How to check the bot is healthy

1. `status/scorecard.md`: coverage and any missed ids.
2. The Actions page: the job "Forecast on new tournament questions" should succeed every 20 minutes;
   warnings titled "Question missed" or "Forecast not posted" appear on a run's summary page.
3. `status/research-session.json`: its date should be today (UTC).
4. The workflow "Test Bot" posts one test question of each type in the bot testing area.

## Other prizes (decided 25 Dec 2026)

- ACX 2027 contest ($10,000; announcement on astralcodexten.com says AI agents may enter and can win): the job now enters it by
  itself when Metaculus lists it as open and ranks bots in it. Its questions wait three at a time (`FB_EXTRA_QUEUE_LIMIT`).
  ACX scores the forecast standing at a cut-off date (17 Jan in 2026): when the 2027 dates are known, re-forecast every
  ACX question in the last three days before the cut-off, because only the forecast standing then counts.
- Market Pulse 27Q1 (about $7,500): found by itself, as before.
- `status/scorecard.md` lists open prize tournaments the bot is not in. Rule: enter one that ranks bots at its launch, after
  reading its rules; skip one whose forecasting window is more than half gone when scores are time-averaged.
- Animal Futures Tournament (33016, $3,400, bots can win): NOT entered. 51% of its window had gone on 25 Dec 2026, its scores are
  time-averaged, and its prize rule needs forecasts held on two long questions for most of the tournament.
- ACX 2026 (32880): Metaculus does not rank bots in it and its scoring cut-off was 17 Jan 2026. Nothing to do.
- A second forecasting bot: no. One prize-eligible bot per user; extra bots are unranked and unpaid.

## Standing instruction, 25 Dec 2026 17:44 CT: use the whole monthly API credit

Albert: the $100 API credit renews on the 25th and unused credit expires; budget the bot to use the full cap every cycle on
Fable, in whatever way most improves coverage and score, not only as a last resort. Built the same evening (pull request 13):
- Before posting a forecast a session wrote, the job adds its own claude-fable-5-2 passes through the API (`run_extra_passes`
  in main.py). They go into the forecast file (`api_passes`, `pass_sources`) and are pooled, posted and scored like the rest.
- Pace (`extra_tier`): even spending over the cycle. On pace: one pass per new season question, and any file a session left
  short is filled up. $5 behind: MiniBench, one-off contests and the last Market Pulse refresh before a close as well.
  $15 behind: two passes each. $10 is held for last-resort forecasts until the last two days.
- Posting comes first: nothing is added in a run where a waiting forecast closes within 40 minutes.
- Spend is on the scorecard ("API credit"). Estimates come from the code's price table; the Console figure is the real one.
- Not yet seen live: the first extra pass on a real question. Check the posting job's log for "Extra passes:".
- If the cycle is not used up for lack of questions (between seasons), that is expected: there is nothing to forecast.

## Second review, 28 to 31 December 2026 (pull request 15)

What the record showed (status/coverage.json, 57 questions): 31 answered, 26 missed. All 200 runs of the
posting job in the three days before had succeeded. Every miss came from two stretches with no research
session: 3 hours on 25 December (1 question) and 15 hours on 28 December (25 MiniBench questions), when the
job's own fallback answered 4 questions, reached a flat $15 daily limit and stopped with about $80 of the
cycle's credit unused. Metaculus ranks bots on the sum of their scores, so a missed question is points lost
outright, and its results posts name coverage first among what separates bots.

Passes of one question agree closely. Over the 16 yes/no questions with two or more passes the middle
spread was 0.26 in log-odds, and pooling was worth about 0.4 points on the typical question; one question
in 16 had a pass far from the others (20% against 91% and 93%). On 8 numeric questions no pass's median fell
outside another pass's 10-to-90 range. So more passes are insurance against the odd bad pass, not a steady
gain, and nothing in the record supports widening or narrowing the numeric ranges yet.

Changed:

1. **Credit plan for the fallback** (`forecaster/budget.py`). The flat daily, monthly and MiniBench limits are
   gone; a $45 daily stop stays as a guard against a fault. Each last resort gets the richest pass the credit
   affords: lean (4 searches, 2 pages), standard (6, 4) or full (10, 8), one pass, or two full ones on a
   season question when last resorts are rare. The plan reads the record for questions asked per day, the
   share the sessions failed on lately (recent days count for more, never under 15%) and the credit left.
   A question goes unanswered only when the credit is used up. Replayed on the record of 28 December (a run
   every 20 minutes, every pass succeeding), it answers all 29 MiniBench questions that closed by 16:00 UTC
   and two more still open then: 31 forecasts for about $18 at the estimated pass costs, against 4 answered
   for $16.94.
2. **Outage window.** When no session answered the questions that closed most recently, the job steps in
   with 80 minutes left, not 55: four runs at a question, not two, so a late run of GitHub's schedule does
   not cost the question. Last resorts run four at a time, up to eight a run (three, one after another,
   before). A question is started with as little as 8 minutes left (12 before).
3. **Cheaper API passes.** Tool versions web_search_20260318 and web_fetch_20260318: Claude filters results
   with code before they reach its context. Measured live on 28 December, one pass of each size on test
   question 43329: lean $0.41 (4 searches, 1 page), standard $0.38 (6, 0), full $0.41 (9, 4); each wrote
   16,000 to 20,000 tokens to the cache. The first check on 25 December, with the first tool versions, wrote
   51,000 tokens for 3 searches and 1 page ($0.64), and the six full passes on tournament questions cost
   $1.21 to $2.53 each. A tournament question may take more than the test question; the record will show.
   The API counts `max_uses` per request, so a pass continued over several requests could run past its
   limits; each request now gets only what the pass has left. If the API refuses the newer versions the pass
   falls back to the first ones.
4. **Extra passes** are full size (it costs about what a lean one does) and wait while the fallback is
   expected to need the credit.
5. **Clamp 2% to 98%** (1% to 99% before): 99% instead of 98% wins 1 point when right and loses 69 when wrong.
6. **Prompt.** Each pass is told to open the resolving source itself and what to try if it will not open,
   and yes/no passes are given the series' base rate (67% No in Spring 2026, 62% in Summer 2026).
7. **Record.** Each API pass's size, tokens, searches and pages are kept, so the cost of each size is learned;
   resolved questions keep the raw pooled forecast (`pool_p_yes`, `pool_cumulative`), and the scorecard
   splits yes/no scores by outcome and shows where the fallback stands.

Decided against, with reasons:

- Automatic recalibration (Platt scaling or widening). Bot makers who tried it on a season's data removed it
  or never had enough resolved questions (Metaculus, strategy advice post, 15 Dec 2026). The data it needs is
  now kept. Decide from about 60 resolved questions, by type and by outcome.
- Fewer than three passes on season questions. The record supports it (see above), but the decision rule set
  on 25 December waits for resolved questions, and a season is where the money is.
- A second hourly research session. It would not have prevented either outage: both were the plan allowance.

Not yet seen live: a pass with the newer tools on a tournament question (the cost figures in `budget.py`
are estimates until three passes of a size are on record), several last resorts side by side, and the outage
window. The three live checks of 28 December cost about $1.20 that the record does not show (the check
workflow does not write the record).

Sources: Metaculus, "FutureEval Summer 2026 results" (1 Dec 2026), "FutureEval Spring results" (9 Sep 2026),
"Strategy advice from AI forecasting bot makers, Summer 2026" (15 Dec 2026); Claude Platform documentation,
web search tool, web fetch tool and thinking pages (read 28 Dec 2026).
