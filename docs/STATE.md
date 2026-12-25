# Working state of the bot

Kept for whoever works on the bot next. Updated 25 December 2026 after the first review.

## Where things stand

- Account: Torquinox-bot on Metaculus. Tournaments: FutureEval Fall 2026 (id 33121, questions
  stop opening about 6 January 2027), MiniBench (two-week rounds, next one starts 28 December 2026),
  Market Pulse 26Q4 (id 33131).
- Source of forecasts: an hourly scheduled Claude session (minute 44, model claude-fable-5-2)
  reads `queue/`, researches, and commits `forecasts/<id>.json`. This job posts them.
- Record so far: 19 tournament questions seen, 18 answered, 1 missed (47501). No answered
  question has resolved yet. `status/scorecard.md` is rewritten every six hours.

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
6. MiniBench questions ask for two passes, not three.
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
