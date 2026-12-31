"""The credit plan: what the record says about the sessions, and what a last-resort forecast may cost."""
from datetime import datetime, timedelta, timezone

import pytest

from forecaster import budget, record
from forecaster.budget import FULL, LEAN, STANDARD, Outlook, Plan

NOW = datetime(2026, 12, 28, 13, 0, tzinfo=timezone.utc)
END = datetime(2027, 1, 25, tzinfo=timezone.utc)


def entry(hours_ago, status="posted", tournament="minibench", **more):
    closes = NOW - timedelta(hours=hours_ago)
    return dict({"status": status, "tournament": tournament, "first_seen": (closes - timedelta(hours=2.8)).isoformat(), "close_time": closes.isoformat()}, **more)


def ledger_of(*entries, **more):
    return dict({"questions": {str(i): e for i, e in enumerate(entries, 1)}}, **more)


def test_a_season_question_may_cost_two_minibench_ones():
    assert budget.weight("minibench") == 1.0 and budget.weight("MiniBench") == 1.0
    assert budget.weight(33121) == 2.0 and budget.weight("acx-2027") == 2.0


def test_sessions_are_down_when_none_of_the_latest_closings_was_theirs():
    assert not budget.sessions_down(ledger_of(), NOW)
    assert not budget.sessions_down(ledger_of(entry(1, "missed")), NOW)                      # one miss is not an outage
    assert budget.sessions_down(ledger_of(entry(2, "missed"), entry(1, "missed")), NOW)
    rescued = entry(1, "posted", last_resort={"model": "claude-fable-5-2"})
    assert budget.sessions_down(ledger_of(entry(2, "missed"), rescued), NOW)                 # the job's own answer is not a session's
    assert not budget.sessions_down(ledger_of(entry(3, "missed"), entry(2, "missed"), entry(1, "posted")), NOW)
    # only the latest three count: a session answer five hours ago says nothing about now
    assert budget.sessions_down(ledger_of(entry(5, "posted"), entry(3, "missed"), entry(2, "missed"), entry(1, "missed")), NOW)
    assert not budget.sessions_down(ledger_of(entry(9, "missed"), entry(8, "missed")), NOW)   # too long ago to judge by
    # a refreshed tournament is not the sessions' three-hour work
    assert not budget.sessions_down(ledger_of(entry(2, "missed", "33131"), entry(1, "missed", "33131")), NOW, skip=[33131])
    assert not budget.sessions_down(ledger_of(entry(-1, "waiting"), entry(-2, "waiting")), NOW)  # still open: nothing to judge yet


def test_the_outlook_reads_demand_and_recent_failures_off_the_record():
    empty = budget.outlook(ledger_of(), NOW, END)
    assert empty.share == budget.MIN_SHARE and empty.units_per_day == 0 and empty.units_left == 0
    assert empty.days_left == pytest.approx(27.4583, abs=0.001)

    healthy = budget.outlook(ledger_of(*[entry(12 * i + 1, tournament="33121") for i in range(20)]), NOW, END)
    assert healthy.share == budget.MIN_SHARE                                 # never planned for fewer failures than the floor
    days_on_record = (19 * 12 + 1 + 2.8) / 24
    assert healthy.units_per_day == pytest.approx(20 * 2 / days_on_record, rel=0.001)     # twenty season questions, two units each
    assert healthy.units_left == pytest.approx(healthy.share * healthy.units_per_day * healthy.days_left, rel=0.001)

    answered = [entry(12 * i + 30, tournament="33121") for i in range(20)]
    outage = budget.outlook(ledger_of(*answered, *[entry(0.5 * i + 0.5, "missed") for i in range(25)]), NOW, END)
    assert 0.6 < outage.share < 0.9 and outage.units_left > 5 * healthy.units_left

    # the same outage a week later, with the sessions answering since: it has mostly stopped counting
    later = NOW + timedelta(days=7)
    since = [{"status": "posted", "tournament": "33121", "first_seen": (later - timedelta(hours=6 * i + 4)).isoformat(),
              "close_time": (later - timedelta(hours=6 * i + 1)).isoformat()} for i in range(28)]
    recovered = budget.outlook(ledger_of(*[entry(0.5 * i + 0.5, "missed") for i in range(25)], *since), later, END)
    assert recovered.share < 0.3 < outage.share

    pulse = [entry(1, "missed", "33131"), entry(2, "missed", "33131")]
    assert budget.outlook(ledger_of(*pulse), NOW, END, skip=["33131"]) == empty   # a refreshed tournament is not the fallback's business


def test_the_cost_of_a_size_is_learned_from_the_record():
    assert [budget.expected_cost(ledger_of(), s) for s in (LEAN, STANDARD, FULL)] == [0.45, 0.60, 0.80]
    # the record as it stood on 28 December 2026: rows without a size were made with the first tool versions and do not count
    rows = [{"posted": True, "passes": 2, "usd": 3.2813}, {"posted": True, "passes": 2, "usd": 4.6332}, {"posted": True, "passes": 2, "usd": 5.0662},
            {"posted": True, "passes": 2, "usd": 3.9613}, {"posted": False, "passes": 0, "usd": 0.4}]
    extra = [{"used": True, "usd": 2.1223}, {"used": True, "usd": 1.2081}, {"used": False, "usd": 0.2}]
    old = ledger_of(last_resort=rows, api_extra=extra)
    assert budget.expected_cost(old, FULL) == 0.80 and budget.expected_cost(old, LEAN) == 0.45
    lean = ledger_of(last_resort=[{"posted": True, "passes": 1, "usd": u, "size": "lean"} for u in (0.41, 0.48, 0.52)])
    assert budget.expected_cost(lean, LEAN) == 0.48 and budget.expected_cost(lean, FULL) == 0.80
    two = ledger_of(last_resort=[{"posted": True, "passes": 1, "usd": 0.4, "size": "lean"}] * 2)
    assert budget.expected_cost(two, LEAN) == 0.45                               # two passes are too few to go by
    mixed = ledger_of(last_resort=[{"posted": True, "passes": 2, "usd": 1.30, "size": "full"}, {"posted": False, "passes": 0, "usd": 0.3, "size": "full"}],
                      api_extra=[{"used": True, "usd": 0.55, "size": "full"}, {"used": True, "usd": 0.71, "size": "full"}, {"used": False, "usd": 0.1, "size": "full"}])
    assert budget.expected_cost(mixed, FULL) == 0.65                             # per pass, over last resorts and extra passes that were used


def test_the_plan_gives_each_question_what_the_credit_affords():
    nothing = ledger_of()
    quiet = Outlook(share=0.3, units_per_day=14, days_left=27, units_left=140)   # $96 over 140 units: 69 cents a unit
    assert budget.plan_rescue(nothing, 98.0, quiet, "minibench") == Plan(STANDARD, 1, 0.60)
    assert budget.plan_rescue(nothing, 98.0, quiet, 33121) == Plan(FULL, 1, 0.80)             # $1.37: one full pass, not two
    calm = Outlook(share=0.15, units_per_day=4, days_left=17, units_left=10)     # $9.60 a unit
    assert budget.plan_rescue(nothing, 98.0, calm, "minibench") == Plan(FULL, 1, 0.80)        # MiniBench never gets two
    assert budget.plan_rescue(nothing, 98.0, calm, 33121) == Plan(FULL, 2, 1.60)
    outage = Outlook(share=0.74, units_per_day=14, days_left=27, units_left=250)  # $78 over 250 units: 31 cents a unit
    assert budget.plan_rescue(nothing, 80.0, outage, "minibench") == Plan(LEAN, 1, 0.45)      # short of a lean pass: still answered, leanly
    assert budget.plan_rescue(nothing, 80.0, outage, 33121) == Plan(STANDARD, 1, 0.60)        # 62 cents for a season question
    # the questions waiting right now are never planned for as fewer than they are
    start = Outlook(share=0.15, units_per_day=0, days_left=27, units_left=0)
    assert budget.plan_rescue(nothing, 6.0, start, "minibench", waiting_units=12) == Plan(LEAN, 1, 0.45)
    assert budget.plan_rescue(nothing, 6.0, start, "minibench", waiting_units=2) == Plan(FULL, 1, 0.80)
    # a size the record shows to cost more than estimated is chosen less readily
    dear = ledger_of(last_resort=[{"posted": True, "passes": 1, "usd": 1.90, "size": "standard"}] * 3)
    assert budget.plan_rescue(dear, 98.0, quiet, "minibench") == Plan(LEAN, 1, 0.45)
    # and once the record shows every size costing about the same, the fullest is taken
    flat = ledger_of(last_resort=[{"posted": True, "passes": 1, "usd": 0.41, "size": name} for name in ("lean", "standard", "full") for _ in range(3)])
    assert budget.plan_rescue(flat, 80.0, quiet, "minibench") == Plan(FULL, 1, 0.41)


def test_a_question_goes_unanswered_only_when_the_credit_is_used_up():
    outage = Outlook(share=1.0, units_per_day=30, days_left=27, units_left=800)
    assert budget.plan_rescue(ledger_of(), 0.30, outage, "minibench") == Plan(LEAN, 1, 0.45)  # some credit left: try, the API is the judge
    assert budget.plan_rescue(ledger_of(), 0.15, outage, "minibench") is None
    assert budget.plan_rescue(ledger_of(), -3.0, outage, 33121) is None


def test_the_reserve_is_what_the_fallback_is_expected_to_need():
    assert budget.rescue_reserve(ledger_of(), Outlook(0.15, 20, 20, 60)) == 36.0             # sixty units at a standard pass each
    assert budget.rescue_reserve(ledger_of(), Outlook(0.15, 20, 1, 3)) == 1.8                # and little near the end of the cycle


def test_the_scorecard_says_where_the_fallback_stands(tmp_path, monkeypatch):
    now = datetime.now(timezone.utc)
    hours = lambda h: (now - timedelta(hours=h)).isoformat()
    ledger = {"questions": {str(i): {"status": "missed", "tournament": "minibench", "first_seen": hours(i + 3), "close_time": hours(i)} for i in range(1, 9)},
              "last_resort": [{"at": hours(1), "question_id": 1, "usd": 4.0, "posted": True, "passes": 2}]}
    summary = record.summarise(ledger, now)
    plan = summary["fallback"]
    assert plan["sessions_down_now"] is True and plan["share_sessions_failed_recently"] > 0.8 and plan["credit_left_usd"] == 96.0
    assert plan["a_last_resort_gets"]["minibench"].startswith("1 ") and plan["cost_per_pass_usd"] == {"lean": 0.45, "standard": 0.6, "full": 0.8}
    text = record.scorecard_text(summary)
    assert "Fallback: the sessions failed on about" in text and "look to be down now" in text and "A last resort now gets: MiniBench 1 " in text
