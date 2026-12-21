import asyncio, json, math, os
from datetime import datetime, timezone

import pytest

from forecaster import agent as agent_mod
from forecaster.agent import AgentConfig, AgentError, AgentUnavailable, build_command, run_agent, scrubbed_env
from forecaster.aggregation import aggregate_binary, clean_percentiles, normalize_options
from forecaster.season import pick_season_ids
from forecaster import prompts

FAKE = os.path.join(os.path.dirname(__file__), "fake_claude.py")


# ---------------------------------------------------------------- aggregation
def test_binary_pool_is_log_odds_mean_not_arithmetic():
    pooled = aggregate_binary([0.9, 0.9, 0.5])
    assert 0.80 < pooled < 0.83            # arithmetic mean would be 0.767
    assert math.isclose(aggregate_binary([0.2, 0.2, 0.2]), 0.2, rel_tol=1e-9)

def test_binary_pool_clamps_and_survives_extremes():
    assert aggregate_binary([0.0, 0.0]) == 0.01
    assert aggregate_binary([1.0, 1.0]) == 0.99
    assert aggregate_binary([0.7], extremize=1.5) > 0.7
    with pytest.raises(ValueError):
        aggregate_binary([])

def test_options_are_mapped_floored_and_normalised():
    probs = normalize_options({"Option Red": 70, "blue": 30, "Purple": 50}, ["Red", "Blue", "Green"])
    assert math.isclose(sum(probs.values()), 1.0, rel_tol=1e-9)
    assert probs["Green"] >= 0.0049 and probs["Red"] > probs["Blue"] > probs["Green"]
    flat = normalize_options({}, ["A", "B"])
    assert math.isclose(flat["A"], 0.5) and math.isclose(flat["B"], 0.5)

def test_percentiles_are_sorted_scaled_and_strictly_increasing():
    fixed = clean_percentiles([(90, 30), (10, 12), (50, 12), ("bad", 1), (0.2, 5)])
    ps = [p for p, _ in fixed]; vs = [v for _, v in fixed]
    assert ps == sorted(ps) and all(0 < p < 1 for p in ps)
    assert all(b > a for a, b in zip(vs, vs[1:]))
    with pytest.raises(ValueError):
        clean_percentiles([(10, 1), (20, 2)])


# ---------------------------------------------------------------- season lookup
def test_season_lookup_picks_open_seasons_only():
    projects = [
        {"id": 1, "name": "Fall 2026 FutureEval Bot Tournament", "slug": "fall-futureeval-2026", "start_date": "2026-09-28T00:00:00Z", "forecasting_end_date": "2027-01-06T00:00:00Z"},
        {"id": 2, "name": "Spring 2027 FutureEval Bot Tournament", "slug": "spring-futureeval-2027", "start_date": "2027-01-04T00:00:00Z", "forecasting_end_date": "2027-05-05T00:00:00Z"},
        {"id": 3, "name": "Summer 2026 FutureEval Bot Tournament", "slug": "summer-futureeval-2026", "start_date": "2026-05-18T00:00:00Z", "forecasting_end_date": "2026-09-06T00:00:00Z"},
        {"id": 4, "name": "MiniBench", "slug": "minibench", "start_date": "2026-12-14T00:00:00Z", "forecasting_end_date": "2027-12-31T00:00:00Z"},
        {"id": 5, "name": "Metaculus Cup", "slug": "metaculus-cup", "start_date": "2026-09-01T00:00:00Z", "forecasting_end_date": "2027-01-01T00:00:00Z"},
    ]
    assert pick_season_ids(projects, datetime(2026, 12, 20, tzinfo=timezone.utc)) == [1]
    assert pick_season_ids(projects, datetime(2027, 1, 5, tzinfo=timezone.utc)) == [2, 1]   # overlap week: both
    assert pick_season_ids(projects, datetime(2027, 2, 1, tzinfo=timezone.utc)) == [2]


# ---------------------------------------------------------------- agent runner
@pytest.fixture()
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "test-credential")
    monkeypatch.setenv("METACULUS_TOKEN", "must-not-leak")
    monkeypatch.setenv("OPENROUTER_API_KEY", "must-not-leak-either")
    monkeypatch.setenv("GITHUB_TOKEN", "nor-this")
    agent_mod.reset_state()
    yield AgentConfig(binary=FAKE, timeout_s=5)
    agent_mod.reset_state()

def test_command_restricts_tools_and_requests_schema():
    cmd = build_command("hello", prompts.BINARY_SCHEMA, AgentConfig(binary="claude", model="fable"))
    assert cmd[cmd.index("--tools") + 1] == "WebSearch,WebFetch"
    assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
    assert "--strict-mcp-config" in cmd and "--no-session-persistence" in cmd
    assert "Bash" not in " ".join(cmd[2:])
    json.loads(cmd[cmd.index("--json-schema") + 1])

def test_agent_returns_structured_output_and_child_env_is_scrubbed(cfg, tmp_path):
    res = asyncio.run(run_agent("forecast this", prompts.BINARY_SCHEMA, cfg))
    assert res["output"]["probability_yes_percent"] == 30.0 and res["cost_usd"] == 0.12
    call = json.loads((tmp_path / "fake_claude_calls.jsonl").read_text().splitlines()[-1])
    assert "CLAUDE_CODE_OAUTH_TOKEN" in call["env_keys"]
    for leaked in ("METACULUS_TOKEN", "OPENROUTER_API_KEY", "GITHUB_TOKEN"):
        assert leaked not in call["env_keys"]
    assert call["cwd_listing"] == []          # empty working directory

def test_plan_limit_marks_agent_unavailable_for_the_rest_of_the_run(cfg):
    with pytest.raises(AgentUnavailable):
        asyncio.run(run_agent("FAKE_LIMIT", prompts.BINARY_SCHEMA, cfg))
    with pytest.raises(AgentUnavailable):     # no second process is started
        asyncio.run(run_agent("forecast this", prompts.BINARY_SCHEMA, cfg))

def test_garbage_and_timeout_raise_agent_error(cfg):
    with pytest.raises(AgentError):
        asyncio.run(run_agent("FAKE_GARBAGE", prompts.BINARY_SCHEMA, cfg))
    agent_mod.reset_state()
    slow = AgentConfig(binary=FAKE, timeout_s=1)
    with pytest.raises(AgentError):
        asyncio.run(run_agent("FAKE_SLOW", prompts.BINARY_SCHEMA, slow))

def test_missing_credential_is_unavailable(cfg, monkeypatch):
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(AgentUnavailable):
        asyncio.run(run_agent("forecast this", prompts.BINARY_SCHEMA, cfg))

def test_scrubbed_env_never_contains_other_secrets(monkeypatch):
    monkeypatch.setenv("METACULUS_TOKEN", "x"); monkeypatch.setenv("ASKNEWS_SECRET", "y")
    env = scrubbed_env("/tmp/home")
    assert "METACULUS_TOKEN" not in env and "ASKNEWS_SECRET" not in env and env["HOME"] == "/tmp/home"
