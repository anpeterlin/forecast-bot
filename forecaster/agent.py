"""Runs one independent research-and-forecast pass with the Claude Code CLI in headless mode.

Each pass is a separate `claude -p` process that does its own web research and
returns schema-validated JSON. Safety properties that matter here:

* The agent gets only the WebSearch and WebFetch tools. It cannot run shell
  commands or read files, so text on a web page cannot make it reveal a secret.
* The child process receives a scrubbed environment: the Claude credential and
  the basics the CLI needs, and nothing else (no Metaculus token, no other keys).
* It runs in an empty temporary directory with no MCP servers.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

# Variables the child may inherit. Everything else is dropped.
_PASS_THROUGH = (
    "PATH", "LANG", "LC_ALL", "TZ", "TMPDIR",
    "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY",
    "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy",
    "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE", "SSL_CERT_DIR",
)
_LIMIT_MARKERS = ("usage limit", "rate limit", "rate_limit", "session limit", "hit your limit", "overloaded", "quota")


class AgentError(RuntimeError):
    """The agent pass produced no usable forecast."""


class AgentUnavailable(AgentError):
    """The agent cannot run at all right now (no CLI, no credential, plan limit reached)."""


@dataclass
class AgentConfig:
    binary: str = field(default_factory=lambda: os.getenv("FB_CLAUDE_BIN", "claude"))
    model: str = field(default_factory=lambda: os.getenv("FB_MODEL", "fable"))
    fallback_model: str = field(default_factory=lambda: os.getenv("FB_FALLBACK_MODEL", "opus,sonnet"))
    effort: str = field(default_factory=lambda: os.getenv("FB_EFFORT", "high"))
    timeout_s: int = field(default_factory=lambda: int(os.getenv("FB_AGENT_TIMEOUT_S", "900")))
    concurrency: int = field(default_factory=lambda: int(os.getenv("FB_AGENT_CONCURRENCY", "3")))


def agent_credentials_present() -> bool:
    return bool(os.getenv("CLAUDE_CODE_OAUTH_TOKEN") or os.getenv("ANTHROPIC_API_KEY"))


def build_command(prompt: str, schema: dict[str, Any], cfg: AgentConfig) -> list[str]:
    cmd = [
        cfg.binary, "-p", prompt,
        "--output-format", "json",
        "--json-schema", json.dumps(schema),
        "--tools", "WebSearch,WebFetch",
        "--allowedTools", "WebSearch,WebFetch",
        "--permission-mode", "dontAsk",
        "--permission-prompts", "none",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--model", cfg.model,
    ]
    if cfg.fallback_model:
        cmd += ["--fallback-model", cfg.fallback_model]
    if cfg.effort:
        cmd += ["--effort", cfg.effort]
    return cmd


def scrubbed_env(home: str) -> dict[str, str]:
    env = {k: os.environ[k] for k in _PASS_THROUGH if os.environ.get(k)}
    env["HOME"] = home
    env["CLAUDE_CONFIG_DIR"] = os.path.join(home, ".claude")
    env["DISABLE_AUTOUPDATER"] = "1"
    env["DISABLE_TELEMETRY"] = "1"
    return env


_semaphore: asyncio.Semaphore | None = None
_unavailable_reason: str | None = None  # set once per process so we stop retrying a dead path


def _sem(cfg: AgentConfig) -> asyncio.Semaphore:
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(max(1, cfg.concurrency))
    return _semaphore


def reset_state() -> None:
    """For tests."""
    global _semaphore, _unavailable_reason
    _semaphore, _unavailable_reason = None, None


async def run_agent(prompt: str, schema: dict[str, Any], cfg: AgentConfig | None = None) -> dict[str, Any]:
    """Run one pass and return {"output": <schema object>, "cost_usd": float, "text": str}."""
    global _unavailable_reason
    cfg = cfg or AgentConfig()
    if _unavailable_reason:
        raise AgentUnavailable(_unavailable_reason)
    if not agent_credentials_present():
        _unavailable_reason = "no CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY set"
        raise AgentUnavailable(_unavailable_reason)
    if shutil.which(cfg.binary) is None and not os.path.isfile(cfg.binary):
        _unavailable_reason = f"Claude Code CLI not found ({cfg.binary})"
        raise AgentUnavailable(_unavailable_reason)

    async with _sem(cfg):
        workdir = tempfile.mkdtemp(prefix="ss-agent-")
        try:
            proc = await asyncio.create_subprocess_exec(
                *build_command(prompt, schema, cfg),
                cwd=workdir,
                env=scrubbed_env(workdir),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                out, err = await asyncio.wait_for(proc.communicate(), timeout=cfg.timeout_s)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                raise AgentError(f"agent pass timed out after {cfg.timeout_s}s")
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    stdout = out.decode("utf-8", "replace").strip()
    stderr = err.decode("utf-8", "replace").strip()
    try:
        payload = json.loads(stdout)
    except json.JSONDecodeError:
        blob = (stdout + " " + stderr)[-600:]
        if any(m in blob.lower() for m in _LIMIT_MARKERS):
            _unavailable_reason = f"plan or rate limit: {blob[-200:]}"
            raise AgentUnavailable(_unavailable_reason)
        raise AgentError(f"agent returned non-JSON output (exit {proc.returncode}): {blob}")

    text = str(payload.get("result") or "")
    if payload.get("is_error"):
        low = text.lower()
        if any(m in low for m in _LIMIT_MARKERS) or "authentication" in low or "log in" in low or "login" in low:
            _unavailable_reason = f"agent unavailable: {text[:200]}"
            raise AgentUnavailable(_unavailable_reason)
        raise AgentError(f"agent run errored: {text[:300]}")
    output = payload.get("structured_output")
    if not isinstance(output, dict):
        raise AgentError(f"agent finished without structured output: {text[:300]}")
    return {"output": output, "cost_usd": float(payload.get("total_cost_usd") or 0.0), "text": text}
