#!/usr/bin/env python3
"""Stand-in for the Claude Code CLI in tests. Emits the documented --output-format json shape."""
import json, os, sys, time

argv = sys.argv[1:]
prompt = argv[argv.index("-p") + 1]
schema = json.loads(argv[argv.index("--json-schema") + 1])
log = os.path.join(os.environ.get("TMPDIR", "/tmp"), "fake_claude_calls.jsonl")
with open(log, "a") as f:
    f.write(json.dumps({"argv": argv, "env_keys": sorted(os.environ), "cwd_listing": os.listdir(".")}) + "\n")

if "FAKE_LIMIT" in prompt:
    print(json.dumps({"is_error": True, "subtype": "success", "result": "You've hit your usage limit. Resets at 5pm."}))
    sys.exit(1)
if "FAKE_GARBAGE" in prompt:
    print("not json at all")
    sys.exit(1)
if "FAKE_SLOW" in prompt:
    time.sleep(30)

props = schema["properties"]
tail = {"rationale": "Base rate 20%, recent evidence pushes up.", "key_evidence": ["2026-12-18: thing happened"], "sources": ["https://example.org/a"]}
if "probability_yes_percent" in props:
    out = {"probability_yes_percent": 30.0, **tail}
elif "options" in props:
    out = {"options": [{"option": "Option Red", "probability_percent": 70}, {"option": "blue", "probability_percent": 30}], **tail}
elif "date" in props["percentiles"]["items"]["properties"]:
    out = {"percentiles": [{"percentile": p, "date": d} for p, d in [(10, "2027-02-01"), (50, "2027-04-01"), (90, "2027-08-01")]], **tail}
else:
    out = {"percentiles": [{"percentile": p, "value": v} for p, v in [(5, 10), (10, 12), (20, 15), (50, 22), (80, 30), (90, 36), (95, 41)]], **tail}
print(json.dumps({"is_error": False, "subtype": "success", "result": "done", "structured_output": out, "total_cost_usd": 0.12, "num_turns": 9}))
