"""Throwaway: show what the run left in queue/ and forecasts/ (no secrets are read)."""
import glob, json, os
for f in sorted(glob.glob("queue/*.json")):
    q = json.load(open(f, encoding="utf-8"))
    keep = {k: q.get(k) for k in ("question_id", "scope", "type", "open_time", "close_time", "range", "passes_wanted", "refresh", "second_look", "last_forecast_time")}
    prompt = q.get("prompt") or ""
    timing = prompt[prompt.find("Timing:"):][:260].replace("\n", " | ") if "Timing:" in prompt else "(no Timing block)"
    print("QUEUE", json.dumps(keep), "| earlier passes:", len(q.get("earlier_passes") or []), "|", timing)
print("FORECAST FILES", sorted(os.path.relpath(p) for p in glob.glob("forecasts/**/*.json", recursive=True))[:60])
