"""Throwaway, read-only: when do the tournament's questions open, close and get scored? Posts nothing."""
import json, warnings
warnings.filterwarnings("ignore")
from forecasting_tools import MetaculusClient
client = MetaculusClient()
for tid in (33121, "minibench", "bot-testing-area"):
    try:
        found = client.get_all_open_questions_from_tournament(tid)
    except Exception as e:
        print("TIMING", tid, "could not list:", type(e).__name__, str(e)[:120]); continue
    print("TIMING", tid, "open questions:", len(found))
    for q in found[:6]:
        qj = (q.api_json or {}).get("question", {}) or {}
        times = {k: v for k, v in qj.items() if any(w in k for w in ("time", "weight", "scor", "default_score", "include_bots"))}
        print("TIMING", tid, json.dumps({"id": q.id_of_question, "type": qj.get("type"), "already_forecasted": q.already_forecasted, **times}, default=str)[:900])
