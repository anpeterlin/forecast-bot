"""Throwaway measurement: can a GitHub runner read the pages that questions name? Standard library only, no secrets."""
import html, json, re, sys, time, urllib.error, urllib.request, urllib.robotparser
from urllib.parse import urlsplit

UA = "forecast-bot/1.0 (+https://github.com/anpeterlin/forecast-bot)"
robots = {}

def allowed(url):
    parts = urlsplit(url)
    root = f"{parts.scheme}://{parts.netloc}"
    if root not in robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            req = urllib.request.Request(root + "/robots.txt", headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=10) as r:
                rp.parse(r.read(500_000).decode("utf-8", "replace").splitlines())
            robots[root] = rp
        except Exception:
            robots[root] = None  # no readable robots file: nothing forbids the page
    rp = robots[root]
    return True if rp is None else rp.can_fetch(UA, url)

def text_of(raw, ctype):
    if "html" not in ctype and "text" not in ctype and "json" not in ctype and "xml" not in ctype:
        return ""
    s = raw.decode("utf-8", "replace")
    s = re.sub(r"(?is)<(script|style|noscript|svg|head)\b.*?</\1>", " ", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    return " ".join(html.unescape(s).split())

rows = []
for item in json.load(open("tools/_livetest/urls.json")):
    url = item["url"]; row = {"qid": item["qid"], "url": url[:110]}
    try:
        row["robots"] = allowed(url)
        if row["robots"]:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8", "Accept-Language": "en"})
            t = time.time()
            with urllib.request.urlopen(req, timeout=20) as r:
                raw = r.read(2_000_000); ctype = r.headers.get("Content-Type", "")
                row.update(status=r.status, type=ctype.split(";")[0], bytes=len(raw), text=len(text_of(raw, ctype)), secs=round(time.time() - t, 1))
    except urllib.error.HTTPError as e:
        row.update(status=e.code)
    except Exception as e:
        row.update(error=f"{type(e).__name__}: {str(e)[:80]}")
    rows.append(row); print(json.dumps(row), flush=True)
ok = [r for r in rows if r.get("status") == 200 and (r.get("text", 0) >= 500 or r.get("type") == "application/pdf")]
qs = {r["qid"] for r in rows}; okq = {r["qid"] for r in ok}
print(f"SUMMARY pages {len(rows)} readable {len(ok)} | questions with pages {len(qs)} with at least one readable {len(okq)}")
