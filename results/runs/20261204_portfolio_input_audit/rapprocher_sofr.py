from bisect import bisect_right
from datetime import date
import http.client
import json
from hashlib import sha256
from pathlib import Path
import math
import sys
import exchange_calendars as xc

start, end = "2021-01-04", "2026-11-16"
base = http.client.HTTPSConnection("markets.newyorkfed.org", timeout=15)

def fetch(kind, key):
    base.request("GET", f"/api/rates/secured/{kind}/search.json?startDate={start}&endDate={end}",
                 headers={"Accept": "application/json"})
    response = base.getresponse()
    print(kind, response.status)
    if response.status != 200:
        raise SystemExit(2)
    raw = response.read(2_000_000)
    rows = json.loads(raw)["refRates"]
    values = {date.fromisoformat(row["effectiveDate"]): float(row[key]) for row in rows}
    assert len(values) == len(rows) and all(math.isfinite(x) for x in values.values())
    return values, sha256(raw).hexdigest()

try:
    level, hash_level = fetch("sofrai", "index")
    rates, hash_rates = fetch("sofr", "percentRate")
except OSError as error:
    print("Connexion NY Fed indisponible :", type(error).__name__)
    raise SystemExit(4)
finally:
    base.close()

fixings = sorted(level)
assert min(fixings).isoformat() == start and max(fixings).isoformat() == end
assert level.keys() == rates.keys() and min(level.values()) > 0
assert max((b-a).days for a,b in zip(fixings,fixings[1:])) <= 5

def accrue(a, b):
    return level[a] * (1.0 + rates[a] * (b - a).days / 36000)

err = max(abs(accrue(a,b) - level[b]) for a,b in zip(fixings,fixings[1:]))
print("Récurrence de l’indice, écart d’arrondi maximal :", err)
assert err <= 1.6e-8

exchange = xc.get_calendar("XNYS", start=start, end=end)
sessions = [v.date() for v in exchange.sessions_in_range(start,end)]
bridged = 0
factors = []
levels = {}
for session in sessions:
    if session in level:
        levels[session] = level[session]
    else:
        pos = bisect_right(fixings, session)
        assert 0 < pos < len(fixings)
        levels[session] = accrue(fixings[pos - 1], session)
        bridged += 1
for a, b in zip(sessions, sessions[1:]):
    factors.append((a, levels[b] / levels[a]))
assert all(math.isfinite(v) and v > 0 for _,v in factors)
out = Path(sys.argv[1])
out.write_text("session,cash_gross\n" + "".join(f"{d},{v:.16g}\n" for d,v in factors))
print(f"{len(fixings)} dates SOFR et indice. {len(sessions)} bornes XNYS, {bridged} dates NYSE sans fixing, {len(factors)} facteurs.")
print("Empreintes des deux réponses et du CSV:", hash_level, hash_rates, sha256(out.read_bytes()).hexdigest())

