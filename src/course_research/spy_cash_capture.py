"""Reproduce the frozen SPY and cash factors from local source captures."""
from bisect import bisect_right
import csv
from datetime import date
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path

import exchange_calendars as xc

from .portfolio_input import EXECUTION_FIELDS


def _read_fixings(body, key):
    rows = json.loads(body)["refRates"]
    values = {date.fromisoformat(row["effectiveDate"]): float(row[key]) for row in rows}
    if len(values) != len(rows) or not all(isfinite(x) for x in values.values()):
        raise ValueError("Fed de New York : dates dupliquées ou valeurs non finies.")
    return values


def rebuild_spy_cash(spy_bytes, index_bytes, rate_bytes, first, last):
    """Return execution CSV bytes and the reconciliation counters used by the original lot."""
    calendar = xc.get_calendar("XNYS", start=first, end=last)
    sessions = [d.date() for d in calendar.sessions_in_range(first, last)]
    source = csv.DictReader(StringIO(spy_bytes.decode("utf-8-sig"), newline=""))
    quotes = {}
    for row in source:
        day = date.fromisoformat(row["date"][:10])
        if sessions[0] <= day <= sessions[-1]:
            if day in quotes or float(row["splitFactor"]) != 1:
                raise ValueError("SPY : doublon ou split dans la fenêtre du flux gelé.")
            quotes[day] = row
    if list(quotes) != sessions:
        raise ValueError("SPY : les séances du flux gelé doivent être complètes et ordonnées.")

    level = _read_fixings(index_bytes, "index")
    rates = _read_fixings(rate_bytes, "percentRate")
    fixings = sorted(level)
    if (level.keys() != rates.keys() or len(fixings) < 2 or min(level.values()) <= 0
            or fixings[0] != sessions[0] or fixings[-1] != sessions[-1]
            or max((b - a).days for a, b in zip(fixings, fixings[1:])) > 5):
        raise ValueError("Cash USD : calendriers SOFR ou niveaux du SOFR Index incompatibles.")

    def accrue(a, b):
        return level[a] * (1 + rates[a] * (b - a).days / 36000)

    error = max(abs(accrue(a, b) - level[b]) for a, b in zip(fixings, fixings[1:]))
    if error > 1.6e-8:
        raise ValueError("Cash USD : écart SOFR / SOFR Index supérieur à la tolérance d’origine.")
    aligned = {
        day: level[day] if day in level else accrue(fixings[bisect_right(fixings, day) - 1], day)
        for day in sessions
    }
    if not all(isfinite(value) and value > 0 for value in aligned.values()):
        raise ValueError("Cash USD : un niveau raccordé est non positif ou non fini.")

    output = StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(EXECUTION_FIELDS)
    for a, b in zip(sessions, sessions[1:]):
        mark = float(quotes[a]["open"])
        next_mark, distribution = (float(quotes[b][name]) for name in ("open", "divCash"))
        if not (all(isfinite(x) for x in (mark, next_mark, distribution))
                and min(mark, next_mark) > 0 and distribution >= 0):
            raise ValueError("SPY : prix d’ouverture ou distribution invalide.")
        stock, cash = (next_mark + distribution) / mark, aligned[b] / aligned[a]
        if not (isfinite(stock) and isfinite(cash) and min(stock, cash) > 0):
            raise ValueError("Facteur total SPY ou cash non positif ou non fini.")
        writer.writerow([a, quotes[a]["open"], repr(stock), repr(cash)])
    last_day = sessions[-1]
    writer.writerow([last_day, quotes[last_day]["open"], "", ""])
    return output.getvalue().encode("utf-8"), {
        "fixings": len(fixings), "sessions": len(sessions), "factors": len(sessions) - 1,
        "missing_fixing_sessions_bridged": sum(day not in level for day in sessions),
        "max_index_reconciliation_error": error,
    }


def verify_original_cash_capture(cash_manifest, spy_manifest):
    """Verify the offline reconstruction against the frozen execution file before any fit."""
    cash_root, spy_root = cash_manifest.parent, spy_manifest.parent
    receipt = json.loads((cash_root / "source_receipt.json").read_text())
    study = json.loads(cash_manifest.read_text())
    spy = json.loads(spy_manifest.read_text())["prices"]["SPY"]
    captures = [(spy_root / spy["path"], receipt["source_spy_sha256"])]
    public = Path(__file__).resolve().parents[2] / "data"
    for series in ("nyfed_sofrai", "nyfed_sofr"):
        local = cash_root / f"{series}.json"
        path = local if local.exists() else public / local.name
        captures.append((path, receipt[f"{series}_sha256"]))
    contents = []
    for path, digest in captures:
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Capture d’origine différente pour {path.name}.")
        contents.append(data)
    serialized, counts = rebuild_spy_cash(*contents, "2021-01-04", "2026-11-16")
    expected = study["execution"]
    if (sha256(serialized).hexdigest() != expected["sha256"]
            or serialized != (cash_root / expected["path"]).read_bytes()
            or any(receipt[key] != value for key, value in counts.items())):
        raise ValueError("Le flux d’exécution SPY–cash reconstruit diffère de la capture d’origine.")
    return {"octets_identiques": True, "execution_sha256": expected["sha256"], **counts}
