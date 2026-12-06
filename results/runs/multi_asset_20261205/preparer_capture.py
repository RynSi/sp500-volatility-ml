from datetime import date
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import csv
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import exchange_calendars as xc

repo, lab = (Path(arg).resolve() for arg in sys.argv[1:3])
os.umask(0o077)
dest = repo / "data/licencie/multi_asset_20261205"
if dest.exists():
    raise SystemExit("Une capture est déjà présente. Vérifier ses pièces avant toute autre acquisition.")
cfg_path = repo / "configs/multi_asset.json"
cfg = json.loads(cfg_path.read_text())
assert cfg["assets"] == ["SPY", "BND", "GLD"]
source_dir = lab / "data/raw/tiingo/20260926_history"
catalog = json.loads((lab / "data/catalogues/tiingo_48_20260927/collection.json").read_text())["instruments"]
expected = [
    day.date().isoformat()
    for day in xc.get_calendar("XNYS", start=cfg["first_input"], end=cfg["last_input"]).sessions
    if cfg["first_input"] <= day.date().isoformat() <= cfg["last_input"]
]
assert len(expected) == 1476 and expected[0] == "2020-12-31" and expected[-1] == "2026-11-16"
start_overlap, end_snapshot = "2026-09-01", "2026-09-25"
expected_history = [d for d in expected if d <= end_snapshot]
expected_api = [d for d in expected if d >= start_overlap]
overlap = [d for d in expected_api if d <= end_snapshot]
tail = [d for d in expected_api if d > end_snapshot]
assert (len(expected_history), len(overlap), len(tail)) == (1440, 18, 36)
fieldnames = ["date", "open", "close", "divCash", "splitFactor"]

def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()

def select_rows(data, first, last):
    rows = {}
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""))
    assert set(fieldnames) <= set(reader.fieldnames)
    for row in reader:
        key = date.fromisoformat(row["date"][:10]).isoformat()
        if first <= key <= last:
            if key in rows:
                raise ValueError(f"Séance dupliquée : {key}")
            values = {name: Decimal(row[name]) for name in fieldnames[1:]}
            if any(not v.is_finite() or (v < 0 if field == "divCash" else v <= 0) for field, v in values.items()):
                raise ValueError(f"Valeur EOD invalide : {key}")
            rows[key] = row
    return rows

names = ("TIINGO_API_KEY", "Tiingo_API_KEY", "Tiingo_key_API", "TIINGO_API_TOKEN")
dotenv = {}
for line in (lab / ".env").read_text().splitlines():
    match = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z_0-9]*)\s*=\s*(.*?)\s*$", line)
    if match is not None and match[1] in names:
        dotenv[match[1]] = match[2].strip("\"'")
token = next((os.environ.get(name) or dotenv.get(name) for name in names
              if os.environ.get(name) or dotenv.get(name)), None)
if token is None:
    raise SystemExit("Aucun jeton Tiingo configuré pour ce raccordement.")

forecasts = repo.parent / "sp500-volatility-ml/results/predictions_local.csv"
attestation = json.loads((repo / "results/cles_historiques.json").read_text())
forecast_hash = fingerprint(forecasts)
assert forecast_hash == attestation["source_sha256"]["predictions_local.csv"]

dest.parent.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix=".multi-20261205-", dir=dest.parent) as tmp:
    staging = Path(tmp) / "bundle"
    staging.mkdir()
    api_dir = staging / "responses"
    api_dir.mkdir()
    price_specs, controls = {}, {}
    tolerance = Decimal("1e-8")
    bnd_exact = Decimal(str(cfg["verified_bnd_distribution"]["per_share_usd"]))
    for asset in cfg["assets"]:
        historical = source_dir / asset / "eod.raw.csv"
        historical_hash = fingerprint(historical)
        if historical_hash != catalog[asset]["raw_sha256"]:
            raise ValueError(f"{asset} : empreinte du fichier historique inattendue.")
        old = select_rows(historical.read_bytes(), expected[0], end_snapshot)
        if list(old) != expected_history:
            raise ValueError(f"{asset} : ordre ou calendrier de l’archive incompatible.")
        connection = http.client.HTTPSConnection("api.tiingo.com", timeout=15)
        endpoint = f"/tiingo/daily/{asset}/prices?startDate={start_overlap}&endDate={expected[-1]}&format=csv"
        try:
            connection.request("GET", endpoint, headers={"Authorization": "Token " + token, "Accept": "text/csv"})
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"{asset} : réponse API {response.status}")
            content = response.read(180001)
        finally:
            connection.close()
        if not content or len(content) > 180000:
            raise ValueError(f"{asset} : taille de réponse inattendue.")
        api_raw = api_dir / f"{asset}.csv"
        api_raw.write_bytes(content)
        new = select_rows(content, start_overlap, expected[-1])
        if list(new) != expected_api:
            raise ValueError(f"{asset} : calendrier EOD du complément incompatible.")
        exceptions = []
        for session in overlap:
            for field in fieldnames[1:]:
                previous, latest = Decimal(old[session][field]), Decimal(new[session][field])
                if abs(previous - latest) <= tolerance:
                    continue
                is_confirmed_rounding = (
                    asset == "BND" and session == cfg["verified_bnd_distribution"]["ex_date"]
                    and field == "divCash" and abs(previous - bnd_exact) <= tolerance
                    and abs(latest - bnd_exact.quantize(Decimal("0.0001"))) <= tolerance
                )
                if not is_confirmed_rounding:
                    raise ValueError(f"{asset} : divergence imprévue sur {session}, champ {field}.")
                exceptions.append({"date": session, "field": field, "resolution": "conservation de la précision Vanguard dans la capture"})
        export = staging / f"{asset}.csv"
        joined = old | {session: new[session] for session in tail}
        assert list(joined) == expected
        with export.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(joined.values())
        price_specs[asset] = {
            "path": export.name, "sha256": fingerprint(export),
            "source": f"Tiingo EOD brut USD {asset}. Capture du laboratoire, puis complément API jusqu'au 16 novembre 2026.",
        }
        controls[asset] = {
            "source_snapshot_sha256": historical_hash, "response_sha256": fingerprint(api_raw),
            "rows_snapshot_used": len(old), "rows_api_used": len(tail), "rows_final": len(joined),
            "common_sessions_checked": len(overlap), "exception_verified": exceptions,
            "splits_in_export": sum(Decimal(row["splitFactor"]) != 1 for row in joined.values()),
            "distributions_in_export": sum(Decimal(row["divCash"]) > 0 for row in joined.values()),
        }
    target_forecasts = staging / "predictions_local.csv"
    shutil.copyfile(forecasts, target_forecasts)
    assert fingerprint(target_forecasts) == forecast_hash
    cfg_hash = fingerprint(cfg_path)
    auth = "Confirmation écrite de l’utilisateur dans le chat du 5 décembre 2026, pour le backtest local : « tout est autorisé pour le backtest »."
    receipt = {
        "date": "2026-12-05", "scope": "spx_forecasts_spy_bnd_gld_educational_portfolio",
        "authorization": auth, "scope_limit": "Raccordement, calcul local et restitution à l'utilisateur. Aucune diffusion publique attribuée à cette confirmation.",
        "first_session": expected[0], "last_session": expected[-1], "required_sessions": len(expected),
        "config_sha256": cfg_hash, "forecasts_sha256": forecast_hash,
        "overlap_tolerance_abs": str(tolerance), "controls": controls,
    }
    manifest = {
        "scope": receipt["scope"], "price_contract": "USD_raw_EOD_open_close_divCash_splitFactor",
        "config_sha256": cfg_hash,
        "rights": {"forecasts": auth, "market_data": auth, "derived_aggregates": "Restitution locale sous la confirmation écrite de l’utilisateur."},
        "forecasts": {"path": target_forecasts.name, "sha256": forecast_hash,
                      "source": "Export historique attesté du devoir SPX, repris sans recalcul."},
        "prices": price_specs,
    }
    for filename, obj in (("source_receipt.json", receipt), ("manifest.json", manifest)):
        (staging / filename).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    staging.rename(dest)

print("Capture privée vérifiée :", len(expected), "séances sur les trois actifs.")
for asset, audit in controls.items():
    print(asset, audit["rows_snapshot_used"], "+", audit["rows_api_used"],
          "| chevauchement", audit["common_sessions_checked"],
          "| arrondis vérifiés", len(audit["exception_verified"]))
print("Empreinte des prévisions historiques concordante.")
