"""Verify the frozen portfolio inputs before any economic calculation."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

from course_research.evidence import key_proof, verify_current_forecasts
from course_research.portfolio import PRIMARY_BASE, PRIMARY_CHALLENGER
from course_research.portfolio_input import _bytes

SCOPE = "spx_forecasts_spy_bnd_gld_educational_portfolio"
CONTRACT = "USD_raw_EOD_open_close_divCash_splitFactor"
QUOTE_FIELDS = ("open", "close", "divCash", "splitFactor")


def normalize_quotes(raw, asset, sessions, issuer_distribution):
    """Move prices and payouts to the final share basis of this exact capture."""
    quotes = pd.read_csv(BytesIO(raw), float_precision="round_trip")
    if not {"date", *QUOTE_FIELDS} <= set(quotes.columns):
        raise ValueError(f"{asset} : colonnes EOD requises absentes.")
    dates = pd.to_datetime(quotes["date"], format="ISO8601", utc=True).dt.tz_localize(None)
    if not pd.DatetimeIndex(dates).equals(sessions):
        raise ValueError(f"{asset} : dates manquantes, excédentaires, dupliquées ou non triées.")
    values = quotes.loc[:, list(QUOTE_FIELDS)].apply(pd.to_numeric, errors="raise")
    values.index = sessions
    if (not np.isfinite(values.to_numpy()).all()
            or (values[["open", "close", "splitFactor"]] <= 0).any().any()
            or (values.divCash < 0).any()):
        raise ValueError(f"{asset} : prix, split ou distribution non admissible.")
    if asset == "BND":
        date = pd.Timestamp(issuer_distribution["ex_date"])
        amount = issuer_distribution["per_share_usd"]
        allowed = (amount, round(amount, 4))
        if not np.isclose(values.loc[date, "divCash"], allowed, rtol=0, atol=1e-8).any():
            raise ValueError("BND : la distribution du 1er septembre ne correspond pas au registre Vanguard.")
        values.loc[date, "divCash"] = amount
    # A split quoted on day t changes older share units only. Day t is post-split.
    adjustment = values.splitFactor.shift(-1, fill_value=1).iloc[::-1].cumprod().iloc[::-1]
    normalized = values.loc[:, ["open", "close", "divCash"]].div(adjustment, axis=0)
    if not np.isfinite(normalized.to_numpy()).all() or (normalized[["open", "close"]] <= 0).any().any():
        raise ValueError(f"{asset} : ajustement de split non fini ou non positif.")
    return normalized.set_axis([f"{asset}_open", f"{asset}_close", f"{asset}_distribution"], axis=1)


def load_multi_asset_inputs(manifest_path, cfg_bytes, history, key_receipt, *, current_forecasts=None, current_proof=None):
    """Check rights references, calendar keys, provider schema and input hashes."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifeste local introuvable : {manifest_path}. Voir data/README.md, section 4.")
    manifest = json.loads(manifest_path.read_text())
    cfg_hash = sha256(cfg_bytes).hexdigest()
    if not isinstance(manifest, dict) or (
        manifest.get("scope") != SCOPE
        or manifest.get("price_contract") != CONTRACT
        or manifest.get("config_sha256") != cfg_hash
    ):
        raise ValueError("Multi-actifs : le manifeste doit couvrir cette étude, sa configuration et son contrat.")
    rights = manifest.get("rights")
    if not isinstance(rights, dict) or set(rights) != {"forecasts", "market_data", "derived_aggregates"} or any(
        not isinstance(value, str) or not value.strip() for value in rights.values()
    ):
        raise ValueError("Multi-actifs : les références d’usage des prévisions, des cours et des agrégats sont requises.")
    forecast_spec = manifest.get("forecasts")
    price_spec = manifest.get("prices")
    cfg = json.loads(cfg_bytes)
    if not isinstance(price_spec, dict) or set(price_spec) != set(cfg["assets"]):
        raise ValueError("Multi-actifs : un fichier EOD est requis pour chaque actif du mandat.")
    if key_receipt is None or not isinstance(forecast_spec, dict) or (
        forecast_spec.get("sha256") != key_receipt["source_sha256"]["predictions_local.csv"]
    ):
        raise ValueError("Multi-actifs : l’archive des prévisions doit correspondre à l’attestation historique.")
    if current_forecasts is None:
        forecasts_raw = _bytes(forecast_spec, manifest_path.parent)
        forecasts = pd.read_csv(
            BytesIO(forecasts_raw), usecols=["origin", "label_end", "main", PRIMARY_BASE, PRIMARY_CHALLENGER],
            float_precision="round_trip",
        )
        for column in ("origin", "label_end"):
            forecasts[column] = pd.to_datetime(forecasts[column], format="%Y-%m-%d")
        forecasts = forecasts.set_index("origin")
        if key_proof(forecasts) != key_receipt["keys"]:
            raise ValueError("Multi-actifs : les clés des prévisions ne sont pas celles de l’archive.")

    else:
        forecasts = verify_current_forecasts(current_forecasts, current_proof or {}, key_receipt["keys"])

    calendar = xc.get_calendar(cfg["exchange"], start=cfg["first_input"], end=history["forecast_design"]["end"])
    sessions = calendar.sessions_in_range(cfg["first_input"], history["forecast_design"]["end"])
    required = sessions[sessions <= pd.Timestamp(cfg["last_input"])]
    prices = pd.concat([
        normalize_quotes(_bytes(price_spec[asset], manifest_path.parent), asset, required,
                         cfg["verified_bnd_distribution"])
        for asset in cfg["assets"]
    ], axis=1)
    proofs = {
        "config_sha256": cfg_hash, "forecasts_sha256": (forecast_spec["sha256"] if current_forecasts is None
                                                        else current_proof["forecasts_sha256"]),
        "prices_sha256": {asset: price_spec[asset]["sha256"] for asset in cfg["assets"]},
        "n_sessions": len(prices),
    }
    return forecasts, prices, sessions, proofs
