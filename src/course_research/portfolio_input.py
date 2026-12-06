"""Private, explicitly authorized inputs for the economic extension."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import exchange_calendars as xc
import pandas as pd

from course_research.evidence import key_proof, verify_current_forecasts
from course_research.portfolio import FORECASTS

SCOPE = "spx_forecast_spy_cash_economic_research"
EXECUTION_FIELDS = ["session", "open_usd", "spy_gross", "cash_gross"]
EXECUTION_CONTRACT = "SPY_USD_open_to_open_total_return_and_USD_cash_gross"


def _bytes(specification, root):
    if not isinstance(specification, dict) or set(specification) != {"path", "sha256", "source"}:
        raise ValueError("Portefeuille : une entrée exige chemin, empreinte et provenance.")
    if not isinstance(specification["source"], str) or not specification["source"].strip():
        raise ValueError("Portefeuille : provenance absente.")
    data = (root / specification["path"]).read_bytes()
    if sha256(data).hexdigest() != specification["sha256"]:
        raise ValueError("Portefeuille : une entrée ne correspond pas à son empreinte.")
    return data


def load_portfolio_inputs(manifest_path, cfg_bytes, history, key_receipt, *, current_forecasts=None, current_proof=None):
    """Check permissions, methodology, source hashes and date/label identities before use."""
    if manifest_path is None:
        raise ValueError("Portefeuille : le reçu local couvrant prévisions, SPY et cash est requis.")
    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or not all(isinstance(manifest.get(name), dict)
                                                 and "sha256" in manifest[name]
                                                 for name in ("forecasts", "execution")):
        raise ValueError("Portefeuille : manifeste incomplet pour les deux fichiers.")
    rights = manifest.get("rights")
    if manifest.get("scope") != SCOPE or not isinstance(rights, dict) or set(rights) != {
        "forecasts", "spy_execution", "cash", "derived_aggregates",
    } or not all(isinstance(text, str) and text.strip() for text in rights.values()):
        raise ValueError("Portefeuille : droits locaux couvrant chaque entrée et les résultats agrégés requis.")
    if (manifest.get("execution_contract") != EXECUTION_CONTRACT
            or manifest.get("config_sha256") != sha256(cfg_bytes).hexdigest()
            or not isinstance(manifest.get("cash_definition"), str) or not manifest["cash_definition"].strip()):
        raise ValueError("Portefeuille : le reçu ne couvre pas la configuration ou le contrat d’exécution.")
    if key_receipt is None or manifest["forecasts"]["sha256"] != key_receipt["source_sha256"]["predictions_local.csv"]:
        raise ValueError("Portefeuille : l’archive des prévisions n’est pas attestée.")
    if current_forecasts is None:
        forecasts_data = _bytes(manifest["forecasts"], path.parent)
        forecasts = pd.read_csv(
            BytesIO(forecasts_data), usecols=["origin", "label_end", "main", "stress", *FORECASTS],
            float_precision="round_trip",
        )
        forecasts["origin"] = pd.to_datetime(forecasts.origin, format="%Y-%m-%d")
        forecasts["label_end"] = pd.to_datetime(forecasts.label_end, format="%Y-%m-%d")
        forecasts = forecasts.set_index("origin")
        if key_proof(forecasts) != key_receipt["keys"]:
            raise ValueError("Portefeuille : origines et maturités différentes de l’attestation.")
        if not pd.api.types.is_bool_dtype(forecasts.stress) or forecasts.stress.isna().any():
            raise ValueError("Portefeuille : indicateur de stress invalide.")
    else:
        forecasts = verify_current_forecasts(current_forecasts, current_proof or {}, key_receipt["keys"])
        if not pd.api.types.is_bool_dtype(forecasts.stress) or forecasts.stress.isna().any():
            raise ValueError("Portefeuille : indicateur de stress courant invalide.")
    execution_data = _bytes(manifest["execution"], path.parent)
    execution = pd.read_csv(BytesIO(execution_data), float_precision="round_trip")
    if list(execution.columns) != EXECUTION_FIELDS:
        raise ValueError("Portefeuille : colonnes des données d’exécution incompatibles.")
    execution["session"] = pd.to_datetime(execution.session, format="%Y-%m-%d")
    execution = execution.set_index("session")
    if execution.index.hasnans or not execution.index.is_unique or not execution.index.is_monotonic_increasing:
        raise ValueError("Portefeuille : dates d’exécution invalides.")
    execution = execution.apply(pd.to_numeric, errors="raise")
    cfg = json.loads(cfg_bytes)
    first, end = history["input_audit"]["start"], history["forecast_design"]["end"]
    market_calendar = xc.get_calendar(cfg["exchange"], start=first, end=end)
    sessions = market_calendar.sessions_in_range(first, end)
    if not execution.index.isin(sessions).all():
        raise ValueError("Portefeuille : séance d’exécution hors calendrier.")
    return forecasts, execution, sessions, {"config_sha256": manifest["config_sha256"],
                                             "forecasts_sha256": (manifest["forecasts"]["sha256"] if current_forecasts is None
                                                                  else current_proof["forecasts_sha256"]),
                                             "execution_sha256": manifest["execution"]["sha256"]}
