"""Compare capped, delayed SPX risk sizing on the attested historical decisions."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

from course_research.evidence import key_proof
from course_research.portfolio import FORECASTS, PRIMARY_BASE, PRIMARY_CHALLENGER, portfolio_schedule, target_weights
from volatility_ml.pipeline import circular_interval


def _contrast(errors, baseline, challenger):
    gaps = errors[baseline] - errors[challenger]
    return {
        "baseline": baseline, "challenger": challenger,
        "mean_gain_pp": float(gaps.mean()),
        "favorable": int((gaps > 0).sum()), "unfavorable": int((gaps < 0).sum()),
        "ties": int((gaps == 0).sum()),
    }, gaps


def compare_risk_budget(predictions, sessions, rule, inference):
    """Model inputs come from the signal date, outcomes from the delayed block."""
    data = rule["primary"]
    signals, bounds = portfolio_schedule(predictions, sessions, data["stride"], rule["execution_lag_sessions"])
    starts = bounds[:-1]
    if not starts.isin(predictions.index).all():
        raise ValueError("Budget SPX : la grille quotidienne ne contient pas toutes les fenêtres décalées.")
    outcomes = predictions.loc[starts, ["y", "label_end"]]
    if not pd.DatetimeIndex(outcomes.label_end).equals(bounds[1:]):
        raise ValueError("Budget SPX : fin de Y20 décalée différente de la prochaine borne.")
    variances = outcomes.y.to_numpy()
    if not (np.isfinite(variances).all() and (variances >= 0).all()):
        raise ValueError("Budget SPX : variance observée invalide.")

    annualization, target = rule["annualization_sessions"], data["volatility_target"]
    minimum, maximum = rule["limits"]["minimum"], rule["limits"]["maximum"]
    weights = target_weights(signals[list(FORECASTS)], annualization, target, minimum, maximum)
    weights["index_100"] = 1.0
    risk = weights.mul(100 * np.sqrt(annualization * variances), axis="index")
    signed_errors = risk - 100 * target
    errors = signed_errors.abs()
    metrics = {}
    for model in weights:
        deviation = signed_errors[model]
        exposure = weights[model]
        metrics[model] = {
            "mae_pp": float(errors[model].mean()),
            "rms_amplitude_pp": float(np.sqrt((risk[model] ** 2).mean())),
            "mean_signed_error_pp": float(deviation.mean()),
            "mean_overshoot_pp": float(deviation.clip(lower=0).mean()),
            "overshoots": int((deviation > 0).sum()),
            "weight_mean": float(exposure.mean()),
            "at_cap": int((exposure == maximum).sum()),
        }

    primary, gaps = _contrast(errors, PRIMARY_BASE, PRIMARY_CHALLENGER)
    years = gaps.index.year
    primary["interval_descriptive_pp"] = circular_interval(
        gaps.to_numpy(), inference["bootstrap_block"], inference["bootstrap_draws"], inference["seed"],
    )
    primary["by_year"] = {
        str(y): {"n": int((years == y).sum()), "gain_pp": float(gaps[years == y].mean())}
        for y in sorted(set(years))
    }
    primary["without_year_pp"] = {
        str(y): float(gaps[years != y].mean()) for y in sorted(set(years)) if (years != y).any()
    }
    return {
        "n": len(weights),
        "first_signal": signals.index[0].date().isoformat(),
        "last_signal": signals.index[-1].date().isoformat(),
        "first_risk_start_close": bounds[0].date().isoformat(),
        "last_risk_end_close": bounds[-1].date().isoformat(),
        "target_pp": 100 * target, "metrics": metrics, "primary": primary,
        "secondary": [_contrast(errors, base, candidate)[0] for base, candidate in (
            ("ridge_h1", "ridge_h1_vix"), ("ewma", PRIMARY_CHALLENGER),
        )],
    }


def risk_budget_from_archive(path, history, receipt, config_bytes):
    """Read the exact derived study output, never the source price or rate captures."""
    if receipt is None:
        raise ValueError("Budget SPX : attestation des clés historiques requise.")
    data = Path(path).read_bytes()
    fingerprint = sha256(data).hexdigest()
    if fingerprint != receipt["source_sha256"]["predictions_local.csv"]:
        raise ValueError("Budget SPX : empreinte du fichier de prévisions incompatible.")
    forecasts = pd.read_csv(
        BytesIO(data), usecols=["origin", "label_end", "main", "y", *FORECASTS], float_precision="round_trip",
    )
    forecasts["origin"] = pd.to_datetime(forecasts.origin, format="%Y-%m-%d")
    forecasts["label_end"] = pd.to_datetime(forecasts.label_end, format="%Y-%m-%d")
    forecasts = forecasts.set_index("origin")
    if key_proof(forecasts) != receipt["keys"]:
        raise ValueError("Budget SPX : clés différentes de l’attestation historique.")

    config = json.loads(config_bytes)
    design = history["forecast_design"]
    start, end = history["input_audit"]["start"], design["end"]
    calendar = xc.get_calendar(config["exchange"], start=start, end=end)
    results = compare_risk_budget(forecasts, calendar.sessions_in_range(start, end), config, design)
    return {
        "mode": "BUDGET_RISQUE_SPX_EXPLORATOIRE",
        "proofs": {
            "forecasts_sha256": fingerprint, "portfolio_config_sha256": sha256(config_bytes).hexdigest(),
            "historical_config_sha256": receipt["configuration_sha256"],
            "code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "risk_budget": results,
    }
