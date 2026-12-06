"""Audit and report the fixed historical SPX experiment."""
from hashlib import sha256
import json
from math import fsum, isclose, isfinite

import pandas as pd

from course_research.reporting import PAIRED_MODELS
from volatility_ml.data import annual_folds

# Applied only to aggregates. Dates, counts and key fingerprints must agree exactly.
REL_TOL = 1e-8
ABS_TOL = 1e-12
VARIANCE_ABS_TOL = 1e-14


def key_proof(predictions):
    """Fingerprint the ordered keys, using ISO dates and an explicit main flag."""
    dates = predictions.index
    ends = pd.DatetimeIndex(predictions.label_end)
    main = predictions.main
    if (
        dates.hasnans or not dates.is_unique or not dates.is_monotonic_increasing
        or ends.hasnans or (ends <= dates).any()
        or not pd.api.types.is_bool_dtype(main) or main.isna().any()
    ):
        raise ValueError("Origines, maturités ou indicateurs principaux invalides.")
    rows = [
        f"{date:%Y-%m-%d},{end:%Y-%m-%d},{int(selected)}\n"
        for date, end, selected in zip(dates, ends, main)
    ]
    principal = [row for row, selected in zip(rows, main) if selected]
    return {
        "n_daily": len(rows),
        "n_main": len(principal),
        "daily_sha256": sha256("".join(rows).encode("ascii")).hexdigest(),
        "main_sha256": sha256("".join(principal).encode("ascii")).hexdigest(),
    }


def fold_dates(folds):
    """Public version of the annual training audit, limited to dates and counts."""
    fields = ("year", "fit_cut", "max_train_label_end", "n_train", "n_daily")
    return [{field: fold[field] for field in fields} for fold in folds]


def historical_plan(panel, cfg, key_receipt):
    """Check both origin grids and the annual cutoffs before fitting an estimator."""
    if not panel.index.is_unique or not panel.index.is_monotonic_increasing:
        raise ValueError("Le calendrier de comparaison doit être trié et unique.")
    start, end, horizon = cfg["test_start"], cfg["end"], cfg["horizon"]
    folds = list(annual_folds(panel, start, end, horizon, spacing=1))
    principal = {
        date for _, _, _, sample in annual_folds(panel, start, end, horizon) for date in sample.index
    }
    if not folds or not principal:
        raise ValueError("Aucune grille principale ou quotidienne admissible.")
    parts, audits = [], []
    for year, cut, train, daily in folds:
        if not (train.label_end < cut).all():
            raise ValueError(f"Cibles d’apprentissage non mûres en {year}.")
        audits.append(dict(year=year, fit_cut=cut.date().isoformat(),
                           max_train_label_end=train.label_end.max().date().isoformat(),
                           n_train=len(train), n_daily=len(daily)))
        parts.append(daily[["label_end"]].assign(main=daily.index.isin(principal)))
    identities = pd.concat(parts)
    keys = key_proof(identities)
    if key_receipt is not None and (keys != key_receipt["keys"] or audits != key_receipt["annual_folds"]):
        raise ValueError("Les origines, maturités ou fenêtres diffèrent de l’attestation historique.")
    return folds, identities.main, keys, audits


def explain_origin(calendar, origin, label_end, fold, cfg):
    """Trace one real or attested row without returning any observations."""
    t = calendar.get_loc(pd.Timestamp(origin))
    horizon, lag = cfg["horizon"], cfg["vix_lag"]
    if t < max(60, lag) or t + horizon >= len(calendar):
        raise ValueError("Calendrier incomplet pour la lecture de la ligne.")
    if calendar[t + horizon] != pd.Timestamp(label_end):
        raise ValueError("La maturité ne correspond pas à la vingtième séance.")
    return {
        "origin": f"{calendar[t]:%Y-%m-%d}",
        "retours_5": f"{calendar[t - 4]:%Y-%m-%d} → {calendar[t]:%Y-%m-%d}",
        "retours_20": f"{calendar[t - 19]:%Y-%m-%d} → {calendar[t]:%Y-%m-%d}",
        "retours_60": f"{calendar[t - 59]:%Y-%m-%d} → {calendar[t]:%Y-%m-%d}",
        "cloture_initiale_r60": f"{calendar[t - 60]:%Y-%m-%d}",
        "vix_observe": f"{calendar[t - lag]:%Y-%m-%d}",
        "cible_debut": f"{calendar[t + 1]:%Y-%m-%d}",
        "cible_fin": f"{calendar[t + horizon]:%Y-%m-%d}",
        "coupure_annuelle": fold["fit_cut"],
        "derniere_maturite_train": fold["max_train_label_end"],
    }


def aggregate_differences(expected, actual, path=""):
    """Identify divergent JSON leaves. Float tolerance never applies to dates or counts."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            return [path or "champs"]
        return [
            difference
            for key, value in expected.items()
            for difference in aggregate_differences(value, actual[key], f"{path}.{key}")
        ]
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return [path]
        return [
            difference
            for index, (left, right) in enumerate(zip(expected, actual))
            for difference in aggregate_differences(left, right, f"{path}[{index}]")
        ]
    if type(expected) is float and type(actual) in (float, int):
        tolerance = VARIANCE_ABS_TOL if path.endswith((".MAE", ".RMSE")) else ABS_TOL
        return [] if isclose(expected, actual, rel_tol=REL_TOL, abs_tol=tolerance) else [path]
    return [] if type(expected) is type(actual) and expected == actual else [path]


def dense_evidence(source_bytes, history, key_receipt):
    """Export only undated metrics from the attested historical evaluation."""
    source_sha = sha256(source_bytes).hexdigest()
    if source_sha != key_receipt["source_sha256"]["evaluation.json"]:
        raise ValueError("L’empreinte de l’évaluation source diffère de l’attestation.")
    source = json.loads(source_bytes)
    if source["fingerprint"] != history["provenance"]["frozen"] or any(
        source[key] != value for key, value in history["main"].items()
    ):
        raise ValueError("L’évaluation source ne correspond pas à l’archive du cours.")
    return {
        "version": 1,
        "source_evaluation_sha256": source_sha,
        "source_daily_keys_sha256": key_receipt["keys"]["daily_sha256"],
        **{key: source[key] for key in ("n_daily", "daily_start", "daily_end", "daily_metrics", "daily_contrasts")},
    }


def validate_dense_evidence(rows, history, key_receipt):
    """Reject missing variants, nonfinite losses, or inconsistent aggregate contrasts."""
    if not isinstance(rows, dict) or set(rows) != {
        "version", "source_evaluation_sha256", "source_daily_keys_sha256",
        "n_daily", "daily_start", "daily_end", "daily_metrics", "daily_contrasts",
    } or (
        rows["version"] != 1
        or rows["source_evaluation_sha256"] != key_receipt["source_sha256"]["evaluation.json"]
        or rows["source_daily_keys_sha256"] != key_receipt["keys"]["daily_sha256"]
        or rows["n_daily"] != history["main"]["n_daily"]
        or not history["main"]["main_start"] == rows["daily_start"] <= history["main"]["main_end"]
        <= rows["daily_end"] <= history["forecast_design"]["end"]
    ):
        raise ValueError("La preuve de la grille dense ne correspond pas à l’archive du cours.")
    main = history["main"]["main_metrics"]
    metrics = rows["daily_metrics"]
    if set(metrics) != set(main) or any(set(metrics[name]) != set(main[name]) for name in main):
        raise ValueError("La preuve de la grille dense ne contient pas les variantes et métriques attendues.")
    if any(type(value) not in (int, float) or not isfinite(value)
           for entry in metrics.values() for value in entry.values()):
        raise ValueError("La preuve de la grille dense contient une métrique non finie.")
    from volatility_ml.pipeline import CONTRASTS

    contrasts = {
        name: metrics[base]["QLIKE"] - metrics[challenge]["QLIKE"]
        for name, (base, challenge) in CONTRASTS.items()
    }
    if aggregate_differences(contrasts, rows["daily_contrasts"], "contrastes"):
        raise ValueError("Les contrastes de la grille dense divergent de ses métriques appariées.")
    return rows


def validate_budget_evidence(archive, history, receipt, config_sha256, target_pp):
    """Check that the public risk-budget result belongs to the attested comparison."""
    from course_research.portfolio import FORECASTS, PRIMARY_BASE, PRIMARY_CHALLENGER

    try:
        proof, result = archive["proofs"], archive["risk_budget"]
        principal, metrics = result["primary"], result["metrics"]
        years = principal["by_year"]
        sample = history["main"]
        if (
            archive["mode"] != "BUDGET_RISQUE_SPX_EXPLORATOIRE"
            or proof["forecasts_sha256"] != receipt["source_sha256"]["predictions_local.csv"]
            or proof["historical_config_sha256"] != receipt["configuration_sha256"]
            or proof["portfolio_config_sha256"] != config_sha256
            or result["target_pp"] != target_pp
            or (result["n"], result["first_signal"], result["last_signal"])
            != (sample["n_main"], sample["main_start"], sample["main_end"])
        ):
            raise ValueError("Le diagnostic de budget SPX ne correspond pas à l’archive attestée.")
        if (
            set(metrics) != {*FORECASTS, "index_100"}
            or (principal["baseline"], principal["challenger"]) != (PRIMARY_BASE, PRIMARY_CHALLENGER)
            or sum(row["n"] for row in years.values()) != result["n"]
            or sum(principal[key] for key in ("favorable", "unfavorable", "ties")) != result["n"]
        ):
            raise ValueError("Variantes ou décomptes incompatibles dans le diagnostic de budget SPX.")
        values = {"mae_pp", "rms_amplitude_pp", "mean_signed_error_pp", "mean_overshoot_pp", "weight_mean"}
        counts = {"overshoots", "at_cap"}
        if any(
            set(row) != values | counts
            or any(type(row[key]) not in (int, float) or not isfinite(row[key]) for key in values)
            or any(type(row[key]) is not int or not 0 <= row[key] <= result["n"] for key in counts)
            or not 0 <= row["weight_mean"] <= 1
            for row in metrics.values()
        ):
            raise ValueError("Métriques ou poids invalides dans le diagnostic de budget SPX.")
        low, high = principal["interval_descriptive_pp"]
        gain = principal["mean_gain_pp"]
        differences = (
            metrics[PRIMARY_BASE]["mae_pp"] - metrics[PRIMARY_CHALLENGER]["mae_pp"],
            fsum(row["gain_pp"] * row["n"] for row in years.values()) / result["n"],
        )
        if not (isfinite(low) and isfinite(high) and low <= high) or any(
            not isclose(gain, difference, rel_tol=0, abs_tol=ABS_TOL) for difference in differences
        ):
            raise ValueError("Contraste principal incohérent dans le diagnostic de budget SPX.")
    except (KeyError, TypeError) as error:
        raise ValueError("Structure incomplète du diagnostic de budget SPX.") from error
    return archive


def check_reproduction(history, key_receipt, selection, summary, keys, paired):
    """Separate a completed evaluation from a documented match to the archive."""
    differences = aggregate_differences(
        {"selected": history["selected"], "validation": history["validation"]}, selection, "selection"
    )
    expected_main = history["main"]
    differences += aggregate_differences(
        expected_main, {field:summary[field] for field in expected_main if field in summary}, "evaluation"
    )
    # The VIX block-3 interval is part of the frozen main test. The direct
    # comparison was documented in the later review, on the same prediction rows.
    required_pairs = PAIRED_MODELS
    for contrast in required_pairs:
        if contrast not in paired:
            differences.append(f"appariement.{contrast}")
            continue
        original = history["paired"][contrast]
        differences += aggregate_differences(
            {key:original[key] for key in ("mean", "n", "positive", "negative", "yearly")}
            | {"interval": original["intervals"][str(history["forecast_design"]["bootstrap_block"])]},
            paired[contrast], f"appariement.{contrast}",
        )
    differences += [f"appariement.{contrast}" for contrast in sorted(paired.keys() - set(required_pairs))]
    folds = fold_dates(summary["annual_fit_audit"])
    if not all(row["max_train_label_end"] < row["fit_cut"] for row in folds):
        differences.append("maturite_train")
    if key_receipt is not None:
        if keys != key_receipt.get("keys"):
            differences.append("cles_ordonnees")
        if folds != key_receipt.get("annual_folds"):
            differences.append("coupures_et_maturites_annuelles")
    if differences:
        status = "CALCUL_TERMINE_ECART_ARCHIVE"
    elif key_receipt is None:
        status = "CALCUL_TERMINE_CLES_NON_ATTESTEES"
    else:
        status = "REPRODUCTION_VERIFIEE"
    return {
        "status": status, "differences": differences,
        "reference_cles": "attestee" if key_receipt else "absente",
        "tolerances": {"relative": REL_TOL, "absolue": ABS_TOL, "absolue_MAE_RMSE": VARIANCE_ABS_TOL},
        "cles": keys, "apprentissages": folds,
    }


STABILITY_LABELS = {
    "vix": "VIX ajouté au Ridge hybride",
    "signed": "Mémoire signée ajoutée",
    "direct": "Ridge direct face au VIX recalibré",
}


def stability(main, direct_by_year):
    """Date-weighted annual and leave-one-year-out means from annual aggregates."""
    ordered = sorted(main["primary_by_year"])
    counts = [main["primary_by_year"][year]["dates"] for year in ordered]
    if set(ordered) != set(direct_by_year) or len(ordered) < 2:
        raise ValueError("Années non appariées pour le diagnostic.")
    if any(n <= 0 for n in counts) or sum(counts) != main["n_main"]:
        raise ValueError("Effectifs incohérents pour le diagnostic.")
    series = {
        "vix": [main["primary_by_year"][year]["primary_vix"] for year in ordered],
        "signed": [main["primary_by_year"][year]["signed_on_downside"] for year in ordered],
        "direct": [direct_by_year[year] for year in ordered],
    }
    rows = [{"annee": year, "n": counts[i], **{col: values[i] for col, values in series.items()}}
            for i, year in enumerate(ordered)]

    def weighted(indices):
        total = sum(counts[i] for i in indices)
        return {"n": total, **{
            col: fsum(counts[i] * values[i] for i in indices) / total
            for col, values in series.items()
        }}

    indices = range(len(ordered))
    excluded = [{"annee": year, **weighted([i for i in indices if i != j])}
                for j, year in enumerate(ordered)]
    return {"annual": rows, "without_year": excluded, "full": weighted(indices)}


def verify_current_forecasts(forecasts, provenance, historical_keys):
    """Bind the in-memory Cboe output to its own bytes and the attested calendar."""
    import numpy as np

    if provenance.get("source") != "Cboe SPX et VIX":
        raise ValueError("La provenance des prévisions courantes doit identifier Cboe.")
    serialized = forecasts.to_csv(index_label="origin").encode("utf-8")
    if sha256(serialized).hexdigest() != provenance.get("forecasts_sha256"):
        raise ValueError("Les prévisions courantes divergent de leur preuve.")
    keys = key_proof(forecasts)
    if keys != provenance.get("keys") or keys != historical_keys:
        raise ValueError("Les clés courantes divergent du calendrier attesté.")
    values = forecasts.select_dtypes(include="number").to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Prévisions courantes non finies.")
    from .portfolio import FORECASTS

    if not (forecasts[list(FORECASTS)] > 0).all().all():
        raise ValueError("Prévisions courantes non positives.")
    return forecasts
