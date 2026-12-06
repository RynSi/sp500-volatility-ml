"""Consolidate existing experiments on the attested Cboe captures."""
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from volatility_ml.data import digest, read_series
from volatility_ml.models import qlike
from volatility_ml.pipeline import circular_interval, predict_folds, select, summarize
from .development import development_diagnostics
from .evidence import key_proof
from .reporting import PAIRED_MODELS
from .multi_asset import compare_allocations
from .multi_asset_input import load_multi_asset_inputs
from .portfolio import portfolio_comparison
from .portfolio_input import load_portfolio_inputs
from .risk_budget import compare_risk_budget


def source_comparison(directory, historical_directory, end):
    """Audit the whole files and compare the preserved historical intersection."""
    import exchange_calendars as xc

    full = {
        "spx": read_series(directory / "SPX_History.csv", "DATE", "SPX", "%m/%d/%Y"),
        "vix": read_series(directory / "VIX_History.csv", "DATE", "CLOSE", "%m/%d/%Y"),
    }
    coverage = {}
    for name, series in full.items():
        # Audit every byte-dated observation, even those after the frozen model end.
        # The estimator and the historical overlap still stop at `end` below.
        dates = series.index
        last = dates[-1]
        sessions = xc.get_calendar("XNYS", start=dates[0], end=last).sessions_in_range(dates[0], last)
        coverage[name] = {
            "first": series.index[0].date().isoformat(),
            "last": series.index[-1].date().isoformat(), "rows": len(series),
            "missing_xnys": sessions.difference(series.dropna().index).strftime("%Y-%m-%d").tolist(),
            "outside_xnys": dates.difference(sessions).strftime("%Y-%m-%d").tolist(),
        }
    if historical_directory is None:
        return {"whole_files": coverage, "intersection": None}
    raw = historical_directory / "raw"
    old = {
        "spx": read_series(raw / "SP500.csv", "observation_date", "SP500", "%Y-%m-%d").loc[:end],
        "vix": read_series(raw / "VIX_History.csv", "DATE", "CLOSE", "%m/%d/%Y").loc[:end],
    }
    comparisons = {}
    for name, previous in old.items():
        previous = previous.loc[old["spx"].index[0]:end]
        sessions = xc.get_calendar("XNYS", start=previous.index[0], end=end).sessions_in_range(previous.index[0], end)
        previous = previous.reindex(sessions)
        if previous.isna().any():
            raise ValueError(f"{name}: trou historique sur une séance attendue.")
        current = full[name].reindex(previous.index)
        if current.isna().any():
            raise ValueError(f"{name}: chevauchement historique incomplet.")
        difference = current.to_numpy() - previous.to_numpy()
        comparisons[name] = {
            "n": len(previous), "identical": int((difference == 0).sum()),
            "different": int((difference != 0).sum()),
            "max_absolute": float(np.max(np.abs(difference))),
        }
    return {"whole_files": coverage, "intersection": comparisons}


def evaluate_cboe(prepared, chosen, forecasts, folds):
    """Score the original comparisons using Cboe targets and the original calendar."""
    from run import paired_diagnostics

    cfg, panel = prepared["config"], prepared["panel"]
    if key_proof(forecasts) != prepared["evaluation_plan"][2]:
        raise ValueError("Origines ou maturités Cboe incompatibles.")
    if not forecasts[["y", "ewma"]].equals(panel.loc[forecasts.index, ["y", "ewma"]]):
        raise ValueError("Cibles et ancre différentes du panel Cboe.")
    summary = summarize(cfg, forecasts, folds)
    principal = forecasts.loc[forecasts.main]
    paired = paired_diagnostics(principal, cfg, summary)
    # Retain the original 2/3/6-origin block sensitivities, with the original seed
    # and draws. This is the existing inference, now applied to Cboe forecasts.
    for key, (baseline, challenger) in PAIRED_MODELS.items():
        difference = qlike(principal.y, principal[baseline]) - qlike(principal.y, principal[challenger])
        paired[key].update(
            baseline=baseline, challenger=challenger, median=float(np.median(difference)),
            intervals={str(block): circular_interval(difference, block, cfg["bootstrap_draws"], cfg["seed"])
                       for block in (2, 3, 6)},
        )
    return {
        "source": "Cboe SPX et VIX", "selection": chosen, "evaluation": summary,
        "paired": paired,
        "development": development_diagnostics(panel, cfg["test_start"]),
        "forecasts_sha256": sha256(forecasts.to_csv(index_label="origin").encode()).hexdigest(),
        "keys": key_proof(forecasts),
    }


def economic_cboe(directory, forecasts, provenance):
    """Value all existing economic rules using the current, verified Cboe forecasts."""
    from run import ROOT, archived, archived_keys

    history = archived()
    receipt = archived_keys(history)
    portfolio_bytes = (ROOT / "configs/portfolio.json").read_bytes()
    multi_bytes = (ROOT / "configs/multi_asset.json").read_bytes()
    checked, execution, sessions, cash_proofs = load_portfolio_inputs(
        directory / "spy_cash_20261205/manifest.json", portfolio_bytes, history, receipt,
        current_forecasts=forecasts, current_proof=provenance,
    )
    other, prices, multi_sessions, multi_proofs = load_multi_asset_inputs(
        directory / "multi_asset_20261205/manifest.json", multi_bytes, history, receipt,
        current_forecasts=forecasts, current_proof=provenance,
    )
    if checked is not forecasts or other is not forecasts:
        raise ValueError("Les portefeuilles n’utilisent pas la sortie Cboe courante.")
    cfg = json.loads(portfolio_bytes)
    with threadpool_limits(limits=1):
        budget = compare_risk_budget(forecasts, sessions, cfg, history["forecast_design"])
        cash_paths, multi_paths = {}, {}
        cash = portfolio_comparison(forecasts, execution, sessions, cfg, paths_out=cash_paths)
        multi = compare_allocations(
            forecasts, prices, multi_sessions, json.loads(multi_bytes), paths_out=multi_paths,
        )
    return ({"source": provenance, "risk_budget": budget,
             "spy_cash": {"proofs": {**cash_proofs, "forecast_source": "Cboe SPX et VIX",
                "market_manifest_sha256": digest(directory / "spy_cash_20261205/manifest.json"),
                "historical_forecasts_replaced": True}, "portfolio": cash},
             "multi_asset": {"proofs": {**multi_proofs, "forecast_source": "Cboe SPX et VIX",
                "market_manifest_sha256": digest(directory / "multi_asset_20261205/manifest.json"),
                "historical_forecasts_replaced": True}, "comparison": multi}},
            cash_paths, multi_paths)


def consolidate(directory, output, *, audit_historical=False):
    """Run the affected original experiments once and preserve all intermediate outputs."""
    from run import ROOT, archived, archived_keys, historical_prices, prepare_cboe_comparisons
    from .garch_box import fit_cboe_garch

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    directory = Path(directory)
    source = directory / "cboe_20261205"
    historical = directory / "reproduction_20261205"
    sources = [ROOT / "run.py", *sorted((ROOT / "src").rglob("*.py")),
               *sorted((ROOT / "configs").glob("*.json")), ROOT / "results/protocole.json",
               ROOT / "results/historique.json", ROOT / "results/cles_historiques.json"]
    frozen = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    inputs = [*source.glob("*.csv"), source / "capture.json",
              historical / "spy_cash_20261205/manifest.json",
              historical / "multi_asset_20261205/manifest.json"]
    input_hashes = {str(p.relative_to(directory)): digest(p) for p in inputs}
    history = archived()
    historical_keys = archived_keys(history)
    if audit_historical:
        historical_prices(historical / "raw", history, permission=historical / "autorisation.json")
        old_path = historical / "multi_asset_20261205/predictions_local.csv"
        if digest(old_path) != historical_keys["source_sha256"]["predictions_local.csv"]:
            raise ValueError("Le témoin FRED ne correspond pas à ses octets attestés.")
    prepared = prepare_cboe_comparisons(source)
    audit = source_comparison(source, historical if audit_historical else None, prepared["config"]["end"])
    with threadpool_limits(limits=1):
        chosen = select(prepared["config"], prepared["panel"])
    # The supplementary studies and depth have frozen model choices. Any difference
    # requires downstream recomputation before their prior results can be reused.
    reuse = chosen["selected"] == prepared["chosen"]
    attempts = []

    def calibrate(returns):
        fitted, details = fit_cboe_garch(returns)
        attempts.append({"n": fitted.n_observations, "starts": details})
        return fitted

    with threadpool_limits(limits=1):
        details = []
        forecasts, folds = predict_folds(
            prepared["config"], prepared["panel"], chosen["selected"],
            calibrate_garch=calibrate, validated_plan=prepared["evaluation_plan"],
            model_details=details,
        )
        forecast_result = evaluate_cboe(prepared, chosen, forecasts, folds)
        economy, cash_paths, multi_paths = economic_cboe(historical, forecasts, forecast_result)
    forecasts.to_csv(output / "predictions_cboe.csv", index_label="origin")
    for group, paths in (("spy_cash", cash_paths), ("multi_asset", multi_paths)):
        for name, path in paths.items():
            path.to_csv(output / f"{group}_{name}.csv")
    changes = {}
    if audit_historical:
        previous = pd.read_csv(old_path, index_col="origin", parse_dates=["origin", "label_end"],
                               float_precision="round_trip")
        if key_proof(previous) != key_proof(forecasts):
            raise ValueError("Comparaison de sources sur des dates différentes.")
        common = list(previous.select_dtypes(include="number").columns.intersection(forecasts.columns))
        changes = {name: {
            "max_absolute": float((forecasts[name] - previous[name]).abs().max()),
            "mean_absolute": float((forecasts[name] - previous[name]).abs().mean()),
        } for name in common}
    old = archived()
    metric_changes = {
        name: {metric: value - old["main"]["main_metrics"][name][metric]
               for metric, value in values.items() if isinstance(value, (int, float))
               and old["main"]["main_metrics"][name][metric] is not None}
        for name, values in forecast_result["evaluation"]["main_metrics"].items()
    }
    if any(digest(ROOT / p) != value for p, value in frozen.items()):
        raise ValueError("Sources modifiées pendant l’exécution.")
    if any(digest(directory / p) != value for p, value in input_hashes.items()):
        raise ValueError("Captures ou manifestes modifiés pendant l’exécution.")
    # Revalidate the market files and their manifests after valuation.
    cfg_cash = (ROOT / "configs/portfolio.json").read_bytes()
    cfg_multi = (ROOT / "configs/multi_asset.json").read_bytes()
    load_portfolio_inputs(historical / "spy_cash_20261205/manifest.json", cfg_cash, history, historical_keys,
                          current_forecasts=forecasts, current_proof=forecast_result)
    load_multi_asset_inputs(historical / "multi_asset_20261205/manifest.json", cfg_multi, history, historical_keys,
                            current_forecasts=forecasts, current_proof=forecast_result)
    result = {
        "status": "CALCULATED_REVIEW_PENDING", "forecast": forecast_result,
        "economic": economy, "source_audit": audit,
        "model_details": [{**row, "cutoff": row["cutoff"].date().isoformat()} for row in details],
        "garch_starts": attempts, "code_sha256": frozen,
        "capture": prepared["capture"], "input_sha256": input_hashes, "configuration_sha256": digest(ROOT / "configs/experiment.json"),
        "comparisons": {"forecasts": changes, "metrics": metric_changes,
                        "same_selected_parameters": reuse,
                        "prior_cboe_studies_reuse": "REQUIRES_INPUT_AND_CODE_AUDIT"},
    }
    (output / "resultat.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    return result
