"""Chronological selection and one frozen retrospective paired comparison."""
from dataclasses import asdict
from time import perf_counter

import numpy as np
import pandas as pd

from .data import H0, H1, VIX, annual_folds
from .garch import conditional_variances, fit_garch
from .models import estimator, fit_log_model, fit_multiplier, forecast_log, metrics, qlike

MODEL_SPECS = {
    "ridge_h0": ("ridge", H0, True),
    "ridge_h0_vix": ("ridge", H0 + [VIX], True),
    "ridge_no_signed": ("ridge", H0 + ["downside20"], True),
    "ridge_h1": ("ridge", H1, True),
    "ridge_h1_vix": ("ridge", H1 + [VIX], True),
    "ridge_direct_h1_vix": ("ridge", H1 + [VIX], False),
    "ols_h1_vix": ("ols", H1 + [VIX], True),
    "rf_h1_vix": ("rf", H1 + [VIX], True),
    "hgb_h1_vix": ("hgb", H1 + [VIX], True),
}
CONTRASTS = {
    "primary_vix": ("ridge_h1", "ridge_h1_vix"),
    "vix_on_h0": ("ridge_h0", "ridge_h0_vix"),
    "downside_on_h0": ("ridge_h0", "ridge_no_signed"),
    "signed_on_downside": ("ridge_no_signed", "ridge_h1"),
    "hybrid_vs_direct": ("ridge_direct_h1_vix", "ridge_h1_vix"),
    "primary_vs_ewma": ("ewma", "ridge_h1_vix"),
}


def select(cfg, panel):
    end = pd.Timestamp(cfg["test_start"]) - pd.Timedelta(days=1)
    folds = list(annual_folds(panel, cfg["validation_start"], end, cfg["horizon"]))
    grids = {"ridge": cfg["ridge_grid"], "rf": cfg["rf_leaf_grid"], "hgb": cfg["boost_leaf_grid"]}
    records, chosen = {}, {}
    for family, grid in grids.items():
        candidates = []
        for parameter in grid:
            differences = []
            for year, _, train, valid in folds:
                model, smearing = fit_log_model(estimator(family, parameter, cfg["seed"]), train, H1)
                prediction = forecast_log(model, smearing, valid, H1)
                losses = qlike(valid.y, prediction)
                differences.extend(losses)
            candidates.append({"parameter": parameter, "mean_qlike": float(np.mean(differences)),
                               "validation_dates": len(differences)})
        records[family] = candidates
        chosen[family] = min(candidates, key=lambda row: row["mean_qlike"])["parameter"]
    return {"selected": chosen, "validation": records}


def garch_vector(history, fit, horizon):
    conditional = conditional_variances(history, fit)
    next_var = fit.omega + fit.alpha * np.square(history) + fit.beta * conditional
    stationary = fit.unconditional_variance
    decay = np.mean(fit.persistence ** np.arange(horizon))
    return stationary + (next_var - stationary) * decay


def predict_folds(cfg, panel, chosen, *, calibrate_garch=None):
    calibrate_garch = fit_garch if calibrate_garch is None else calibrate_garch
    outputs, audits = [], []
    for year, cutoff, train, daily in annual_folds(panel, cfg["test_start"], cfg["end"], cfg["horizon"], spacing=1):
        output = daily[["y", "label_end", "ewma"]].copy()
        output["stress"] = daily.ewma.gt(train.ewma.quantile(.75))
        output["rv20"] = np.exp(daily.log_rv20)
        output["vix_raw"] = daily.vix_variance
        output["ewma_calibrated"] = daily.ewma * fit_multiplier(train.y, train.ewma)
        output["vix_calibrated"] = daily.vix_variance * fit_multiplier(train.y, train.vix_variance)
        return_history = panel.r.dropna()
        start = perf_counter()
        gfit = calibrate_garch(return_history.loc[return_history.index < cutoff])
        durations = {"garch": perf_counter() - start}
        history = return_history.loc[:daily.index[-1]]
        output["garch"] = pd.Series(garch_vector(history.to_numpy(), gfit, cfg["horizon"]), index=history.index).loc[daily.index]
        betas = {}
        for name, (family, columns, hybrid) in MODEL_SPECS.items():
            start = perf_counter()
            model, smearing = fit_log_model(estimator(family, chosen.get(family), cfg["seed"]), train, columns, hybrid)
            durations[name] = perf_counter() - start
            output[name] = forecast_log(model, smearing, daily, columns, hybrid)
            if family in ("ridge", "ols"):
                betas[name] = dict(zip(columns, model.steps[-1][1].coef_.tolist()))
        audits.append(dict(year=year, fit_cut=cutoff.date().isoformat(),
                           max_train_label_end=train.label_end.max().date().isoformat(),
                           n_train=len(train), n_daily=len(daily), seconds=durations,
                           garch=asdict(gfit), standardized_coefficients=betas))
        outputs.append(output)
    result = pd.concat(outputs)
    if not result.index.is_unique:
        raise ValueError("Duplicate evaluated dates")
    main_grid = pd.DatetimeIndex([
        date for _, _, _, sample in annual_folds(panel, cfg["test_start"], cfg["end"], cfg["horizon"])
        for date in sample.index
    ])
    result["main"] = result.index.isin(main_grid)
    return result, audits


def circular_interval(difference, block, draws, seed):
    rng = np.random.default_rng(seed)
    n = len(difference)
    starts = rng.integers(0, n, size=(draws, (n + block - 1) // block))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    return np.quantile(difference[indices].mean(axis=1), [.025, .975]).tolist()


def summarize(cfg, predictions, audits):
    methods = ["rv20", "ewma", "ewma_calibrated", "garch", "vix_raw", "vix_calibrated", *MODEL_SPECS]

    def score(frame):
        return {name: metrics(frame.y, frame[name], frame.ewma) for name in methods}

    def differences(frame):
        return {name: float(np.mean(qlike(frame.y, frame[a]) - qlike(frame.y, frame[b])))
                for name, (a, b) in CONTRASTS.items()}

    main = predictions.loc[predictions.main]
    if (main.label_end.iloc[:-1].to_numpy() > main.index[1:].to_numpy()).any():
        raise ValueError("Main test horizons overlap")
    primary = qlike(main.y, main.ridge_h1) - qlike(main.y, main.ridge_h1_vix)
    periods = {str(year): {"dates": len(frame), **differences(frame)} for year, frame in main.groupby(main.index.year)}
    regimes = {str(stress): {"dates": len(frame), **differences(frame)} for stress, frame in main.groupby(main.stress)}
    worst = sorted(zip(main.index.strftime("%Y-%m-%d"), primary), key=lambda row: row[1])[:5]
    return dict(n_main=len(main), n_daily=len(predictions), main_start=main.index[0].date().isoformat(),
                main_end=main.index[-1].date().isoformat(), daily_start=predictions.index[0].date().isoformat(),
                daily_end=predictions.index[-1].date().isoformat(),
                main_metrics=score(main), daily_metrics=score(predictions), main_contrasts=differences(main),
                daily_contrasts=differences(predictions), primary_by_year=periods, primary_by_regime=regimes,
                primary_interval=circular_interval(primary, cfg["bootstrap_block"], cfg["bootstrap_draws"], cfg["seed"]),
                worst_vix_dates=worst, annual_fit_audit=audits)
