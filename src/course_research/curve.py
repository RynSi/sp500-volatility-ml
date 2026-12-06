"""Planned causal comparison on licensed SPX term-structure observations."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from volatility_ml.data import H1, VIX, annual_folds, make_panel
from volatility_ml.models import fit_multiplier, metrics, qlike
from volatility_ml.pipeline import circular_interval

NAMES = ("vix9d", "vix", "vix3m", "vix6m", "vix1y")
DAYS = (9, 30, 93, 184, 366)
BASE = [*H1, VIX]
EXTRA = [f"log_{name}" for name in NAMES if name != "vix"]


def curve_features(prices, cfg):
    """Use one calendar and one publication lag, aligned to the underlying."""
    panel = make_panel(prices, cfg)
    vol = prices[list(NAMES)].shift(cfg["vix_lag"])
    if ((vol.notna()) & ((vol <= 0.) | ~np.isfinite(vol))).any().any():
        raise ValueError("Invalid implied-volatility value")
    log_iv = 2. * np.log(vol / 100.)
    for name in NAMES:
        panel[f"log_{name}"] = log_iv[name]
    panel["pente"] = log_iv[["vix3m", "vix6m", "vix1y"]].mean(axis=1, skipna=False) - log_iv.vix9d
    weight = (30 - 9) / (93 - 9)
    panel["courbure"] = log_iv.vix - (1 - weight) * log_iv.vix9d - weight * log_iv.vix3m
    panel["common"] &= np.isfinite(log_iv).all(axis=1)
    return panel


def curve_design(train, valid, representation, n_components):
    """Scale features on the train. For PCA, keep VIX level and compress slopes."""
    if representation == "pca":
        scaler = StandardScaler()
        relative_train = train[EXTRA].subtract(train.log_vix, axis=0)
        relative_valid = valid[EXTRA].subtract(valid.log_vix, axis=0)
        x = scaler.fit_transform(relative_train)
        if np.linalg.matrix_rank(x) < n_components:
            raise ValueError("PCA rank below the frozen dimension")
        pca = PCA(n_components=n_components, svd_solver="full")
        scores = pca.fit_transform(x)
        next_scores = pca.transform(scaler.transform(relative_valid))
        base = StandardScaler().fit(train[BASE])
        return (np.column_stack([base.transform(train[BASE]), scores]),
                np.column_stack([base.transform(valid[BASE]), next_scores]),
                {"components": pca.components_.tolist(),
                 "variance": pca.explained_variance_ratio_.tolist()})
    new_columns = {"prix_vix": [], "maturites": EXTRA, "facteurs": ["pente", "courbure"]}
    columns = [*BASE, *new_columns[representation]]
    scaler = StandardScaler().fit(train[columns])
    return scaler.transform(train[columns]), scaler.transform(valid[columns]), None


def compare_curve(prices, cfg):
    plan = cfg["curve"]
    if tuple(plan["maturities_days"]) != DAYS:
        raise ValueError("Maturities differ from the Cboe conventions in the protocol")
    panel = curve_features(prices, cfg)
    start, end = pd.Timestamp(cfg["test_start"]), pd.Timestamp(cfg["end"])
    sessions = panel.index[(panel.index >= start) & (panel.index <= end)]
    grid = sessions[::cfg["horizon"]]
    mature_grid = grid[panel.loc[grid, "label_end"].le(end)]
    fits, pieces, notes = 0, [], []
    names = ("prix_vix", "facteurs", "maturites", "pca")
    for year, cut, train, valid in annual_folds(panel, start, end, cfg["horizon"]):
        if len(train) < plan["min_train"] or len(valid) < plan["min_per_year"]:
            raise ValueError(f"Insufficient paired coverage in {year}: train {len(train)}, evaluation {len(valid)}")
        estimate = pd.DataFrame({"y": valid.y, "ewma": valid.ewma}, index=valid.index)
        estimate["stress"] = valid.ewma.gt(train.ewma.quantile(.75))
        scale = fit_multiplier(train.y, train.vix_variance)
        estimate["vix_recalibre"] = valid.vix_variance * scale
        target = np.log(train.y)
        note = {"year": year, "n_train": len(train), "n_test": len(valid),
                "cut": cut.date().isoformat(), "max_label_end": train.label_end.max().date().isoformat()}
        for name in names:
            x, xv, details = curve_design(train, valid, name, plan["pca_components"])
            model = Ridge(alpha=plan["mean_ridge_penalty"] * len(train)).fit(x, target)
            estimate[name] = np.mean(np.exp(target - model.predict(x))) * np.exp(model.predict(xv))
            fits += 1
            if details:
                note["pca"] = details
        notes.append(note)
        pieces.append(estimate)
    wanted = set(mature_grid.year)
    if {note["year"] for note in notes} != wanted or not pieces:
        raise ValueError("No complete year-by-year comparison on the frozen grid")
    pred = pd.concat(pieces)
    if len(pred) < plan["min_grid_coverage"] * len(mature_grid):
        raise ValueError("Insufficient full-curve coverage on the frozen grid")
    left, right = plan["primary"]
    diff = qlike(pred.y, pred[left]) - qlike(pred.y, pred[right])
    for old, new in zip(notes[:-1], notes[1:]):
        matrix = np.asarray(old["pca"]["components"]) @ np.asarray(new["pca"]["components"]).T
        new["pca"]["similarity_to_previous_scaled_basis"] = np.abs(matrix).tolist()
    yearly = {str(y):float(diff[pred.index.year == y].mean()) for y in sorted(wanted)}
    lower, upper = circular_interval(diff, cfg["bootstrap_block"], cfg["bootstrap_draws"], cfg["seed"])
    values = {name: metrics(pred.y, pred[name], pred.ewma) for name in ("vix_recalibre", *names)}
    primary = {"mean": float(diff.mean()), "years": yearly,
               "positive_dates": int((diff > 0).sum()), "interval": [lower, upper],
               "stress": {str(k):float(diff[pred.stress.to_numpy() == k].mean())
                          for k in sorted(pred.stress.unique())}}
    favorable = (primary["mean"] > 0 and lower > 0 and sum(v > 0 for v in yearly.values()) >= 4
                 and values[right]["QLIKE"] < values["vix_recalibre"]["QLIKE"])
    return {"n": len(pred), "grid": len(mature_grid), "fits": fits, "metrics": values,
            "primary": primary, "audit": notes, "statistical_gate": bool(favorable)}
