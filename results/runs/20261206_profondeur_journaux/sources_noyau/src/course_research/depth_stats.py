"""Paired descriptive statistics for the SPX history experiment."""
import numpy as np

from volatility_ml.models import metrics, qlike
from .model_studies import _calibration


def levels(frame, forecast):
    return {**metrics(frame.y, forecast, frame.ewma), **_calibration(frame.y, forecast)}


def bootstrap_weights(n, blocks, draws, seed):
    """Match the historical circular block draws, shared across every contrast."""
    weights = {}
    for block in blocks:
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, n, size=(draws, (n + block - 1) // block))
        indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
        weights[str(block)] = np.stack([np.bincount(row, minlength=n) for row in indices]) / n
    return weights


def paired_diagnostics(frame, delta, reference, weights):
    years = frame.index.year
    mean = float(delta.mean())
    ref_mean = float(reference.mean())
    yearly = {}
    leave_out = {}
    for year in sorted(set(years)):
        member = years == year
        yearly[str(year)] = {"n": int(member.sum()), "gain": float(delta[member].mean())}
        leave_out[str(year)] = float(delta[~member].mean()) if (~member).any() else None
    regimes = {}
    for value, name in [(True, "stress"), (False, "calme")]:
        member = frame.stress.to_numpy() == value
        regimes[name] = {"n": int(member.sum()), "gain": float(delta[member].mean()) if member.any() else None}
    return {
        "n": len(frame), "gain": mean, "gain_relatif": mean / ref_mean if ref_mean > 0 else None,
        "mediane": float(np.median(delta)), "favorables": int((delta > 0).sum()),
        "defavorables": int((delta < 0).sum()), "egalites": int((delta == 0).sum()),
        "annees": yearly, "regimes": regimes, "retrait_annee": leave_out,
        "intervalles": {block: np.quantile(matrix @ delta, [.025, .975]).tolist()
                        for block, matrix in weights.items()},
    }


def describe_contrasts(panel, forecasts, contrasts, cfg, spec):
    """Terms are (forecast id, coefficient), with 2-term spreads or 4-term interactions."""
    result = {}
    for grid, frame in [("principale", panel.loc[panel.main]), ("quotidienne", panel)]:
        weights = bootstrap_weights(len(frame), spec["bootstrap_blocs"][grid],
                                    cfg["bootstrap_draws"], cfg["seed"])
        predictions = {key: value.loc[frame.index] for key, value in forecasts.items()}
        losses = {key: qlike(frame.y, value) for key, value in predictions.items()}
        scores = {key: levels(frame, value) for key, value in predictions.items()}
        spreads = {}
        for label, terms in contrasts.items():
            if not all(key in losses for key, _ in terms):
                continue
            delta = sum(weight * losses[key] for key, weight in terms)
            if len(terms) == 4:
                # A10 - A5, independently grouped as G_avec - G_sans.
                a, b, c, d = (losses[key] for key, _ in terms)
                if not np.allclose(delta, (d - b) - (c - a), rtol=0, atol=spec["tolerance_identite"]):
                    raise ValueError(f"Identité de l’interaction violée pour {label}.")
            spreads[label] = paired_diagnostics(frame, delta, losses[terms[0][0]], weights)
            if len(terms) == 4:
                # A difference of differences has no single baseline loss.
                spreads[label]["gain_relatif"] = None
        result[grid] = {"scores": scores, "contrastes": spreads}
    return result


def classify(score_grids, contrast, principal_block):
    main = score_grids["principale"]["contrastes"].get(contrast)
    daily = score_grids["quotidienne"]["contrastes"].get(contrast)
    if main is None or daily is None:
        return "non concluant techniquement"
    interval = main["intervalles"][str(principal_block)]
    for sign, decision in [(1, "gain stable"), (-1, "dégradation stable")]:
        if (sign * main["gain"] > 0 and sign * daily["gain"] > 0
                and all(sign * bound > 0 for bound in interval)
                and sum(sign * row["gain"] > 0 for row in main["annees"].values()) >= 2
                and all(sign * value > 0 for value in main["retrait_annee"].values())):
            return decision
    return "écart incertain"
