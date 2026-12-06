"""Descriptive family-wise intervals for the separate official VIX backcast sensitivity."""
from itertools import combinations
from statistics import NormalDist

import exchange_calendars as xc
import numpy as np
import pandas as pd

from volatility_ml.data import digest
from .depth_report import raw_qlike, read_audit, read_run
from .depth_stats import bootstrap_weights
from .portfolio import target_weights


def intervals_and_detection(differences, weights, alpha, power):
    """Fixed bootstrap scales, joint maximum statistic and indicative Gaussian MDE."""
    estimates = differences.mean(axis=0)
    centered = weights @ differences - estimates
    scales = centered.std(axis=0, ddof=1)
    valid = scales > 0
    standardized = np.zeros_like(centered)
    standardized[:, valid] = centered[:, valid] / scales[valid]
    critical = float(np.quantile(np.max(np.abs(standardized), axis=1), 1 - alpha))
    marginal = np.quantile(centered + estimates, [alpha / 2, 1 - alpha / 2], axis=0).T
    simultaneous = estimates[:, None] + np.array([-1, 1]) * critical * scales[:, None]
    mde = (critical + NormalDist().inv_cdf(power)) * scales
    return critical, marginal, simultaneous, scales, mde


def robustness_table(directory, reference, model_cfg, historical_cfg, spec, portfolio_cfg):
    result, matrix, ledger, panel = read_run(directory)
    prior, _, _, prior_panel = read_run(reference)
    if (result["cles"] != prior["cles"] or not panel.y.equals(prior_panel.y)
            or not panel.label_end.equals(prior_panel.label_end)):
        raise ValueError("Origines et labels non identiques au lot étendu précédent.")
    depths = spec["fenetres_inference"]
    models = model_cfg["representants"]
    pairs = [(model, short, long) for model in models for short, long in combinations(depths, 2)]
    report = {}
    for grid, frame in [("principale", panel.loc[panel.main]), ("quotidienne", panel)]:
        keys = [f"{model}:{w}" for model in models for w in depths]
        losses = {name: raw_qlike(frame.y, frame[name]) for name in keys}
        limits = portfolio_cfg["limits"]
        exposure = target_weights(frame[keys], portfolio_cfg["annualization_sessions"],
                                  portfolio_cfg["primary"]["volatility_target"], limits["minimum"], limits["maximum"])
        deltas = np.column_stack([losses[f"{model}:{a}"] - losses[f"{model}:{b}"] for model, a, b in pairs])
        blocks = spec["blocs_inference"][grid]
        bootstrap = bootstrap_weights(len(frame), blocks, historical_cfg["bootstrap_draws"], historical_cfg["seed"])
        outcomes = {str(size): intervals_and_detection(deltas, weights, spec["alpha_descriptif"], spec["puissance_indicative"])
                    for size, weights in bootstrap.items()}
        entries = {}
        for i, (model, a, b) in enumerate(pairs):
            k1, k2 = f"{model}:{a}", f"{model}:{b}"
            stats = result["scores"][grid]["scores"]
            entries[f"{model}:{a}>{b}"] = {
                "gain_qlike": float(deltas[:, i].mean()),
                "gain_qlike_relatif": float(deltas[:, i].mean() / losses[k1].mean()),
                "gain_mae_vol_pp": stats[k1]["ann_MAE_pp"] - stats[k2]["ann_MAE_pp"],
                "ecart_moyen_absolu_poids_pp": float(100 * (exposure[k2] - exposure[k1]).abs().mean()),
                "variation_moyenne_poids_pp": float(100 * (exposure[k2] - exposure[k1]).mean()),
                "fraction_meme_poids": float(np.isclose(exposure[k1], exposure[k2], atol=1e-12, rtol=0).mean()),
                "blocs": {size: {
                    "marginal_95": marginal[i].tolist(),
                    "simultane_95": simultaneous[i].tolist(),
                    "erreur_type_blocs": float(scales[i]),
                    "effet_detectable_80": float(mde[i]),
                } for size, (_, marginal, simultaneous, scales, mde) in outcomes.items()},
            }
        report[grid] = {"n": len(frame), "contrastes": entries,
                        "critiques_simultanees": {size: parts[0] for size, parts in outcomes.items()}}
    n_prelaunch = {}
    release = pd.Timestamp(spec["premiere_publication_vix_spx"])
    start, end = spec["debut_panel"], historical_cfg["end"]
    calendar = xc.get_calendar("XNYS", start=start, end=end).sessions_in_range(start, end)
    vix_source = pd.Series(calendar, index=calendar).shift(historical_cfg["vix_lag"])
    for row in matrix["travaux"]:
        if row["model"] == "ridge_direct_h1_vix" and row["window"] == "20":
            train = vix_source.loc[row["support"]["premiere_observation"]:row["support"]["derniere_observation"]]
            if len(train) != row["support"]["n"]:
                raise ValueError("Support du diagnostic pré-lancement incompatible.")
            n_prelaunch[row["cut"]] = {"labels": len(train), "vix_source_pre_lancement": int(train.lt(release).sum())}
    return {"etat": "VALIDE", "resultat": result, "comparaisons": report, "vix_pre_lancement": n_prelaunch,
            "reconciliation": read_audit(result, matrix, ledger, panel, model_cfg, historical_cfg, extended=True),
            "sha256_sortie_locale": digest(directory / "resultat.json")}
