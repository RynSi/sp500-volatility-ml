"""Separate, retrospective comparisons on the attested SPX evaluation dates."""

import numpy as np
import pandas as pd

from volatility_ml.data import H1, VIX, annual_folds
from volatility_ml.garch import fit_garch
from volatility_ml.models import estimator, fit_log_model, fit_multiplier, forecast_log, metrics, qlike
from volatility_ml.pipeline import circular_interval, garch_vector

from .qlike_ridge import fit_qlike_ridge

VIX_COLUMNS = [*H1, VIX]


def _prediction(model, train, daily, columns, *, hybrid=True, anchor="ewma"):
    if anchor != "ewma":
        # The frozen helper reads its offset from 'ewma'. Supply the new offset on copies.
        train = train.assign(ewma=train[anchor])
        daily = daily.assign(ewma=daily[anchor])
    fitted, factor = fit_log_model(model, train, columns, hybrid)
    forecast = forecast_log(fitted, factor, daily, columns, hybrid)
    if not (np.isfinite(forecast) & (forecast > 0)).all():
        raise ValueError("Prévisions non positives ou non finies.")
    return forecast


def _calibration(observed, forecast):
    missed = forecast < observed
    return {
        "moyenne_variance_prevue": float(forecast.mean()),
        "moyenne_variance_observee": float(observed.mean()),
        "erreur_signee_prevision_moins_observation": float((forecast - observed).mean()),
        "ecart_type_variance_prevue": float(forecast.std(ddof=0)),
        "ecart_type_variance_observee": float(observed.std(ddof=0)),
        "sous_estimations": int(missed.sum()),
        "pire_ratio_observation_prevision": float((observed[missed] / forecast[missed]).max()) if missed.any() else None,
    }


def _paired_results(predictions, columns, comparisons, cfg):
    main = predictions.loc[predictions.main]
    if main.empty or not predictions.index.is_unique or not predictions.index.is_monotonic_increasing:
        raise ValueError("Grilles de comparaison vides, dupliquées ou non ordonnées.")
    score = {
        grid: {name: {**metrics(frame.y, frame[name], frame.ewma), **_calibration(frame.y, frame[name])}
               for name in columns}
        for grid, frame in (("principale", main), ("quotidienne", predictions))
    }
    regimes = {}
    if "stress" in predictions:
        for stress, frame in main.groupby("stress"):
            regimes["stress" if stress else "calme"] = {
                "n": len(frame),
                "scores": {name: {"QLIKE": float(qlike(frame.y, frame[name]).mean()),
                                  **_calibration(frame.y, frame[name])}
                           for name in columns},
            }
    reaction = {}
    if "stress" in predictions:
        years = pd.Series(predictions.index.year, index=predictions.index)
        enters_stress = predictions.stress & ~predictions.stress.shift(fill_value=True) & years.eq(years.shift())
        reaction = {
            "entrees_en_stress_meme_annee": int(enters_stress.sum()),
            "variation_mediane_variance_en_pct": {
                name: float(100 * predictions[name].pct_change().loc[enters_stress].median())
                for name in columns
            } if enters_stress.any() else {},
        }
    contrasts = {}
    for challenger, baseline in comparisons:
        losses = qlike(predictions.y, predictions[baseline]) - qlike(predictions.y, predictions[challenger])
        delta = pd.Series(losses, index=predictions.index).loc[main.index]
        contrasts[f"{baseline}_moins_{challenger}"] = {
            "gain_principal": float(delta.mean()),
            "gain_quotidien": float(losses.mean()),
            "intervalle_descriptif_95": circular_interval(
                delta.to_numpy(), cfg["bootstrap_block"], cfg["bootstrap_draws"], cfg["seed"],
            ),
            "annees": {str(year): float(value) for year, value in delta.groupby(delta.index.year).mean().items()},
            "dates_favorables": int((delta > 0).sum()),
            "dates_defavorables": int((delta < 0).sum()),
        }
    return {"n_main": len(main), "n_daily": len(predictions), "scores": score,
            "regimes_principale": regimes, "reaction_quotidienne": reaction, "contrastes": contrasts}


def compare_xgboost(panel, folds, predictions, cfg, plan, *, har_predictions=None):
    """Choose one tree limit on 2019–2021 using price variables only.

    An optional HAR table must have the same origins, ordered HAR columns, and
    data and configuration provenance verified by the caller.
    """
    from xgboost import XGBRegressor, __version__

    har_columns = ["har_prix", "har_vix"]
    if har_predictions is not None:
        if (not har_predictions.index.equals(predictions.index)
                or har_predictions.columns.tolist() != har_columns):
            raise ValueError("Prévisions HAR incompatibles avec les clés ou les colonnes attendues.")
        values = har_predictions.to_numpy()
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError("Prévisions HAR non positives ou non finies.")
        predictions[har_columns] = har_predictions
    spec = plan["xgboost"]
    if __version__ != spec["version"]:
        raise ValueError(f"Le protocole utilise XGBoost {spec['version']}.")
    params = {
        "objective": "reg:squarederror", "booster": "gbtree", "tree_method": "hist",
        "grow_policy": "lossguide", "max_depth": 0, "max_bin": spec["max_bin"],
        "n_estimators": spec["rounds"], "learning_rate": spec["learning_rate"],
        "min_child_weight": spec["minimum_leaf_hessian"], "reg_lambda": spec["l2"],
        "subsample": 1, "colsample_bytree": 1, "n_jobs": 1, "device": "cpu",
        "random_state": cfg["seed"],
    }
    validation_end = pd.Timestamp(cfg["test_start"]) - pd.Timedelta(days=1)
    validation_folds = list(annual_folds(panel, cfg["validation_start"], validation_end, cfg["horizon"]))
    if not validation_folds:
        raise ValueError("Aucune origine de validation XGBoost admissible.")
    validation = {}
    for limit in spec["leaf_grid"]:
        losses = []
        for _, _, train, valid in validation_folds:
            forecast = _prediction(XGBRegressor(**params, max_leaves=limit), train, valid, H1)
            losses.extend(qlike(valid.y, forecast))
        validation[limit] = {"QLIKE": float(np.mean(losses)), "n": len(losses)}
    chosen = min(validation, key=lambda limit: (validation[limit]["QLIKE"], limit))
    for _, _, train, daily in folds:
        for label, columns in (("xgb_prix", H1), ("xgb_vix", VIX_COLUMNS)):
            predictions.loc[daily.index, label] = _prediction(
                XGBRegressor(**params, max_leaves=chosen), train, daily, columns,
            )
    if har_predictions is None:
        forecast_har(panel, folds, predictions, cfg, plan)
    benchmarks = ["hgb_h1_vix", "rf_h1_vix", "ridge_h1_vix", "ridge_direct_h1_vix",
                  "garch", "har_prix", "har_vix", "vix_calibrated"]
    return {"selection": {"max_leaves": chosen, "validation": validation, "version": __version__},
            "ajustements": {"xgboost_validation": len(spec["leaf_grid"]) * len(validation_folds),
                            "xgboost_evaluation": 2 * len(folds),
                            "har": 0 if har_predictions is not None else 2 * len(folds)},
            **_paired_results(predictions, ["xgb_prix", "xgb_vix", *benchmarks],
                              [("xgb_vix", "xgb_prix"), ("xgb_vix", "vix_calibrated")], cfg)}


def har_panel(panel, lags, floor):
    """Log means of past squared closes, using the original uncompressed calendar."""
    squares = panel.r.pow(2)
    features = {f"log_har{k}": np.log(squares.rolling(k).mean().clip(lower=floor)) for k in lags}
    return panel.assign(**features), list(features)


def forecast_har(panel, folds, predictions, cfg, plan):
    enriched, har = har_panel(panel, plan["har_lags"], plan["har_variance_floor"])
    for _, _, train, daily in folds:
        for label, cols in (("har_prix", har), ("har_vix", [*har, VIX])):
            predictions.loc[daily.index, label] = _prediction(
                estimator("ols", None, cfg["seed"]), enriched.loc[train.index], enriched.loc[daily.index], cols,
                hybrid=False,
            )


def compare_har(panel, folds, predictions, cfg, plan):
    forecast_har(panel, folds, predictions, cfg, plan)
    return {"zeros_journaliers_eligibles": int(panel.loc[panel.common, "r"].eq(0).sum()),
            "ajustements": {"har": 2 * len(folds)},
            **_paired_results(predictions, ["har_prix", "har_vix", "vix_calibrated"],
                              [("har_vix", "har_prix"), ("har_vix", "vix_calibrated")], cfg)}


def garch_training_anchors(returns, archived_garch, first_test_year, horizon, minimum, *, calibrate_garch=None):
    """Use a frozen annual parameter vector at each historical forecast origin."""
    calibrate_garch = fit_garch if calibrate_garch is None else calibrate_garch
    parts = []
    details = []
    for year in sorted(set(returns.index.year)):
        if year >= first_test_year:
            break
        year_index = returns.index[returns.index.year == year]
        cutoff = year_index[0]
        prefix = returns.loc[returns.index < cutoff]
        if len(prefix) < minimum:
            continue
        fit = calibrate_garch(prefix.to_numpy())
        history = returns.loc[:year_index[-1]]
        forecast = pd.Series(garch_vector(history.to_numpy(), fit, horizon), index=history.index)
        parts.append(forecast.loc[year_index])
        details.append({"annee": int(year), "coupure": cutoff.date().isoformat(),
                        "dernier_rendement_calibration": prefix.index[-1].date().isoformat(),
                        "n_calibration": len(prefix)})
    if not parts:
        raise ValueError("Préfixe GARCH préquentiel indisponible.")
    anchors = pd.concat([*parts, archived_garch]).rename("garch_anchor")
    if (not anchors.index.is_unique or not anchors.index.is_monotonic_increasing
            or not (anchors.gt(0) & np.isfinite(anchors)).all()):
        raise ValueError("Clés ou valeurs GARCH incompatibles avec l’ancrage préquentiel.")
    return anchors, details


def compare_garch_anchors(panel, folds, predictions, cfg, plan, alpha, *, calibrate_garch=None):
    first_test_year = pd.Timestamp(cfg["test_start"]).year
    anchors, calibrations = garch_training_anchors(
        panel.r.dropna(), predictions.garch, first_test_year, cfg["horizon"], plan["garch_minimum_returns"],
        calibrate_garch=calibrate_garch,
    )
    enriched = panel.join(anchors)
    training = []
    variants = [
        ("ridge_direct_commun", VIX_COLUMNS, False, "ewma"),
        ("ridge_ewma_prix_commun", H1, True, "ewma"),
        ("ridge_ewma_vix_commun", VIX_COLUMNS, True, "ewma"),
        ("ridge_garch_prix", H1, True, "garch_anchor"),
        ("ridge_garch_vix", VIX_COLUMNS, True, "garch_anchor"),
    ]
    for year, cut, train, daily in folds:
        if not train.index[train.index >= anchors.index[0]].isin(anchors.index).all():
            raise ValueError(f"Ancre GARCH manquante après le préfixe initial en {year}.")
        common = enriched.loc[train.index.intersection(anchors.index)]
        if common.empty or not common.label_end.lt(cut).all():
            raise ValueError(f"Apprentissage commun GARCH/EWMA incompatible en {year}.")
        training.append({"annee": year, "n_train": len(common), "n_ecarte_demarrage": len(train) - len(common),
                         "premiere_origine": common.index[0].date().isoformat(),
                         "derniere_maturite": common.label_end.max().date().isoformat()})
        for label, cols, hybrid, anchor in variants:
            predictions.loc[daily.index, label] = _prediction(
                estimator("ridge", alpha, cfg["seed"]), common, enriched.loc[daily.index], cols,
                hybrid=hybrid, anchor=anchor,
            )
    comparisons = [("ridge_garch_prix", "ridge_ewma_prix_commun"), ("ridge_garch_vix", "ridge_ewma_vix_commun"),
                   ("ridge_garch_vix", "ridge_garch_prix"), ("ridge_garch_vix", "garch"),
                   ("ridge_garch_vix", "vix_calibrated")]
    columns = ["ewma", "garch", *(variant[0] for variant in variants), "vix_calibrated"]
    return {"calibrations_pretest": calibrations, "supports": training,
            "ajustements": {"ridge": len(training) * len(variants), "garch": len(calibrations)},
            **_paired_results(predictions, columns, comparisons, cfg)}


def compare_direct_vix(folds, predictions, cfg, alpha):
    """Add the price-only direct Ridge to verified same-train VIX references."""
    for _, _, train, daily in folds:
        model = estimator("ridge", alpha, cfg["seed"])
        predictions.loc[daily.index, "ridge_direct_h1"] = _prediction(
            model, train, daily, H1, hybrid=False,
        )
    columns = ["ridge_direct_h1", "ridge_direct_h1_vix", "vix_calibrated"]
    comparisons = [("ridge_direct_h1_vix", "ridge_direct_h1"),
                   ("ridge_direct_h1_vix", "vix_calibrated")]
    return {"ajustements": {"ridge": len(folds)},
            **_paired_results(predictions, columns, comparisons, cfg)}


def compare_qlike(folds, predictions, cfg, alpha):
    details = []
    for year, _, train, daily in folds:
        penalty = alpha / len(train)
        fitted = fit_qlike_ridge(train[VIX_COLUMNS], train.y, train.ewma, penalty=penalty)
        predictions.loc[daily.index, "ridge_qlike_vix"] = fitted.predict(daily[VIX_COLUMNS], daily.ewma)
        details.append({"annee": year, "penalite_moyenne": penalty, "gradient_max": fitted.gradient_max})
    return {"controles_numeriques": details,
            "ajustements": {"ridge_qlike": len(details)},
            **_paired_results(predictions, ["ridge_qlike_vix", "ridge_h1_vix", "vix_calibrated"],
                              [("ridge_qlike_vix", "ridge_h1_vix"), ("ridge_qlike_vix", "vix_calibrated")], cfg)}


def window_start(calendar, first_feature, cut, years):
    """Retain a full origin window, including the feature warm-up before its start."""
    start = cut - pd.DateOffset(years=years)
    if start < calendar[0]:
        return None
    first_session = calendar[calendar.searchsorted(start)]
    return first_session if first_session >= first_feature else None


def compare_training_windows(panel, folds, predictions, cfg, plan):
    first_feature = panel.index[panel.common][0]
    validation_year = plan["window_validation_year"]
    first_test_year = plan["window_first_evaluation_year"]
    if first_test_year <= validation_year:
        raise ValueError("La validation des fenêtres doit précéder leur évaluation.")
    validation_folds = [fold for fold in folds if fold[0] == validation_year]
    evaluation_folds = [fold for fold in folds if fold[0] >= first_test_year]
    if not validation_folds or not evaluation_folds:
        raise ValueError("Coupures de validation ou d’évaluation des fenêtres absentes.")
    first_evaluation_cutoff = min(cut for _, cut, _, _ in evaluation_folds)
    annual_validation = predictions.loc[predictions.main & (predictions.index.year == validation_year)]
    mature = annual_validation.label_end.lt(first_evaluation_cutoff)
    validation_origins = annual_validation.index[mature]
    evaluation_mask = predictions.index.year >= first_test_year
    if not len(validation_origins) or not predictions.loc[evaluation_mask, "main"].any():
        raise ValueError("Grille de validation mûre ou d’évaluation vide.")

    selected_folds = [*validation_folds, *evaluation_folds]
    starts = {
        years: {year: window_start(panel.index, first_feature, cut, years) for year, cut, _, _ in selected_folds}
        for years in plan["window_years"]
    }
    available = {str(years): dates for years, dates in starts.items() if None not in dates.values()}
    windows = {"croissante": {year: first_feature for year, _, _, _ in selected_folds}, **available}
    sizes = {label: [] for label in windows}

    def forecast_windows(stage_folds):
        for year, cut, train, daily in stage_folds:
            for label, dates in windows.items():
                recent = train.loc[dates[year]:]
                if recent.empty or not recent.label_end.lt(cut).all():
                    raise ValueError(f"Fenêtre d’apprentissage vide ou immature en {year}.")
                model = estimator("ridge", plan["window_ridge_mean_penalty"] * len(recent), cfg["seed"])
                predictions.loc[daily.index, f"ridge_{label}"] = _prediction(
                    model, recent, daily, VIX_COLUMNS, hybrid=False,
                )
                scale = fit_multiplier(recent.y, recent.vix_variance)
                predictions.loc[daily.index, f"vix_{label}"] = scale * daily.vix_variance
                sizes[label].append({"annee": year, "n_train": len(recent),
                                     "debut_calendaire": dates[year].date().isoformat(),
                                     "derniere_maturite": recent.label_end.max().date().isoformat()})

    forecast_windows(validation_folds)
    valid = predictions.loc[validation_origins]
    columns = [f"{family}_{label}" for family in ("ridge", "vix") for label in windows]
    validation = {model: float(qlike(valid.y, valid[model]).mean()) for model in columns}
    chosen = {family: min(windows, key=lambda label: validation[f"{family}_{label}"])
              for family in ("ridge", "vix")}
    forecast_windows(evaluation_folds)
    evaluation = predictions.loc[evaluation_mask]
    comparisons = [(f"{family}_{label}", f"{family}_croissante")
                   for family in ("ridge", "vix") for label in available]
    n_adjustments = len(selected_folds) * len(windows)
    return {"fenetres_non_admissibles": [years for years in starts if str(years) not in available],
            "validation": {"annee": validation_year, "n": len(valid), "QLIKE": validation, "choix": chosen,
                           "premiere_coupure_evaluation": first_evaluation_cutoff.date().isoformat(),
                           "origines_exclues_maturite": annual_validation.index[~mature].strftime("%Y-%m-%d").tolist()},
            "ajustements": {"ridge": n_adjustments, "facteur_vix": n_adjustments},
            "supports": sizes, "penalite_ridge_par_observation": plan["window_ridge_mean_penalty"],
            **_paired_results(evaluation, columns, comparisons, cfg)}
