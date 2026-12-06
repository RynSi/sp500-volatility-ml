"""Walk-forward SPX depth comparisons against a preregistered key matrix."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
import pandas as pd

from volatility_ml.data import H0, H1, VIX
from volatility_ml.models import estimator, fit_log_model, fit_multiplier, forecast_log, qlike, xgboost_estimator
from volatility_ml.pipeline import MODEL_SPECS, garch_vector

from .depth_stats import classify, describe_contrasts, levels
from .evidence import key_proof
from .garch_box import fit_cboe_garch
from .model_studies import har_panel, window_start
from .depth_qlike import depth_qlike
from .depth_reuse import forecast_digest, read_previous

VALIDATED = {"VALIDE", "REUTILISE_VERIFIE"}
FIXED = ("rv20", "ewma", "vix_raw")


@dataclass(frozen=True)
class Model:
    family: str
    columns: tuple = ()
    offset: str = "direct"
    common_garch: bool = False


def inventory(har):
    models = {
        label: Model(family, tuple(columns), "ewma" if hybrid else "direct")
        for label, (family, columns, hybrid) in MODEL_SPECS.items()
    }
    models.update({
        "ewma_calibrated": Model("facteur", offset="ewma"),
        "vix_calibrated": Model("facteur", (VIX,), offset="vix_variance"),
        "garch": Model("garch"),
        "ridge_direct_h1": Model("ridge", tuple(H1)),
        "har_prix": Model("ols", tuple(har)),
        "har_vix": Model("ols", (*har, VIX)),
        "ridge_qlike_prix": Model("qlike", tuple(H1), "ewma"),
        "ridge_qlike_vix": Model("qlike", (*H1, VIX), "ewma"),
        "ridge_no_signed_vix": Model("ridge", (*H0, "downside20", VIX), "ewma"),
    })
    for name in ("ols", "rf", "hgb", "xgb"):
        models[f"{name}_h1"] = Model(name, tuple(H1), "ewma")
        models[f"{name}_h1_vix"] = Model(name, (*H1, VIX), "ewma")
    for label, source in (
        ("ridge_direct_commun", "ridge_direct_h1_vix"),
        ("ridge_direct_prix_commun", "ridge_direct_h1"),
        ("ridge_ewma_prix_commun", "ridge_h1"),
        ("ridge_ewma_vix_commun", "ridge_h1_vix"),
    ):
        model = models[source]
        models[label] = Model(model.family, model.columns, model.offset, common_garch=True)
    for label, columns in (("ridge_garch_prix", H1), ("ridge_garch_vix", [*H1, VIX])):
        models[label] = Model("ridge", tuple(columns), "garch_anchor", common_garch=True)
    return models


def ablations():
    return {
        "ridge_H0": ("ridge_h0", "ridge_h0_vix"),
        "ridge_H0_downside": ("ridge_no_signed", "ridge_no_signed_vix"),
        "ridge_H1": ("ridge_h1", "ridge_h1_vix"),
        "ridge_direct": ("ridge_direct_h1", "ridge_direct_h1_vix"),
        "HAR": ("har_prix", "har_vix"),
        "ridge_ewma_commun": ("ridge_ewma_prix_commun", "ridge_ewma_vix_commun"),
        "ridge_direct_commun": ("ridge_direct_prix_commun", "ridge_direct_commun"),
        "ridge_garch": ("ridge_garch_prix", "ridge_garch_vix"),
        "qlike": ("ridge_qlike_prix", "ridge_qlike_vix"),
        **{name: (f"{name}_h1", f"{name}_h1_vix") for name in ("ols", "rf", "hgb", "xgb")},
    }


def model_exclusions():
    return {
        "RV20, EWMA brute, VIX brut": "Références causales sans paramètre estimé. Aucune fenêtre à régler.",
        "GARCH univarié, facteurs EWMA/VIX": "Contrats de référence distincts, sans variante VIX appariée.",
        "H4": "Mélange de modèles et politique historique. L’essai isole la combinaison de fenêtres d’un modèle.",
        "H13": "Nouvel ancrage VIX et mémoires supplémentaires, hors ablation de l’architecture comparable H0/H1.",
        "Courbe implicite": "Contrat à cinq maturités distinctes. Les deux CSV du lot ne couvrent que SPX et VIX.",
        "A20": "Fonction algébrique historiquement contrôlée, sans comparaison empirique homologuée.",
    }


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def key_span(index):
    payload = ("\n".join(index.strftime("%Y-%m-%d")) + "\n").encode() if len(index) else b""
    return sha256(payload).hexdigest()


def prepare_panel(prices, panel_builder, cfg, spec, old_keys, studies):
    """Establish origins and target maturity independently of model outputs."""
    from volatility_ml.data import annual_folds

    panel = panel_builder(prices, cfg)
    if not panel.common.iloc[60:-cfg["horizon"]].all():
        raise ValueError("Origines admissibles non continues après amorçage.")
    panel, har = har_panel(panel, studies["har_lags"], studies["har_variance_floor"])
    spacing = cfg["horizon"]
    grid = pd.DatetimeIndex([
        date for _, _, _, rows in annual_folds(panel, cfg["test_start"], cfg["end"], spacing)
        for date in rows.index
    ])
    daily = pd.concat([rows for _, _, _, rows in annual_folds(panel, cfg["test_start"], cfg["end"], spacing, spacing=1)])
    daily = daily.assign(main=daily.index.isin(grid), stress=False)
    if key_proof(daily) != old_keys:
        raise ValueError("Les clés Cboe diffèrent du calendrier historique attesté.")
    evaluation = daily.loc[daily.index.year >= spec["premiere_annee_evaluation"]].copy()
    if (int(evaluation.main.sum()), len(evaluation)) != (35, 711):
        raise ValueError("Clés d’évaluation inattendues.")
    first_eval = evaluation.index[0]
    validation = daily.loc[daily.main & (daily.index.year == spec["annee_validation"])]
    excluded = validation.index[~validation.label_end.lt(first_eval)]
    validation = validation.loc[validation.label_end.lt(first_eval)]
    if (validation.index.strftime("%Y-%m-%d").tolist() != spec["validation_origines"]
            or excluded.strftime("%Y-%m-%d").tolist() != spec["validation_exclues"]):
        raise ValueError("La liste des origines de validation mûres a changé.")
    for year in sorted(set(evaluation.index.year)):
        cutoff = panel.index[panel.index.year == year][0]
        learned = panel.loc[panel.common & panel.label_end.lt(cutoff), "ewma"]
        evaluation.loc[evaluation.index.year == year, "stress"] = (
            evaluation.loc[evaluation.index.year == year, "ewma"] > learned.quantile(.75)
        )
    return panel, validation, evaluation, har


def support(panel, cut, window, family):
    """Return estimation keys. Purge old supervisory labels at the recent origin."""
    calendar = panel.index
    garch = family == "garch"
    admissible = panel.r.notna() if garch else panel.common
    prefix = panel.loc[admissible & (calendar < cut if garch else panel.label_end.lt(cut))]
    theoretical = calendar[0] if window == "croissante" else cut - pd.DateOffset(
        years=3 if window == "ancien" else int(window))
    first = prefix.index[0] if window == "croissante" else window_start(
        calendar, panel.index[admissible][0], cut, 3 if window == "ancien" else int(window)
    )
    if first is None:
        return None, {"debut_theorique": str(theoretical.date()), "motif": "historique ou warm-up incomplet"}
    recent = prefix.loc[first:]
    if window == "ancien":
        before_recent = prefix.index < recent.index[0] if garch else prefix.label_end.lt(recent.index[0])
        train = prefix.loc[before_recent].tail(len(recent))
        theoretical = train.index[0] if not train.empty else theoretical
        if len(train) != len(recent) or len(train) == 0:
            return None, {"motif": "effectif ancien insuffisant après purge"}
    else:
        train = recent
    if train.empty or (not garch and not train.label_end.lt(cut).all()):
        raise ValueError("Train vide ou immature.")
    if not calendar[calendar.slice_indexer(train.index[0], train.index[-1])].equals(train.index):
        raise ValueError("Le train contient une séance manquante.")
    details = {
        "debut_theorique": str(theoretical.date()), "premiere_observation": str(train.index[0].date()),
        "derniere_observation": str(train.index[-1].date()), "n": len(train),
        "derniere_maturite": None if garch else str(train.label_end.max().date()),
        "unite": "rendements de vraisemblance" if garch else "labels mûrs",
        "sha256_train": key_span(train.index),
    }
    if window == "ancien":
        details.update(premiere_origine_recente=str(recent.index[0].date()),
                       n_recent=len(recent), purge_seances=calendar.get_loc(recent.index[0])
                       - calendar.get_loc(train.index[-1]) - 1)
    return train.index, details


def cut_schedule(panel, evaluation, freq):
    """Use actual XNYS sessions, including days with no mature evaluation label."""
    if freq == "annuelle":
        return pd.DatetimeIndex([panel.index[panel.index.year == year][0]
                                 for year in sorted(set(evaluation.index.year))])
    return panel.loc[evaluation.index[0]:evaluation.index[-1]].index[::int(freq)]


def fit_key(data_id, lot, stage, model, window, cut, anchor, freq, phase):
    return "|".join([data_id, lot, stage, model, window, str(cut.date()), anchor, str(freq), phase])


def fit_plan(panel, validation, evaluation, models, spec, data_id, *, extended_windows=None):
    """Declare scheduled model/window/cut/anchor/phase keys before fitting."""
    rows, supports = [], {}
    lot = spec["lot"] if extended_windows is None else spec["lot"] + "_etendu"

    def add(stage, sample, method_names, windows, frequency="annuelle", phase="evaluation"):
        cuts = cut_schedule(panel, sample, frequency)
        for i, cut in enumerate(cuts):
            right = cuts[i + 1] if i + 1 < len(cuts) else pd.Timestamp.max
            out = sample.index[(sample.index >= cut) & (sample.index < right)]
            for window in windows:
                for name in method_names:
                    model = models[name]
                    support_key = (cut, window, model.family == "garch")
                    if support_key not in supports:
                        supports[support_key] = support(panel, cut, window, model.family)
                    train, train_info = supports[support_key]
                    anchor = ("garch_prequentiel_commun" if model.common_garch else
                              "garch_filtre_depuis_train" if model.family == "garch" else model.offset)
                    rows.append({
                        "key": fit_key(data_id, lot, stage, name, window, cut, anchor, frequency, phase),
                        "stage": stage, "model": name, "window": window, "cut": cut, "frequency": frequency,
                        "phase": phase, "anchor": anchor, "train": train, "origins": out, "support": train_info,
                    })
    if extended_windows is None:
        add("principale", validation, models, spec["fenetres"], phase="validation")
        add("principale", evaluation, models, spec["fenetres"])
        add("recence", evaluation, models, ["ancien"])
        add("courbe", evaluation, spec["representants"], spec["extensions"])
        add("frequence", evaluation, spec["representants"], ["5", "10"], spec["frequence"])
    else:
        add("etendu", validation, spec["representants"], extended_windows, phase="validation")
        add("etendu", evaluation, spec["representants"], extended_windows)
    keys = [row["key"] for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Matrice de contrats dupliquée.")
    return rows


def forecast_id(row):
    return f'{row["model"]}:{row["window"]}' if row["stage"] != "frequence" else f'{row["model"]}:{row["window"]}:20'


def combine_windows(forecasts, model):
    parts = [forecasts.get(f"{model}:{window}") for window in ("3", "5", "10")]
    if any(part is None for part in parts):
        return None
    if not all(part.index.equals(parts[0].index) for part in parts):
        raise ValueError("Combinaison de fenêtres sur des origines différentes.")
    return sum(parts) / 3


def contrast_plan(models, spec, choices, *, extended_windows=None):
    """Keys and required legs come from the design, independently of forecast availability."""
    pairs = {}

    def add(label, a, b):
        pairs[label] = [(a, 1), (b, -1)]

    if extended_windows is not None:
        for model in spec["representants"]:
            for window in extended_windows:
                if window != "5":
                    add(f"etendu:{model}:5>{window}", f"{model}:5", f"{model}:{window}")
                if window not in ("5", "10"):
                    add(f"etendu:{model}:10>{window}", f"{model}:10", f"{model}:{window}")
        return pairs
    for model in models:
        for a, b in [("5", "10"), ("3", "5"), ("3", "10"), ("10", "croissante")]:
            add(f"profondeur:{model}:{a}>{b}", f"{model}:{a}", f"{model}:{b}")
        for w in spec["fenetres"]:
            add(f"benchmark:{model}:{w}", f"vix_calibrated:{w}", f"{model}:{w}")
        add(f"recence:{model}", f"{model}:ancien", f"{model}:3")
        for w in [*spec["fenetres"], "validation"]:
            if w == "validation" and choices.get(model) is None:
                continue
            add(f"combinaison:{model}:{w}", f"{model}:{choices[model] if w == 'validation' else w}", f"{model}:moyenne")
        add(f"combinaison:{model}:vix_moyenne", "vix_calibrated:moyenne", f"{model}:moyenne")
        if choices.get("vix_calibrated") is not None:
            add(f"combinaison:{model}:vix_validation", f'vix_calibrated:{choices["vix_calibrated"]}', f"{model}:moyenne")
    for label, (no, yes) in ablations().items():
        add(f"vix:{label}:5", f"{no}:5", f"{yes}:5")
        add(f"vix:{label}:10", f"{no}:10", f"{yes}:10")
        pairs[f"vix:{label}:interaction"] = [(f"{no}:10", 1), (f"{yes}:10", -1),
                                              (f"{no}:5", -1), (f"{yes}:5", 1)]
    for model in spec["representants"]:
        for w in spec["extensions"]:
            add(f"courbe:{model}:{w}", f"{model}:5", f"{model}:{w}")
        for w in ("5", "10"):
            add(f"frequence:{model}:{w}", f"{model}:{w}", f"{model}:{w}:20")
        add(f"frequence:{model}:profondeur_20", f"{model}:5:20", f"{model}:10:20")
        pairs[f"frequence:{model}:interaction"] = [
            (f"{model}:5:20", 1), (f"{model}:10:20", -1), (f"{model}:5", -1), (f"{model}:10", 1),
        ]
    return pairs


def audit_plan(rows):
    return [{
        **{key: value for key, value in row.items() if key not in {"train", "origins", "cut"}},
        "cut": str(row["cut"].date()), "n_origins": len(row["origins"]),
        "origins_sha256": key_span(row["origins"]), "etat": "NON_COMMENCE", "ajustements_attendus": 1,
    } for row in rows]


def checked_keys(expected, observed, label):
    """Report differences, including duplicates, even if a simple count agrees."""
    expected, observed = list(expected), list(observed)
    return {
        "objet": label, "attendus": len(expected), "valides": len(set(observed)),
        "manquants": sorted(set(expected) - set(observed)),
        "inattendus": sorted(set(observed) - set(expected)),
        "doublons": len(observed) - len(set(observed)),
    }


def complete(checks):
    return all(not (entry["manquants"] or entry["inattendus"] or entry["doublons"]) for entry in checks)


def anchor_plan(returns, panel, evaluation, studies, data_id, spec):
    rows = []
    first = panel.index[panel.common][0]
    for year in range(first.year, evaluation.index[-1].year + 1):
        segment = panel.index[(panel.index.year == year) & (panel.index >= first)
                              & (panel.index <= evaluation.index[-1])]
        cut = panel.index[panel.index.year == year][0]
        prefix = returns.loc[returns.index < cut]
        key = fit_key(data_id, spec["lot"], "ancres", "garch", "croissante", cut,
                      "prefixe_spx_2009", "annuelle", "validation" if year <= spec["annee_validation"] else "evaluation")
        if len(prefix) < studies["garch_minimum_returns"]:
            raise ValueError(f"Préfixe GARCH préquentiel trop court dès {cut.date()}.")
        rows.append({"key": key, "stage": "ancres", "model": "garch", "window": "croissante",
                     "cut": cut, "train": prefix.index, "origins": segment, "anchor": "prefixe_spx_2009",
                     "frequency": "annuelle", "phase": "validation" if year <= spec["annee_validation"] else "evaluation",
                     "support": {"sha256_train": key_span(prefix.index), "n": len(prefix),
                                 "derniere_observation": str(prefix.index[-1].date())}})
    return rows


def make_estimator(model, n, cfg, spec, studies):
    p = spec["reglages"]
    if model.family == "xgb":
        return xgboost_estimator(studies["xgboost"], cfg["seed"], p["xgb"])
    penalty = p["ridge_reference"] / p["ridge_denominator"]
    parameter = n * penalty if model.family == "ridge" else p.get(model.family)
    return estimator(model.family, parameter, cfg["seed"])


def linear_parameters(columns, beta, intercept, scaler):
    original = beta / scaler.scale_
    return {
        "beta_standardises": dict(zip(columns, beta.tolist())),
        "beta_unites_originales": dict(zip(columns, original.tolist())),
        "intercept_standardise": float(intercept),
        "intercept_unites_originales": float(intercept - original @ scaler.mean_),
    }


def fit_predictor(model, train, returns, cfg, spec, studies, *, previous_error=None):
    """Produce one fitted predictor and auditable parameters, with no future labels."""
    if model.family == "garch":
        fit, attempts = fit_cboe_garch(returns)
        starts = [(0.05, 0.90), (0.10, 0.80), (0.05, 0.94)]
        initial_pct = fit.initial_variance * 100**2
        for trace, (alpha, beta) in zip(attempts, starts):
            trace["depart"] = {"log_omega": float(np.log(max(1e-10, initial_pct * (1 - (alpha + beta))))),
                               "persistance": alpha + beta, "part_choc": alpha / (alpha + beta)}
        return fit, {"parametres": asdict(fit), "persistance": fit.persistence, "departs": attempts,
                     "entrainement": None, "raison_train": "vraisemblance journalière, sans Y20 ajusté"}
    columns = list(model.columns)
    parameters = {}
    if model.family == "facteur":
        scale = fit_multiplier(train.y, train[model.offset])
        parameters["facteur"] = scale

        def predict(sample):
            return scale * sample[model.offset]
    elif model.family == "qlike":
        p = spec["reglages"]["ridge_reference"] / spec["reglages"]["ridge_denominator"]
        fitted, recovery = depth_qlike(train[columns], train.y, train[model.offset], p, previous_error=previous_error)
        parameters = {**linear_parameters(columns, fitted.coefficients, fitted.intercept, fitted.scaler),
                      "gradient_max": fitted.gradient_max, "penalite_moyenne": p, "reprise_numerique": recovery}

        def predict(sample):
            return fitted.predict(sample[columns], sample[model.offset])
    else:
        hybrid = model.offset != "direct"
        fit_train = train.assign(ewma=train[model.offset]) if hybrid and model.offset != "ewma" else train
        fitted, smear = fit_log_model(make_estimator(model, len(train), cfg, spec, studies),
                                      fit_train, columns, hybrid)
        parameters["smearing"] = smear
        if model.family in ("ridge", "ols"):
            scaler, regression = (step[1] for step in fitted.steps)
            parameters.update(linear_parameters(columns, regression.coef_, regression.intercept_, scaler))
            if model.family == "ridge":
                parameters["alpha_somme"] = regression.alpha
        elif model.family == "rf":
            trees = fitted.estimators_
            parameters.update(trees=len(trees), feuille_min=fitted.min_samples_leaf,
                              profondeur_moyenne=float(np.mean([tree.get_depth() for tree in trees])),
                              feuilles_moyennes=float(np.mean([tree.get_n_leaves() for tree in trees])))
        elif model.family == "hgb":
            parameters.update(iterations=fitted.n_iter_, plafond_feuilles=fitted.max_leaf_nodes)
        elif model.family == "xgb":
            parameters.update(iterations=fitted.get_booster().num_boosted_rounds(),
                              plafond_feuilles=spec["reglages"]["xgb"])

        def predict(sample):
            data = sample.assign(ewma=sample[model.offset]) if hybrid and model.offset != "ewma" else sample
            return forecast_log(fitted, smear, data, columns, hybrid)
    return predict, {"parametres": parameters, "entrainement": levels(train, predict(train))}


def predict_fitted(predictor, model, returns, train, sample, horizon):
    if model.family != "garch":
        return predictor(sample)
    history = returns.loc[train[0]:sample.index[-1]]
    forecast = pd.Series(garch_vector(history.to_numpy(), predictor, horizon), index=history.index)
    return forecast.loc[sample.index]


def status_counts(records):
    values = list(records.values())
    return {
        "attendus": len(values),
        "nouveaux_valides": sum(item["etat"] == "VALIDE" for item in values),
        "reutilisations": sum(item["etat"] == "REUTILISE_VERIFIE" for item in values),
        "facteurs_analytiques": sum(item.get("nature") == "facteur" and item["etat"] == "VALIDE" for item in values),
        "garch_valides_incluant_ancres": sum(item.get("nature") == "garch" and item["etat"] == "VALIDE" for item in values),
        "estimateurs_fits_sans_facteurs": sum(item["etat"] == "VALIDE" and item.get("nature") != "facteur"
                                             for item in values),
        "echecs": sum(item["etat"] == "ECHEC" for item in values),
        "bloques": sum(item["etat"] == "BLOQUE" for item in values),
    }


def verify_records(planned, ledger, pieces):
    fit_check = checked_keys((row["key"] for row in planned),
                             (key for key, value in ledger.items() if value["etat"] in VALIDATED),
                             "ajustements")
    dates_check = checked_keys(
        (row["key"] for row in planned),
        (row["key"] for row in planned if row["key"] in pieces and
         pieces[row["key"]].index.equals(row["origins"]) and
         (np.isfinite(pieces[row["key"]]) & pieces[row["key"]].gt(0)).all()),
        "prévisions par calendrier exact et positivité",
    )
    return [fit_check, dates_check]


def assemble(rows, pieces, index):
    blocks = {}
    for row in rows:
        blocks.setdefault(forecast_id(row), []).append(pieces.get(row["key"]))
    return {key: values for key, parts in blocks.items() if all(part is not None for part in parts)
            and (values := pd.concat(parts)).index.equals(index)}


def run_depth(panel, validation, evaluation, returns, har, cfg, spec, studies, data_id,
              archive: Path, *, extended_windows=None, reuse=None):
    """Execute the frozen matrix, then reconcile receipts and publish aggregate scores."""
    models = inventory(har)
    plan = fit_plan(panel, validation, evaluation, models, spec, data_id, extended_windows=extended_windows)
    anchors = [] if extended_windows is not None else anchor_plan(returns, panel, evaluation, studies, data_id, spec)
    archive.mkdir(parents=False, exist_ok=False)
    strategy_start = perf_counter()
    dry_choices = {model: "3" for model in models}  # Symbolic cardinality; actual choices bind before evaluation.
    matrix = {
        "modeles": {key: asdict(value) for key, value in models.items()},
        "non_applicables": model_exclusions(), "travaux": audit_plan([*anchors, *plan]),
        "fixes": list(FIXED), "contrastes": list(contrast_plan(models, spec, dry_choices, extended_windows=extended_windows)),
        "previsions_combinees": list(models) if extended_windows is None else [],
    }
    write_json(archive / "matrice_avant_fit.json", matrix)
    ledger, pieces, cache = {}, {}, {}
    old_ledger, old_pieces, reuse_receipt = read_previous(reuse[0], reuse[1], matrix, reuse[2]) if reuse else ({}, {}, {})
    panel = panel.assign(garch_anchor=np.nan)

    def perform(row):
        start = perf_counter()
        key, name, train, origin = (row[field] for field in ("key", "model", "train", "origins"))
        model = models[name]
        entry = {"nature": model.family, "etat": "IMPLEMENTE", "support": row["support"]}
        ledger[key] = entry
        try:
            if train is None or (model.common_garch and
                                 panel.loc[train.union(origin), "garch_anchor"].isna().any()):
                entry.update(etat="BLOQUE", motif="fenêtre incomplète ou ancre préquentielle manquante")
                return
            previous = old_ledger.get(key, {})
            if previous.get("etat") in VALIDATED:
                prediction = old_pieces[key]
                if (not prediction.index.equals(origin) or not (np.isfinite(prediction) & prediction.gt(0)).all()
                        or forecast_digest(prediction) != previous["prediction_sha256"]
                        or previous["support"] != row["support"]):
                    raise ValueError("Identité de la prévision précédente non vérifiée.")
                pieces[key] = prediction
                entry.update(previous)
                entry.update(etat="REUTILISE_VERIFIE", source=key, source_archive=reuse_receipt,
                             source_sortie_sha256=previous["prediction_sha256"],
                             secondes_source=previous["secondes"], etat_source=previous["etat"])
                return
            previous_error = previous.get("motif") if model.family == "qlike" else None
            identity = (model.family, model.columns, model.offset, row["support"]["sha256_train"])
            if identity in cache:
                predictor, source, details = cache[identity]
                entry.update(etat="REUTILISE_VERIFIE", source=source,
                             source_sortie_sha256=ledger[source]["prediction_sha256"],
                             identite_train=row["support"]["sha256_train"], **details)
            else:
                predictor, details = fit_predictor(model, None if model.family == "garch" else panel.loc[train],
                                                  returns.loc[train] if model.family == "garch" else None,
                                                  cfg, spec, studies, previous_error=previous_error)
                entry.update(etat="EXECUTE_A_VERIFIER", **details)
            sample = panel.loc[origin]
            if model.family != "garch" and not panel.loc[train, "label_end"].lt(row["cut"]).all():
                raise ValueError("Maturité non respectée.")
            if train[-1] >= row["cut"] or (origin < row["cut"]).any():
                raise ValueError("Provenance temporelle invalide.")
            values = np.asarray(predict_fitted(predictor, model, returns, train, sample, cfg["horizon"]), dtype=float)
            if values.shape != (len(origin),) or not (np.isfinite(values) & (values > 0)).all():
                raise ValueError("Prévisions non positives, non finies ou mal appariées.")
            pieces[key] = pd.Series(values, index=origin)
            entry["prediction_sha256"] = sha256(values.astype("<f8").tobytes()).hexdigest()
            if entry["etat"] == "EXECUTE_A_VERIFIER":
                entry["etat"] = "VALIDE"
                cache[identity] = (predictor, key, details)
        except (ValueError, RuntimeError, FloatingPointError, ArithmeticError, ImportError) as error:
            entry.update(etat="ECHEC", motif=f"{type(error).__name__}: {error}")
        finally:
            entry["secondes"] = perf_counter() - start

    def phase(stage, phase_name, entries):
        selected = [row for row in entries if row["stage"] == stage and row["phase"] == phase_name]
        print(f"[{archive.name}] {stage} / {phase_name}: {len(selected)} contrats", flush=True, file=sys.stderr)
        for row in selected:
            perform(row)
            if stage == "ancres" and row["key"] in pieces:
                panel.loc[row["origins"], "garch_anchor"] = pieces[row["key"]]
        write_json(archive / "ajustements.json", ledger)
        # Each completed stage keeps local values and the exact keys for recovery/audit.
        stage_outputs = {row["key"]: pieces[row["key"]] for row in selected if row["key"] in pieces}
        if stage_outputs:
            pd.concat(stage_outputs, names=["contrat", "origine"]).to_csv(archive / f"{stage}_{phase_name}.csv")

    primary_stage = "principale" if extended_windows is None else "etendu"
    if anchors:
        phase("ancres", "validation", anchors)
    phase(primary_stage, "validation", plan)
    val_rows = [row for row in plan if row["phase"] == "validation"]
    valid = assemble(val_rows, pieces, validation.index)
    valid_scores = {key: levels(validation, prediction) for key, prediction in valid.items()}
    choices = {}
    for model in models:
        candidates = [f"{model}:{window}" for window in spec["fenetres"]]
        choices[model] = min(candidates, key=lambda key: valid_scores[key]["QLIKE"]).split(":")[1] if (
            extended_windows is None and all(key in valid_scores for key in candidates)
        ) else None
    write_json(archive / "validation_avant_evaluation.json", {"n": len(validation), "origines_sha256": key_span(validation.index),
                                                            "scores": valid_scores, "choix": choices})
    if anchors:
        phase("ancres", "evaluation", anchors)
    phase(primary_stage, "evaluation", plan)
    if extended_windows is None:
        phase("recence", "evaluation", plan)
    main_rows = [row for row in plan if row["phase"] == "evaluation" and row["stage"] in (primary_stage, "recence")]
    forecasts = assemble(main_rows, pieces, evaluation.index)
    for name, value in [("rv20", np.exp(evaluation.log_rv20)), ("ewma", evaluation.ewma),
                        ("vix_raw", evaluation.vix_variance)]:
        forecasts[name] = value
    if extended_windows is None:
        fixed_panel = panel.loc[evaluation.index]
        for name, original in [("rv20", np.exp(fixed_panel.log_rv20)), ("ewma", fixed_panel.ewma),
                               ("vix_raw", fixed_panel.vix_variance)]:
            if not np.array_equal(forecasts[name], original):
                raise ValueError(f"Référence fixe modifiée: {name}")
        for model in models:
            prediction = combine_windows(forecasts, model)
            if prediction is not None:
                forecasts[f"{model}:moyenne"] = prediction
        pd.DataFrame(forecasts).to_csv(archive / "noyau_previsions.csv")
        phase("courbe", "evaluation", plan)
        phase("frequence", "evaluation", plan)
        forecasts.update(assemble([row for row in plan if row["stage"] in ("courbe", "frequence")],
                                  pieces, evaluation.index))
    required_scores = set(FIXED) | {forecast_id(row) for row in plan if row["phase"] == "evaluation"}
    if extended_windows is None:
        required_scores.update(f"{model}:moyenne" for model in models)
    contrasts = contrast_plan(models, spec, choices, extended_windows=extended_windows)
    scores = describe_contrasts(evaluation, forecasts, contrasts, cfg, spec)
    checks = verify_records([*anchors, *plan], ledger, pieces)
    checks.append(checked_keys((forecast_id(row) for row in val_rows), valid_scores, "métriques de validation"))
    checks.extend([
        checked_keys(required_scores, report["scores"], f"métriques {grid}")
        for grid, report in scores.items()
    ])
    checks.extend([
        checked_keys(matrix["contrastes"], report["contrastes"], f"contrastes appariés {grid}")
        for grid, report in scores.items()
    ])
    panel_output = pd.concat([evaluation[["main", "label_end", "y", "stress"]], pd.DataFrame(forecasts)], axis=1)
    panel_output.to_csv(archive / "previsions_locales.csv")
    pd.DataFrame(valid).assign(y=validation.y).to_csv(archive / "validation_locale.csv")
    result = {
        "etat": "VALIDE" if complete(checks) else "ECHEC", "cles": key_proof(evaluation),
        "validation": {"n": len(validation), "origines_sha256": key_span(validation.index),
                       "choix": choices, "scores": valid_scores},
        "modeles": matrix["modeles"], "non_applicables": matrix["non_applicables"],
        "scores": scores, "completude": checks, "compteurs": status_counts(ledger),
        "decisions": {model: classify(scores, f"profondeur:{model}:5>10", spec["bootstrap_blocs"]["principale"][0])
                      for model in models} if extended_windows is None else {},
        "secondes_experience": perf_counter() - strategy_start, "reutilisation_interlot": reuse_receipt,
    }
    write_json(archive / "resultat.json", result)
    return result
