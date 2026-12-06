"""Reconcile local forecast receipts and produce aggregate-only course tables."""
from collections import defaultdict
import json

import numpy as np
import pandas as pd

from volatility_ml.data import digest
from volatility_ml.pipeline import circular_interval
from .depth import ablations, checked_keys, complete, contrast_plan, forecast_id, inventory
from .depth_stats import describe_contrasts
from .evidence import key_proof

ORDER = ("3", "5", "10", "croissante")


def read_run(directory):
    result = json.loads((directory / "resultat.json").read_text())
    matrix = json.loads((directory / "matrice_avant_fit.json").read_text())
    ledger = json.loads((directory / "ajustements.json").read_text())
    forecasts = pd.read_csv(directory / "previsions_locales.csv", parse_dates=[0, "label_end"],
                            index_col=0, float_precision="round_trip")
    if result["etat"] != "VALIDE" or not complete(result["completude"]) or key_proof(forecasts) != result["cles"]:
        raise ValueError(f"Lot de profondeur incomplet ou non conforme : {directory.name}.")
    if set(ledger) != {row["key"] for row in matrix["travaux"]}:
        raise ValueError("Le registre ne reprend pas exactement la matrice.")
    return result, matrix, ledger, forecasts


def raw_qlike(y, h):
    """Independent rearrangement of the point losses used for reconciliation."""
    return y / h - np.log(y) + np.log(h) - 1


def anchor_contrasts():
    terms = {}
    for window in ORDER:
        for challenged, reference in [
            ("ridge_garch_prix", "ridge_ewma_prix_commun"),
            ("ridge_garch_vix", "ridge_ewma_vix_commun"),
            ("ridge_garch_vix", "ridge_direct_commun"),
            ("ridge_garch_prix", "ridge_direct_prix_commun"),
        ]:
            terms[f"{reference}>{challenged}:{window}"] = [
                (f"{reference}:{window}", 1), (f"{challenged}:{window}", -1),
            ]
    return terms


def read_audit(result, matrix, ledger, predictions, spec, cfg, *, extended=False):
    """Independently verify every aggregate QLIKE and spread against saved level forecasts."""
    har = list(result["modeles"]["har_prix"]["columns"])
    models = inventory(har)
    eval_ids = sorted({forecast_id(row) for row in matrix["travaux"]
                       if row["stage"] != "ancres" and row["phase"] == "evaluation"})
    if not extended:
        eval_ids += [f"{model}:moyenne" for model in models]
    eval_ids += matrix["fixes"]
    exported = predictions.drop(columns=["main", "label_end", "y", "stress"])
    check = checked_keys(eval_ids, exported, "colonnes et niveaux des prévisions finales")
    if not complete([check]) or not (np.isfinite(exported) & exported.gt(0)).all(axis=None):
        raise ValueError("Le fichier final contient des prévisions manquantes ou inadmissibles.")
    windows = list(dict.fromkeys(row["window"] for row in matrix["travaux"])) if extended else None
    comparisons = contrast_plan(models, spec, result["validation"]["choix"], extended_windows=windows)
    max_loss, max_contrast = 0., 0.
    for grid, frame in [("principale", predictions.loc[predictions.main]), ("quotidienne", predictions)]:
        losses = {name: raw_qlike(frame.y, frame[name]) for name in exported}
        expected = result["scores"][grid]
        max_loss = max(max_loss, max(abs(loss.mean() - expected["scores"][col]["QLIKE"])
                                     for col, loss in losses.items()))
        for label, terms in comparisons.items():
            diff = sum(losses[col] * weight for col, weight in terms)
            line = expected["contrastes"][label]
            max_contrast = max(max_contrast, abs(diff.mean() - line["gain"]))
            if int((diff > 1e-12).sum()) > line["favorables"] or int((diff < -1e-12).sum()) > line["defavorables"]:
                raise ValueError("Le signe des pertes appariées est incohérent.")
        if not extended:
            representative = "ridge_direct_h1_vix"
            diff = losses[f"{representative}:5"] - losses[f"{representative}:10"]
            interval = result["scores"][grid]["contrastes"][f"profondeur:{representative}:5>10"]["intervalles"]
            for block, limits in interval.items():
                direct = circular_interval(diff.to_numpy(), int(block), cfg["bootstrap_draws"], cfg["seed"])
                if not np.allclose(limits, direct, atol=1e-12, rtol=0):
                    raise ValueError("Écart au bootstrap circulaire de référence.")
    if max(max_loss, max_contrast) > 1e-12:
        raise ValueError("La lecture indépendante contredit les QLIKE ou les contrastes.")
    garch = [value for value in ledger.values()
             if value.get("nature") == "garch" and value.get("etat_source", value["etat"]) == "VALIDE"]
    return {"max_ecart_qlike": max_loss, "max_ecart_contraste": max_contrast,
            "bootstrap_representant_reconcilie": not extended,
            "garch_departs": sum(len(row["departs"]) for row in garch),
            "garch_departs_admis": sum(attempt["admis"] for row in garch for attempt in row["departs"]),
            "garch_gradient_max_des_departs_admis": max(attempt["gradient_projete_max"] for row in garch
                                                       for attempt in row["departs"] if attempt["admis"])}


def diagnostics(matrix, ledger, cfg):
    windows = []
    groups = defaultdict(list)
    for row in matrix["travaux"]:
        entry = ledger[row["key"]]
        if row["stage"] == "principale" and row["model"] in ("ridge_direct_h1_vix", "garch"):
            windows.append({**row["support"], "modele": row["model"], "coupure": row["cut"],
                            "fenetre": row["window"]})
        if row["phase"] == "evaluation" and row["stage"] == "principale":
            params = entry["parametres"]
            coefficients = params.get("beta_unites_originales", {})
            scalars = {key: value for key, value in params.items() if isinstance(value, (int, float))}
            if "persistance" in entry:
                scalars.update(persistance=entry["persistance"])
            if entry["entrainement"] is not None:
                scalars.update(QLIKE_train=entry["entrainement"]["QLIKE"])
            groups[f'{row["model"]}:{row["window"]}'].append({**coefficients, **scalars})
    parameters = {}
    for name, items in groups.items():
        data = pd.DataFrame(items, dtype=float)
        parameters[name] = {key: {"min": float(data[key].min()), "max": float(data[key].max()),
                                 "mediane": float(data[key].median())}
                            for key in data.columns}
    timing = defaultdict(lambda: {"contrats": 0, "secondes": 0.})
    for row in matrix["travaux"]:
        if row["phase"] == "evaluation":
            stage = row["stage"]
            entry = ledger[row["key"]]
            group = timing[f'{stage}:{row["model"]}:{row["window"]}']
            group["contrats"] += 1
            group["secondes"] += entry.get("secondes_source", entry["secondes"])
    return {"supports": windows, "parametres": parameters, "temps": dict(timing),
            "origines": {"horizon": cfg["horizon"], "seuil_stress_quantile": .75}}


def public_depth_report(core, extended, spec, cfg, *, initial=None):
    """Return scores and audit evidence without dated targets or forecasts."""
    base, matrix, ledger, panel = read_run(core)
    long, long_matrix, long_ledger, long_panel = read_run(extended)
    if base["cles"] != long["cles"] or not panel.y.equals(long_panel.y) or not panel.label_end.equals(long_panel.label_end):
        raise ValueError("Les cibles ou clés des deux lots diffèrent.")
    overlap = {}
    for name in spec["representants"]:
        for window in ("5", "10"):
            column = f"{name}:{window}"
            difference = raw_qlike(panel.y, panel[column]) - raw_qlike(panel.y, long_panel[column])
            overlap[column] = {"ecart_max_variance": float((panel[column] - long_panel[column]).abs().max()),
                               "gain_qlike_principale_etendu": float(difference.loc[panel.main].mean()),
                               "gain_qlike_quotidien_etendu": float(difference.mean())}
    comparisons = anchor_contrasts()
    names = {name for legs in comparisons.values() for name, _ in legs}
    by_anchor = describe_contrasts(panel, {name: panel[name] for name in names}, comparisons, cfg, spec)
    checks = [
        checked_keys(comparisons, grid["contrastes"], f"ancres:{label}")
        for label, grid in by_anchor.items()
    ]
    if not complete(checks):
        raise ValueError("Contrastes d’ancres incomplets.")
    diagnostics_all = diagnostics(matrix, ledger, cfg)
    audited = {
        "noyau": read_audit(base, matrix, ledger, panel, spec, cfg),
        "etendu": read_audit(long, long_matrix, long_ledger, long_panel, spec, cfg, extended=True),
    }
    receipt = {key: digest(path / "resultat.json") for key, path in (("noyau", core), ("etendu", extended))}
    if initial:
        previous = json.loads((initial / "resultat.json").read_text())
        primary_error = [entry["motif"] for entry in json.loads((initial / "ajustements.json").read_text()).values()
                         if entry["etat"] == "ECHEC"]
        receipt["premiere_tentative"] = {"etat": previous["etat"], "compteurs": previous["compteurs"],
                                        "erreurs": primary_error, "sha256": digest(initial / "resultat.json")}
    recovery = [entry["parametres"]["reprise_numerique"] for entry in ledger.values()
                if entry.get("parametres", {}).get("reprise_numerique")]
    return {"etat": "VALIDE", "noyau": base, "etendu": long, "amorce_commune_5_10": overlap,
            "ancres": {label: grid["contrastes"] for label, grid in by_anchor.items()},
            "completude_ancres": checks, "diagnostics": diagnostics_all, "reconciliation": audited,
            "empreintes_sorties_locales": receipt, "reprises_numeriques": recovery,
            "interactions_vix": list(ablations())}


def model_table(result):
    base = result["noyau"]
    main = base["scores"]["principale"]
    rows = []
    for model, decision in base["decisions"].items():
        depth = main["contrastes"][f"profondeur:{model}:5>10"]
        recent = main["contrastes"][f"recence:{model}"]
        best = min(ORDER, key=lambda window: main["scores"][f"{model}:{window}"]["QLIKE"])
        rows.append({"Modèle": model, **{w: main["scores"][f"{model}:{w}"]["QLIKE"] for w in ORDER},
                     "10 − 5 (gain)": depth["gain"], "IC bas": depth["intervalles"]["3"][0],
                     "IC haut": depth["intervalles"]["3"][1], "Récence": recent["gain"],
                     "Validation": base["validation"]["choix"][model], "Minimum ex post": best,
                     "Conclusion": decision})
    return pd.DataFrame(rows).set_index("Modèle")


def verify_qlike_recovery(directory, panel):
    """Check stationarity on the real recovered train with a distinct formula."""
    from .depth import support

    result, matrix, ledger, _ = read_run(directory)
    recoveries = []
    for row in matrix["travaux"]:
        entry = ledger[row["key"]]
        parameters = entry["parametres"]
        trace = parameters.get("reprise_numerique")
        if not trace or entry.get("etat_source", entry["etat"]) != "VALIDE":
            continue
        train_keys, proof = support(panel, pd.Timestamp(row["cut"]), row["window"], "ridge")
        if proof != row["support"]:
            raise ValueError("Le train au contrôle indépendant QLIKE a changé.")
        slopes = parameters["beta_standardises"]
        train = panel.loc[train_keys]
        x = train[list(slopes)].to_numpy()
        x = (x - x.mean(axis=0)) / x.std(axis=0)
        beta = np.array(list(slopes.values()))
        intercept = parameters["intercept_standardise"]
        penalty = parameters["penalite_moyenne"]
        estimate = train.ewma.to_numpy() * np.exp(intercept + x @ beta)
        ratio = train.y.to_numpy() / estimate
        gradient_intercept = float((1 - ratio).mean())
        gradient_slopes = x.T @ (1 - ratio) / len(x) + penalty * beta
        bound = float(gradient_slopes @ gradient_slopes / (2 * penalty))
        full_objective = float(raw_qlike(train.y.to_numpy(), estimate).mean() + penalty * (beta @ beta) / 2)
        recentered_objective = trace["objectif"] - np.log(train.y / train.ewma).mean()
        if (max(abs(gradient_intercept), np.abs(gradient_slopes).max()) > 1e-6
                or abs(full_objective - recentered_objective) > 1e-12):
            raise ValueError("Le contrôle indépendant de la convergence QLIKE échoue.")
        recoveries.append({"modele": row["model"], "coupure": row["cut"], "fenetre": row["window"],
                           "n": len(train), "gradient_intercept": gradient_intercept,
                           "gradient_pentes_max": float(np.abs(gradient_slopes).max()),
                           "borne_ecart_objectif_profile": bound,
                           "objectif_qlike_penalise": full_objective,
                           "statut_solveur": trace["message"]})
    if not recoveries or result["etat"] != "VALIDE":
        raise ValueError("Le témoin de reprise QLIKE est absent.")
    return recoveries
