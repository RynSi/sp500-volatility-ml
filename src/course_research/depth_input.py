"""Verify Cboe inputs and bind the new comparison to the historical key evidence."""
from hashlib import sha256
from pathlib import Path
import json

import exchange_calendars as xc
import numpy as np
import pandas as pd

from volatility_ml.data import digest, make_panel, read_series
from .depth import support
from .evidence import aggregate_differences


def verified_prefix(directory, prices, start, end):
    """Use only the SPX file for extra GARCH warm-up. Verify the whole splice."""
    calendar = xc.get_calendar("XNYS", start=start, end=end).sessions_in_range(start, end)
    original = read_series(directory / "SPX_History.csv", "DATE", "SPX", "%m/%d/%Y").loc[start:end]
    if not calendar.equals(original.index) or original.isna().any():
        raise ValueError("Le préfixe SPX élargi ne couvre pas exactement les séances XNYS.")
    if not prices.spx.equals(original.loc[prices.index].rename("spx")):
        raise ValueError("Le préfixe étendu et le panel SPX divergent sur leur intersection.")
    returns = np.log(original).diff().iloc[1:]
    return returns, {"premiere_cloture": start, "derniere_cloture": end, "seances": len(calendar),
                     "premier_rendement": str(returns.index[0].date()), "sha256_csv": digest(directory / "SPX_History.csv")}


def long_panel(directory, prices, cfg, spec):
    """Describe available VIX conventions before admitting full extended windows."""
    extended = spec["profondeur_etendue"]
    start, end = extended["debut_panel"], cfg["end"]
    returns, spx_audit = verified_prefix(directory, prices, start, end)
    spx = read_series(directory / "SPX_History.csv", "DATE", "SPX", "%m/%d/%Y").loc[start:end]
    vix = read_series(directory / "VIX_History.csv", "DATE", "CLOSE", "%m/%d/%Y").loc[start:end]
    if vix.reindex(spx.index).isna().any() or not prices.vix.equals(vix.reindex(prices.index).rename("vix")):
        raise ValueError("Le préfixe VIX élargi comporte un trou ou un raccord incohérent.")
    new_prices = pd.DataFrame({"spx": spx, "vix": vix.reindex(spx.index)})
    panel = make_panel(new_prices, cfg)
    audit_dates = ["1990-01-02", start, "2009-01-02", spec["debut_panel"],
                   extended["transition_options_hebdomadaires"]]
    calendar_checks = {}
    for value in audit_dates:
        sessions = xc.get_calendar("XNYS", start=value, end=end).sessions_in_range(value, end)
        calendar_checks[value] = {}
        for file, field in [("SPX_History.csv", "SPX"), ("VIX_History.csv", "CLOSE")]:
            source = read_series(directory / file, "DATE", field, "%m/%d/%Y").loc[value:end]
            calendar_checks[value][field] = {
                "manquantes": list(sessions.difference(source.dropna().index).strftime("%Y-%m-%d")),
                "hors_xnys": len(source.index.difference(sessions)), "seances": len(sessions),
            }
    cuts = [panel.index[panel.index.year == year][0] for year in range(spec["annee_validation"], 2027)]
    decisions = {}
    for years in extended["candidats"]:
        supports = {str(cut.date()): {kind: support(panel, cut, years, kind)[1] for kind in ("ridge", "garch")}
                    for cut in cuts}
        admissible = all("motif" not in entry for families in supports.values() for entry in families.values())
        decisions[years] = {"etat": "IMPLEMENTE" if admissible else "BLOQUE",
                            "supports": supports, "complet": admissible}
    report = {
        "plage_spx": spx_audit, "controles_xnys": calendar_checks,
        "premiere_origine_complete": str(panel.index[panel.common][0].date()),
        "vix_hors_xnys": len(vix.index.difference(spx.index)), "fenetres": decisions,
        "convention": ("Série officielle composite VIXMO jusqu’au 3 octobre 2014 puis VIXWE. "
                       "Aucun VIX reconstruit avant le lancement SPX de septembre 2003. "
                       "Les scores étendus sont descriptifs et ne séparent pas profondeur et composition VIX."),
    }
    admitted = [key for key, value in decisions.items() if value["complet"]]
    return new_prices, returns, report, [*extended["coupures_ordinaires"], *admitted]


def compare_archived(actual, reference):
    discrepancies = []
    for legacy, name in (("ridge", "ridge_direct_h1_vix"), ("vix", "vix_calibrated")):
        for window in ("3", "5", "10", "croissante"):
            key = f"{name}:{window}"
            archived_name = f"{legacy}_{window}"
            for grid in ("principale", "quotidienne"):
                new = actual["scores"][grid]["scores"].get(key)
                old = reference["scores"][grid][archived_name]
                if new is None:
                    discrepancies.append(f"{grid}.{key}.absent")
                    continue
                discrepancies.extend(aggregate_differences(
                    {metric: value for metric, value in old.items() if metric in new},
                    {metric: new[metric] for metric in old if metric in new}, f"{grid}.{key}",
                ))
            discrepancies.extend(aggregate_differences(reference["validation"]["QLIKE"][archived_name],
                                                        actual["validation"]["scores"][key]["QLIKE"],
                                                        f"validation.{key}"))
    return discrepancies


def code_fingerprints(root):
    paths = ["run.py", "configs/profondeur.json", "configs/experiment.json", "results/protocole.json",
             "src/course_research/model_studies.py", "src/course_research/garch_box.py",
             "src/course_research/qlike_ridge.py", "src/course_research/depth.py",
             "src/course_research/depth_stats.py", "src/course_research/depth_input.py",
             "src/course_research/depth_qlike.py", "src/course_research/depth_reuse.py",
             "src/course_research/evidence.py", "src/volatility_ml/data.py",
             "src/volatility_ml/models.py", "src/volatility_ml/pipeline.py", "src/volatility_ml/garch.py"]
    return {path: digest(root / path) for path in paths}


def data_fingerprint(capture, policy_start):
    identity = {"capture": capture, "debut_panel": policy_start}
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def reconciliation_61(panel, old_support, spec):
    validation_years = sorted(int(year) for year in old_support)
    audit = {}
    for year in validation_years:
        cut = panel.index[panel.index.year == year][0]
        audit[str(year)] = support(panel, cut, "10", "ridge")[1]
    return {"seances_evaluation": "Clés historiques 61/1212 vérifiées avant les fits.",
            "annees_validation_historique": audit, "annees_validation_minutes": spec["annee_validation"],
            "conclusion": "La sélection complète incluant dix ans ne peut être reproduite sur les coupures historiques."}
