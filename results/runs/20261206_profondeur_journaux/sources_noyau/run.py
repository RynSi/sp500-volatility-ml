"""Read the original SPX archive or reproduce it with exactly the authorised files."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import tempfile
import sys

import exchange_calendars as xc
import pandas as pd
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from course_research.evidence import (
    aggregate_differences, check_reproduction, explain_origin, fold_dates, historical_plan, key_proof,
    validate_budget_evidence, validate_dense_evidence,
)
from course_research.licensed_data import _download, _institution_url, load_licensed
from course_research.reporting import PAIRED_MODELS
from volatility_ml.data import H1, RAW, VIX, annual_folds, digest, load, make_panel, read_series
from volatility_ml.models import qlike
from volatility_ml.pipeline import circular_interval, predict_folds, select, summarize

SCOPE = "historical_spx_educational_ml"


def archived():
    """Aggregate historical results; this never trains a model."""
    return json.loads((ROOT / "results/historique.json").read_text())


def curve_protocol():
    return {**archived()["forecast_design"], **json.loads((ROOT / "results/protocole.json").read_text())}


def capture_status(directory=None):
    """Match exact supplier bytes. Inspect neither observations nor credentials."""
    if directory is not None:
        candidates = [Path(directory)]
    else:
        candidates = [ROOT / "data/raw", ROOT.parent / "sp500-volatility-ml/data/raw"]
    fingerprints = archived()["provenance"]["frozen"]["raw"]
    checked = []
    for path in candidates:
        missing = [name for name in RAW if not (path / name).is_file()]
        changed = [name for name in RAW if (path / name).is_file()
                   and digest(path / name) != fingerprints[name]]
        if not missing and not changed:
            return {"status": "CAPTURE_ORIGINALE_VERIFIEE", "directory": path, "checked": list(RAW)}
        checked.append({"directory": str(path), "missing": missing, "different_sha256": changed})
    return {"status": "CAPTURE_ORIGINALE_INDISPONIBLE", "details": checked}


def _permission(path, *, scope=SCOPE, fingerprints=None):
    if path is None:
        raise ValueError("Fournir le reçu institutionnel documentant le droit d'utiliser les trois séries.")
    permit = json.loads(Path(path).read_text())
    if not isinstance(permit, dict) or permit.get("scope") != scope:
        raise ValueError(f"Le reçu doit couvrir {scope}.")
    if not isinstance(permit.get("permission_reference"), str) or not permit["permission_reference"].strip():
        raise ValueError("Le reçu doit identifier la référence de l'autorisation écrite.")
    if fingerprints is None:
        fingerprints = archived()["provenance"]["frozen"]["raw"]
    if permit.get("sha256") != fingerprints:
        raise ValueError("Le reçu ne correspond pas aux empreintes de la capture attendue.")
    return permit


def _acquire_exact(destination, urls):
    if not isinstance(urls, dict) or set(urls) != set(RAW):
        raise ValueError("Le reçu doit référencer les trois URL institutionnelles autorisées.")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Choisir un nouveau répertoire pour l'archive institutionnelle.")
    approved = {name: _institution_url(url) for name, url in urls.items()}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "capture"
        staging.mkdir()
        for name, url in approved.items():
            body = _download(url)
            if len(body) > 12 * 1024 * 1024:
                raise ValueError(f"Taille inattendue de {name}")
            (staging / name).write_bytes(body)
        status = capture_status(staging)
        if status["status"] != "CAPTURE_ORIGINALE_VERIFIEE":
            raise ValueError("Les fichiers de l'institution ne sont pas la capture d'origine.")
        staging.rename(destination)


def archived_keys(history):
    path = ROOT / "results/cles_historiques.json"
    receipt_path = ROOT / "results/reproduction_historique.json"
    if not path.is_file() or not receipt_path.is_file():
        return None
    evidence = json.loads(path.read_text())
    receipt = json.loads(receipt_path.read_text())
    frozen = history["provenance"]["frozen"]
    originals = receipt["reproduction_apple_arm64_openblas"]["sha256"]
    if (
        evidence["version"] != 1
        or evidence["configuration_sha256"] != frozen["config"]
        or receipt["snapshot"] != frozen
        or evidence["source_sha256"] != {name: row["original"] for name, row in originals.items()}
        or any(evidence["keys"][field] != history["main"][field] for field in ("n_main", "n_daily"))
    ):
        raise ValueError("Les preuves de clés ne sont pas rattachées à l'archive attendue.")
    return evidence


def archived_daily(history, key_receipt):
    path = ROOT / "results/grille_dense_historique.json"
    if key_receipt is None or not path.is_file():
        return None
    return validate_dense_evidence(json.loads(path.read_text()), history, key_receipt)


def archived_risk_budget(history, key_receipt):
    """Read the public budget result only when its input evidence is available."""
    path = ROOT / "results/budget_risque_spx.json"
    if key_receipt is None or not path.is_file():
        return None
    config = ROOT / "configs/portfolio.json"
    target_pp = 100 * json.loads(config.read_text())["primary"]["volatility_target"]
    return validate_budget_evidence(json.loads(path.read_text()), history, key_receipt, digest(config), target_pp)


def paired_diagnostics(main, cfg, summary):
    results = {}
    for key, (baseline, challenger) in PAIRED_MODELS.items():
        difference = qlike(main.y, main[baseline]) - qlike(main.y, main[challenger])
        interval = summary["primary_interval"] if key == "VIX_increment" else circular_interval(
            difference, cfg["bootstrap_block"], cfg["bootstrap_draws"], cfg["seed"]
        )
        results[key] = {
            "mean": float(difference.mean()), "n": len(difference),
            "positive": int((difference > 0).sum()), "negative": int((difference < 0).sum()),
            "yearly": {str(year): float(difference[main.index.year == year].mean())
                       for year in sorted(set(main.index.year))},
            "interval": interval,
        }
    return results


def _verified_prices(directory, history, *, urls=None, acquire=False):
    """Verify files, configuration and aligned observations before feature engineering."""
    configuration_file = ROOT / "configs/experiment.json"
    if digest(configuration_file) != history["provenance"]["frozen"]["config"]:
        raise ValueError("La configuration historique a été modifiée.")
    cfg = json.loads(configuration_file.read_text())
    status = capture_status(directory)
    if status["status"] != "CAPTURE_ORIGINALE_VERIFIEE" and acquire:
        if directory is None:
            raise ValueError("L'acquisition exige un répertoire de destination explicite.")
        _acquire_exact(directory, urls)
        status = capture_status(directory)
    if status["status"] != "CAPTURE_ORIGINALE_VERIFIEE":
        raise FileNotFoundError("Les trois fichiers locaux ne correspondent pas aux empreintes originales.")
    prices, audit = load(status["directory"], cfg["end"])
    if audit != history["input_audit"]:
        raise ValueError("Contrat de données différent de l’archive.")
    return prices, cfg, audit


def historical_prices(directory, history, *, permission, acquire=False):
    """One licensed acquisition/loading step shared by CLI and notebook."""
    permit = _permission(permission)
    return _verified_prices(directory, history, urls=permit.get("urls"), acquire=acquire)


def _verified_panel(directory, history, *, urls=None, acquire=False):
    prices, cfg, audit = _verified_prices(directory, history, urls=urls, acquire=acquire)
    return make_panel(prices, cfg), cfg, audit


def historical_selection(cfg, panel, history):
    chosen = select(cfg, panel)
    if chosen["selected"] != history["selected"]:
        raise ValueError("La sélection diffère de la version archivée.")
    return chosen


def reproduction(directory=None, *, permission=None, acquire=False, show_row_values=False,
                 include_notebook_diagnostics=False):
    """Recompute the original benchmark only under the documented data permission."""
    history = archived()
    key_receipt = archived_keys(history)
    daily = archived_daily(history, key_receipt)
    prices, cfg, audit = historical_prices(directory, history, permission=permission, acquire=acquire)
    panel = make_panel(prices, cfg)
    historical_plan(panel, cfg, key_receipt)
    with threadpool_limits(limits=1):
        chosen = historical_selection(cfg, panel, history)
        predictions, folds = predict_folds(cfg, panel, chosen["selected"])
        return historical_evaluation(
            panel, cfg, audit, history, key_receipt, daily, chosen, predictions, folds,
            show_row_values=show_row_values, include_notebook_diagnostics=include_notebook_diagnostics,
        )


def historical_evaluation(panel, cfg, audit, history, key_receipt, daily, chosen, predictions, folds,
                          *, show_row_values=False, include_notebook_diagnostics=False):
    """Score explicit dated predictions and verify identity against the historical evidence."""
    keys = key_proof(predictions)
    rows = panel.loc[predictions.index]
    if not pd.DatetimeIndex(predictions.label_end).equals(pd.DatetimeIndex(rows.label_end)):
        raise ValueError("Les maturités des prévisions diffèrent du calendrier de la cible.")
    if not predictions[["y", "ewma"]].equals(rows[["y", "ewma"]]):
        raise ValueError("La cible ou la référence EWMA des prévisions diffère du panel courant.")
    if key_receipt is not None and (keys != key_receipt["keys"] or fold_dates(folds) != key_receipt["annual_folds"]):
        raise ValueError("Les prévisions n’utilisent pas les origines et coupures attestées.")
    summary = summarize(cfg, predictions, folds)
    backend = sorted({item["internal_api"] for item in threadpool_info() if item["user_api"] == "blas"})
    main = predictions.loc[predictions.main]
    paired = paired_diagnostics(main, cfg, summary)
    verification = check_reproduction(history, key_receipt, chosen, summary, keys, paired)
    forecast_digest = sha256(predictions.to_csv(index_label="origin").encode("utf-8")).hexdigest()
    expected_digest = (key_receipt or {}).get("source_sha256", {}).get("predictions_local.csv")
    verification["previsions_csv_sha256"] = forecast_digest
    verification["previsions_csv_octets_identiques"] = (
        forecast_digest == expected_digest if expected_digest is not None else None
    )
    if daily is not None:
        daily_fields = ("n_daily", "daily_start", "daily_end", "daily_metrics", "daily_contrasts")
        daily_drift = aggregate_differences(
            {key: daily[key] for key in daily_fields}, {key: summary[key] for key in daily_fields},
            "grille_dense",
        )
        if daily_drift:
            verification["status"] = "CALCUL_TERMINE_ECART_ARCHIVE"
            verification["differences"].extend(daily_drift)
        verification["grille_dense"] = "ECART_ARCHIVE" if daily_drift else "VERIFIEE"
    else:
        verification["grille_dense"] = "NON_ATTESTEE"
    original = main.iloc[0]
    fold = next(row for row in folds if row["year"] == original.name.year)
    result = {
        "mode": "RECALCUL_SUR_CAPTURE_ORIGINALE", "inputs": audit, "selection": chosen,
        "evaluation": summary, "paired": paired, "verification": verification,
        "example": explain_origin(panel.index, original.name, original.label_end, fold, cfg),
        "runtime": {"python": platform.python_version(), "arch": platform.machine(), "blas": backend,
                    **{pkg: version(pkg) for pkg in ("numpy", "scipy", "scikit-learn", "pandas")}},
    }
    if include_notebook_diagnostics:
        from course_research.development import development_diagnostics

        with threadpool_limits(limits=1):
            result["development"] = development_diagnostics(panel, cfg["test_start"])
        if show_row_values:
            columns = ["y", "ridge_h1", "ridge_h1_vix"]
            result["local_forecast_series"] = main.loc[:, columns].copy()
    if show_row_values:
        cols = [*H1, VIX, "y"]
        result["local_row_values"] = panel.loc[original.name, cols].astype(float).to_dict()
        forecast_columns = ["ewma", "garch", "vix_calibrated", "ridge_h1", "ridge_h1_vix", "ridge_direct_h1_vix"]
        result["local_row_forecasts"] = original[forecast_columns].astype(float).to_dict()
    return result


def amplitude_comparison(directory=None, *, permission=None):
    """Run the separately authorised exploratory comparison on the original capture."""
    from course_research import amplitude_shape as study

    _permission(permission, scope=study.SCOPE)
    history = archived()
    key_receipt = archived_keys(history)
    if not key_receipt or study.ALPHA != history["selected"]["ridge"]:
        raise ValueError("Attestation des clés ou réglage Ridge historique indisponible.")
    daily = archived_daily(history, key_receipt)
    if daily is None:
        raise ValueError("La preuve des métriques de la grille dense est nécessaire avant tout fit.")
    references = {"main_metrics": history["main"]["main_metrics"], "daily_metrics": daily["daily_metrics"]}
    panel, cfg, _ = _verified_panel(directory, history)
    with threadpool_limits(limits=1):
        comparison = study.compare_amplitude_shape(panel, cfg, key_receipt, references=references)
    return {
        "mode": "COMPARAISON_AMPLITUDES_EXPLORATOIRE",
        "configuration_sha256": history["provenance"]["frozen"]["config"],
        "module_sha256": digest(Path(study.__file__)),
        "dense_evidence_sha256": digest(ROOT / "results/grille_dense_historique.json"),
        "comparison": comparison,
    }


def portfolio_study(manifest, *, show_first=False):
    """Use attested forecasts and separate licensed SPY/cash data without any model refit."""
    from course_research.portfolio import portfolio_comparison
    from course_research.portfolio_input import load_portfolio_inputs

    configuration = (ROOT / "configs/portfolio.json").read_bytes()
    history = archived()
    forecasts, execution, sessions, proofs = load_portfolio_inputs(
        manifest, configuration, history, archived_keys(history),
    )
    with threadpool_limits(limits=1):
        results = portfolio_comparison(
            forecasts, execution, sessions, json.loads(configuration), show_first=show_first,
        )
    return {"mode": "PORTEFEUILLE_EXPLORATOIRE_SPY_CASH", "proofs": proofs, "portfolio": results}


def risk_budget_study(path):
    """Use only the internal derived historical output to check SPX risk sizing."""
    from course_research.risk_budget import risk_budget_from_archive

    history = archived()
    config = (ROOT / "configs/portfolio.json").read_bytes()
    return risk_budget_from_archive(path, history, archived_keys(history), config)


def multi_asset_study(manifest, *, show_first=False):
    """Run the same multi-asset pipeline from a terminal or the course notebook."""
    from course_research import multi_asset, multi_asset_input

    configuration = (ROOT / "configs/multi_asset.json").read_bytes()
    history = archived()
    forecasts, prices, sessions, proofs = multi_asset_input.load_multi_asset_inputs(
        manifest, configuration, history, archived_keys(history),
    )
    with threadpool_limits(limits=1):
        result = multi_asset.compare_allocations(
            forecasts, prices, sessions, json.loads(configuration), show_first=show_first,
        )
    return {
        "mode": "PORTEFEUILLE_EXPLORATOIRE_SPY_BND_GLD", "proofs": proofs,
        "comparison": result,
    }


def reproduction_paths(directory, *, require_economic=True):
    """Resolve the private, relocatable input layout shared by the notebook and CLI."""
    root = Path(directory).expanduser()
    paths = {
        "raw": root / "raw",
        "permission": root / "autorisation.json",
        "forecasts": root / "multi_asset_20261205/predictions_local.csv",
        "spy_cash": root / "spy_cash_20261205/manifest.json",
        "multi_asset": root / "multi_asset_20261205/manifest.json",
    }
    files = [paths["raw"] / name for name in RAW] + [paths["permission"]]
    economic = ("forecasts", "spy_cash", "multi_asset")
    if require_economic:
        files.extend(paths[name] for name in economic)
    missing = [path.relative_to(root).as_posix() for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Dossier de reproduction incomplet. Fichiers absents : " + ", ".join(missing))
    for name in economic:
        if not paths[name].is_file():
            paths[name] = None
    return paths


def verify_complete_forecasts(recalculated):
    """Require the original forecast bytes before reusing them in the economic tests."""
    proof = recalculated["verification"]
    if (proof["status"] != "REPRODUCTION_VERIFIEE" or proof["grille_dense"] != "VERIFIEE"
            or proof["previsions_csv_octets_identiques"] is not True):
        raise ValueError("Les résultats et les octets des prévisions historiques doivent tous concorder.")


def complete_reproduction(directory):
    """Rerun the submitted comparisons and return the combined results only on success."""
    from course_research.spy_cash_capture import verify_original_cash_capture

    paths = reproduction_paths(directory)
    execution_capture = verify_original_cash_capture(paths["spy_cash"], paths["multi_asset"])
    forecasts = reproduction(
        paths["raw"], permission=paths["permission"], include_notebook_diagnostics=True,
    )
    verify_complete_forecasts(forecasts)
    return {
        "mode": "REPRODUCTION_COMPLETE",
        "execution_capture": execution_capture,
        "forecast": forecasts,
        "risk_budget": risk_budget_study(paths["forecasts"]),
        "spy_cash": portfolio_study(paths["spy_cash"]),
        "multi_asset": multi_asset_study(paths["multi_asset"]),
    }


def window_study_new_capture(directory, permission):
    """Run the window comparison on one independently documented capture."""
    from course_research import model_studies as study

    raw = Path(directory).expanduser()
    plan_path = ROOT / "results/protocole.json"
    cfg_path = ROOT / "configs/experiment.json"
    plan = json.loads(plan_path.read_text())["model_studies"]
    cfg = json.loads(cfg_path.read_text())
    fingerprints = {name: digest(raw / name) for name in RAW}
    permit = _permission(permission, scope=plan["permission_scope"], fingerprints=fingerprints)
    if not isinstance(permit.get("source"), str) or not permit["source"].strip():
        raise ValueError("Identifier le fournisseur et le champ SPX de la nouvelle capture dans source.")
    prices, audit = load(raw, cfg["end"])
    if audit["vix_missing"]:
        raise ValueError("La nouvelle capture doit fournir un VIX pour chaque séance du panel.")
    panel = make_panel(prices, cfg)
    folds = list(annual_folds(panel, cfg["test_start"], cfg["end"], cfg["horizon"], spacing=1))
    principal = [
        origin
        for _, _, _, main in annual_folds(panel, cfg["test_start"], cfg["end"], cfg["horizon"])
        for origin in main.index
    ]
    if not folds:
        raise ValueError("Aucune origine d’évaluation disponible dans la nouvelle capture.")
    predictions = pd.concat([
        frame[["y", "label_end", "ewma"]].assign(stress=frame.ewma.gt(train.ewma.quantile(.75)))
        for _, _, train, frame in folds
    ])
    predictions["main"] = predictions.index.isin(principal)
    keys = key_proof(predictions)
    with threadpool_limits(limits=1):
        result = study.compare_training_windows(panel, folds, predictions, cfg, plan)
    return {
        "mode": "ETUDE_FENETRES_NOUVELLE_CAPTURE",
        "source": permit["source"],
        "capture": audit,
        "config_sha256": digest(cfg_path),
        "protocole_sha256": digest(plan_path),
        "code_etude_sha256": digest(Path(study.__file__)),
        "grilles": keys,
        "resultats": result,
    }


def model_study(name, directory, permission):
    """Run one separate model study on attested data and reference forecasts."""
    plan_path = ROOT / "results/protocole.json"
    plan = json.loads(plan_path.read_text())["model_studies"]
    _permission(permission, scope=plan["permission_scope"])
    if directory is None:
        raise ValueError("Indiquer le dossier local de reproduction avec --donnees.")

    from course_research import model_studies as study

    history = archived()
    receipt = archived_keys(history)
    if receipt is None:
        raise ValueError("L’attestation des références et des clés est nécessaire.")
    forecast_path = directory / "multi_asset_20261205/predictions_local.csv"
    forecast_sha = digest(forecast_path)
    if forecast_sha != receipt["source_sha256"]["predictions_local.csv"]:
        raise ValueError("Les prévisions de référence diffèrent de leur empreinte.")
    prices, cfg, _ = _verified_prices(directory / "raw", history)
    panel = make_panel(prices, cfg)
    folds, principal, keys, audits = historical_plan(panel, cfg, receipt)
    forecasts = pd.read_csv(forecast_path, index_col="origin", parse_dates=["origin", "label_end"],
                            float_precision="round_trip")
    if (key_proof(forecasts) != keys or not forecasts.main.equals(principal)
            or not forecasts[["y", "ewma"]].equals(panel.loc[forecasts.index, ["y", "ewma"]])):
        raise ValueError("Les clés ou les cibles de référence diffèrent du panel.")
    alpha = history["selected"]["ridge"]
    with threadpool_limits(limits=1):
        if name == "fenetres":
            result = study.compare_training_windows(panel, folds, forecasts, cfg, plan)
        elif name == "xgboost":
            result = study.compare_xgboost(panel, folds, forecasts, cfg, plan)
        elif name == "har-xgboost":
            result = {"har": study.compare_har(panel, folds, forecasts, cfg, plan)}
            result["xgboost"] = study.compare_xgboost(
                panel, folds, forecasts, cfg, plan,
                har_predictions=forecasts[["har_prix", "har_vix"]].copy(),
            )
        elif name == "garch":
            result = study.compare_garch_anchors(panel, folds, forecasts, cfg, plan, alpha)
        elif name == "har":
            result = study.compare_har(panel, folds, forecasts, cfg, plan)
        elif name == "qlike":
            result = study.compare_qlike(folds, forecasts, cfg, alpha)
        elif name == "direct":
            result = study.compare_direct_vix(folds, forecasts, cfg, alpha)
        else:
            raise ValueError("Comparaison inconnue.")
    return {"mode": "ETUDE_MODELES_EXPLORATOIRE", "comparaison": name,
            "protocole_sha256": digest(plan_path), "references_sha256": forecast_sha,
            "config_historique_sha256": history["provenance"]["frozen"]["config"],
            "code_etude_sha256": digest(Path(study.__file__)),
            "grilles_reference": keys, "coupures_reference": audits, "resultats": result}


def cboe_prices(directory, end):
    """Align the two original Cboe files without reconstructing a missing session."""
    manifest = json.loads((directory / "capture.json").read_text())
    names = {"SPX_History.csv": "SPX", "VIX_History.csv": "CLOSE"}
    if manifest.get("source") != "Cboe SPX et VIX" or set(manifest.get("sha256", {})) != names.keys():
        raise ValueError("Le manifeste Cboe doit identifier les deux séries et leurs empreintes.")
    hashes = {name: digest(directory / name) for name in names}
    if hashes != manifest["sha256"]:
        raise ValueError("Empreinte de la capture Cboe différente du manifeste.")
    start = "2011-10-06"
    spx, vix = [
        read_series(directory / file, "DATE", column, "%m/%d/%Y").loc[start:end]
        for file, column in names.items()
    ]
    sessions = xc.get_calendar("XNYS", start=start, end=end).sessions_in_range(start, end)
    if spx.index.difference(sessions).size or spx.reindex(sessions).isna().any():
        raise ValueError("Les clôtures SPX Cboe ne couvrent pas exactement les séances XNYS.")
    vix_extra = int(vix.index.difference(sessions).size)
    vix = vix.reindex(sessions)
    if vix.isna().any():
        raise ValueError("Clôture VIX Cboe manquante sur une séance SPX.")
    if hashes != {name: digest(directory / name) for name in names}:
        raise ValueError("La capture Cboe a changé pendant sa lecture.")
    return pd.DataFrame({"spx": spx, "vix": vix}), {
        "sha256": hashes, "start": start, "end": end, "sessions": len(sessions),
        "vix_hors_xnys": vix_extra, "manifest_sha256": digest(directory / "capture.json"),
    }


def cboe_model_studies(directory):
    """Run the pinned contrasts on the Cboe capture and rebuild all its references."""
    from course_research import model_studies as study
    from course_research import garch_box

    cfg_path = ROOT / "configs/experiment.json"
    plan_path = ROOT / "results/protocole.json"
    cfg = json.loads(cfg_path.read_text())
    plan = json.loads(plan_path.read_text())["model_studies"]
    history = archived()
    receipt = archived_keys(history)
    if receipt is None or digest(cfg_path) != receipt["configuration_sha256"]:
        raise ValueError("La configuration et les clés historiques doivent être attestées.")
    prices, capture = cboe_prices(directory, cfg["end"])
    extended = make_panel(prices, cfg)
    panel = make_panel(prices.loc[history["input_audit"]["start"]:], cfg)
    folds, principal, keys, audits = historical_plan(panel, cfg, receipt)
    long_folds, long_principal, long_keys, _ = historical_plan(extended, cfg, None)
    if long_keys != keys or not long_principal.equals(principal):
        raise ValueError("La capture étendue et le préfixe du devoir ne donnent pas les mêmes origines.")
    window_rows = pd.concat([
        daily[["y", "label_end", "ewma"]].assign(stress=daily.ewma.gt(train.ewma.quantile(.75)))
        for _, _, train, daily in long_folds
    ]).assign(main=long_principal)
    if key_proof(window_rows) != keys:
        raise ValueError("Clés de l’étude de fenêtres incompatibles.")
    chosen = history["selected"]
    alpha = chosen["ridge"]
    garch_attempts = []

    def calibrate_garch(returns):
        fit, attempts = garch_box.fit_cboe_garch(returns)
        garch_attempts.append({"n": fit.n_observations, "departs": attempts})
        return fit

    with threadpool_limits(limits=1):
        windows = study.compare_training_windows(extended, long_folds, window_rows, cfg, plan)
        if windows["fenetres_non_admissibles"]:
            raise ValueError("Une fenêtre annoncée n’est pas entière sur le support Cboe.")
        forecasts, refits = predict_folds(cfg, panel, chosen, calibrate_garch=calibrate_garch)
        if key_proof(forecasts) != keys or not forecasts.main.equals(principal):
            raise ValueError("Les références réestimées ont des clés différentes.")
        direct = study.compare_direct_vix(folds, forecasts, cfg, alpha)
        har = study.compare_har(panel, folds, forecasts, cfg, plan)
        garch = study.compare_garch_anchors(panel, folds, forecasts, cfg, plan, alpha, calibrate_garch=calibrate_garch)
        qlike_results = study.compare_qlike(folds, forecasts, cfg, alpha)
        xgb = study.compare_xgboost(
            panel, folds, forecasts, cfg, plan, har_predictions=forecasts[["har_prix", "har_vix"]].copy(),
        )
    return {
        "mode": "ETUDES_CBOE_LOCALES", "capture": capture, "cles": keys, "coupures": audits,
        "config_sha256": digest(cfg_path), "protocole_sha256": digest(plan_path),
        "code_etude_sha256": digest(Path(study.__file__)), "lanceur_sha256": digest(__file__),
        "code_recherche_garch_sha256": digest(Path(garch_box.__file__)),
        "reglages_references": chosen,
        "environnement": {
            "python": platform.python_version(),
            "blas": sorted({pool["internal_api"] for pool in threadpool_info() if pool["user_api"] == "blas"}),
            **{name: version(name) for name in ("numpy", "scipy", "pandas", "scikit-learn", "xgboost")},
            "threads_numeriques": 1,
        },
        "references": {"modeles": sum(len(a["seconds"]) - 1 for a in refits), "garch": len(refits),
                       "parametres_garch": [{"annee": a["year"], **a["garch"]} for a in refits]},
        "garch_departs": garch_attempts,
        "resultats": {"fenetres": windows, "direct": direct, "har": har, "garch": garch,
                      "qlike": qlike_results, "xgboost": xgb},
    }



def cboe_depth_study(directory, archive, *, extended=False):
    """Use the same verified analysis path from the terminal and both notebooks."""
    from course_research.depth import prepare_panel, run_depth, write_json
    from course_research.depth_input import (
        code_fingerprints, compare_archived, data_fingerprint, long_panel, reconciliation_61, verified_prefix,
    )

    frozen = code_fingerprints(ROOT)
    cfg = json.loads((ROOT / "configs/experiment.json").read_text())
    spec = json.loads((ROOT / "configs/profondeur.json").read_text())
    studies = json.loads((ROOT / "results/protocole.json").read_text())["model_studies"]
    expected_capture = json.loads((ROOT / "data/cboe_capture_20261205.json").read_text())
    history = archived()
    historical = archived_keys(history)
    if historical is None or frozen["configs/experiment.json"] != historical["configuration_sha256"]:
        raise ValueError("La configuration historique n’est pas attestée.")
    prices, capture = cboe_prices(directory, cfg["end"])
    if (capture["sha256"] != expected_capture["sha256"] or capture["sessions"] != 3809
            or capture["start"] != spec["debut_panel"]):
        raise ValueError("L’expérience exige les octets et la plage de la capture Cboe du 5 décembre.")
    historical_cboe = json.loads((ROOT / "results/etudes_finales.json").read_text())
    reference = historical_cboe["cboe"]["resultats"]["fenetres"]
    if (spec["reglages"]["xgb"] != historical_cboe["cboe"]["resultats"]["xgboost"]["selection"]["max_leaves"]
            or spec["reglages"]["ridge_reference"] != history["selected"]["ridge"] or any(
        spec["reglages"][model] != history["selected"][model] for model in ("rf", "hgb")
    )):
        raise ValueError("Les réglages historiques diffèrent.")
    metadata = {"capture": capture, "sources_sha256": frozen,
                "environnement": {"python": platform.python_version(),
                                  **{name: version(name) for name in (
                                      "numpy", "scipy", "pandas", "scikit-learn", "xgboost", "exchange-calendars",
                                  )}, "threads_numeriques": 1}}
    windows = None
    if extended:
        prices, returns, long_audit, windows = long_panel(directory, prices, cfg, spec)
        metadata["diagnostic_etendu"] = long_audit
        if not any(w in windows for w in spec["profondeur_etendue"]["candidats"]):
            raise ValueError("Aucune fenêtre étendue complète n’est admissible.")
    else:
        returns, metadata["amorce_garch"] = verified_prefix(
            directory, prices, spec["debut_amorce_spx"], cfg["end"],
        )
    panel, validation, evaluation, har = prepare_panel(prices, make_panel, cfg, spec, historical["keys"], studies)
    if not extended:
        metadata["diagnostic_61"] = reconciliation_61(panel, range(2019, 2022), spec)
    data_id = data_fingerprint(capture, str(prices.index[0].date()))
    archive.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        result = run_depth(panel, validation, evaluation, returns, har, cfg, spec, studies, data_id,
                           archive, extended_windows=windows)
    metadata["sources_stables"] = (frozen == code_fingerprints(ROOT))
    metadata["captures_stables"] = all(digest(directory / name) == value for name, value in capture["sha256"].items())
    if not extended:
        metadata["rapprochement_archive"] = compare_archived(result, reference)
    result["provenance"] = metadata
    if (not metadata["sources_stables"] or not metadata["captures_stables"]
            or metadata.get("rapprochement_archive")):
        result["etat"] = "ECHEC"
    write_json(archive / "resultat.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--tout", type=Path, help="Dossier autorisé pour reproduire les résultats de la remise.")
    modes.add_argument("--courbe", type=Path, help="Manifeste SPX et cinq maturités sous autorisation.")
    modes.add_argument("--recalculer", action="store_true", help="Reproduire l’étude historique.")
    modes.add_argument("--amplitudes", action="store_true", help="Tester la variable d’amplitude selon son protocole.")
    modes.add_argument("--etudes-cboe", type=Path, help="Calcul local sur les deux captures Cboe vérifiées.")
    modes.add_argument("--profondeur-cboe", type=Path, help="Comparaison locale de profondeur sur la capture Cboe.")
    modes.add_argument("--profondeur-etendue", type=Path, help="Sensibilité Cboe à préfixe étendu, après le noyau.")
    modes.add_argument("--etude-modeles",
                       choices=("fenetres", "direct", "har", "garch", "qlike", "xgboost", "har-xgboost"),
                       help="Comparaison exploratoire sur des captures dont l’usage est attesté.")
    modes.add_argument("--portefeuille", type=Path, help="Manifeste local et autorisé pour le lot SPY-cash.")
    modes.add_argument("--multi-actifs", type=Path, help="Manifeste local et autorisé pour SPY, BND et GLD.")
    modes.add_argument("--budget-spx", type=Path, help="Prévisions historiques internes et preuve de calendrier.")
    parser.add_argument("--donnees", type=Path, help="Dossier des trois captures ou dossier de reproduction pour --etude-modeles.")
    parser.add_argument("--autorisation", type=Path, help="Reçu d’usage correspondant au mode demandé.")
    parser.add_argument("--acquerir", action="store_true", help="Acquérir les fichiers institutionnels autorisés.")
    parser.add_argument("--nouvelle-capture", action="store_true",
                        help="Étudier les fenêtres sur une autre capture identifiée par son propre reçu.")
    parser.add_argument("--archive-profondeur", type=Path, help="Nouveau dossier local pour les preuves et prévisions privées.")
    args = parser.parse_args()
    if bool(args.profondeur_cboe or args.profondeur_etendue) != bool(args.archive_profondeur):
        parser.error("--profondeur-cboe ou --profondeur-etendue exige --archive-profondeur")
    if args.nouvelle_capture and (args.etude_modeles != "fenetres" or args.donnees is None):
        parser.error("--nouvelle-capture exige --etude-modeles fenetres --donnees DOSSIER")
    if args.courbe:
        if args.autorisation or args.donnees:
            parser.error("--courbe lit l’autorisation et les données dans son manifeste")
        from course_research.curve import compare_curve

        cfg = curve_protocol()
        prices, evidence = load_licensed(args.courbe, cfg["end"], acquire=args.acquerir)
        with threadpool_limits(limits=1):
            evidence_curve = compare_curve(prices, cfg)
        print(json.dumps({"mode": "COURBE_REELLE_EXPLORATOIRE", "sha256": evidence["sha256"],
                          "curve": evidence_curve}, ensure_ascii=False, indent=2, allow_nan=False))
        return
    if args.acquerir and not args.recalculer:
        parser.error("--acquerir exige --recalculer et --autorisation")
    if args.tout:
        if args.autorisation or args.donnees:
            parser.error("--tout utilise les entrées et le reçu du dossier indiqué")
        try:
            result = complete_reproduction(args.tout)
        except (ValueError, FileNotFoundError) as error:
            parser.exit(2, f"Reproduction complète interrompue. {error}\n")
    elif args.portefeuille:
        if args.autorisation or args.donnees:
            parser.error("--portefeuille lit les autorisations et les données dans son manifeste")
        try:
            result = portfolio_study(args.portefeuille)
        except (ValueError, FileNotFoundError) as error:
            parser.exit(2, f"Comparaison économique interrompue. {error}\n")
    elif args.multi_actifs:
        if args.autorisation or args.donnees:
            parser.error("--multi-actifs lit les autorisations et les sources dans son manifeste")
        try:
            result = multi_asset_study(args.multi_actifs)
        except (ValueError, FileNotFoundError) as error:
            parser.exit(2, f"Comparaison multi-actifs interrompue. {error}\n")
    elif args.budget_spx:
        if args.autorisation or args.donnees:
            parser.error("--budget-spx attend seulement l’archive des prévisions historiques")
        try:
            result = risk_budget_study(args.budget_spx)
        except (ValueError, FileNotFoundError) as error:
            parser.exit(2, f"Contrôle du budget de risque interrompu. {error}\n")
    elif args.profondeur_cboe or args.profondeur_etendue:
        if args.autorisation or args.donnees:
            parser.error("Le lot de profondeur lit uniquement le dossier Cboe indiqué.")
        try:
            result = cboe_depth_study(args.profondeur_cboe or args.profondeur_etendue,
                                      args.archive_profondeur, extended=bool(args.profondeur_etendue))
        except (ValueError, KeyError, OSError, ImportError, RuntimeError) as error:
            parser.exit(2, f"Étude de profondeur interrompue. {error}\n")
        print(json.dumps({"etat": result["etat"], "archive": str(args.archive_profondeur),
                          "compteurs": result["compteurs"]}, ensure_ascii=False))
        return 0 if result["etat"] == "VALIDE" else 2
    elif args.etudes_cboe:
        if args.autorisation or args.donnees:
            parser.error("--etudes-cboe lit ses entrées dans le dossier indiqué")
        try:
            result = cboe_model_studies(args.etudes_cboe)
        except (ValueError, OSError, ImportError, RuntimeError) as error:
            parser.exit(2, f"Études Cboe interrompues. {error}\n")
    elif args.etude_modeles:
        try:
            if args.nouvelle_capture:
                result = window_study_new_capture(args.donnees, args.autorisation)
            else:
                result = model_study(args.etude_modeles, args.donnees, args.autorisation)
        except (ValueError, FileNotFoundError, ImportError, RuntimeError) as error:
            parser.exit(2, f"Étude de modèles interrompue. {error}\n")
    elif args.amplitudes:
        try:
            result = amplitude_comparison(args.donnees, permission=args.autorisation)
        except (ValueError, FileNotFoundError) as error:
            parser.exit(2, f"Comparaison des amplitudes interrompue. {error}\n")
    elif args.recalculer:
        try:
            result = reproduction(args.donnees, permission=args.autorisation, acquire=args.acquerir)
        except (ValueError, FileNotFoundError) as error:
            parser.exit(2, f"Reproduction interrompue. {error}\n")
        result = {"mode": result["mode"], "verification": result["verification"],
                  "runtime": result["runtime"], "evaluation": result["evaluation"]["main_metrics"]}
    else:
        if args.autorisation:
            parser.error("--autorisation exige --recalculer, --amplitudes ou --etude-modeles")
        hist = archived()
        try:
            budget = archived_risk_budget(hist, archived_keys(hist))
        except (ValueError, FileNotFoundError) as error:
            parser.exit(2, f"Lecture des résultats interrompue. {error}\n")
        result = {"mode": "RESULTATS_HISTORIQUES_ARCHIVES", "data": capture_status(args.donnees),
                  "main_qlike": {k:m["QLIKE"] for k, m in hist["main"]["main_metrics"].items()},
                  "budget_risque_spx": budget["risk_budget"] if budget else None}
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str, allow_nan=False))
    if args.recalculer and result["verification"]["status"] != "REPRODUCTION_VERIFIEE":
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
