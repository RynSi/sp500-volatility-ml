"""Compare two minimum-variance allocations with a common, delayed execution ledger."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from volatility_ml.pipeline import circular_block_indices

from course_research.portfolio import PRIMARY_BASE, PRIMARY_CHALLENGER, annual_ce, portfolio_schedule


def minimum_variance(covariance, lower, upper):
    """Solve the 3-asset problem by checking the interior and each feasible edge."""
    scale = np.max(np.abs(covariance))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Multi-actifs : matrice de risque invalide.")
    matrix = covariance / scale
    if not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0) or np.linalg.eigvalsh(matrix)[0] <= 0:
        raise ValueError("Multi-actifs : matrice non symétrique ou non définie positive.")
    ones = np.ones(3)
    unconstrained = np.linalg.solve(matrix, ones)
    unconstrained /= unconstrained.sum()
    candidates = []
    if np.all((unconstrained >= lower) & (unconstrained <= upper)):
        candidates.append(unconstrained)
    eye = np.eye(3)
    for fixed, low, high in zip(range(3), lower, upper):
        j, k = [i for i in range(3) if i != fixed]
        for bound in (low, high):
            left = max(lower[j], 1 - bound - upper[k])
            right = min(upper[j], 1 - bound - lower[k])
            if left > right:
                continue
            base = eye[fixed] * bound + eye[k] * (1 - bound)
            direction = eye[j] - eye[k]
            free = -(direction @ matrix @ base) / (direction @ matrix @ direction)
            candidates.append(base + np.clip(free, left, right) * direction)
    if not candidates:
        raise ValueError("Multi-actifs : contraintes de portefeuille incompatibles.")
    return min(candidates, key=lambda weights: weights @ matrix @ weights)


def forecast_weights(returns, signals, cfg):
    """Update a common EWMA from observed closes and replace only the SPY scale."""
    warmup = cfg["warmup"]
    first = returns.loc[returns.index < signals.index[0]]
    if len(first) != warmup:
        raise ValueError("Multi-actifs : préfixe de covariance incorrect.")
    initial = first.to_numpy()
    state = initial.T @ initial / warmup
    lower, upper = np.asarray(cfg["minimum_weights"]), np.asarray(cfg["maximum_weights"])
    paths = {model: [] for model in (PRIMARY_BASE, PRIMARY_CHALLENGER)}
    first_covariance = {}
    decay = cfg["ewma_decay"]
    for date, row in returns.iloc[warmup:].loc[:signals.index[-1]].iterrows():
        movement = row.to_numpy()
        state = decay * state + (1 - decay) * np.outer(movement, movement)
        if date not in signals.index:
            continue
        scale = np.sqrt(np.diag(state))
        if not (np.isfinite(scale).all() and (scale > 0).all()):
            raise ValueError("Multi-actifs : volatilité EWMA non positive.")
        correlation = state / np.outer(scale, scale)
        for model in paths:
            variance = signals.loc[date, model]
            if not np.isfinite(variance) or variance <= 0:
                raise ValueError("Multi-actifs : une prévision SPX est invalide.")
            model_scale = scale.copy()
            model_scale[0] = np.sqrt(variance)
            covariance = correlation * np.outer(model_scale, model_scale)
            weight = minimum_variance(covariance, lower, upper)
            if not paths[model]:
                first_covariance[model] = covariance.tolist()
            paths[model].append(weight)
    if any(len(rows) != len(signals) for rows in paths.values()):
        raise ValueError("Multi-actifs : poids et origines non appariés.")
    return {name: np.asarray(rows) for name, rows in paths.items()}, first_covariance


def rebalance_assets(holdings, wealth, target, rate):
    """Fees are paid out of capital before enforcing target weights."""
    current_weights = holdings / wealth
    if rate == 0:
        fee_fraction = 0.0
    else:
        def residual(fee_fraction):
            turnover = np.abs((1 - fee_fraction) * target - current_weights).sum()
            return fee_fraction - rate * turnover

        fee_fraction = brentq(residual, 0, 1, xtol=1e-14)
    cost = wealth * fee_fraction
    after = (wealth - cost) * target
    notional = np.abs(after - holdings).sum()
    if abs(cost - rate * notional) > 1e-12 * wealth:
        raise ValueError("Multi-actifs : frais et notionnel ne se réconcilient pas.")
    return after, cost, notional


# Compatibility for the established Python API.
rebalance = rebalance_assets


def execution_path(gross_factors, opening_weights, fee_bps):
    """Mark each open-to-open interval, including initial purchases and final sales."""
    fee = fee_bps / 10_000
    capital, holdings = 1.0, np.zeros(3)
    records = []
    for date, factors in gross_factors.iterrows():
        before = capital
        cost, notional = 0.0, 0.0
        if date in opening_weights:
            holdings, cost, notional = rebalance_assets(holdings, before, opening_weights[date], fee)
        holdings = holdings * factors.to_numpy()
        capital = holdings.sum()
        held_weights = holdings / capital
        if date == gross_factors.index[-1]:
            sale_cost = fee * capital
            cost, notional, capital = cost + sale_cost, notional + capital, capital - sale_cost
        records.append((float(capital / before - 1), capital, notional / before, cost, *held_weights))
    fields = ["net", "wealth", "turnover", "cost", *[f"held_{name}" for name in gross_factors]]
    path = pd.DataFrame(records, index=gross_factors.index, columns=fields)
    if not np.isfinite(path.to_numpy()).all() or (path.wealth <= 0).any():
        raise ValueError("Multi-actifs : flux ou capital invalides.")
    if not np.allclose((1 + path.net).cumprod(), path.wealth, atol=1e-12, rtol=1e-12):
        raise ValueError("Multi-actifs : rendements et capital ne se réconcilient pas.")
    return path


def summarize_path(path, cfg):
    annual = cfg["annualization"]
    peak = np.maximum.accumulate(np.r_[1.0, path.wealth.to_numpy()])[1:]
    held = path[[f"held_{name}" for name in cfg["assets"]]].to_numpy()
    outside = (held < np.asarray(cfg["minimum_weights"]) - cfg["weight_atol"]) | (
        held > np.asarray(cfg["maximum_weights"]) + cfg["weight_atol"]
    )
    return {
        "terminal_wealth": float(path.wealth.iloc[-1]),
        "volatility": float(np.sqrt(annual) * path.net.std(ddof=1)),
        "drawdown": float(np.min(path.wealth / peak - 1)),
        "turnover_total": float(path.turnover.sum()),
        "fees_per_initial_capital": float(path.cost.sum()),
        "days_outside_target_bounds_before_trade": int(outside.any(axis=1).sum()),
        "ce_ann": float(annual_ce(path.net.to_numpy(), annual, cfg["gamma"])),
    }


def paired_results(paths, cfg):
    left = paths[PRIMARY_BASE].net
    right = paths[PRIMARY_CHALLENGER].net
    if not left.index.equals(right.index):
        raise ValueError("Multi-actifs : trajectoires économiques non appariées.")
    annual, gamma = cfg["annualization"], cfg["gamma"]

    def ce_delta_bps(a, b, axis=None):
        return 10_000 * (annual_ce(b, annual, gamma, axis) - annual_ce(a, annual, gamma, axis))

    n, stride = cfg["origins"], cfg["stride"]
    a, b = left.to_numpy(), right.to_numpy()
    bootstrap = cfg["bootstrap"]
    span = bootstrap["block_origins"]
    blocks = circular_block_indices(n, span, bootstrap["draws"], bootstrap["seed"])
    samples = (blocks[..., None] * stride + np.arange(stride)).reshape(bootstrap["draws"], -1)
    gains = ce_delta_bps(a[samples], b[samples], axis=1)
    years = right.index.year
    return {
        "ce_gain_bps": float(ce_delta_bps(a, b)),
        "interval_descriptive_bps": np.quantile(gains, (0.025, 0.975)).tolist(),
        "annual_bps": {str(y): float(ce_delta_bps(a[years == y], b[years == y])) for y in sorted(set(years))},
        "without_year_bps": {str(y): float(ce_delta_bps(a[years != y], b[years != y])) for y in sorted(set(years))},
    }


def compare_allocations(forecasts, prices, sessions, cfg, *, show_first=False, paths_out=None):
    """Use split-only OHLC and a single explicit ex-date distribution convention."""
    assets = cfg["assets"]
    signal, bounds = portfolio_schedule(forecasts, sessions, cfg["stride"], cfg["lag"])
    if len(signal) != cfg["origins"] or bounds[-1] != prices.index[-1]:
        raise ValueError("Multi-actifs : le calendrier n'est pas celui des 61 blocs complets.")
    opens = prices[[f"{name}_open" for name in assets]].set_axis(assets, axis=1)
    closes = prices[[f"{name}_close" for name in assets]].set_axis(assets, axis=1)
    distributions = prices[[f"{name}_distribution" for name in assets]].set_axis(assets, axis=1)
    observed = np.log(((closes + distributions) / closes.shift()).iloc[1:])
    weights, first_covariance = forecast_weights(observed, signal, cfg)
    base, challenger = weights[PRIMARY_BASE], weights[PRIMARY_CHALLENGER]
    changed = np.max(np.abs(challenger - base), axis=1) > cfg["weight_atol"]
    decision = {
        "n_origins": len(signal), "n_changed": int(changed.sum()),
        "max_difference": float(np.max(np.abs(challenger - base))),
        "first_signal": signal.index[0].date().isoformat(),
        "first_open": bounds[0].date().isoformat(),
        "last_open": bounds[-1].date().isoformat(),
        "portfolio_weights": {
            model: {
                asset: {
                    "target_mean": float(rows[:, j].mean()),
                    "at_lower_bound": int(np.isclose(rows[:, j], cfg["minimum_weights"][j],
                                                     rtol=0, atol=cfg["weight_atol"]).sum()),
                    "at_upper_bound": int(np.isclose(rows[:, j], cfg["maximum_weights"][j],
                                                     rtol=0, atol=cfg["weight_atol"]).sum()),
                } for j, asset in enumerate(assets)
            } for model, rows in weights.items()
        },
    }
    first = {model: {"weights": dict(zip(assets, rows[0].tolist())),
                     "daily_covariance": first_covariance[model]} for model, rows in weights.items()}
    if not changed.any():
        bundle = {"decision": decision, "status": "MEMES_DECISIONS", "economic": None}
        if show_first:
            bundle["private_first_decision"] = first
        return bundle
    repeat = np.tile(cfg["fixed_weights"], (len(signal), 1))
    schedules = {model: dict(zip(bounds[:-1], targets))
                 for model, targets in (weights | {"fixed_60_30_10": repeat}).items()}
    factors = ((opens + distributions).shift(-1) / opens).loc[bounds[0]:bounds[-1]].iloc[:-1]
    if len(factors) != len(signal) * cfg["stride"] or not np.isfinite(factors.to_numpy()).all():
        raise ValueError("Multi-actifs : facteurs d'exécution incomplets.")
    scenarios = {cost: {model: execution_path(factors, schedule, cost) for model, schedule in schedules.items()}
                 for cost in (cfg["fee_bps"], *cfg["cost_checks_bps"])}
    primary = scenarios[cfg["fee_bps"]]
    if paths_out is not None:
        paths_out.update(primary)
    results = paired_results(primary, cfg)
    risk_measures = {model: summarize_path(path, cfg) for model, path in primary.items()}
    checks = {}
    for cost in cfg["cost_checks_bps"]:
        values = {name: summarize_path(path, cfg) for name, path in scenarios[cost].items()}
        checks[str(cost)] = 10_000 * (values[PRIMARY_CHALLENGER]["ce_ann"] - values[PRIMARY_BASE]["ce_ann"])
    supported = (
        results["ce_gain_bps"] > 0
        and results["interval_descriptive_bps"][0] > 0
        and all(gain > 0 for gain in results["without_year_bps"].values())
        and checks["10"] > 0
    )
    bundle = {
        "status": "SOUTIEN_EXPLORATOIRE" if supported else "GAIN_NON_ETABLI",
        "decision": decision,
        "economic": {"metrics": risk_measures, "primary": results, "cost_checks_bps": checks},
    }
    if show_first:
        first["fixed_60_30_10"] = {"weights": dict(zip(assets, cfg["fixed_weights"]))}
        for model, row in first.items():
            row["fees_first_open"] = float(primary[model].cost.iloc[0])
            row["net_first_block"] = float(primary[model].wealth.iloc[cfg["stride"] - 1] - 1)
        bundle["private_first_decision"] = first
    return bundle
