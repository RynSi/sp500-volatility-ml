"""One-asset, cash-funded portfolio with delayed execution and exact linear fees."""
import numpy as np
import pandas as pd

from volatility_ml.pipeline import circular_block_indices

FORECASTS = ("rv20", "ewma", "garch", "vix_calibrated", "ridge_h1", "ridge_h1_vix", "ridge_direct_h1_vix")
PRIMARY_BASE = "vix_calibrated"
PRIMARY_CHALLENGER = "ridge_direct_h1_vix"


def portfolio_schedule(forecasts, sessions, stride, lag):
    """Select origins on exchange positions, never on a compressed list of rows."""
    main = forecasts.index[forecasts.main]
    if len(main) < 2:
        raise ValueError("Portefeuille : la grille principale exige au moins deux dates.")
    positions = sessions.get_indexer(main)
    if np.any(positions < 0) or not np.all(np.diff(positions) == 20):
        raise ValueError("Portefeuille : grille principale incomplète ou irrégulière.")
    if not np.all(sessions.get_indexer(pd.DatetimeIndex(forecasts.loc[main, "label_end"])) == positions + 20):
        raise ValueError("Portefeuille : les maturités Y20 diffèrent du calendrier de marché.")
    schedule = np.arange(positions[0], positions[-1] + 20, stride)
    origin = sessions[schedule]
    if not origin.isin(forecasts.index).all():
        raise ValueError("Portefeuille : une origine de la grille de rééquilibrage manque.")
    if not np.all(sessions.get_indexer(pd.DatetimeIndex(forecasts.loc[origin, "label_end"])) == schedule + 20):
        raise ValueError("Portefeuille : date de maturité invalide dans cette fréquence.")
    bounds = np.r_[schedule + lag, positions[-1] + 20 + lag]
    if bounds[-1] >= len(sessions):
        raise ValueError("Portefeuille : calendrier insuffisant jusqu’à la liquidation.")
    return forecasts.loc[origin], sessions[bounds]


def rebalance(risky, cash, target, fee):
    """Target w as a fraction of *post-fee* wealth, from pre-trade holdings."""
    wealth = risky + cash
    gap = target * wealth - risky
    trade = gap / (1.0 + np.sign(gap) * fee * target)
    cost = fee * abs(trade)
    after_fee = wealth - cost
    return target * after_fee, (1 - target) * after_fee, abs(trade), cost


def simulate(returns, allocations, fee):
    """Grow holdings at each open-to-open interval, including entry and final liquidation."""
    if len(returns) < 2 or not allocations.index.isin(returns.index).all() or allocations.index[0] != returns.index[0]:
        raise ValueError("Portefeuille : expositions mal alignées.")
    if not (np.isfinite(allocations).all() and allocations.between(0, 1).all() and 0 <= fee < 1):
        raise ValueError("Portefeuille : poids ou coût hors bornes.")
    targets = allocations.to_dict()
    risky, cash = 0.0, 1.0
    rows = []
    for pos, (date, spy, money) in enumerate(returns[["spy_gross", "cash_gross"]].itertuples()):
        before = risky + cash
        traded, cost = 0.0, 0.0
        if date in targets:
            risky, cash, traded, cost = rebalance(risky, cash, targets[date], fee)
        exposure = risky / (risky + cash)
        turnover = traded / before
        events = int(traded > 1e-14)
        risky *= spy
        cash *= money
        if pos == len(returns) - 1:
            exit_value = risky + cash
            risky, cash, exit_traded, exit_cost = rebalance(risky, cash, 0.0, fee)
            turnover += exit_traded / exit_value
            cost += exit_cost
            events += int(exit_traded > 1e-14)
        ending = risky + cash
        rows.append((ending / before - 1.0, ending, exposure, turnover, events, cost))
    result = pd.DataFrame(rows, index=returns.index, columns=[
        "net_return", "wealth", "exposure", "turnover", "trades", "cost_per_initial_capital",
    ])
    if not np.isfinite(result.to_numpy()).all() or not (result.wealth > 0).all():
        raise ValueError("Portefeuille : richesse non positive ou calcul non fini.")
    return result


def annual_ce(values, sessions, gamma, axis=None):
    """Arithmetic annualized mean-variance certainty equivalent on net returns."""
    return sessions * (np.mean(values, axis=axis) - gamma * np.var(values, ddof=1, axis=axis) / 2)


def portfolio_metrics(path, cash, target, sessions, gamma, tail):
    net = path.net_return.to_numpy()
    excess = net - (cash.to_numpy() - 1)
    annual_vol = float(np.sqrt(sessions) * net.std(ddof=1))
    excess_std = excess.std(ddof=1)
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0)**2))
    peak = np.maximum.accumulate(np.r_[1.0, path.wealth.to_numpy()])[1:]
    mdd = float(np.min(path.wealth / peak - 1))
    cagr = float(path.wealth.iloc[-1] ** (sessions / len(net)) - 1)
    floor = float(np.quantile(net, tail))
    return {
        "n_sessions": len(net), "cumulative": float(path.wealth.iloc[-1] - 1), "cagr": cagr,
        "volatility": annual_vol, "target_volatility_error": float(abs(annual_vol - target)),
        "sharpe_excess": float(np.sqrt(sessions) * excess.mean() / excess_std) if excess_std else None,
        "sortino_cash": float(np.sqrt(sessions) * excess.mean() / downside) if downside else None,
        "max_drawdown": mdd, "calmar": float(cagr / -mdd) if mdd < 0 else None,
        "historical_var_loss": -floor, "historical_es_loss": float(-net[net <= floor].mean()),
        "annual_turnover": float(path.turnover.sum() * sessions / len(net)),
        "cumulative_cost_per_initial_capital": float(path.cost_per_initial_capital.sum()),
        "mean_exposure": float(path.exposure.mean()), "trades": int(path.trades.sum()),
        "annual_ce": float(annual_ce(net, sessions, gamma)),
    }


def _paired_ce(base, challenger, sessions, gamma, bootstrap):
    if not base.index.equals(challenger.index):
        raise ValueError("Portefeuille : les chemins ne sont pas appariés.")
    a, b = base.to_numpy(), challenger.to_numpy()
    n, block = len(a), bootstrap["block_sessions"]
    sample = circular_block_indices(n, block, bootstrap["draws"], bootstrap["seed"])
    gaps = annual_ce(b[sample], sessions, gamma, axis=1) - annual_ce(a[sample], sessions, gamma, axis=1)
    return {
        "gain_ce_ann": float(annual_ce(b, sessions, gamma) - annual_ce(a, sessions, gamma)),
        "interval_descriptive": np.quantile(gaps, [0.025, 0.975]).tolist(), "n_sessions": n,
        "without_year": {
            str(y): float(annual_ce(b[base.index.year != y], sessions, gamma)
                          - annual_ce(a[base.index.year != y], sessions, gamma))
            for y in np.unique(base.index.year) if (base.index.year != y).sum() >= 2
        },
    }


def target_weights(variance, annualization, target, minimum, maximum):
    """Convert forecasts of mean daily squared returns to bounded target exposures."""
    if not (np.isfinite(variance.to_numpy()).all() and (variance > 0).all().all()):
        raise ValueError("Portefeuille : prévision de variance absente, invalide ou non positive.")
    return (target / np.sqrt(annualization * variance)).clip(lower=minimum, upper=maximum)


def _portfolio_paths(signal, bounds, execution, pre_vol, cfg, rule):
    target, cap, fee = rule["volatility_target"], rule["maximum"], rule["fee_bps"] / 10000
    weights = target_weights(signal[list(FORECASTS)], cfg["annualization_sessions"],
                             target, cfg["limits"]["minimum"], cap)
    weights.index = bounds[:-1]
    weights["constant"] = min(cap, target / pre_vol)
    sample = execution.loc[bounds[0]:bounds[-1]].iloc[:-1]
    paths = {name: simulate(sample, weights[name], fee) for name in weights.columns}
    paths["buy_hold"] = simulate(sample, pd.Series([1.0], index=bounds[:1]), fee)
    return sample, paths


def portfolio_scenario(forecasts, execution, sessions, cfg, rule):
    """Build the execution calendar, check the funding sample and value one scenario."""
    signal, bounds = portfolio_schedule(forecasts, sessions, rule["stride"], cfg["execution_lag_sessions"])
    start = sessions.get_loc(signal.index[0])
    n_pre = cfg["static_calibration_sessions"]
    if start < n_pre:
        raise ValueError("Portefeuille : préfixe SPY insuffisant pour le témoin fixe.")
    need = sessions[start - n_pre:sessions.get_loc(bounds[-1]) + 1]
    rows = execution.reindex(need)
    factors = rows.loc[:, ["spy_gross", "cash_gross"]].iloc[:-1]
    if (not np.isfinite(rows.open_usd.to_numpy()).all() or not (rows.open_usd > 0).all()
            or not np.isfinite(factors.to_numpy()).all() or not (factors > 0).all().all()):
        raise ValueError("Portefeuille : cotations ou facteurs manquants sur le calendrier requis.")
    pre_vol = float(np.std(factors.spy_gross.iloc[:n_pre], ddof=1) * np.sqrt(cfg["annualization_sessions"]))
    if pre_vol <= 0:
        raise ValueError("Portefeuille : volatilité du préfixe indéterminée.")
    sample, paths = _portfolio_paths(signal, bounds, rows, pre_vol, cfg, rule)
    return signal, bounds, sample, paths



def portfolio_comparison(forecasts, execution, sessions, cfg, *, show_first=False, paths_out=None):
    """Run the preregistered economic comparison on common, complete execution dates."""
    annual = cfg["annualization_sessions"]
    primary = cfg["primary"] | {"maximum": cfg["limits"]["maximum"]}
    signal, bounds, marks, paths = portfolio_scenario(forecasts, execution, sessions, cfg, primary)
    if paths_out is not None:
        paths_out.update(paths)
    metrics = {
        name: portfolio_metrics(path, marks.cash_gross, primary["volatility_target"],
                                annual, primary["gamma"], cfg["tail_probability"])
        for name, path in paths.items()
    }
    base = paths[PRIMARY_BASE].net_return
    challenger = paths[PRIMARY_CHALLENGER].net_return
    gain = _paired_ce(base, challenger, annual, primary["gamma"], cfg["bootstrap"])
    gain["benchmark"], gain["challenger"] = PRIMARY_BASE, PRIMARY_CHALLENGER
    gain["ce_difference_bps"] = 10000 * gain["gain_ce_ann"]
    base_cal, direct_cal = metrics[PRIMARY_BASE], metrics[PRIMARY_CHALLENGER]
    gain["constant_fx_eur_illustration"] = cfg["illustration_capital_eur_at_constant_fx"] * (
        direct_cal["cumulative"] - base_cal["cumulative"]
    )
    sensitivity = []
    for setting, options in cfg["sensitivity"].items():
        for value in options:
            rule = primary | {setting: value}
            if setting == "gamma":
                trial_base, trial_challenger = base, challenger
            else:
                _, _, _, trial = portfolio_scenario(forecasts, execution, sessions, cfg, rule)
                trial_base = trial[PRIMARY_BASE].net_return
                trial_challenger = trial[PRIMARY_CHALLENGER].net_return
            if not trial_base.index.equals(base.index) or not trial_challenger.index.equals(base.index):
                raise ValueError("Portefeuille : la sensibilité change les dates économiques.")
            sensitivity.append({
                "setting": setting, "value": value,
                "gain_ce_ann": float(annual_ce(trial_challenger, annual, rule["gamma"])
                                     - annual_ce(trial_base, annual, rule["gamma"])),
            })
    groups = []
    for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        between = (base.index >= start) & (base.index < end)
        groups.append({
            "year": int(start.year), "stress_known_at_origin": bool(signal.stress.iloc[i]),
            "spy_up_ex_post": bool(marks.loc[between, "spy_gross"].prod() > 1),
            "net_gain": float((1 + challenger.loc[between]).prod() - (1 + base.loc[between]).prod()),
        })
    diagnostics = pd.DataFrame(groups)
    result = {
        "opening": bounds[0].date().isoformat(), "liquidation": bounds[-1].date().isoformat(),
        "origins": len(signal), "metrics": metrics, "primary": gain, "sensitivity": sensitivity,
        "by_year": _group_summary(diagnostics, "year"),
        "by_stress": _group_summary(diagnostics, "stress_known_at_origin"),
        "by_spy_direction": _group_summary(diagnostics, "spy_up_ex_post"),
    }
    if show_first:
        result["private_first_decision"] = {
            name: {
                "target_weight": float(path.exposure.iloc[0]),
                "opening_fee": float(path.cost_per_initial_capital.iloc[0]),
                "net_block": float(path.wealth.iloc[primary["stride"] - 1] - 1),
            }
            for name, path in paths.items()
        }
    return result


def _group_summary(diagnostics, grouping):
    return [{"group": str(key), "blocks": len(rows), "mean_block_net_gain": float(rows.net_gain.mean())}
            for key, rows in diagnostics.groupby(grouping)]
