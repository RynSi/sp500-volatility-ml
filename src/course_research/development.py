"""Reproduce the course's descriptive development audit without fitting forecasts."""
import numpy as np
import pandas as pd
from scipy import stats

from volatility_ml.data import H1, VIX

TEST_LAGS = 10
PLOT_LAGS = 20


def _autocorrelations(values):
    centered = values - values.mean()
    total = centered @ centered
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Les autocorrélations exigent une série de variance finie et positive.")
    return [float((centered[k:] @ centered[:-k]) / total) for k in range(1, PLOT_LAGS + 1)]


def _ljung_box(correlations, n):
    lags = np.arange(1, TEST_LAGS + 1)
    statistic = float(n * (n + 2) * np.sum(np.square(correlations[:TEST_LAGS]) / (n - lags)))
    return {"n": n, "lags": TEST_LAGS, "statistic": statistic,
            "p_asymptotic": float(stats.chi2.sf(statistic, TEST_LAGS))}


def _arch_lm(returns):
    squares = np.square(returns - returns.mean())
    windows = np.lib.stride_tricks.sliding_window_view(squares, TEST_LAGS + 1)
    target = windows[:, -1]
    regressors = np.column_stack([np.ones(len(windows)), windows[:, :-1]])
    coefficients = np.linalg.lstsq(regressors, target, rcond=None)[0]
    residuals = target - regressors @ coefficients
    centered = target - target.mean()
    total = centered @ centered
    if not np.isfinite(total) or total <= 0:
        raise ValueError("ARCH-LM exige des carrés de variance finie et positive.")
    r_squared = max(0.0, float(1 - (residuals @ residuals) / total))
    statistic = len(target) * r_squared
    return {"n": len(target), "lags": TEST_LAGS, "statistic": statistic, "r_squared": r_squared,
            "p_asymptotic": float(stats.chi2.sf(statistic, TEST_LAGS))}


def development_diagnostics(panel, test_start):
    """Use complete rows with mature labels before test_start and retain no dated values."""
    if not panel.index.is_unique or not panel.index.is_monotonic_increasing:
        raise ValueError("Le diagnostic exige des séances ordonnées et uniques.")
    eligible = panel.common & panel.label_end.lt(pd.Timestamp(test_start))
    positions = np.flatnonzero(eligible.to_numpy())
    if len(positions) <= PLOT_LAGS or np.any(np.diff(positions) != 1):
        raise ValueError("Le diagnostic exige un bloc de développement complet et sans trou.")
    development = panel.loc[eligible]
    returns = development.r.to_numpy(dtype=float)
    if not np.isfinite(returns).all():
        raise ValueError("Rendements de développement non finis.")
    n = len(returns)
    acf_returns = _autocorrelations(returns)
    acf_squares = _autocorrelations(np.square(returns))
    standardized = (returns - returns.mean()) / returns.std(ddof=1)
    counts, bounds = np.histogram(standardized, bins=np.linspace(-8, 8, 49))
    probabilities = np.linspace(0.01, 0.99, 49)
    log_target = np.log(development.y)
    return {
        "n": n,
        "first": development.index[0].date().isoformat(),
        "last": development.index[-1].date().isoformat(),
        "max_label_end": development.label_end.max().date().isoformat(),
        "lb_returns": _ljung_box(acf_returns, n),
        "lb_squares": _ljung_box(acf_squares, n),
        "arch_lm": _arch_lm(returns),
        "skew": float(stats.skew(returns, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(returns, bias=False)),
        "autocorrelation": {"return": acf_returns, "squared": acf_squares},
        "distribution": {
            "histogram_counts": counts.tolist(),
            "bounds": bounds.tolist(),
            "omitted_from_histogram": int(n - counts.sum()),
            "normal_quantiles": stats.norm.ppf(probabilities).tolist(),
            "observed_quantiles": np.quantile(standardized, probabilities).tolist(),
        },
        "feature_scan": {col: float(development[col].corr(log_target)) for col in [*H1, VIX]},
        "spearman": {col: float(development[col].corr(log_target, method="spearman")) for col in [*H1, VIX]},
    }
