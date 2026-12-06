"""Profiled QLIKE estimator used by the Cboe and historical-depth comparisons."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler


def _positive_log(values, size, name):
    values = np.asarray(values, dtype=float)
    if values.shape != (size,) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(f"{name} must contain one positive finite value per row")
    return np.log(values)


def _profile(x, log_ratio, beta, penalty):
    """Value, gradient, and curvature after optimizing the free intercept."""
    z = log_ratio - x @ beta
    log_total = logsumexp(z)
    weights = np.exp(z - log_total)
    mean = x.mean(axis=0)
    tilted = weights @ x
    centered = x - tilted
    intercept = float(log_total - np.log(len(x)))
    value = intercept + mean @ beta + 0.5 * penalty * (beta @ beta)
    gradient = mean - tilted + penalty * beta
    hessian = (centered.T * weights) @ centered + penalty * np.eye(x.shape[1])
    return float(value), gradient, hessian, intercept


@dataclass(frozen=True)
class QlikeRidge:
    scaler: StandardScaler
    coefficients: np.ndarray
    intercept: float
    gradient_max: float

    def predict(self, features, baseline):
        x = self.scaler.transform(features)
        log_base = _positive_log(baseline, len(x), "baseline")
        with np.errstate(over="raise"):
            result = np.exp(log_base + self.intercept + x @ self.coefficients)
        if not np.isfinite(result).all() or np.any(result <= 0):
            raise FloatingPointError("forecast outside positive representable range")
        return result


def fit_qlike_ridge(features, target, baseline, *, penalty):
    """Fit on mature training rows only. The caller supplies the positive offset."""
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("the mean-loss Ridge penalty must be finite and positive")
    scaler = StandardScaler()
    x = scaler.fit_transform(features)
    if not np.isfinite(x).all():
        raise ValueError("training features must be finite")
    log_ratio = _positive_log(target, len(x), "target") - _positive_log(
        baseline, len(x), "baseline"
    )

    def value_and_gradient(beta):
        value, gradient, _, _ = _profile(x, log_ratio, beta, penalty)
        return value, gradient

    result = minimize(
        value_and_gradient, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
        options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-8},
    )
    value, gradient, _, intercept = _profile(x, log_ratio, result.x, penalty)
    gradient_max = float(np.linalg.norm(gradient, ord=np.inf))
    if not result.success or not np.isfinite(value) or not np.isfinite(gradient_max) or gradient_max > 1e-6:
        raise RuntimeError(f"QLIKE fit rejected: {result.message}; gradient={gradient_max:.3g}")
    return QlikeRidge(scaler, result.x.copy(), intercept, gradient_max)
