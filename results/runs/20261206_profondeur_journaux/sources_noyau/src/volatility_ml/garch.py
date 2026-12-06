# Adapted from prior individual work, QPM garch_baseline.py (core through forecast).
"""Gaussian QMLE GARCH(1,1) baseline for the 20-session price-variance study.

This module deliberately models *price* log returns only.  Let ``r_t`` be the
close-to-close log return in decimal units.  The zero-mean Gaussian QMLE model
is

``h_t = omega + alpha r_(t-1)^2 + beta h_(t-1)``,
``r_t | F_(t-1) ~ (0, h_t)``.

``h_t`` is therefore the variance forecast made before observing ``r_t``.  At
the close of date ``t``, after observing ``r_t``, the one-session forecast is
``h_(t+1)``.  For the experiment's target -- the mean of the next 20 squared
returns -- :func:`forecast_mean_future_squared_returns` returns
``mean(h_(t+1), ..., h_(t+20))``.  It is causal when ``history`` ends at date
``t``; it never accesses later returns.

Calibration rescales decimal returns by 100 only for numerical conditioning.
The public parameters and all filter/forecast outputs are converted back to
decimal-return-squared units.  The initial conditional variance is the mean of
the first ``min(75, n)`` squared *training* returns.  It is a documented
initial condition, not a fitted parameter, and parameters must be fitted on
the frozen train sample only (through 2021-12-31 in H3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import optimize, signal


RETURN_SCALE = 100.0
PERSISTENCE_CAP = 0.999
PERSISTENCE_MAXIMUM = PERSISTENCE_CAP - 1e-8
MIN_TRAINING_OBSERVATIONS = 30


@dataclass(frozen=True)
class GarchFit:
    """Fitted GARCH(1,1) parameters in decimal-return units.

    ``converged`` is retained in the result for an auditable fit status.  A
    non-converged optimizer result is never returned by :func:`fit_garch`:
    that function raises instead of silently treating an approximate solution
    as a calibration.
    """

    omega: float
    alpha: float
    beta: float
    initial_variance: float
    negative_log_likelihood: float
    n_observations: int
    converged: bool
    optimizer_message: str

    @property
    def persistence(self) -> float:
        """Return ``alpha + beta`` (strictly below :data:`PERSISTENCE_CAP`)."""
        return self.alpha + self.beta

    @property
    def unconditional_variance(self) -> float:
        """Stationary variance ``omega / (1 - alpha - beta)``."""
        return self.omega / (1.0 - self.persistence)


def _as_finite_returns(returns: Iterable[float], *, minimum: int) -> np.ndarray:
    values = np.asarray(list(returns), dtype=float)
    if values.ndim != 1:
        raise ValueError("Returns must be a one-dimensional sequence")
    if values.size < minimum:
        raise ValueError(f"At least {minimum} finite returns are required")
    if not np.isfinite(values).all():
        raise ValueError("Returns must be finite; missing observations cannot be compressed")
    return values


def _initial_variance(returns: np.ndarray) -> float:
    initial = float(np.mean(np.square(returns[: min(75, returns.size)])))
    if not np.isfinite(initial) or initial <= 0.0:
        raise ValueError("Initial variance must be strictly positive")
    return initial


def _scaled_negative_log_likelihood(parameters: np.ndarray, returns: np.ndarray, initial: float) -> float:
    """Gaussian QMLE objective without the additive ``n log(2 pi) / 2``."""
    omega, alpha, beta = parameters
    if omega <= 0.0 or alpha < 0.0 or beta < 0.0 or alpha + beta > PERSISTENCE_MAXIMUM:
        return float("inf")
    inputs = np.empty_like(returns)
    inputs[0] = initial
    inputs[1:] = omega + alpha * np.square(returns[:-1])
    variances = signal.lfilter([1.0], [1.0, -beta], inputs)
    if not np.isfinite(variances).all() or (variances <= 0.0).any():
        return float("inf")
    return float(0.5 * np.sum(np.log(variances) + np.square(returns) / variances))


def fit_garch(training_returns: Iterable[float]) -> GarchFit:
    """Fit a zero-mean Gaussian-QMLE GARCH(1,1) on a frozen training sample.

    The three fixed starts reduce local-optimizer sensitivity without using
    validation or pseudo-test observations.  Failure of all constrained SLSQP
    optimizations raises :class:`RuntimeError` so a downstream experiment
    cannot accidentally label a failed calibration as a forecast.
    """
    decimal_returns = _as_finite_returns(training_returns, minimum=MIN_TRAINING_OBSERVATIONS)
    scaled_returns = decimal_returns * RETURN_SCALE
    scaled_initial = _initial_variance(scaled_returns)
    empirical_variance = float(np.mean(np.square(scaled_returns)))
    omega_upper = max(100.0, 1_000.0 * empirical_variance)
    bounds = ((1e-12, omega_upper), (0.0, PERSISTENCE_MAXIMUM), (0.0, PERSISTENCE_MAXIMUM))
    constraint = {
        "type": "ineq",
        "fun": lambda parameter: PERSISTENCE_MAXIMUM - float(parameter[1] + parameter[2]),
    }
    starts = ((0.05, 0.90), (0.10, 0.80), (0.05, 0.94))
    successful: list[optimize.OptimizeResult] = []
    messages: list[str] = []
    for alpha_start, beta_start in starts:
        omega_start = max(1e-10, scaled_initial * (1.0 - alpha_start - beta_start))
        result = optimize.minimize(
            _scaled_negative_log_likelihood,
            x0=np.array((omega_start, alpha_start, beta_start), dtype=float),
            args=(scaled_returns, scaled_initial),
            method="SLSQP",
            bounds=bounds,
            constraints=(constraint,),
            options={"maxiter": 2_000, "ftol": 1e-11, "disp": False},
        )
        parameters = np.asarray(result.x, dtype=float)
        feasible = (
            parameters.shape == (3,)
            and np.isfinite(parameters).all()
            and parameters[0] > 0.0
            and parameters[1] >= 0.0
            and parameters[2] >= 0.0
            and parameters[1] + parameters[2] <= PERSISTENCE_MAXIMUM
            and np.isfinite(result.fun)
        )
        messages.append(str(result.message))
        if result.success and feasible:
            successful.append(result)

    if not successful:
        detail = "; ".join(messages)
        raise RuntimeError(f"GARCH(1,1) Gaussian-QMLE calibration failed: {detail}")
    best = min(successful, key=lambda result: float(result.fun))
    omega, alpha, beta = np.asarray(best.x, dtype=float)
    scale_squared = RETURN_SCALE ** 2
    return GarchFit(
        omega=float(omega / scale_squared),
        alpha=float(alpha),
        beta=float(beta),
        initial_variance=float(scaled_initial / scale_squared),
        negative_log_likelihood=float(best.fun),
        n_observations=int(decimal_returns.size),
        converged=True,
        optimizer_message=str(best.message),
    )


def conditional_variances(history_returns: Iterable[float], fit: GarchFit) -> np.ndarray:
    """Return ``h_t`` for each observed return, with no look-ahead.

    The first returned value is the initial variance retained from training.
    After each observed return ``r_t``, the state advances to ``h_(t+1)``.
    Consequently, changing a return after index ``k`` cannot alter any output
    through index ``k``.
    """
    returns = _as_finite_returns(history_returns, minimum=1)
    if not fit.converged:
        raise RuntimeError("Cannot forecast from a non-converged GARCH fit")
    if fit.omega <= 0.0 or fit.alpha < 0.0 or fit.beta < 0.0 or fit.persistence >= PERSISTENCE_CAP:
        raise ValueError("GARCH fit violates stationarity constraints")
    if fit.initial_variance <= 0.0 or not np.isfinite(fit.initial_variance):
        raise ValueError("GARCH fit has an invalid initial variance")
    inputs = np.empty_like(returns)
    inputs[0] = fit.initial_variance
    inputs[1:] = fit.omega + fit.alpha * np.square(returns[:-1])
    variances = signal.lfilter([1.0], [1.0, -fit.beta], inputs)
    if not np.isfinite(variances).all() or (variances <= 0.0).any():
        raise RuntimeError("GARCH filtering produced an invalid conditional variance")
    return variances


def future_variance_path(
    fit: GarchFit,
    last_return: float,
    current_variance: float,
    horizon: int = 20,
) -> np.ndarray:
    """Return ``[h_(t+1|t), ..., h_(t+horizon|t)]`` at date ``t`` close."""
    if horizon < 1:
        raise ValueError("horizon must be at least one")
    if not np.isfinite(last_return) or not np.isfinite(current_variance) or current_variance <= 0.0:
        raise ValueError("last_return and current_variance must be finite, with positive variance")
    next_variance = fit.omega + fit.alpha * float(last_return) ** 2 + fit.beta * current_variance
    path = np.empty(horizon, dtype=float)
    path[0] = next_variance
    for index in range(1, horizon):
        path[index] = fit.omega + fit.persistence * path[index - 1]
    return path


def forecast_mean_future_squared_returns(
    fit: GarchFit,
    history_returns: Iterable[float],
    horizon: int = 20,
) -> float:
    """Causally forecast mean future squared returns from data available at close ``t``.

    If ``history_returns`` ends with ``r_t``, this is the model expectation of
    ``(r_(t+1)^2 + ... + r_(t+horizon)^2) / horizon``.  It matches the H3
    pseudo-test target's *mean* convention, rather than its unnormalised sum.
    """
    returns = _as_finite_returns(history_returns, minimum=1)
    current_variance = conditional_variances(returns, fit)[-1]
    return float(np.mean(future_variance_path(fit, returns[-1], current_variance, horizon)))

