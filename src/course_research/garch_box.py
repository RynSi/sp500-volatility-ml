"""Fit the same GARCH likelihood in box coordinates on the Cboe capture."""
import numpy as np
from scipy import optimize, signal

from volatility_ml.garch import (
    GarchFit, MIN_TRAINING_OBSERVATIONS, PERSISTENCE_MAXIMUM, RETURN_SCALE,
    _as_finite_returns, _initial_variance, _scaled_negative_log_likelihood,
)


def _parameters(coordinates):
    log_omega, persistence, shock_fraction = coordinates
    alpha = persistence * shock_fraction
    return np.exp(log_omega), alpha, persistence - alpha


def loss_gradient(coordinates, squares, initial):
    """Mean Gaussian loss and gradient, holding the initial variance fixed."""
    omega, alpha, beta = _parameters(coordinates)
    recurrence = [1.0, -beta]
    h = signal.lfilter([1.0], recurrence, np.r_[initial, omega + alpha * squares[:-1]])
    inputs = np.vstack((
        np.r_[0.0, np.full(len(h) - 1, omega)],
        np.r_[0.0, coordinates[2] * squares[:-1] + (1.0 - coordinates[2]) * h[:-1]],
        np.r_[0.0, coordinates[1] * (squares[:-1] - h[:-1])],
    ))
    derivatives = signal.lfilter([1.0], recurrence, inputs, axis=-1)
    ratio = squares / h
    gradient = 0.5 * (derivatives @ ((1.0 - ratio) / h)) / len(h)
    return float(0.5 * np.mean(np.log(h) + ratio)), gradient


def fit_cboe_garch(returns):
    """Keep the original model and starts, with analytic box-constrained optimization."""
    scaled = _as_finite_returns(returns, minimum=MIN_TRAINING_OBSERVATIONS) * RETURN_SCALE
    initial = _initial_variance(scaled)
    squares = scaled ** 2
    low = np.array([np.log(1e-12), 0.0, 0.0])
    high = np.array([np.log(max(100.0, 1_000.0 * squares.mean())), PERSISTENCE_MAXIMUM, 1.0])
    bounds = list(zip(low, high))
    successful, attempts = [], []
    for alpha, beta in ((0.05, 0.90), (0.10, 0.80), (0.05, 0.94)):
        persistence = alpha + beta
        start = [np.log(max(1e-10, initial * (1.0 - persistence))), persistence, alpha / persistence]
        result = optimize.minimize(
            loss_gradient, start, args=(squares, initial), jac=True, method="L-BFGS-B",
            bounds=bounds, options={"maxiter": 2_000, "ftol": 1e-14, "gtol": 1e-8},
        )
        value, gradient = loss_gradient(result.x, squares, initial)
        residual = float(np.linalg.norm(result.x - np.clip(result.x - gradient, low, high), ord=np.inf))
        original = _scaled_negative_log_likelihood(_parameters(result.x), scaled, initial)
        feasible = (result.success and np.isfinite(original) and residual <= 1e-6
                    and np.isclose(value, original / len(scaled), rtol=1e-11, atol=1e-12))
        attempts.append({
            "succès_solveur": bool(result.success), "admis": bool(feasible), "message": str(result.message),
            "gradient_projete_max": residual, "objectif_moyen": value,
            "iterations": int(result.nit), "evaluations_couplees": int(result.nfev),
        })
        if feasible:
            successful.append((original, result.x, str(result.message)))
    if not successful:
        raise RuntimeError(f"GARCH Cboe : aucune des trois calibrations admissible. {attempts!r}")
    best, coordinates, message = min(successful, key=lambda candidate: candidate[0])
    omega, alpha, beta = _parameters(coordinates)
    fit = GarchFit(
        float(omega / RETURN_SCALE**2), float(alpha), float(beta), initial / RETURN_SCALE**2,
        best, len(scaled), True, message,
    )
    return fit, attempts
