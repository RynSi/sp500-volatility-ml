"""Kernel copied from the executed H13 snapshot. Source SHA256: b7c677d565d2c89f295d5ee00d8c9faeb4fce0e8ff7f9f1870e9d25b019c3416."""
import numpy as np

K = 252
class GateError(ValueError):
    """Invalid kernel input."""

def weighted_memories(raw_returns: object, half_life: int, *, window: int = K) -> tuple[np.ndarray, np.ndarray]:
    """Recency weights on RAW union sessions; strict warmup and NaN propagation."""
    if half_life <= 0 or window <= 0:
        raise GateError("Positive half-life and memory length required")
    r = np.asarray(raw_returns, dtype=float)
    if r.ndim != 1 or np.isinf(r).any():
        raise GateError("Raw memories require a one-dimensional finite-or-NaN series")
    if not len(r):
        return r.copy(), r.copy()
    a = 2 ** (-1 / half_life)
    weights = a ** np.arange(window, dtype=float)
    weights /= weights.sum()
    first = np.convolve(r, weights, mode="full")[:len(r)]
    second = np.convolve(r ** 2, weights, mode="full")[:len(r)]
    first[:window - 1], second[:window - 1] = np.nan, np.nan
    return first, second
