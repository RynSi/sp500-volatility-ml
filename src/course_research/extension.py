"""Exploratory VIX-anchored ablation and equal-weight H4-style reference."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .h13_memory import weighted_memories

AMPLITUDES = ["a5", "a60"]
SIGNS = ["s5", "s60"]


def attach_h13(panel):
    enriched = panel.copy()
    past = enriched.r.to_numpy()
    base = np.maximum(enriched.ewma.to_numpy(), 1e-12)
    for half_life in (5, 60):
        mean, energy = weighted_memories(past, half_life)
        enriched[f"a{half_life}"] = np.log(np.maximum(energy, 1e-12) / base)
        enriched[f"s{half_life}"] = mean / np.sqrt(base)
    return enriched


def anchored_forecast(train, valid, columns):
    """Fit shape to log Y/VIX and calibrate its level on the same mature data."""
    y = train.y.to_numpy()
    offset = train.vix_variance.to_numpy()
    target = np.log(y / offset)
    if columns:
        # H13 used mean squared loss + one times the squared coefficient norm.
        regression = make_pipeline(StandardScaler(), Ridge(alpha=len(train))).fit(train[columns], target)
        train_shape = regression.predict(train[columns])
        valid_shape = regression.predict(valid[columns])
    else:
        train_shape = np.zeros(len(train))
        valid_shape = np.zeros(len(valid))
    # Mean exp(log(Y/VIX) - g) is also the QLIKE-minimizing scale of VIX exp(g).
    multiplier = float(np.exp(target - train_shape).mean())
    forecast = valid.vix_variance.to_numpy() * np.exp(valid_shape) * multiplier
    if not (np.isfinite(forecast) & (forecast > 0)).all():
        raise ValueError("Invalid VIX-anchored forecast")
    return forecast, multiplier


def h4_equal(ewma, ridge, garch):
    """Mean on the variance scale, with fixed weights one third."""
    block = np.stack([ewma, ridge, garch])
    if not (np.isfinite(block) & (block > 0)).all():
        raise ValueError("Every expert must be positive and finite")
    return block.mean(axis=0)
