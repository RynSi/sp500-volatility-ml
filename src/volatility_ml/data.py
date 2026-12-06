"""Public-source inputs, NYSE sessions, causal features and future Y20 labels."""
from hashlib import sha256
from pathlib import Path

import exchange_calendars as xc
import numpy as np
import pandas as pd

RAW = ("SP500.csv", "VIX_History.csv", "VIXCLS_crosscheck.csv")
H0 = ["log_rv5", "log_rv20", "log_rv60"]
H1 = H0 + ["downside20", "signed5"]
VIX = "log_vix_lag1"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_series(path, date, val, date_format):
    frame = pd.read_csv(path, usecols=[date, val], na_values=["."])
    dates = pd.to_datetime(frame[date], format=date_format, errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError(f"Unordered, missing or duplicate date in {path.name}")
    series = pd.Series(pd.to_numeric(frame[val], errors="raise").to_numpy(), index=dates, name=val)
    known = series.dropna()
    if not (np.isfinite(known) & (known > 0)).all():
        raise ValueError(f"Invalid index values in {path.name}")
    return series


def load(raw, end):
    raw = Path(raw)
    spx = read_series(raw / RAW[0], "observation_date", "SP500", "%Y-%m-%d").loc[:end]
    vix = read_series(raw / RAW[1], "DATE", "CLOSE", "%m/%d/%Y").loc[:end]
    cross = read_series(raw / RAW[2], "observation_date", "VIXCLS", "%Y-%m-%d").loc[:end]
    nyse = xc.get_calendar("XNYS", start=spx.index.min().strftime("%Y-%m-%d"), end=end)
    sessions = nyse.sessions_in_range(spx.index.min(), end)
    if spx.dropna().index.difference(sessions).size or spx.reindex(sessions).isna().any():
        raise ValueError("SPX disagrees with XNYS sessions. Inspect dates before computing returns.")
    vix, cross = vix.reindex(sessions), cross.reindex(sessions)
    overlap = vix.notna() & cross.notna()
    if not overlap.any() or not np.allclose(vix[overlap], cross[overlap], atol=0.005, rtol=0):
        raise ValueError("Cboe and FRED VIXCLS failed close reconciliation")
    prices = pd.DataFrame({"spx": spx.reindex(sessions), "vix": vix})
    audit = {
        "start": sessions[0].date().isoformat(),
        "end": sessions[-1].date().isoformat(),
        "sessions": len(sessions),
        "spx_missing": int(prices.spx.isna().sum()),
        "vix_missing": int(vix.isna().sum()),
        "vix_crosscheck_pairs": int(overlap.sum()),
        "vix_crosscheck_max_abs": float((vix[overlap] - cross[overlap]).abs().max()),
        "sha256": {name: digest(raw / name) for name in RAW},
    }
    return prices, audit


def make_panel(prices, cfg):
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing:
        raise ValueError("Panel requires ordered unique sessions")
    if prices.spx.isna().any():
        raise ValueError("Missing SPX at a known exchange session")
    result, squares = price_memory(prices, cfg["ewma_decay"])
    result["vix_variance"] = vix_variance(prices.vix, cfg["vix_lag"])
    result[VIX] = np.log(result.vix_variance)
    result["label_end"], result["y"] = future_target(squares, cfg["horizon"])
    result["common"] = (
        np.isfinite(result[H1 + [VIX, "ewma", "y"]]).all(axis=1)
        & result.ewma.gt(0) & result.y.gt(0)
    )
    return result


def price_memory(prices, ewma_decay):
    """Build price-only variables known at the close of each origin."""
    result = prices.copy()
    result["r"] = np.log(prices.spx).diff()
    squares = result.r.pow(2)
    result["ewma"] = squares.ewm(alpha=1 - ewma_decay, adjust=False).mean()
    for window in (5, 20, 60):
        mean_square = squares.rolling(window).mean()
        result[f"log_rv{window}"] = np.log(mean_square.where(mean_square > 0))
    negative_square = squares.where(result.r < 0, 0).where(result.r.notna())
    total20 = squares.rolling(20).sum()
    result["downside20"] = negative_square.rolling(20).sum() / total20.where(total20 > 0)
    weights = np.exp2(-np.arange(59, -1, -1) / 5)
    weights /= weights.sum()
    signed = result.r.rolling(60).apply(lambda values: np.dot(values, weights), raw=True)
    result["signed5"] = signed / np.sqrt(result.ewma.where(result.ewma > 0))
    return result, squares


def vix_variance(vix_close, lag):
    """Convert the previous VIX close in annualized points to daily variance."""
    return (vix_close.shift(lag) / 100).pow(2) / 252


def future_target(squared_returns, horizon):
    """Match the next horizon squares to their origin and record maturity."""
    calendar = squared_returns.index
    label_end = pd.Series(calendar, index=calendar).shift(-horizon)
    target_future_variance = squared_returns.rolling(horizon).mean().shift(-horizon)
    return label_end, target_future_variance


def annual_folds(panel, start, end, horizon, spacing=20):
    """Fixed calendar grid. Train only on labels ending strictly before annual cut."""
    calendar = panel.index
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    calendar_segment = calendar[(calendar >= start) & (calendar <= end)]
    origins = calendar_segment[::spacing]
    selected = panel.index.isin(origins) & panel.common & panel.label_end.le(end)
    for year in sorted(set(calendar_segment.year)):
        cutoff = calendar[calendar.year == year][0]
        training = panel.loc[panel.common & panel.label_end.lt(cutoff)]
        evaluation = panel.loc[selected & (calendar.year == year)]
        if len(evaluation):
            if training.empty:
                raise ValueError(f"Empty training fold for {year}")
            yield int(year), cutoff, training, evaluation
