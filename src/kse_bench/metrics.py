"""Point forecast metrics and the Diebold-Mariano test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def summary(actual: pd.Series, forecast: pd.Series, naive: pd.Series) -> dict[str, float]:
    error = forecast - actual
    return {
        "MAE": error.abs().mean(),
        "MAPE": 100 * (error.abs() / actual).mean(),
        "RMSE": float(np.sqrt((error**2).mean())),
        "bias": error.mean(),
        "rMAE": error.abs().mean() / (naive - actual).abs().mean(),
    }


def daily_mae(actual: pd.Series, forecast: pd.Series, day: pd.Series) -> pd.Series:
    return (forecast - actual).abs().groupby(day).mean()


def diebold_mariano(loss_a: pd.Series, loss_b: pd.Series, lags: int = 7) -> tuple[float, float]:
    """Two-sided test on paired daily losses. A negative statistic means A is more accurate."""
    diff = (loss_a - loss_b).dropna().to_numpy()
    n = len(diff)
    centred = diff - diff.mean()
    variance = centred @ centred / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        variance += 2 * weight * (centred[lag:] @ centred[:-lag]) / n
    statistic = diff.mean() / np.sqrt(variance / n)
    return float(statistic), float(2 * stats.t.sf(abs(statistic), df=n - 1))
