"""Walk-forward backtest: expanding window, refit on the first day of each month."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from joblib import Parallel, delayed

from .config import DATA_START, SELECTION_START, TEST_START, VALIDATION_END, VALIDATION_START
from .dataset import blend_weather, load_demand, load_weather
from .features import GROUPS, build_features, feature_names
from .metrics import summary
from .models import make_model

# The 28-day lag needs four weeks of history, so training starts after them.
TRAIN_START = pd.Timestamp(DATA_START) + pd.Timedelta(days=28)


@dataclass(frozen=True)
class Setup:
    """Everything that defines one entry in the comparison."""

    model: str
    features: tuple[str, ...]
    params: dict[str, Any] = field(default_factory=dict)
    # Column subtracted from demand before fitting and added back to the forecast.
    anchor: str | None = None
    # Days after which a training row counts half. None means equal weights.
    half_life: float | None = None


def check_period(end: str, frozen: bool = False) -> None:
    """The 2026 test year stays closed until the configuration is frozen."""
    if not frozen and pd.Timestamp(end) >= pd.Timestamp(TEST_START):
        raise PermissionError(f"{end} is in the hold-out year, pass frozen=True to score it")


def load_table(
    end: str = VALIDATION_END,
    frozen: bool = False,
    weather_age: int = 2,
    weather: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Features, actual demand and the PSE forecast for every hour up to `end`."""
    check_period(end, frozen)
    stop = pd.Timestamp(end).tz_localize("Europe/Warsaw") + pd.Timedelta(days=1)
    demand = load_demand()
    demand = demand[demand.index < stop]
    days = pd.date_range(DATA_START, end, freq="D")
    blended = blend_weather(weather or load_weather())
    table = build_features(demand, blended, days, weather_age=weather_age)
    return table.join(demand[["load", "pse"]].rename(columns={"load": "actual"}))


def fit_window(table: pd.DataFrame, first_day: pd.Timestamp) -> pd.DataFrame:
    """Rows with a known target when the forecast for `first_day` is issued."""
    last_full_day = first_day - pd.Timedelta(days=2)
    return table[(table.day >= TRAIN_START) & (table.day <= last_full_day)]


def _one_month(table: pd.DataFrame, setup: Setup, month: pd.Period) -> pd.Series:
    first_day = month.start_time
    train = fit_window(table, first_day).dropna(subset=["actual"])
    score = table[table.day.dt.to_period("M") == month]
    columns = list(setup.features)
    offset = train[setup.anchor].fillna(train.lag7).to_numpy() if setup.anchor else 0.0
    weight = None
    if setup.half_life:
        weight = 0.5 ** ((first_day - train.day).dt.days.to_numpy() / setup.half_life)
    model = make_model(setup.model, **setup.params)
    model.fit(train[columns], train.actual.to_numpy() - offset, weight)
    forecast = model.predict(score[columns])
    if setup.anchor:
        forecast = forecast + score[setup.anchor].fillna(score.lag7).to_numpy()
    return pd.Series(forecast, index=score.index)


def walk_forward(
    table: pd.DataFrame,
    setup: Setup,
    start: str = VALIDATION_START,
    end: str = VALIDATION_END,
    frozen: bool = False,
    jobs: int = 12,
) -> pd.Series:
    check_period(end, frozen)
    months = pd.period_range(start, end, freq="M")
    table = table[table.day <= pd.Timestamp(end)]
    parts = Parallel(n_jobs=jobs)(delayed(_one_month)(table, setup, m) for m in months)
    return pd.concat(parts).loc[lambda s: s.index.isin(table.index)]


def scoreboard(table: pd.DataFrame, forecasts: dict[str, pd.Series]) -> pd.DataFrame:
    """Metrics for all forecasts on the hours they share, next to the naive and PSE forecasts."""
    index = next(iter(forecasts.values())).index
    known = table.loc[index]
    rows = {"naive (same hour last week)": known.lag7, "PSE": known.pse} | forecasts
    board = pd.DataFrame(
        {
            name: summary(known.actual, series.loc[index], known.lag7)
            for name, series in rows.items()
        }
    ).T
    # In January the models have seen only half a year and no winter, so it is also left out once.
    later = known[known.day >= SELECTION_START]
    board["MAE Feb-Dec"] = [
        (series.loc[later.index] - later.actual).abs().mean() for series in rows.values()
    ]
    return board


WEATHER_GROUPS = ("weather", "inertia", "weather_change", "solar", "vs_typical_weather")
NO_WEATHER = tuple(feature_names(*[g for g in GROUPS if g not in WEATHER_GROUPS]))
ALL_FEATURES = tuple(feature_names())
