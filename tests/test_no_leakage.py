"""Corrupt everything published after the issue time. No feature may change.

The second half injects mistakes on purpose and checks that the same comparison catches them.
A leakage test that has never failed proves little.
"""

import numpy as np
import pandas as pd
import pytest

from kse_bench import features
from kse_bench.config import CITIES, WEATHER_VARS
from kse_bench.dataset import VINTAGES, national_weather
from kse_bench.foundation import make_task

TZ = "Europe/Warsaw"
# An ordinary day, both clock changes with the day after each, and a holiday.
DAYS = ["2025-03-12", "2025-03-30", "2025-03-31", "2025-05-01"]


def local_hour(day: pd.Timestamp, offset_days: int, hour: int) -> pd.Timestamp:
    local = day + pd.Timedelta(days=offset_days, hours=hour)
    return local.tz_localize(TZ).tz_convert("UTC")


def break_demand(demand: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    broken = demand.copy()
    broken.loc[local_hour(day, -1, 8) :, ["load", "pse"]] = np.nan
    broken.loc[local_hour(day, -2, 0) :, "pv"] = np.nan
    return broken


def break_weather(weather: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    broken = weather.copy()
    for column in weather.columns:
        # A value for hour t with age k was issued around t - 24k. Break those issued after 09:00.
        issued = weather.index - pd.Timedelta(days=int(column[-1]))
        broken.loc[issued > local_hour(day, -1, 9), column] = -999.0
    return broken


def moved_columns(demand, weather, day: str, **options) -> set[str]:
    """Names of features that change when the future is corrupted."""
    stamp = pd.Timestamp(day)
    days = pd.DatetimeIndex([stamp])
    clean = features.build_features(demand, weather, days, **options)
    dirty = features.build_features(
        break_demand(demand, stamp), break_weather(weather, stamp), days, **options
    )
    return {c for c in clean if not clean[c].equals(dirty[c])}


@pytest.mark.parametrize("day", DAYS)
def test_future_does_not_reach_features(demand, weather, day):
    assert moved_columns(demand, weather, day) == set()


@pytest.mark.parametrize("day", DAYS)
def test_injected_one_day_lag_is_caught(demand, weather, day, monkeypatch):
    monkeypatch.setattr(features, "LAGS", (1, *features.LAGS))
    assert moved_columns(demand, weather, day) == {"lag1"}


def test_injected_late_morning_hour_is_caught(demand, weather, monkeypatch):
    monkeypatch.setattr(features, "LAST_KNOWN_HOUR", features.LAST_KNOWN_HOUR + 1)
    moved = moved_columns(demand, weather, "2025-03-12")
    assert {"lag_recent", "morning_level"} <= moved


@pytest.mark.parametrize("age", [0, 1])
def test_injected_fresher_weather_is_caught(demand, weather, age):
    moved = moved_columns(demand, weather, "2025-03-12", weather_age=age)
    assert {"temp", "radiation", "temp_24h", "pv_expected"} <= moved


def test_future_does_not_leak_through_city_averages(demand):
    """Same check one step earlier, because averaging also shifts values by up to an hour."""
    index = pd.date_range("2024-12-10", "2025-04-02", freq="h")
    names = [f"{v}{s}" for v in WEATHER_VARS for s in VINTAGES.values()]
    rng = np.random.default_rng(2)
    day = pd.Timestamp("2025-03-12")
    clean, dirty = [], []
    for city in CITIES:
        raw = pd.DataFrame(rng.uniform(0, 20, (len(index), len(names))), columns=names)
        broken = raw.copy()
        for age, suffix in VINTAGES.items():
            late = index.tz_localize("UTC") - pd.Timedelta(days=age) > local_hour(day, -1, 9)
            broken.loc[late, [f"{v}{suffix}" for v in WEATHER_VARS]] = -999.0
        clean.append(raw.assign(time=index, city=city.name))
        dirty.append(broken.assign(time=index, city=city.name))
    days = pd.DatetimeIndex([day])
    tables = [
        features.build_features(demand, national_weather(pd.concat(parts)), days)
        for parts in (clean, dirty)
    ]
    pd.testing.assert_frame_equal(*tables)


def test_future_does_not_reach_the_foundation_model(demand, weather):
    day = pd.Timestamp("2025-03-12")
    clean, hours = make_task(demand.load, weather, day)
    dirty, _ = make_task(break_demand(demand, day).load, break_weather(weather, day), day)
    assert hours[-1] == local_hour(day, 0, 23)
    np.testing.assert_array_equal(clean["target"], dirty["target"])
    for side in ("past_covariates", "future_covariates"):
        for name, values in clean[side].items():
            np.testing.assert_array_equal(values, dirty[side][name])
