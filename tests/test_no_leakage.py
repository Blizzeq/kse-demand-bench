"""Corrupt everything published after the issue time. No feature may change."""

import numpy as np
import pandas as pd
import pytest

from kse_bench.features import build_features, feature_names

TZ = "Europe/Warsaw"


# An ordinary day, both clock changes with the day after each, and a holiday.
@pytest.mark.parametrize("day", ["2025-03-12", "2025-03-30", "2025-03-31", "2025-05-01"])
def test_future_does_not_reach_features(demand, weather, day):
    day = pd.Timestamp(day)
    clean = build_features(demand, weather, pd.DatetimeIndex([day]))[feature_names()]

    def utc(offset_days: int, hour: int) -> pd.Timestamp:
        local = day + pd.Timedelta(days=offset_days, hours=hour)
        return local.tz_localize(TZ).tz_convert("UTC")

    broken_demand = demand.copy()
    broken_demand.loc[utc(-1, 8) :, ["load", "pse"]] = np.nan
    broken_demand.loc[utc(-2, 0) :, "pv"] = np.nan
    broken_weather = weather.copy()
    for column in weather.columns:
        age = int(column[-1])
        # A value for hour t with age k was issued around t - 24k. Break those issued after 09:00.
        issued = weather.index - pd.Timedelta(days=age)
        broken_weather.loc[issued > utc(-1, 9), column] = -999.0

    dirty = build_features(broken_demand, broken_weather, pd.DatetimeIndex([day]))[feature_names()]
    pd.testing.assert_frame_equal(clean, dirty)


def test_leaky_weather_is_detected(demand, weather):
    day = pd.DatetimeIndex([pd.Timestamp("2025-03-12")])
    honest = build_features(demand, weather, day, weather_age=2)
    leaky = build_features(demand, weather, day, weather_age=0)
    assert not np.allclose(honest.temp, leaky.temp)
