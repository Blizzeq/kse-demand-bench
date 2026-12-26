import numpy as np
import pandas as pd

from kse_bench.features import build_features
from kse_bench.special_days import day_factors, day_keys, history_factors


def test_special_days_get_the_right_name():
    days = pd.DatetimeIndex(
        ["2025-04-19", "2025-04-21", "2025-05-02", "2025-06-20", "2025-11-10", "2025-12-24"]
    )
    names = ["easter-1", "easter+1", "0502-work", "corpus+1", "bridge", "1224-off"]
    assert day_keys(days).tolist() == names
    assert day_keys(pd.DatetimeIndex(["2024-12-24"])).tolist() == ["1224-work"]
    assert day_keys(pd.DatetimeIndex(["2025-03-12", "2025-10-04"])).tolist() == ["", ""]


def flat_history() -> pd.Series:
    index = pd.date_range("2014-12-31 23:00", "2020-01-31 22:00", freq="h", tz="UTC")
    return pd.Series(20000.0, index=index)


def test_factor_recovers_a_known_drop():
    load = flat_history()
    local = load.index.tz_convert("Europe/Warsaw")
    easter_saturdays = ["2015-04-04", "2016-03-26", "2017-04-15", "2018-03-31", "2019-04-20"]
    load[np.isin(local.strftime("%Y-%m-%d"), easter_saturdays)] *= 0.9
    factors = history_factors(load)
    assert np.allclose(factors.loc["easter-1"], 0.9)
    assert np.allclose(factors.drop("easter-1"), 1.0)


def test_ordinary_and_unknown_days_keep_factor_one():
    factors = pd.DataFrame(0.8, index=["easter-1"], columns=range(24))
    table = day_factors(pd.DatetimeIndex(["2025-04-19", "2025-04-20", "2025-03-12"]), factors)
    assert table.mean(axis=1).round(6).tolist() == [0.8, 1.0, 1.0]


def test_new_year_date_on_a_new_weekday_uses_the_same_date():
    factors = pd.DataFrame([[0.8] * 24, [0.9] * 24], index=["1227-work", "1227-off"])
    table = day_factors(pd.DatetimeIndex(["2025-12-27", "2025-12-28"]), factors)
    assert table.mean(axis=1).round(6).tolist() == [0.85, 1.0]


def test_features_use_the_factor_of_the_day_and_of_the_lags(demand, weather):
    factors = pd.DataFrame(0.8, index=["easter-1"], columns=range(24))
    days = pd.DatetimeIndex(["2025-04-19", "2025-04-20", "2025-04-21", "2025-04-26"])
    table = build_features(demand, weather, days, special=factors).groupby("day").first()
    assert table.special_factor.tolist() == [0.8, 1, 1, 1]
    assert table.special_d1.round(6).tolist() == [1, 0.8, 1, 1]
    assert table.special_d2.round(6).tolist() == [1, 1, 0.8, 1]
    assert table.special_d7.round(6).tolist() == [1, 1, 1, 0.8]
