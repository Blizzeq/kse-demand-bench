import numpy as np
import pandas as pd

from kse_bench.features import build_features
from kse_bench.special_days import (
    HolidayHistory,
    day_factors,
    day_keys,
    drop_against_weekday,
    learn_history,
)

LEVELS = pd.Series([20.0, 20.0, 20.0, 20.0, 20.0, 18.0, 16.0])


def names(*days: str) -> list[str]:
    return day_keys(pd.DatetimeIndex(days)).tolist()


def test_special_days_get_the_right_name():
    assert names("2025-04-19", "2025-04-21") == ["easter-1", "easter+1"]
    assert names("2025-05-02", "2025-06-20") == ["0502-work", "corpus+1"]
    assert names("2025-11-10", "2025-11-11", "2025-11-12") == ["bridge", "holiday-1111", "after"]
    assert names("2025-08-14", "2025-08-16") == ["eve", "long-weekend-sat"]
    assert names("2024-12-24", "2025-12-24") == ["1224-work", "1224-off"]
    assert names("2025-03-12", "2025-10-04") == ["", ""]


def test_days_around_a_sunday_holiday_are_ordinary():
    assert names("2025-06-07", "2025-06-08", "2025-06-09") == ["", "pentecost", ""]
    assert names("2015-10-31", "2015-11-01", "2015-11-02") == ["", "holiday-1101", ""]


def flat_load() -> pd.Series:
    index = pd.date_range("2014-12-31 23:00", "2020-01-31 22:00", freq="h", tz="UTC")
    return pd.Series(20000.0, index=index)


def test_factor_recovers_a_known_drop():
    load = flat_load()
    local = load.index.tz_convert("Europe/Warsaw")
    easter_saturdays = ["2015-04-04", "2016-03-26", "2017-04-15", "2018-03-31", "2019-04-20"]
    load[np.isin(local.strftime("%Y-%m-%d"), easter_saturdays)] *= 0.9
    learned = learn_history(load)
    assert np.allclose(learned.factors.loc["easter-1"], 0.9)
    assert np.allclose(learned.factors.drop("easter-1"), 1.0)
    assert np.allclose(learned.levels, 20000)


def test_ordinary_and_unknown_days_keep_factor_one():
    days = pd.DatetimeIndex(["2025-04-19", "2025-04-20", "2025-03-12"])
    known = HolidayHistory(pd.DataFrame(0.8, index=["easter-1"], columns=range(24)), LEVELS)
    table = day_factors(days, known)
    assert table.mean(axis=1).round(6).tolist() == [0.8, 1.0, 1.0]


def test_new_year_date_on_a_new_weekday_uses_the_same_date():
    known = HolidayHistory(
        pd.DataFrame([[0.8] * 24, [0.9] * 24], index=["1227-work", "1227-off"]), LEVELS
    )
    table = day_factors(pd.DatetimeIndex(["2025-12-27", "2025-12-28"]), known)
    assert table.mean(axis=1).round(6).tolist() == [0.85, 1.0]


def test_weekday_holiday_is_a_large_drop_for_the_lags():
    known = HolidayHistory(pd.DataFrame([[1.0] * 24], index=["holiday-1111"]), LEVELS)
    days = pd.DatetimeIndex(["2025-11-11", "2025-11-13", "2025-11-16"])
    assert day_factors(days, known).mean(axis=1).tolist() == [1.0, 1.0, 1.0]
    # A Tuesday that looks like a Sunday is 20% below an ordinary Tuesday.
    assert drop_against_weekday(days, known).round(6).tolist() == [0.8, 1.0, 1.0]


def test_features_use_the_factor_of_the_day_and_of_the_lags(demand, weather):
    days = pd.DatetimeIndex(["2025-04-19", "2025-04-20", "2025-04-21", "2025-04-26"])
    known = HolidayHistory(pd.DataFrame(0.8, index=["easter-1"], columns=range(24)), LEVELS)
    table = build_features(demand, weather, days, holiday_history=known).groupby("day").first()
    assert table.special_factor.tolist() == [0.8, 1, 1, 1]
    assert table.special_d1.round(6).tolist() == [1, 0.8, 1, 1]
    assert table.special_d2.round(6).tolist() == [1, 1, 0.8, 1]
    assert table.special_d7.round(6).tolist() == [1, 1, 1, 0.8]
