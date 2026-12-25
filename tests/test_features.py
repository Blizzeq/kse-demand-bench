import numpy as np
import pandas as pd

from kse_bench.calendar import calendar_table, solar_elevation
from kse_bench.dataset import quarter_to_hourly
from kse_bench.features import build_features


def test_quarters_are_labelled_by_their_end():
    raw = pd.DataFrame(
        {
            "dtime_utc": pd.date_range("2025-01-01 00:15", periods=8, freq="15min").astype(str),
            "x": [1, 1, 1, 1, 2, 2, 2, 2],
        }
    )
    hourly = quarter_to_hourly(raw, ["x"])
    assert hourly.x.tolist() == [1.0, 2.0]
    assert hourly.index[0] == pd.Timestamp("2025-01-01 00:00", tz="UTC")


def test_incomplete_hour_is_missing():
    raw = pd.DataFrame(
        {"dtime_utc": pd.date_range("2025-01-01 00:15", periods=3, freq="15min"), "x": 1.0}
    )
    assert quarter_to_hourly(raw, ["x"]).x.isna().all()


def test_days_have_23_24_or_25_hours(demand, weather):
    days = pd.DatetimeIndex(["2025-03-29", "2025-03-30", "2025-03-31"])
    assert build_features(demand, weather, days).groupby("day").size().tolist() == [24, 23, 24]


def test_lags_point_at_the_same_local_hour(demand, weather):
    day = pd.Timestamp("2025-04-02")  # its 7-day lag sits on the other side of the clock change
    table = build_features(demand, weather, pd.DatetimeIndex([day]))
    noon = table[table.hour == 12]
    source = pd.Timestamp("2025-03-26 12:00", tz="Europe/Warsaw").tz_convert("UTC")
    assert noon.lag7.iloc[0] == demand.load[source]


def test_rolling_temperature_matches_a_plain_loop(demand, weather):
    day = pd.Timestamp("2025-03-12")
    table = build_features(demand, weather, pd.DatetimeIndex([day]))
    end = table.index[5]
    values = []
    for step in range(72):
        hour = end - pd.Timedelta(hours=step)
        back = (day - hour.tz_convert("Europe/Warsaw").tz_localize(None).normalize()).days
        values.append(weather.loc[hour, f"temperature_2m_v{max(2 - back, 0)}"])
    assert np.isclose(table.temp_72h.iloc[5], np.mean(values))


def test_polish_calendar():
    cal = calendar_table(pd.date_range("2025-04-28", "2025-05-05"))
    assert cal.loc["2025-05-01", "is_holiday"] == 1
    assert cal.loc["2025-05-02", "is_bridge"] == 1
    assert cal.loc["2025-05-02", "day_type"] == 0
    christmas_eve = calendar_table(pd.DatetimeIndex(["2024-12-24", "2025-12-24"]))
    assert christmas_eve.is_holiday.tolist() == [0, 1]  # a public holiday since 2025


def test_sun_is_highest_around_noon_in_june():
    index = pd.date_range("2025-06-21", periods=24, freq="h", tz="UTC")
    height = solar_elevation(index)
    assert height.argmax() in (10, 11)
    assert 58 < height.max() < 63
