"""Feature table for day-ahead forecasts issued on D-1 at 09:00 Warsaw time.

Every column uses only information available at that moment. `tests/test_no_leakage.py` proves it
by corrupting everything after the issue time and checking that no feature moves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import calendar_table, solar_elevation
from .config import LAST_KNOWN_HOUR, LOCAL_TZ
from .dataset import add_local_clock, to_day_hour
from .special_days import day_factors

LAGS = (2, 3, 4, 5, 6, 7, 8, 14, 21, 28)
PV_WINDOW = 14
LEVEL_DAYS = 5

GROUPS: dict[str, tuple[str, ...]] = {
    "calendar": ("hour", "dow", "day_type", "is_off"),
    "season": ("month", "doy_sin", "doy_cos", "trend"),
    "lags": tuple(f"lag{k}" for k in LAGS) + ("mean_d2", "max_d2", "min_d2", "mean_week"),
    "holidays": (
        "is_holiday", "prev_off", "next_off", "is_bridge", "holiday_gap", "xmas_break",
        "summer_break",
    ),
    "typical": ("typical", "typical_level", "lag_same_type"),
    "morning": ("lag_recent", "morning_level", "morning_vs_week", "morning_vs_d2"),
    "weather": (
        "temp", "radiation", "cloud", "wind", "humidity", "precipitation", "heating", "cooling",
    ),
    "inertia": ("temp_24h", "temp_72h", "temp_168h", "temp_day", "radiation_day"),
    "weather_change": (
        "temp_vs_d2", "temp_vs_week", "radiation_vs_d2", "radiation_vs_week", "temp_day_vs_week",
    ),
    "solar": ("sun_height", "pv_yield", "pv_expected", "pv_vs_d2", "pv_vs_week"),
    # The groups below came out of the error analysis of the first 2025 backtest.
    "special_days": ("off_d2", "off_d7", "off_days_week", "half_working"),
    "level": ("morning_vs_typical", "level_ratio", "expected"),
    "vs_typical_weather": ("temp_vs_typical", "radiation_vs_typical", "pv_vs_typical"),
    "holiday_history": (
        "special_factor", "special_effect", "special_d1", "special_d2", "special_d7",
    ),
}  # fmt: skip


def feature_names(*groups: str) -> list[str]:
    return [name for group in (groups or tuple(GROUPS)) for name in GROUPS[group]]


class AsOfWeather:
    """Weather as it was known at the issue time, for windows ending inside day D."""

    def __init__(self, weather: pd.DataFrame, rows: pd.DatetimeIndex, age: int = 2) -> None:
        self.age = age
        self.weather = weather.interpolate(limit=6)
        index = self.weather.index
        self.pos = index.get_indexer(rows)
        local = rows.tz_convert(LOCAL_TZ)
        day = local.normalize()
        previous = (day.tz_localize(None) - pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
        self.day_start = index.get_indexer(day.tz_convert("UTC"))
        self.prev_start = index.get_indexer(previous.tz_convert("UTC"))
        if min(self.pos.min(), self.day_start.min(), self.prev_start.min()) < 0:
            raise ValueError("weather does not cover all requested rows")

    def _column(self, var: str, age: int) -> np.ndarray:
        return self.weather[f"{var}_v{age}"].to_numpy()

    def now(self, var: str) -> np.ndarray:
        return self._column(var, self.age)[self.pos]

    def rolling(self, var: str, hours: int) -> np.ndarray:
        def total(age: int, first: np.ndarray, stop: np.ndarray) -> np.ndarray:
            cumulative = np.concatenate([[0.0], np.cumsum(self._column(var, age))])
            return np.where(stop > first, cumulative[stop] - cumulative[np.minimum(first, stop)], 0)

        stop = self.pos + 1
        first = stop - hours
        today = total(self.age, np.maximum(first, self.day_start), stop)
        yesterday = total(max(self.age - 1, 0), np.maximum(first, self.prev_start), self.day_start)
        earlier = total(0, first, self.prev_start)
        return (today + yesterday + earlier) / hours


def _reference_days(cal: pd.DataFrame) -> pd.DataFrame:
    """Per day, a weekday label where holidays behave like Sundays, and a 'clean day' flag."""
    out = pd.DataFrame(index=cal.index)
    out["label"] = np.where(cal.is_holiday == 1, 6, cal.dow)
    out["clean"] = (cal.is_holiday == 0) & (cal.is_bridge == 0) & (cal.xmas_break == 0)
    return out


def build_features(
    demand: pd.DataFrame,
    weather: pd.DataFrame,
    days: pd.DatetimeIndex,
    weather_age: int = 2,
    special: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Features for every hour of the given local days, indexed by UTC hour start.

    `demand` needs `load` and `pv`, with NaN wherever the value is not known yet.
    `weather_age=2` is the honest setting. 1 and 0 exist only to measure what leakage would buy.
    `special` holds the 2015-2019 holiday factors. Without it every day counts as ordinary.
    """
    start = days.min().tz_localize(LOCAL_TZ).tz_convert("UTC")
    stop = (days.max() + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ).tz_convert("UTC")
    rows = pd.date_range(start, stop, freq="h", inclusive="left")
    clock = add_local_clock(rows)
    clock = clock[clock.day.isin(days)]
    rows = clock.index
    day, hour = pd.DatetimeIndex(clock.day), clock.hour.to_numpy()

    def at(table: pd.DataFrame, shift: int) -> np.ndarray:
        """Value on the same local hour, `shift` days earlier."""
        source = table.reindex(day - pd.Timedelta(days=shift)).to_numpy()
        return source[np.arange(len(day)), hour]

    def daily(series: pd.Series, shift: int) -> np.ndarray:
        return series.reindex(day - pd.Timedelta(days=shift)).to_numpy()

    out = pd.DataFrame(index=rows)
    calendar_days = pd.date_range(days.min() - pd.Timedelta(days=70), days.max(), freq="D")
    cal = calendar_table(calendar_days)
    for name in cal.columns:
        out[name] = cal[name].reindex(day).to_numpy()
    out["hour"] = hour
    out["month"] = day.month
    out["trend"] = (day - pd.Timestamp("2024-06-14")).days

    # Demand history.
    load = to_day_hour(demand["load"])
    for lag in LAGS:
        out[f"lag{lag}"] = at(load, lag)
    full_day = load.mean(axis=1, skipna=False)
    out["mean_d2"] = daily(full_day, 2)
    out["max_d2"] = daily(load.max(axis=1, skipna=False), 2)
    out["min_d2"] = daily(load.min(axis=1, skipna=False), 2)
    out["mean_week"] = daily(full_day.rolling(7, min_periods=5).mean(), 2)

    # The part of D-1 that is already known at 09:00.
    early = list(range(LAST_KNOWN_HOUR + 1))
    morning = load[early].mean(axis=1, skipna=False)
    out["lag_recent"] = np.where(hour <= LAST_KNOWN_HOUR, at(load, 1), at(load, 2))
    out["morning_level"] = daily(morning, 1)
    out["morning_vs_week"] = daily(morning, 1) - daily(morning, 8)
    out["morning_vs_d2"] = daily(morning, 1) - daily(morning, 2)

    # A typical profile, the mean of the last four comparable days that were not special.
    ref = _reference_days(cal)
    known = load.reindex(calendar_days)
    complete = known.notna().all(axis=1) & ref.clean
    history = pd.date_range(days.min() - pd.Timedelta(days=LEVEL_DAYS + 1), days.max(), freq="D")
    comparable: dict[pd.Timestamp, pd.DatetimeIndex] = {}
    same_type = {}
    for d in history:
        past = ref.index <= d - pd.Timedelta(days=2)
        matching = past & complete & (ref.label == ref.label.loc[d])
        comparable[d] = known.index[matching][-4:]
        same_type[d] = known[past & complete & (cal.day_type == cal.day_type.loc[d])].tail(1).mean()

    def over_comparable(table: pd.DataFrame) -> pd.DataFrame:
        means = {d: table.reindex(used).mean() for d, used in comparable.items()}
        return pd.DataFrame(means).T

    typical = over_comparable(load)
    out["typical"] = at(typical, 0)
    out["typical_level"] = daily(typical.mean(axis=1), 0)
    out["lag_same_type"] = at(pd.DataFrame(same_type).T, 0)

    # Holidays also distort the days the lags come from.
    off = cal.is_off.astype(float)
    out["off_d2"] = daily(off, 2)
    out["off_d7"] = daily(off, 7)
    out["off_days_week"] = daily(off.rolling(7).sum(), 2)
    # Weekdays when many people take leave: bridges and the Christmas break.
    out["half_working"] = ((out.is_off == 0) & ((out.is_bridge == 1) | (out.xmas_break == 1))) * 1

    # How far demand has recently been from what the typical profile says for those days.
    ratio = (full_day / typical.mean(axis=1)).where(ref.clean)
    out["morning_vs_typical"] = daily(morning / typical[early].mean(axis=1), 1)
    out["level_ratio"] = daily(ratio.rolling(LEVEL_DAYS, min_periods=1).mean(), 2).copy()
    out["level_ratio"] = out.level_ratio.fillna(1.0)
    out["expected"] = out.typical * out.level_ratio

    # How much demand dropped on days like this one in 2015-2019, and on the days the lags use.
    if special is None:
        special = pd.DataFrame(index=pd.Index([], dtype=str), columns=range(24), dtype=float)
    around = pd.date_range(days.min() - pd.Timedelta(days=7), days.max(), freq="D")
    factors = day_factors(around, special)
    out["special_factor"] = at(factors, 0)
    out["special_effect"] = (out.special_factor - 1) * out.typical
    for lag in (1, 2, 7):
        out[f"special_d{lag}"] = daily(factors.mean(axis=1), lag)

    # Weather for day D, always the vintage available at the issue time.
    asof = AsOfWeather(weather, rows, age=weather_age)
    out["temp"] = asof.now("temperature_2m")
    out["radiation"] = asof.now("shortwave_radiation")
    out["cloud"] = asof.now("cloud_cover")
    out["wind"] = asof.now("wind_speed_10m")
    out["humidity"] = asof.now("relative_humidity_2m")
    out["precipitation"] = asof.now("precipitation")
    out["heating"] = np.maximum(15 - out.temp, 0)
    out["cooling"] = np.maximum(out.temp - 20, 0)
    for window in (24, 72, 168):
        out[f"temp_{window}h"] = asof.rolling("temperature_2m", window)
    out["temp_day"] = out.temp.groupby(day).transform("mean")
    out["radiation_day"] = out.radiation.groupby(day).transform("mean")

    # How day D differs from the days the demand lags come from.
    temp_past = to_day_hour(weather["temperature_2m_v0"])
    rad_past = to_day_hour(weather["shortwave_radiation_v0"])
    out["temp_vs_d2"] = out.temp - at(temp_past, 2)
    out["temp_vs_week"] = out.temp - at(temp_past, 7)
    out["radiation_vs_d2"] = out.radiation - at(rad_past, 2)
    out["radiation_vs_week"] = out.radiation - at(rad_past, 7)
    out["temp_day_vs_week"] = out.temp_day - daily(temp_past.mean(axis=1).rolling(7).mean(), 2)

    out["temp_vs_typical"] = out.temp - at(over_comparable(temp_past), 0)
    out["radiation_vs_typical"] = out.radiation - at(over_comparable(rad_past), 0)

    # MW of solar output the national fleet delivers per W/m2, learned from D-16 to D-3.
    out["sun_height"] = solar_elevation(rows)
    pv = to_day_hour(demand["pv"])
    pv_sum = pv.sum(axis=1, min_count=20).rolling(PV_WINDOW, min_periods=7).mean()
    rad_sum = rad_past.sum(axis=1, min_count=20).rolling(PV_WINDOW, min_periods=7).mean()
    out["pv_yield"] = daily(pv_sum / rad_sum, 3)
    out["pv_expected"] = out.radiation * out.pv_yield
    out["pv_vs_d2"] = out.radiation_vs_d2 * out.pv_yield
    out["pv_vs_week"] = out.radiation_vs_week * out.pv_yield
    out["pv_vs_typical"] = out.radiation_vs_typical * out.pv_yield

    out.insert(0, "day", day)
    return out
