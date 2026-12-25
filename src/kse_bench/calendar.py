"""Polish calendar effects."""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd


def calendar_table(days: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per local day."""
    years = range(days.min().year - 1, days.max().year + 2)
    names = holidays.country_holidays("PL", years=years, language="en_US")
    # The holidays package lists Sundays only on request, so these are named public holidays.
    is_holiday = pd.Series([d.date() in names for d in days], index=days)
    padded = pd.date_range(days.min() - pd.Timedelta(days=10), days.max() + pd.Timedelta(days=10))
    off = pd.Series([d.date() in names or d.dayofweek >= 5 for d in padded], index=padded)
    holiday_dates = np.array(sorted(np.datetime64(d) for d in names), dtype="datetime64[D]")
    gap = np.abs(days.to_numpy().astype("datetime64[D]")[:, None] - holiday_dates[None, :])

    out = pd.DataFrame(index=days)
    out["dow"] = days.dayofweek
    out["is_holiday"] = is_holiday.astype(int)
    out["is_off"] = off.reindex(days).astype(int)
    out["prev_off"] = off.shift(1).reindex(days).astype(int)
    out["next_off"] = off.shift(-1).reindex(days).astype(int)
    out["is_bridge"] = ((out.is_off == 0) & (out.prev_off == 1) & (out.next_off == 1)).astype(int)
    out["holiday_gap"] = np.minimum(gap.min(axis=1).astype(int), 7)
    month_day = days.month * 100 + days.day
    out["xmas_break"] = ((month_day >= 1222) | (month_day <= 106)).astype(int)
    out["summer_break"] = days.month.isin([7, 8]).astype(int)
    # 0 working day, 1 Saturday, 2 Sunday or public holiday.
    out["day_type"] = np.where(
        is_holiday.to_numpy() | (days.dayofweek == 6), 2, np.where(days.dayofweek == 5, 1, 0)
    )
    out["doy_sin"] = np.sin(2 * np.pi * days.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * days.dayofyear / 365.25)
    return out


def solar_elevation(index: pd.DatetimeIndex, lat: float = 52.0, lon: float = 19.4) -> np.ndarray:
    """Sun height in degrees at the middle of each hour, clipped at -12 (nautical dusk)."""
    mid = index.tz_convert("UTC") + pd.Timedelta(minutes=30)
    day = mid.dayofyear + (mid.hour + mid.minute / 60) / 24
    declination = np.radians(23.44) * np.sin(2 * np.pi * (day - 81) / 365.25)
    b = 2 * np.pi * (day - 81) / 364
    equation_of_time = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    solar_hour = mid.hour + mid.minute / 60 + lon / 15 + equation_of_time / 60
    hour_angle = np.radians(15 * (solar_hour - 12))
    phi = np.radians(lat)
    sine = np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.cos(
        hour_angle
    )
    return np.clip(np.degrees(np.arcsin(sine)), -12, None).to_numpy()
