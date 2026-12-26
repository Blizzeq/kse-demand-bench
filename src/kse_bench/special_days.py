"""How much demand drops on special days, measured on Polish demand from 2015 to 2019.

The PSE series starts in June 2024, so the first Easter and the first May weekend a model meets
are the ones it has to forecast. Five older years show what such days usually look like. Only the
ratio to an ordinary day of the same kind is taken from them, never a level.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import holidays
import numpy as np
import pandas as pd
from dateutil.easter import easter

from .calendar import calendar_table
from .config import RAW_DIR
from .dataset import to_day_hour

HISTORY_YEARS = range(2015, 2020)
COMPARABLE_DAYS = 4


class HolidayHistory(NamedTuple):
    """`factors`: ratio to an ordinary day, by kind of special day and hour. Public holidays are
    compared with Sundays. `levels`: mean demand of an ordinary Monday, Tuesday and so on."""

    factors: pd.DataFrame
    levels: pd.Series


NO_HISTORY = HolidayHistory(
    pd.DataFrame(index=pd.Index([], dtype=str), columns=range(24), dtype=float),
    pd.Series(1.0, index=range(7)),
)


def day_keys(days: pd.DatetimeIndex) -> pd.Series:
    """A name for every special day, empty for ordinary ones.

    A holiday that falls on a Sunday gives nobody a day off, so the days around it are ordinary.
    """
    cal = calendar_table(days)
    keys = {}
    for day in days:
        row = cal.loc[day]
        month_day = f"{day:%m%d}"
        after_easter = (day - pd.Timestamp(easter(day.year))).days
        off = "off" if row.is_holiday or row.dow == 6 else "sat" if row.dow == 5 else "work"
        if -2 <= after_easter <= 2:
            key = f"easter{after_easter:+d}"
        elif after_easter == 49:
            key = "pentecost"
        elif 60 <= after_easter <= 62:
            key = f"corpus{after_easter - 60:+d}"
        elif month_day >= "1222" or month_day <= "0105" or month_day == "0502":
            key = f"{month_day}-{off}"
        elif row.is_holiday:
            key = f"holiday-{month_day}"
        elif row.is_bridge:
            key = "bridge"
        elif row.dow < 5 and _day_off(day, 1):
            key = "eve"
        elif row.dow < 5 and _day_off(day, -1):
            key = "after"
        elif row.dow == 5 and any(_day_off(day, shift) for shift in (-2, -1, 2)):
            key = "long-weekend-sat"
        else:
            key = ""
        keys[day] = key
    return pd.Series(keys)


def _day_off(day: pd.Timestamp, shift: int) -> bool:
    """Is the day `shift` days away a public holiday other than a Sunday?"""
    other = day + pd.Timedelta(days=shift)
    return other.dayofweek < 6 and other.date() in holidays.country_holidays("PL", years=other.year)


def learn_history(load: pd.Series) -> HolidayHistory:
    """Mean ratio to the four ordinary days of the same kind before it."""
    table = to_day_hour(load)
    days = pd.DatetimeIndex(table.index)
    keys = day_keys(days)
    cal = calendar_table(days)
    label = pd.Series(np.where(cal.is_holiday == 1, 6, cal.dow), index=days)
    clean = (keys == "") & table.notna().all(axis=1)
    in_history = np.isin(days.year, list(HISTORY_YEARS))

    ratios: dict[str, list[pd.Series]] = {}

    def compare(day: pd.Timestamp, key: str, kind: int) -> None:
        usual = table[clean & (label == kind) & (days < day)].tail(COMPARABLE_DAYS)
        if len(usual) == COMPARABLE_DAYS:  # not yet the case in the first weeks of 2015
            ratios.setdefault(key, []).append(pd.Series(table.loc[day] / usual.mean()))

    for day in days[(keys != "").to_numpy() & in_history]:
        compare(day, keys[day], int(label[day]))
        if keys[day] == "1224-work":
            # A public holiday since 2025, so the same days are also compared with Sundays.
            compare(day, "1224-off", 6)
    factors = pd.DataFrame({k: pd.concat(r, axis=1).mean(axis=1) for k, r in ratios.items()}).T
    ordinary = table[clean.to_numpy() & in_history].mean(axis=1)
    return HolidayHistory(
        factors, ordinary.groupby(pd.DatetimeIndex(ordinary.index).dayofweek).mean()
    )


def load_history(raw_dir: Path = RAW_DIR) -> HolidayHistory:
    raw = pd.read_parquet(raw_dir / "opsd_poland_load.parquet").set_index("utc_timestamp").load
    # 2020 is left out because of the lockdowns, apart from January.
    return learn_history(raw.asfreq("h")[:"2020-01-31"])


def day_factors(days: pd.DatetimeIndex, history: HolidayHistory) -> pd.DataFrame:
    """Hourly factor for each day, 1.0 on ordinary days.

    A date around New Year may never have fallen on the same kind of weekday in 2015-2019. It then
    gets the mean of the same date on other weekdays.
    """
    keys = day_keys(days)
    factors = history.factors
    table = factors.reindex(keys.to_numpy())
    dated = factors[factors.index.str.fullmatch(r"\d{4}-\w+")]
    same_date = dated.groupby(dated.index.str[:4]).mean().reindex(keys.str[:4].to_numpy())
    table.index = same_date.index = days
    return table.fillna(same_date).fillna(1.0)


def drop_against_weekday(days: pd.DatetimeIndex, history: HolidayHistory) -> pd.Series:
    """Whole-day ratio to an ordinary day with the same weekday, also for public holidays."""
    sunday_like = calendar_table(days).is_holiday == 1
    levels = history.levels.reindex(days.dayofweek).to_numpy()
    scale = np.where(sunday_like, history.levels[6] / levels, 1.0)
    return day_factors(days, history).mean(axis=1) * scale
