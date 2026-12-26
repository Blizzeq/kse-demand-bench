"""Turn raw downloads into tidy hourly tables indexed by UTC hour start."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import CITIES, LOCAL_TZ, NWP_MODELS, RAW_DIR, WEATHER_VARS

VINTAGES = {0: "", 1: "_previous_day1", 2: "_previous_day2"}
# Demand follows people, solar output and wind follow area.
POPULATION_WEIGHTED = {"temperature_2m", "relative_humidity_2m", "precipitation"}
# Open-Meteo reports these as averages or sums over the preceding hour.
PRECEDING_HOUR = {"shortwave_radiation", "precipitation"}


def quarter_to_hourly(raw: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Average quarter-hours into hours. Hours with a missing quarter become NaN."""
    # `dtime_utc` marks the END of each quarter, so 22:15 belongs to the hour starting at 22:00.
    start = pd.to_datetime(raw["dtime_utc"]) - pd.Timedelta(minutes=15)
    frame = raw[columns].astype(float).assign(utc=start.dt.floor("h"))
    grouped = frame.groupby("utc")[columns]
    hourly = grouped.mean().where(grouped.count() == 4)
    return hourly.asfreq("h").tz_localize("UTC")


def load_demand(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    raw = pd.read_parquet(raw_dir / "pse_kse-load.parquet")
    raw = raw.drop_duplicates("dtime_utc", keep="last")
    hourly = quarter_to_hourly(raw, ["load_actual", "load_fcst"])
    hourly = hourly.rename(columns={"load_actual": "load", "load_fcst": "pse"})
    settled = pd.read_parquet(raw_dir / "pse_his-wlk-cal.parquet")
    settled = settled.drop_duplicates("dtime_utc", keep="last")
    return hourly.join(quarter_to_hourly(settled, ["pv"]))


def national_weather(raw: pd.DataFrame) -> pd.DataFrame:
    """Collapse 12 cities into one national series per variable and vintage."""
    raw = raw.assign(utc=pd.to_datetime(raw["time"]).dt.tz_localize("UTC"))
    population = pd.Series({c.name: c.weight for c in CITIES})
    out = {}
    for var in WEATHER_VARS:
        for age, suffix in VINTAGES.items():
            wide = raw.pivot(index="utc", columns="city", values=f"{var}{suffix}").astype(float)
            weights = population if var in POPULATION_WEIGHTED else population * 0 + 1.0
            weights = weights.reindex(wide.columns)
            series = (wide * weights).sum(axis=1, min_count=1) / (wide.notna() * weights).sum(
                axis=1
            )
            following = series.shift(-1)
            series = following if var in PRECEDING_HOUR else (series + following) / 2
            out[f"{var}_v{age}"] = series
    return pd.DataFrame(out)


def load_weather(raw_dir: Path = RAW_DIR) -> dict[str, pd.DataFrame]:
    return {
        nwp: national_weather(pd.read_parquet(raw_dir / f"weather_{nwp}.parquet"))
        for nwp in NWP_MODELS
    }


def blend_weather(models: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Equal-weight average over weather models, skipping gaps."""
    stacked = np.stack([frame.to_numpy() for frame in _aligned(models)])
    first = _aligned(models)[0]
    return pd.DataFrame(np.nanmean(stacked, axis=0), index=first.index, columns=first.columns)


def _aligned(models: dict[str, pd.DataFrame]) -> list[pd.DataFrame]:
    frames = list(models.values())
    index = frames[0].index
    for frame in frames[1:]:
        index = index.union(frame.index)
    return [frame.reindex(index) for frame in frames]


def add_local_clock(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(LOCAL_TZ)
    return pd.DataFrame(
        {"day": local.normalize().tz_localize(None), "hour": local.hour}, index=index
    )


def to_day_hour(series: pd.Series) -> pd.DataFrame:
    """Day by local hour. The repeated October hour is averaged, the missing March one filled."""
    frame = add_local_clock(pd.DatetimeIndex(series.index)).assign(value=series)
    wide = frame.pivot_table(index="day", columns="hour", values="value", dropna=False)
    wide = wide.asfreq("D").reindex(columns=range(24))
    spring = wide[2].isna() & wide[1].notna() & wide[3].notna()
    wide.loc[spring, 2] = (wide.loc[spring, 1] + wide.loc[spring, 3]) / 2
    return wide
