"""Chronos-2, a pretrained time series model used as published, without any training on our data.

Runs as its own process, `python -m kse_bench.foundation`. PyTorch and the boosting libraries each
bring an OpenMP runtime, and on macOS loading both in one process crashes the interpreter.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .calendar import calendar_table
from .config import (
    LAST_KNOWN_HOUR,
    LOCAL_TZ,
    PROCESSED_DIR,
    VALIDATION_END,
    VALIDATION_START,
    check_period,
)
from .dataset import blend_weather, load_demand, load_weather

MODEL_ID = "amazon/chronos-2"
# The weights were published on 2025-10-30, so nothing from 2026 can be in their training data.
REVISION = "915ec4364a8c2ad819c5cbfaf17fb092943969b0"
MAX_CONTEXT = 8192
WEATHER = ("temperature_2m", "shortwave_radiation", "cloud_cover", "wind_speed_10m")
CALENDAR = ("dow", "is_holiday", "is_off", "is_bridge", "xmas_break")


def _utc(day: pd.Timestamp, hour: int = 0) -> pd.Timestamp:
    return (day + pd.Timedelta(hours=hour)).tz_localize(LOCAL_TZ).tz_convert("UTC")


def asof_covariates(weather: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Weather as known at the issue time plus calendar columns, up to the end of `day`."""
    stop = _utc(day + pd.Timedelta(days=1))
    frame = weather[weather.index < stop]
    age = np.select(
        [frame.index >= _utc(day), frame.index >= _utc(day - pd.Timedelta(days=1))], [2, 1], 0
    )
    out = pd.DataFrame(index=frame.index)
    for name in WEATHER:
        choices = [frame[f"{name}_v{k}"].to_numpy() for k in (0, 1, 2)]
        out[name] = np.choose(age, choices)
    local_day = frame.index.tz_convert(LOCAL_TZ).normalize().tz_localize(None)
    cal = calendar_table(pd.date_range(local_day.min(), local_day.max(), freq="D"))
    for name in CALENDAR:
        out[name] = cal[name].reindex(local_day).to_numpy(dtype=float)
    return out.interpolate(limit=6)


def make_task(
    load: pd.Series, weather: pd.DataFrame | None, day: pd.Timestamp
) -> tuple[dict[str, Any], pd.DatetimeIndex]:
    """Model input for one forecast day and the hours it has to predict."""
    cut = _utc(day - pd.Timedelta(days=1), LAST_KNOWN_HOUR + 1)
    past = load[load.index < cut].iloc[-MAX_CONTEXT:]
    horizon = pd.date_range(cut, _utc(day + pd.Timedelta(days=1)), freq="h", inclusive="left")
    task: dict[str, Any] = {"target": past.to_numpy(dtype=np.float32)}
    if weather is not None:
        known = asof_covariates(weather, day).astype(np.float32)
        before, after = known.reindex(past.index), known.reindex(horizon)
        task["past_covariates"] = {c: before[c].to_numpy() for c in known}
        task["future_covariates"] = {c: after[c].to_numpy() for c in known}
    return task, horizon


def forecast(
    load: pd.Series,
    weather: pd.DataFrame | None,
    days: pd.DatetimeIndex,
    device: str = "cpu",
    batch: int = 16,
) -> pd.Series:
    """Median forecast for every hour of `days`. `weather=None` gives the demand-only variant."""
    from chronos import Chronos2Pipeline

    pipeline = Chronos2Pipeline.from_pretrained(MODEL_ID, revision=REVISION, device_map=device)
    parts = []
    for begin in range(0, len(days), batch):
        tasks = [make_task(load, weather, day) for day in days[begin : begin + batch]]
        longest = max(len(horizon) for _, horizon in tasks)
        # Every task in a call shares one horizon, so shorter days are padded and cut back later.
        for task, horizon in tasks:
            for name, values in task.get("future_covariates", {}).items():
                pad = longest - len(horizon)
                task["future_covariates"][name] = np.pad(values, (0, pad), mode="edge")
        quantiles, _ = pipeline.predict_quantiles(
            [task for task, _ in tasks], prediction_length=longest, quantile_levels=[0.5]
        )
        for (_, horizon), values, day in zip(tasks, quantiles, days[begin:], strict=False):
            series = pd.Series(np.asarray(values)[0, : len(horizon), 0], index=horizon)
            parts.append(series[series.index >= _utc(day)])
    return pd.concat(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot forecasts for a range of days")
    parser.add_argument("--start", default=VALIDATION_START)
    parser.add_argument("--end", default=VALIDATION_END)
    parser.add_argument("--frozen", action="store_true", help="needed for the hold-out year")
    parser.add_argument("--out", type=Path, default=PROCESSED_DIR / "chronos_raw.parquet")
    args = parser.parse_args()
    check_period(args.end, args.frozen)
    days = pd.date_range(args.start, args.end, freq="D")
    load = load_demand().load
    load = load[load.index < _utc(days[-1] + pd.Timedelta(days=1))]
    forecasts = {
        "chronos-2": forecast(load, blend_weather(load_weather()), days, device="mps"),
        "chronos-2, no weather": forecast(load, None, days),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(forecasts).to_parquet(args.out)


if __name__ == "__main__":
    main()
