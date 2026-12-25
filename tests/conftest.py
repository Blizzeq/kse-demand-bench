"""Synthetic inputs, so the tests run without downloading anything."""

import numpy as np
import pandas as pd
import pytest

from kse_bench.config import WEATHER_VARS


@pytest.fixture(scope="session")
def demand() -> pd.DataFrame:
    index = pd.date_range("2024-12-31 23:00", "2025-06-30 21:00", freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    local = index.tz_convert("Europe/Warsaw")
    base = 17000 + 3000 * np.sin(2 * np.pi * (local.hour - 8) / 24) - 1500 * (local.dayofweek >= 5)
    load = base + rng.normal(0, 200, len(index))
    pv = np.clip(np.sin(np.pi * (local.hour - 6) / 12), 0, None) * 5000
    return pd.DataFrame({"load": load, "pse": load + 100, "pv": pv}, index=index)


@pytest.fixture(scope="session")
def weather() -> pd.DataFrame:
    index = pd.date_range("2024-12-10", "2025-07-02", freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    names = [f"{v}_v{age}" for v in WEATHER_VARS for age in (0, 1, 2)]
    return pd.DataFrame(rng.uniform(0, 20, (len(index), len(names))), index=index, columns=names)
