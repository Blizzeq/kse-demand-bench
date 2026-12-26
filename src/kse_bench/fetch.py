"""Download raw inputs: PSE system load and archived Open-Meteo forecasts."""

from __future__ import annotations

import io
import time
from pathlib import Path

import pandas as pd
import requests
import truststore

from .config import CITIES, DATA_END, DATA_START, NWP_MODELS, RAW_DIR, WEATHER_VARS

# kse-load: actual and forecast demand. his-wlk-cal: settled generation incl. solar and wind.
PSE_REPORTS = ("kse-load", "his-wlk-cal")
PSE_URL = "https://api.raporty.pse.pl/api"
# European hourly demand for 2015-2020, collected from ENTSO-E by Open Power System Data.
OPSD_URL = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
OPEN_METEO_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"

# Use the operating system certificate store, so TLS also works behind an inspecting proxy.
truststore.inject_into_ssl()


def _get(url: str, params: dict[str, str] | None = None, attempts: int = 6) -> requests.Response:
    for attempt in range(attempts):
        try:
            response = requests.get(url, params=params, timeout=120)
            if response.status_code == 200:
                return response
            error = f"HTTP {response.status_code}: {response.text[:200]}"
            if response.status_code < 500 and response.status_code != 429:
                raise RuntimeError(error)
        except requests.RequestException as exc:
            error = repr(exc)
        time.sleep(min(60, 3 * 2**attempt))
    raise RuntimeError(f"giving up on {url}: {error}")


def fetch_pse(report: str, start: str = DATA_START, end: str = DATA_END) -> pd.DataFrame:
    """One PSE report (`kse-load`, `his-wlk-cal`), requested month by month."""
    rows: list[dict[str, object]] = []
    for month in pd.period_range(start, end, freq="M"):
        first = max(month.start_time, pd.Timestamp(start)).date()
        last = min(month.end_time, pd.Timestamp(end)).date()
        query = f"business_date ge '{first}' and business_date le '{last}'"
        payload = _get(f"{PSE_URL}/{report}", {"$filter": query, "$first": "5000"}).json()
        rows += payload["value"]
        while payload.get("nextLink"):
            payload = _get(payload["nextLink"]).json()
            rows += payload["value"]
    return pd.DataFrame(rows)


def fetch_weather(nwp: str, start: str, end: str) -> pd.DataFrame:
    """Hourly weather per city, as seen 0, 1 and 2 days before each valid hour."""
    names = [f"{v}{s}" for v in WEATHER_VARS for s in ("", "_previous_day1", "_previous_day2")]
    frames = []
    for chunk in pd.period_range(start, end, freq="Q"):
        params = {
            "latitude": ",".join(str(c.lat) for c in CITIES),
            "longitude": ",".join(str(c.lon) for c in CITIES),
            "hourly": ",".join(names),
            "start_date": str(max(chunk.start_time, pd.Timestamp(start)).date()),
            "end_date": str(min(chunk.end_time, pd.Timestamp(end)).date()),
            "models": nwp,
            "timezone": "UTC",
        }
        for city, block in zip(CITIES, _get(OPEN_METEO_URL, params).json(), strict=True):
            frames.append(pd.DataFrame(block["hourly"]).assign(city=city.name))
        time.sleep(15)  # long ranges count as many calls against the free per-minute limit
    return pd.concat(frames, ignore_index=True)


def fetch_older_demand() -> pd.DataFrame:
    """Polish demand from 2015 to 2020. The full file has 130 MB, only one column is kept."""
    column = "PL_load_actual_entsoe_transparency"
    content = io.BytesIO(_get(OPSD_URL).content)
    raw = pd.read_csv(content, usecols=["utc_timestamp", column], parse_dates=["utc_timestamp"])
    return raw.rename(columns={column: "load"}).dropna()


def fetch_all(raw_dir: Path = RAW_DIR, force: bool = False) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for report in PSE_REPORTS:
        target = raw_dir / f"pse_{report}.parquet"
        if force or not target.exists():
            fetch_pse(report).to_parquet(target)
            print(f"saved {target.name}", flush=True)
    target = raw_dir / "opsd_poland_load.parquet"
    if force or not target.exists():
        fetch_older_demand().to_parquet(target)
        print(f"saved {target.name}", flush=True)
    # Two weeks of extra history feed the smoothed-temperature features.
    weather_start = str((pd.Timestamp(DATA_START) - pd.Timedelta(days=14)).date())
    weather_end = str((pd.Timestamp(DATA_END) + pd.Timedelta(days=1)).date())
    for nwp in NWP_MODELS:
        target = raw_dir / f"weather_{nwp}.parquet"
        if force or not target.exists():
            fetch_weather(nwp, weather_start, weather_end).to_parquet(target)
            print(f"saved {target.name}", flush=True)
