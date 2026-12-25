"""Project-wide constants. Everything that defines the forecasting task lives here."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = ROOT / "docs" / "figures"

LOCAL_TZ = "Europe/Warsaw"

# First full day after the June 2024 balancing market reform, when PSE switched its publications.
DATA_START = "2024-06-14"
DATA_END = "2026-12-20"

# The forecast for day D is issued on D-1 at 09:00 Warsaw time, the hour PSE publishes its own.
ISSUE_HOUR = 9
# Quarter-hourly actuals appear with a lag, so the last hour we trust at 09:00 is 07:00-08:00.
LAST_KNOWN_HOUR = 7

# Model selection only ever sees 2025. The 2026 test year is scored once, at the end.
VALIDATION_START, VALIDATION_END = "2025-01-01", "2025-12-31"
# January is still reported, but choices are made on the months after it. See docs/protocol.md.
SELECTION_START = "2025-02-01"
TEST_START, TEST_END = "2026-01-01", DATA_END


@dataclass(frozen=True)
class City:
    name: str
    lat: float
    lon: float
    weight: float  # rough population of the urban area, in thousands


CITIES = (
    City("Warszawa", 52.23, 21.01, 3100),
    City("Katowice", 50.26, 19.02, 2700),
    City("Krakow", 50.06, 19.94, 1400),
    City("Lodz", 51.76, 19.46, 1000),
    City("Gdansk", 54.35, 18.65, 1100),
    City("Poznan", 52.41, 16.93, 950),
    City("Wroclaw", 51.11, 17.04, 850),
    City("Szczecin", 53.43, 14.55, 550),
    City("Bydgoszcz", 53.12, 18.01, 600),
    City("Lublin", 51.25, 22.57, 550),
    City("Bialystok", 53.13, 23.16, 400),
    City("Rzeszow", 50.04, 22.00, 450),
)

NWP_MODELS = ("icon_seamless", "ecmwf_ifs025", "gfs_seamless")
WEATHER_VARS = (
    "temperature_2m",
    "shortwave_radiation",
    "cloud_cover",
    "wind_speed_10m",
    "relative_humidity_2m",
    "precipitation",
)


def check_period(end: str, frozen: bool = False) -> None:
    """The 2026 test year stays closed until the configuration is frozen."""
    if not frozen and end >= TEST_START:
        raise PermissionError(f"{end} is in the hold-out year, pass frozen=True to score it")
