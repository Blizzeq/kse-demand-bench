# kse-demand-bench

Day-ahead forecasts of hourly electricity demand in Poland, comparing several models with the
forecast published by the grid operator, PSE.

Work in progress. The data download, the feature table and the leakage tests are in place. No model
has been trained yet, so there are no results to show. The rules of the comparison were written
down first, in [docs/protocol.md](docs/protocol.md).

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/). On macOS the boosting libraries also need
`brew install libomp`.

```bash
uv sync --extra dev
uv run pytest
uv run python -c "from kse_bench.fetch import fetch_all; fetch_all()"
```

Raw data is not stored in the repository. The last command downloads it from the public PSE API and
from Open-Meteo.

## Data sources

- Demand, the PSE forecast and solar generation come from the
  [PSE market data API](https://api.raporty.pse.pl/).
- Archived weather forecasts come from [Open-Meteo](https://open-meteo.com/), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). City values are averaged into one
  national series.
