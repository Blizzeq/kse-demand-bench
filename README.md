# kse-demand-bench

I forecast electricity demand in the Polish power system (KSE) for every hour of the next day and
compare the result with the forecast that PSE, the grid operator, publishes at the same time. I
wanted to see how close I could get with public data, and which kind of model gets there.

So far a LASSO, a small neural network and Chronos-2 are level with PSE over 2025. Chronos-2 comes
pretrained and I haven't trained it on this data at all. Random Forest and gradient boosting have
higher errors, but I haven't tuned them yet.

<!-- week -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/week-dark.png">
  <img alt="Actual demand, the best model and the PSE forecast over one week" src="docs/figures/week-light.png">
</picture>
<!-- /week -->

I didn't pick this week by hand. It is the one where LASSO had its median error.

## Results for 2025

LASSO, the neural network and the tree models all get the same inputs. These are demand from
previous days and from the morning of the forecast, the profile of a typical day, the calendar
with holidays, the weather forecast and expected solar output. I train them again on the first day
of each month. LASSO is a separate linear model for each hour, and the neural network is an average
of five small ones. Chronos-2 gets past demand, the weather and the calendar directly.

MAE is the average miss in megawatts, for a system that uses about 18,000 MW on average.

<!-- scores -->
| Model | MAE, MW | MAPE | vs PSE, MW | MAE Feb-Dec | MAE without weather |
| --- | ---: | ---: | ---: | ---: | ---: |
| LASSO | 380 | 2.1% | −27 ± 37 | 378 | 499 |
| Neural network | 399 | 2.2% | −8 ± 46 | 390 | 1,008 |
| Chronos-2 | 404 | 2.3% | −3 ± 44 | 404 | 585 |
| **PSE forecast** | 407 | 2.3% |  | 411 |  |
| CatBoost | 477 | 2.6% | +69 ± 77 | 413 | 627 |
| LightGBM | 513 | 2.9% | +106 ± 75 | 453 | 630 |
| Random Forest | 567 | 3.2% | +160 ± 82 | 508 | 631 |
| XGBoost | 574 | 3.1% | +167 ± 98 | 490 | 689 |
| Hong, short history | 650 | 3.7% | +243 ± 80 | 626 | 820 |
| **Same hour last week** | 966 | 5.4% |  | 915 |  |
| Hong regression | 2,050 | 11.1% | +1,643 ± 637 | 1,548 | 1,483 |
<!-- /scores -->

The "vs PSE" column is the average daily difference with a 95% interval. When the interval includes
zero, as it does for LASSO, the neural network, Chronos-2 and CatBoost, I can't say who is better.
LASSO also has a head start here, because it picks its own penalty during training while the other
models run on default settings.

<details>
<summary>RMSE, bias and error relative to last week</summary>

<!-- metrics -->
| Model | RMSE, MW | Bias, MW | MAE relative to last week |
| --- | ---: | ---: | ---: |
| LASSO | 522 | −53 | 0.39 |
| Neural network | 558 | −55 | 0.41 |
| Chronos-2 | 557 | −6 | 0.42 |
| PSE forecast | 560 | +115 | 0.42 |
| CatBoost | 668 | −107 | 0.49 |
| LightGBM | 705 | −110 | 0.53 |
| Random Forest | 794 | −119 | 0.59 |
| XGBoost | 832 | −167 | 0.59 |
| Hong, short history | 882 | +9 | 0.67 |
| Same hour last week | 1,470 | −21 | 1.00 |
| Hong regression | 3,113 | −1,748 | 2.12 |
<!-- /metrics -->

</details>

The two Hong rows are a classic benchmark by Tao Hong, a regression on calendar and temperature that
doesn't look at past demand. The original version needs at least a full year of data and I had half
a year at the start, so it fell apart. "Hong, short history" is my version without the trend and the
monthly levels.

### Weather

<!-- models -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/models-dark.png">
  <img alt="Mean absolute error of each model with and without the weather forecast" src="docs/figures/models-light.png">
</picture>
<!-- /models -->

I ran every model twice, with and without the weather forecast. The neural network suffers most
without it and ends up worse than simply repeating last week. For Chronos-2 the second run is past
demand alone, without the calendar. The original Hong regression doesn't fit on this chart, and it
is the only model that does better without weather.

### Month by month

<!-- months -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/months-dark.png">
  <img alt="Error of each model minus the error of PSE, for each month of 2025" src="docs/figures/months-light.png">
</picture>
<!-- /months -->

January is the worst month for every tree model. They had only seen mid-July to December and their
forecasts came out about 1,000 MW too low on average. That is why the table also shows February to
December. I added this split after seeing the first results, and I will choose the settings on those
eleven months. In August every model in the chart except "Hong, short history" was closer than PSE.

### Hour by hour

<!-- hours -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hours-dark.png">
  <img alt="Mean absolute error of PSE and three models by hour of the day" src="docs/figures/hours-light.png">
</picture>
<!-- /hours -->

Everyone struggles around noon, including PSE. LASSO gains the most over PSE at noon and again
around 17:00. At night the two are close.

### Which inputs matter

<!-- groups -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/groups-dark.png">
  <img alt="Change in error after removing one group of features" src="docs/figures/groups-light.png">
</picture>
<!-- /groups -->

I took the inputs away one group at a time. LASSO clearly needs the weather, holidays, solar output,
nearby days off and this morning's demand. The two boosting models barely react to losing any single
group, probably because the groups overlap. Season and trend make LASSO worse, which makes sense with
less than two years of data, so I leave them out from here on. There are 36 comparisons in this
chart, so one or two that only just clear zero can be luck.

## How I keep it fair

The forecast for a given day is made at 09:00 the day before, when PSE publishes its own. At that
point I know demand up to 08:00, solar output up to three days before the target day and a weather
forecast made at least 48 hours ahead. The PSE forecast is not an input to any model above. The
tests overwrite everything after 09:00 and check that no input changes.

I wrote the rules down in [docs/protocol.md](docs/protocol.md) before training the first model, and
later changes are listed at the bottom of that file. I added some inputs after looking at the first
2025 errors, so the numbers above are probably a bit optimistic. The year 2026 stays untouched until the
settings are final, and then I score it once.

Two things I can't fix:

- The data starts in June 2024, when PSE changed what it publishes, so for the first half of 2025
  the models meet each season for the first time.
- PSE sometimes overwrites old values. I can't check that the history I downloaded is exactly what
  was available at 09:00 on the day.

## Still to do

- [ ] Tuning and averaging the best models
- [ ] The test on 2026

## Running it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). On macOS also run `brew install libomp`.

```bash
uv sync --extra dev --extra foundation
uv run python -c "from kse_bench.fetch import fetch_all; fetch_all()"
uv run python -m kse_bench.experiments defaults
uv run python -m kse_bench.experiments chronos
uv run python -m kse_bench.experiments groups
uv run python -m kse_bench.figures
```

This downloads the data, runs the 2025 backtest and redraws the tables and charts above. The
Chronos-2 step is written for a Mac with Apple Silicon. `uv run pytest` runs the tests.

## Data

Demand, solar output and the PSE forecast come from the [PSE API](https://api.raporty.pse.pl/). I
found no licence for them, so the raw files are not in this repo. Weather forecasts come from
[Open-Meteo](https://open-meteo.com/) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I average three weather models over 12
Polish cities, with temperature weighted by population.

The code is under the [MIT licence](LICENSE).
