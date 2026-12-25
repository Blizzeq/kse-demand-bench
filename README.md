# kse-demand-bench

How well can you forecast Poland's electricity demand one day ahead, and how much does the choice of
model matter? This project compares a classic regression, a LASSO, a Random Forest, three gradient
boosting libraries, a neural network and a pretrained time series model. They share the same data
and the same backtest, and the forecast published by PSE, the grid operator, is the benchmark.

> **Draft.** Everything below comes from the 2025 backtest, the year used for making choices.
> Settings are not frozen and the 2026 test has not been run. Anything without results says so.

<!-- The comments on the results describe the runs saved by 2026-12-26 00:01. Tables and charts
     refresh with `python -m kse_bench.figures`, the sentences around them do not. -->

<!-- models -->
![MAE of every model in 2025](docs/figures/models.png)
<!-- /models -->

## Results before tuning

<!-- scores -->
| Model | MAE, MW | MAE Feb-Dec | MAPE | RMSE, MW | Bias, MW | MAE / naive | MAE without weather |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LASSO per hour | 399 | 399 | 2.23% | 549 | −59 | 0.41 | 519 |
| **PSE (grid operator)** | 407 | 411 | 2.29% | 560 | +115 | 0.42 |  |
| Neural net (MLP) | 452 | 399 | 2.53% | 629 | −91 | 0.47 | 1,002 |
| CatBoost | 488 | 434 | 2.71% | 686 | −83 | 0.50 | 604 |
| LightGBM | 526 | 468 | 2.94% | 731 | −106 | 0.54 | 648 |
| XGBoost | 557 | 484 | 3.09% | 791 | −143 | 0.58 | 701 |
| Random Forest | 572 | 522 | 3.23% | 796 | −75 | 0.59 | 653 |
| **Naive (same hour last week)** | 966 | 915 | 5.44% | 1,470 | −21 | 1.00 |  |
| Hong regression | 2,050 | 1,548 | 11.08% | 3,113 | −1,748 | 2.12 | 1,483 |
| Chronos-2, zero-shot | not run yet |  |  |  |  |  |  |
<!-- /scores -->

MAE is the mean absolute error, the average distance between the forecast and actual demand.
Negative bias means the forecast was too low on average. The naive forecast repeats the same hour
from a week earlier.

February to December is shown separately. In January the models had less than six months of history
behind them, and I added this split after seeing how much that month distorts the yearly average.

LASSO, a linear model fitted separately for each hour, has the lowest error of all models. It is
also the only one that tunes itself during training, because it picks its penalty by
cross-validation, so the comparison will be fairer once the others are tuned. Its difference from
PSE is too small to tell apart from chance.

The Hong regression does badly because of the short history. It uses no past demand and learns a
separate level for every calendar month, so until July 2025 it had to forecast months it had never
seen, and it extended a trend estimated from half a year.

Without weather data the neural network does worse than the naive forecast. The tree models lose
much less.

### Month by month

<!-- months -->
![MAE relative to PSE by month](docs/figures/months.png)
<!-- /months -->

In January the neural network and all tree models forecast demand far too low. They had been trained
on July to December only. From June to August every boosting model has a lower error than PSE, while
April, May and November are weak months for all of them.

### By hour and type of day

<!-- profile -->
![MAE by hour and type of day](docs/figures/profile.png)
<!-- /profile -->

The middle of the day is the hardest part for everyone, PSE included. The LASSO spike at 20:00 comes
mostly from February, when the model for that single hour went wrong. I have not found the cause
yet.

### Compared with PSE

<!-- versus_pse -->
![MAE difference from PSE](docs/figures/versus_pse.png)
<!-- /versus_pse -->

The intervals come from daily errors and allow for the fact that a bad day is often followed by
another one. Leaving January out narrows the gap for every model except LASSO, which had little to
lose there. CatBoost then joins LASSO and the neural network in the group that cannot be told apart
from PSE.

### Example week

<!-- week -->
![Actual demand and forecasts in one week](docs/figures/week.png)
<!-- /week -->

## The task

The forecast covers every hour of day D and is issued on D-1 at 09:00 Warsaw time, the hour at which
PSE publishes its own. Only information available at that moment is allowed.

- Demand is known up to 08:00 on D-1.
- The weather for day D comes from archived forecasts made at least 48 hours ahead, not from
  measurements.
- The PSE forecast is the benchmark and is not an input to any model shown here.

Tests corrupt all data after the issue time and check that no feature changes. Every model except
the pretrained one is trained again on the first day of each month on all the data known by then.
The task, the periods and the metrics were written down before the first model was trained, in
[docs/protocol.md](docs/protocol.md).

## The models

| Model | How it works | Worth knowing |
| --- | --- | --- |
| Hong regression | Linear regression on calendar and temperature | A classic benchmark, uses no past demand |
| LASSO per hour | 24 linear models, each drops the features it does not need | Can follow demand beyond the range it was trained on, picks its own penalty |
| Random Forest | Average of many independent trees | Predicts averages of past values, so it cannot go beyond them |
| XGBoost, LightGBM, CatBoost | Trees built one after another, each correcting the previous ones | Struggle beyond the range of the training data, like the forest |
| Neural net (MLP) | Average of five small networks | Sensitive to scaling and random start |
| Chronos-2 | Pretrained on other time series, used without training on this data | Gets past demand, the weather and the calendar directly |

## What the features add

The inputs come in groups, from the calendar and past demand to the expected output of solar panels,
which lowers the demand seen by the grid. I tested them on one linear and two boosting models.

<!-- groups_added -->
![MAE by feature set](docs/figures/groups_added.png)
<!-- /groups_added -->

Weather is the largest single step for both boosting models and the second largest for LASSO, after
the typical day. For LASSO the holiday features only pay off together with the ones added after
them.

Groups overlap, so the order matters in the chart above. The next one shows what is lost when a
single group is removed from the full set. Taking away one weather group leaves the others in place,
so none of these rows is a model without weather.

<!-- groups_removed -->
![MAE change without a group](docs/figures/groups_removed.png)
<!-- /groups_removed -->

Demand from previous days turns out to be replaceable, probably because the typical day and this
morning's demand carry much of the same information. There are 24 comparisons here, so one or two
that only just clear zero can be chance.

## Tuning

### What the model predicts

Instead of demand itself, a model can predict the difference from a value known at issue time. Each
cell shows the MAE for the whole year and for February to December, with the lowest in bold.

<!-- anchors -->
| MAE, MW | demand itself | minus latest known day | minus same day last week | minus typical day | minus last similar day |
| --- | ---: | ---: | ---: | ---: | ---: |
| LASSO per hour | 399 / 399 | **394** / **394** | 424 / 426 | 451 / 450 | 429 / 432 |
| Neural net (MLP) | 452 / **399** | 442 / 402 | 456 / 416 | **431** / 420 | 432 / 405 |
| CatBoost | 488 / 434 | **451** / **420** | 557 / 495 | 544 / 521 | 486 / 452 |
| LightGBM | 526 / **468** | **502** / 471 | 741 / 626 | 751 / 587 | 611 / 504 |
| XGBoost | 557 / **484** | **529** / 494 | 801 / 697 | 801 / 612 | 606 / 557 |
| Random Forest | 572 / 522 | **536** / **507** | 894 / 828 | 841 / 686 | 655 / 553 |
<!-- /anchors -->

Over the whole year, predicting the change from the latest known day looks like a gain for the tree
models. Most of it comes from January. From February on, none of the models improves by more than
chance could explain.

### How much old data counts

A half-life of 90 days means that a day from three months ago counts half as much as yesterday.

<!-- weights -->
_Not run yet._
<!-- /weights -->

### Hyperparameters and model average

_Not run yet._

## Does it hold up on new data?

### Test on 2026

_Not run yet._ The year 2026 will be scored once, after the settings are frozen, with all models
reported. This section will show how much of the improvement found in 2025 survives.

### Forward test

_Not started yet._ The frozen model will save its forecast before each delivery day begins.

## Limits

- PSE changed its publications in June 2024, so the data starts there. Until mid-July 2025 the
  models see each season for the first time.
- The 2025 results are optimistic for any setting picked on 2025. That is what the 2026 test is for.
- PSE sometimes overwrites its historical data. I cannot confirm that the demand and the PSE
  forecast returned for past days are the versions that were available at 09:00.

## Run it yourself

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). On macOS the boosting libraries also need
`brew install libomp`.

```bash
uv sync --extra dev --extra foundation
uv run pytest
uv run python -c "from kse_bench.fetch import fetch_all; fetch_all()"
uv run python -m kse_bench.experiments defaults
uv run python -m kse_bench.figures
```

The third command downloads the data. The fourth runs one stage of the backtest, and `--help` lists
the others. The last one redraws the charts and fills in the tables on this page.

## Data

- Demand, the PSE forecast and solar generation come from the
  [PSE market data API](https://api.raporty.pse.pl/). I found no explicit licence, so the raw data
  is not stored here.
- Archived weather forecasts from the ICON, ECMWF and GFS models come from
  [Open-Meteo](https://open-meteo.com/), licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The three models and 12 cities are
  averaged into one national series, with temperature weighted by population.

The code is available under the [MIT licence](LICENSE).
