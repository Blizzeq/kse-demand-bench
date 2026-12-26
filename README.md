# kse-demand-bench

I forecast electricity demand in the Polish power system (KSE) for every hour of the next day and
compare the result with the forecast that PSE, the grid operator, publishes at the same time. I
wanted to see how close I could get with public data, and which kind of model gets there.

In 2025 my best forecast misses by 307 MW on average and the PSE forecast by 407 MW. It is a plain
average of three models, a LASSO, a small neural network and
[Chronos-2](https://huggingface.co/amazon/chronos-2), which Amazon publishes already trained and
which I use as it is. I also used 2025 to choose the inputs and settings, so this number is probably
a bit optimistic. The test on 2026 will show how much of it holds.

<!-- week -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/week-dark.png">
  <img alt="Actual demand, the average of three models and the PSE forecast over one week" src="docs/figures/week-light.png">
</picture>
<!-- /week -->

I didn't pick this week by hand. It is the one where the average had its median error.

## Results for 2025

MAE is the average miss in megawatts, for a system that uses about 18,000 MW on average. MAPE is the
same miss as a percentage of demand.

<!-- final -->
| Model | MAE, MW | MAPE | vs PSE, MW | MAE Feb-Dec |
| --- | ---: | ---: | ---: | ---: |
| Average of LASSO, neural network and Chronos-2 | 307 | 1.7% | −100 ± 28 | 309 |
| Average of LASSO and neural network | 313 | 1.8% | −94 ± 28 | 315 |
| Average of all five | 316 | 1.8% | −91 ± 29 | 310 |
| Average of the four tuned models | 325 | 1.8% | −82 ± 30 | 316 |
| Neural network, tuned | 333 | 1.9% | −74 ± 29 | 332 |
| LASSO, tuned | 348 | 2.0% | −59 ± 29 | 348 |
| CatBoost, tuned | 388 | 2.2% | −19 ± 42 | 368 |
| Chronos-2 | 404 | 2.3% | −3 ± 44 | 404 |
| **PSE forecast** | 407 | 2.3% |  | 411 |
| LightGBM, tuned | 407 | 2.3% | 0 ± 42 | 383 |
| **Same hour last week** | 966 | 5.4% |  | 915 |
<!-- /final -->

The "vs PSE" column is the average daily difference with a 95% interval. When the interval includes
zero, as it does for CatBoost, Chronos-2 and LightGBM, I can't say who is better. The average of
three was closer than PSE on 69% of days. I tried four different averages and this one had the
lowest error, but the other three were at most 8 MW behind it from February to December. Mixing in
the PSE forecast as well didn't help (312 MW). PSE forecasts 115 MW too high on average, while the
average of three is almost centred (+3 MW).

### Month by month

<!-- months -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/months-dark.png">
  <img alt="Error of each model minus the error of PSE, for each month of 2025" src="docs/figures/months-light.png">
</picture>
<!-- /months -->

The average beats PSE in every month, by the least in May. In January the two boosting models came
out more than 300 MW too low on average, probably because they had only seen mid-July to December.
That is why the table also shows February to December. I added this split after seeing the first
results, and I chose the settings on those eleven months.

### Hour by hour

<!-- hours -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hours-dark.png">
  <img alt="Mean absolute error of PSE, the average and its three models by hour of the day" src="docs/figures/hours-light.png">
</picture>
<!-- /hours -->

Everyone struggles around noon, including PSE, and that is also where I gain the most. At night the
difference is about 35 to 60 MW. The average is better than each of its three models at every hour.

### Holidays

<!-- holidays -->
| MAE, MW | 39 special days | 326 ordinary days |
| --- | ---: | ---: |
| Average of three | 444 | 290 |
| **PSE forecast** | 458 | 401 |
| Neural network | 462 | 317 |
| LASSO | 500 | 330 |
| CatBoost | 546 | 369 |
| LightGBM | 578 | 387 |
| Chronos-2 | 779 | 359 |
<!-- /holidays -->

Special days are public holidays, the days just before and after them, bridge days and the time
around Christmas and New Year. There my average is level with PSE, because a gap of 14 MW over 39
days can easily be chance. The advantage comes from ordinary days. Chronos-2 is much worse on
special days, although it gets a holiday calendar too.

These days were the weak spot of my first version. My demand data starts in June 2024, so in 2025
the models met their first Easter and first May weekend. I added demand from 2015 to 2019 and use it
only to learn how far each kind of holiday falls below an ordinary day.

## How I got there

LASSO, the neural network and the tree models all get the same inputs. These are demand from
previous days and from the morning of the forecast, the profile of a typical day, the calendar with
holidays, the weather forecast and expected solar output. I train them again on the first day of
each month. LASSO is a separate linear model for each hour, and the neural network is an average of
five small ones. Chronos-2 gets past demand, the weather and the calendar directly.

### First run, default settings

<!-- scores -->
| Model | MAE, MW | MAPE | vs PSE, MW | MAE Feb-Dec | MAE without weather |
| --- | ---: | ---: | ---: | ---: | ---: |
| LASSO | 361 | 2.0% | −46 ± 32 | 361 | 487 |
| Neural network | 401 | 2.2% | −6 ± 44 | 382 | 909 |
| Chronos-2 | 404 | 2.3% | −3 ± 44 | 404 | 585 |
| **PSE forecast** | 407 | 2.3% |  | 411 |  |
| CatBoost | 433 | 2.4% | +26 ± 58 | 397 | 594 |
| LightGBM | 461 | 2.6% | +54 ± 52 | 428 | 575 |
| Random Forest | 503 | 2.8% | +96 ± 51 | 472 | 580 |
| XGBoost | 537 | 2.9% | +130 ± 91 | 459 | 632 |
| Hong, short history | 650 | 3.7% | +243 ± 80 | 626 | 820 |
| **Same hour last week** | 966 | 5.4% |  | 915 |  |
| Hong regression | 2,050 | 11.1% | +1,643 ± 637 | 1,548 | 1,483 |
<!-- /scores -->

The two Hong rows are a classic benchmark by Tao Hong, a regression on calendar and temperature that
doesn't look at past demand. The original version needs at least a full year of data and I had half
a year at the start, so it fell apart. "Hong, short history" is my version without the trend and the
monthly levels.

<!-- models -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/models-dark.png">
  <img alt="Mean absolute error of each model with and without the weather forecast" src="docs/figures/models-light.png">
</picture>
<!-- /models -->

I ran every model twice, with and without the weather forecast and the solar output I expect from
it. The neural network suffers most without it. For Chronos-2 the second run is past demand alone,
without the calendar. The original Hong regression doesn't fit on this chart, and it is the only
model that does better without weather.

### Which inputs matter

<!-- groups -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/groups-dark.png">
  <img alt="Change in error after removing one group of features" src="docs/figures/groups-light.png">
</picture>
<!-- /groups -->

I took the inputs away one group at a time. The holiday history, which is what I learned from 2015
to 2019, helps all three models. LASSO gets 79 MW worse without the weather and 10 MW worse without
solar output. LightGBM gets 18 MW worse without the typical day. Otherwise the two boosting models
barely react to losing a group, probably because the groups overlap. Season and trend make LASSO and
LightGBM worse, which makes sense with less than two years of data, so I left them out from here on.
There are 39 comparisons in this chart, so one or two that only just clear zero can be luck.

### Tuning

<!-- tuning -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/tuning-dark.png">
  <img alt="Error of four models with default settings, with fewer inputs and after tuning" src="docs/figures/tuning-light.png">
</picture>
<!-- /tuning -->

I searched the settings of four models with [Optuna](https://optuna.org/), 16 to 60 tries each. The
neural network and the boosting models gained about 15 to 35 MW from it. LASSO gained nothing,
because it already picks its own penalty during training. Averaging the three models then took about
24 MW more off the best single one. They make different mistakes, and part of them cancels out.

<details>
<summary>What else I tried, and the other metrics</summary>

Predicting the difference from an earlier day instead of demand itself. MAE in MW, February to
December:

<!-- anchors -->
| MAE Feb-Dec, MW | demand itself | minus latest known day | minus same day last week | minus typical day | minus a simple estimate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neural network | **347** | 348 | 356 | 354 | 358 |
| LASSO | 348 | **345** | 349 | 353 | 352 |
| CatBoost | 390 | **388** | 435 | 422 | 409 |
| LightGBM | **418** | 445 | 489 | 454 | 439 |
| XGBoost | **437** | 480 | 526 | 460 | 438 |
| Random Forest | **468** | 508 | 550 | 498 | 469 |
<!-- /anchors -->

Letting older days count less in training, with a weight that halves every so many days:

<!-- weights -->
| MAE Feb-Dec, MW | equal weights | half-life 365 days | half-life 180 days | half-life 90 days | half-life 45 days |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neural network | **347** | 349 | 351 | 354 | 362 |
| LASSO | 348 | **348** | 350 | 356 | 377 |
| CatBoost | 390 | **386** | 390 | 388 | 407 |
| LightGBM | 418 | 418 | **414** | 417 | 446 |
<!-- /weights -->

Other metrics for the final models over the whole year:

<!-- metrics -->
| Model | RMSE, MW | Bias, MW | MAE relative to last week |
| --- | ---: | ---: | ---: |
| Average of LASSO, neural network and Chronos-2 | 408 | +3 | 0.32 |
| Average of LASSO and neural network | 419 | +7 | 0.32 |
| Average of all five | 421 | −18 | 0.33 |
| Average of the four tuned models | 432 | −21 | 0.34 |
| Neural network | 441 | +1 | 0.34 |
| LASSO | 468 | +14 | 0.36 |
| CatBoost | 522 | −49 | 0.40 |
| Chronos-2 | 557 | −6 | 0.42 |
| PSE forecast | 560 | +115 | 0.42 |
| LightGBM | 551 | −52 | 0.42 |
| Same hour last week | 1,470 | −21 | 1.00 |
<!-- /metrics -->

</details>

## How I keep it fair

The forecast for a given day is made at 09:00 the day before, when PSE publishes its own. At that
point I know demand up to 08:00, solar output up to three days before the target day and a weather
forecast made at least 48 hours ahead. The PSE forecast is not an input to any model in the tables.
The tests overwrite everything after 09:00 and check that no input changes.

I wrote the rules down in [docs/protocol.md](docs/protocol.md) before training the first model, and
later changes are listed at the bottom of that file. The biggest one is that I added some inputs,
including the holiday history, after looking at the 2025 errors.

Three things I can't fix:

- The data starts in June 2024, when PSE changed what it publishes, so for the first half of 2025
  the models meet each season for the first time.
- PSE sometimes overwrites old values. I can't check that the history I downloaded is exactly what
  was available at 09:00 on the day.
- Chronos-2 came out in October 2025, so it may have seen some 2025 demand in its own training. It
  can't have seen 2026.

## The test on 2026

I haven't run it yet. No choice above used any result from 2026. I will score 1 January to 20
December 2026 once, with the settings frozen, and the result that counts is the error of the average
of three over the whole period. All the other models will be listed next to it, including the ones
that lose.

## Running it

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). On macOS also run `brew install libomp`.

```bash
uv sync --extra dev --extra foundation
uv run python -c "from kse_bench.fetch import fetch_all; fetch_all()"
uv run python -m kse_bench.experiments defaults
uv run python -m kse_bench.experiments chronos
uv run python -m kse_bench.experiments groups
uv run python -m kse_bench.experiments anchors
uv run python -m kse_bench.experiments weights
uv run python -m kse_bench.experiments tune --model lasso --trials 16
uv run python -m kse_bench.experiments tune --model lightgbm --trials 60
uv run python -m kse_bench.experiments tune --model catboost --trials 35
uv run python -m kse_bench.experiments tune --model mlp --trials 40
uv run python -m kse_bench.experiments final
uv run python -m kse_bench.figures
```

This downloads the data, runs the 2025 backtest and redraws the tables and charts above. The results
of the tuning are already in `reports/`, so you can skip those four lines. The Chronos-2 step is
written for a Mac with Apple Silicon. `uv run pytest` runs the tests.

## Data

- Demand, solar output and the PSE forecast come from the [PSE API](https://api.raporty.pse.pl/). I
  found no licence for them.
- Polish demand from 2015 to 2019 comes from Open Power System Data. 2020. *Data Package Time
  series*. Version 2020-10-06. <https://doi.org/10.25832/time_series/2020-10-06>. The primary source
  is ENTSO-E Transparency. The package asks for attribution but doesn't name a licence for the data.
- Weather forecasts come from [Open-Meteo](https://open-meteo.com/) under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). I average three weather models over 12
  Polish cities, with temperature weighted by population.

The raw files are not in this repo. The code is under the [MIT licence](LICENSE).
