# kse-demand-bench

I forecast electricity demand in the Polish power system (KSE) for every hour of the next day and
compare the result with the forecast that PSE, the grid operator, publishes at the same time. I
wanted to see how close I could get with public data, and which kind of model gets there. This is a
personal project.

I chose the models and their settings on 2025, froze them and then ran them once on 2026. On those
354 days my forecast misses by 328 MW on average and the PSE forecast by 439 MW, so the error is 25%
smaller. The forecast is a plain average of three models, a linear model (LASSO), a small neural
network and [Chronos-2](https://huggingface.co/amazon/chronos-2), which Amazon publishes already
trained and which I use as it is.

<!-- week -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/week-dark.png">
  <img alt="Actual demand, the average of three models and the PSE forecast over one week" src="docs/figures/week-light.png">
</picture>
<!-- /week -->

I didn't pick this week by hand. It is the one where the average had its median error.

## What I learned

<!-- steps -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/steps-dark.png">
  <img alt="Error from the naive forecast to the final average, next to PSE" src="docs/figures/steps-light.png">
</picture>
<!-- /steps -->

- **The weather forecast decides who beats PSE.** With past demand and the calendar alone, LASSO
  misses by 515 MW. That is about half of the 987 MW you get by repeating last week, but in 2026 no
  model beat PSE without the weather. With it the models I train get 100 to 320 MW better.
- **Averaging different models works.** The average is 31 MW better than the best single model. The
  errors of LASSO and the neural network have a correlation of 0.77, and those of Chronos-2 only
  about 0.55 with either of them. So it can fix some of their mistakes, although it is much weaker
  on its own. Adding it lowered the error in both years, but only by 7 to 8 MW, which may still be
  chance.
- **A linear model beat gradient boosting.** LASSO is 39 MW better than CatBoost and 51 MW better
  than LightGBM in 2026. Most of that comes from January, where the boosting models forecast over
  400 MW too low.
- **Old holidays help.** My demand data starts in June 2024, so the models hardly knew what Easter
  looks like. Holiday patterns from 2015 to 2019 took 16 to 25 MW off the error of the three models
  I checked, from February to December 2025.
- **A pretrained model gets close to PSE without any training.** Chronos-2 is level with it over the
  whole year, but on holidays it is far behind the other main models.

Some ideas gave little or nothing. Predicting the change from an earlier day gained at most 3 MW,
and giving older days less weight at most 4 MW. I kept the weights anyway, because the tuning picked
them for all four models. Columns for the season and the trend made LASSO worse, and mixing the PSE
forecast into my average didn't help.

## The test on 2026

MAE is the average miss in megawatts, for a system that used about 18,700 MW on average in 2026. The
test covers 1 January to 20 December.

<!-- ranking -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/ranking-dark.png">
  <img alt="Error of every model minus the error of PSE, with 95% intervals" src="docs/figures/ranking-light.png">
</picture>
<!-- /ranking -->

I named the average of three as my main result before the test, because it was the best one in 2025.
There it had 307 MW against 407 MW for PSE, which is also 25% less. In 2026 it was closer than PSE
on 71% of days. The gap to the other three averages is small enough to be chance.

The tuned CatBoost and LightGBM and Chronos-2 also have a lower error than PSE, but their intervals
include zero, so that lead can be chance too. All tuned models also leave out the season and trend
columns.

<details>
<summary>All models in numbers, 2026 and 2025</summary>

MAPE is the average miss as a percentage of demand. "vs PSE" is the average daily difference with a
95% interval. The Hong regression is a classic benchmark that I describe below.

<!-- test -->
| Model | MAE 2026, MW | MAPE 2026 | vs PSE 2026, MW | MAE 2025, MW |
| --- | ---: | ---: | ---: | ---: |
| **Average of LASSO, neural network and Chronos-2** | 328 | 1.8% | −111 ± 34 | 307 |
| Average of LASSO and neural network | 335 | 1.8% | −103 ± 37 | 313 |
| Average of all five | 337 | 1.8% | −102 ± 38 | 316 |
| Average of the four tuned models | 349 | 1.9% | −90 ± 43 | 325 |
| LASSO, tuned | 359 | 1.9% | −80 ± 38 | 348 |
| Neural network, tuned | 361 | 1.9% | −78 ± 39 | 333 |
| LASSO | 376 | 2.0% | −63 ± 41 | 361 |
| CatBoost, tuned | 398 | 2.1% | −40 ± 50 | 388 |
| Neural network | 403 | 2.2% | −36 ± 44 | 401 |
| LightGBM, tuned | 410 | 2.2% | −29 ± 58 | 407 |
| CatBoost | 413 | 2.2% | −25 ± 53 | 433 |
| Chronos-2 | 426 | 2.3% | −12 ± 43 | 404 |
| **PSE forecast** | 439 | 2.4% |  | 407 |
| LightGBM | 457 | 2.4% | +19 ± 56 | 461 |
| XGBoost | 476 | 2.5% | +38 ± 56 | 537 |
| Random Forest | 510 | 2.7% | +72 ± 63 | 503 |
| Hong, short history | 703 | 3.7% | +264 ± 95 | 650 |
| Hong regression | 790 | 4.1% | +351 ± 183 | 2,050 |
| **Same hour last week** | 987 | 5.3% |  | 966 |
<!-- /test -->

<!-- metrics -->
| Model | RMSE, MW | Bias, MW | MAE relative to last week |
| --- | ---: | ---: | ---: |
| Average of LASSO, neural network and Chronos-2 | 437 | −51 | 0.33 |
| Average of LASSO and neural network | 448 | −81 | 0.34 |
| Average of all five | 456 | −59 | 0.34 |
| Average of the four tuned models | 475 | −76 | 0.35 |
| LASSO, tuned | 472 | −102 | 0.36 |
| Neural network, tuned | 480 | −60 | 0.37 |
| LASSO | 498 | −121 | 0.38 |
| CatBoost, tuned | 551 | −63 | 0.40 |
| Neural network | 527 | −163 | 0.41 |
| LightGBM, tuned | 572 | −79 | 0.42 |
| CatBoost | 570 | −41 | 0.42 |
| Chronos-2 | 579 | +9 | 0.43 |
| PSE forecast | 580 | +184 | 0.44 |
| LightGBM | 626 | −55 | 0.46 |
| XGBoost | 648 | −75 | 0.48 |
| Random Forest | 704 | −103 | 0.52 |
| Hong, short history | 890 | −421 | 0.71 |
| Hong regression | 1,214 | −377 | 0.80 |
| Same hour last week | 1,453 | −71 | 1.00 |
<!-- /metrics -->

</details>

### Month by month

<!-- months -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/months-dark.png">
  <img alt="Error of each model minus the error of PSE, for each month of 2026" src="docs/figures/months-light.png">
</picture>
<!-- /months -->

The average beats PSE in every month, by the least in October and by the most in July and December.
The two boosting models were far behind PSE in January, just as in January 2025.

PSE forecast too much demand in 2026, by 184 MW on average and by more than 500 MW in July and
December. After the test I checked how much of my lead comes from that:

- If I subtract the average PSE error of the last 28 known days from its forecast, PSE gets to 423
  MW.
- Without July and December it is 332 MW for my average and 411 MW for PSE.

So it explains only a part. I did both checks after seeing the 2026 results, so they are not part of
the test.

### Hour by hour

<!-- hours -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hours-dark.png">
  <img alt="Mean absolute error of PSE, the average and its three models by hour of the day" src="docs/figures/hours-light.png">
</picture>
<!-- /hours -->

Everyone struggles around noon, including PSE. My average is ahead at every hour, by 80 to 170 MW,
and the most in the morning. It is also better than each of its three models at every hour except
17:00, where LASSO is 2 MW ahead.

### Holidays

<!-- holidays -->
| MAE, MW | Special 2026 | Ordinary 2026 | Special 2025 | Ordinary 2025 |
| --- | ---: | ---: | ---: | ---: |
| Average of three | 463 | 316 | 444 | 290 |
| Neural network | 487 | 351 | 462 | 317 |
| LASSO | 490 | 348 | 500 | 330 |
| **PSE forecast** | 498 | 434 | 458 | 401 |
| LightGBM | 525 | 401 | 578 | 387 |
| CatBoost | 531 | 387 | 546 | 369 |
| Chronos-2 | 829 | 393 | 779 | 359 |
<!-- /holidays -->

Special days are public holidays, the days just before and after them, bridge days and the time
around Christmas and New Year. There were 39 of them in 2025 and 27 in the 2026 test, which ends
before Christmas. On these days it is a tie with PSE in both years. The gap of 35 MW in 2026 can
easily be chance with so few days. My advantage comes from ordinary days. Chronos-2 is much worse on
special days. It gets a holiday calendar, but not the patterns from 2015 to 2019.

These days were the weak spot of my first version, so I added the older demand. I use it only to
learn how far each kind of holiday falls below an ordinary day.

## How I got there

Everything in this part is about 2025, the year I used for all the choices.

LASSO, the neural network and the tree models all get the same inputs. These are demand from
previous days and from the morning of the forecast, the profile of a typical day, the calendar with
holidays, the weather forecast and expected solar output. I train them again on the first day of
each month. LASSO is a separate linear model for each hour, and the neural network is an average of
five small ones. Chronos-2 gets past demand, the weather and the calendar directly.

### Default settings

<!-- models -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/models-dark.png">
  <img alt="Mean absolute error of each model with and without the weather forecast" src="docs/figures/models-light.png">
</picture>
<!-- /models -->

I ran every model twice, with and without the weather forecast and the solar output I expect from
it. The neural network suffers most without them. For Chronos-2 the second run is past demand alone,
without the calendar. These are not my very first numbers, because I repeated the run after adding
the holiday patterns and a few other inputs.

"Hong, short history" is based on a classic benchmark by Tao Hong, a regression on calendar and
temperature that doesn't look at past demand. The original needs at least a full year of data and I
had half a year at the start, so it fell apart (2,050 MW) and doesn't fit on this chart. My version
leaves out the trend and the monthly levels.

In January 2025 the tree models came out far too low, probably because they had only seen mid-July
to December. I didn't want that one month to decide, so I made the choices below on February to
December. I added this rule after seeing the first results.

<details>
<summary>The numbers behind the chart</summary>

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

</details>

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
because it already picks its own penalty during training. The best settings also give older days
less weight, with a half-life of 90 days for the neural network and 365 for the rest. Averaging the
three models then took about 24 MW more off the best single one.

<details>
<summary>What else I tried</summary>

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

</details>

## How I keep it fair

The forecast for a given day is made at 09:00 the day before, when PSE publishes its own. At that
point I know demand up to 08:00, solar output up to three days before the target day and a weather
forecast made at least 48 hours ahead. The PSE forecast is not an input to any model in the tables.
The tests overwrite everything after 09:00 and check that no input changes.

I wrote the rules down in [docs/protocol.md](docs/protocol.md) before training the first model, and
later changes are listed at the bottom of that file. The biggest one is that I added some inputs,
including the holiday history, after looking at the 2025 errors. That is why the 2025 numbers may be
a bit optimistic and why 2026 is the result that counts. I froze the settings in a commit before the
test, and the code refuses to run it a second time.

Three things I can't fix:

- The data starts in June 2024, when PSE changed what it publishes, so for the first half of 2025
  the models meet each season for the first time.
- PSE overwrites old values. For the morning before the forecast I use the corrected demand, while
  at 09:00 only preliminary numbers were available, which may help me. The PSE forecast I downloaded
  may be a later version, which would help PSE. I can't measure either.
- Chronos-2 came out in October 2025, so it may have seen some 2025 demand in its own training. It
  can't have seen 2026.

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
of the tuning are already in `reports/`, so you can skip those four lines. The `chronos` step is
written for a Mac with Apple Silicon, and `final` needs its result. `uv run pytest` runs the tests.

The 2026 test is the stage `holdout --frozen`. It refuses to start as long as `reports/holdout_2026`
has a result, so the 2026 tables and charts stay as they are.

## Data

- Demand, solar output and the PSE forecast come from PSE S.A., through the [PSE
  API](https://api.raporty.pse.pl/), downloaded on 25 December 2026. I processed them, mostly by
  averaging to full hours and computing errors. PSE allows [reuse of the information on its
  website](https://www.pse.pl/bip/ponowne-wykorzystanie-informacji-publicznej) if you name the
  source and the date. That page doesn't mention the API by name.
- Polish demand from 2015 to 2019 comes from Open Power System Data. 2020. *Data Package Time
  series*. Version 2020-10-06. <https://doi.org/10.25832/time_series/2020-10-06>. The primary source
  is the ENTSO-E Transparency Platform. I found no open licence for it, and actual demand is not on
  the [ENTSO-E
  list](https://transparencyplatform.zendesk.com/hc/en-us/articles/40921911218961-Legal-Terms-and-Conditions)
  of freely reusable data. So I only compute holiday ratios from it.
- [Weather data by Open-Meteo.com](https://open-meteo.com/), under [CC BY
  4.0](https://creativecommons.org/licenses/by/4.0/). I average three weather models (ICON, ECMWF
  IFS and GFS) over 12 Polish cities, with temperature weighted by population. The free API is for
  non-commercial use.
- [Chronos-2](https://huggingface.co/amazon/chronos-2) is published by Amazon under Apache 2.0.

The raw files are not in this repo. The code is under the [MIT licence](LICENSE).
