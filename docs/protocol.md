# Test protocol

Written on 2026-12-25, before any model was trained. Changes made later are listed at the bottom.

## The task

Forecast hourly electricity demand of the Polish power system (KSE) for every hour of day D.
The forecast is issued on D-1 at 09:00 Warsaw time. PSE, the grid operator, publishes its own
forecast for day D at the same hour, so both sides work with the same clock.

## What is known at 09:00 on D-1

| Input | Used up to | Why |
| --- | --- | --- |
| Actual demand | D-1, hour 07:00-08:00 | PSE updates quarter-hourly actuals during the day with a short lag |
| Solar generation | D-3 | Settled values appear the next night, one spare day added |
| Weather for day D | forecast made at least 48 h before each hour | A 24 h old forecast for D 18:00 would come from D-1 18:00, after the issue time |
| Weather for D-1 | forecast made at least 24 h before each hour | Same reasoning |
| Weather up to D-2 | latest model run | Already in the past |
| Demand from 2015 to 2019 | all of it | Long past. Only used to see how much demand drops on holidays |
| PSE forecast for D | not used as a feature | It is the benchmark. One separate experiment blends it in and is labelled as such |

## How the data is split

The idea is simple. A model learns from the past, forecasts days it has never seen, and I compare
that with what really happened.

| Period | Role |
| --- | --- |
| 2024-07-12 to 2024-12-30 | First training data. It starts four weeks after the first PSE record, because the longest lag needs them |
| 2025 | Backtest. Every choice is made here, on February to December: features, target transform, sample weights, hyperparameters and which models go into the average |
| 2026-01-01 to 2026-12-20 | Hold-out test, 354 days. Scored once, after the settings are frozen. All models are reported, including the ones that lost |

In both years the test moves forward month by month. On the first day of each month every model is
trained again on all the days known at that moment, and then forecasts the whole month. For
example, the forecasts for May 2026 come from a model trained on days up to 2026-04-29. So the
model does learn from early 2026 before it forecasts late 2026, as it would in real use, but never
from the month it is forecasting or anything after it. The settings stay the same all year.

The code enforces this. Scoring any day of 2026 raises an error unless it is asked for explicitly,
training stops two days before the first forecast day, and tests check both.

Chronos-2 is not trained on this data at all. Its weights were published on 2025-10-30, so they
cannot contain anything from 2026. They may have seen public series that overlap with 2025, so its
2025 result deserves less trust than its 2026 result.

## Metrics

MAE in MW is the main metric and the tuning objective. MAPE, RMSE, bias and MAE relative to the
seasonal naive forecast (same hour a week earlier) are reported next to it. Differences between
models are tested with a Diebold-Mariano test on daily mean absolute errors with a
Newey-West variance, because errors within a day are strongly correlated.

## Changes after the fact

- 2026-12-26: choices on 2025 are made on February to December. January is still scored and shown.
  In January the models have trained on less than six months and have never seen a winter, so that
  month decides the ranking on its own. I made this change after seeing the first 2025 results,
  not before.
- 2026-12-26: I added three feature groups (`special_days`, `level`, `vs_typical_weather`) after
  looking at the errors of the first 2025 run. It was weakest on bridge days, around Christmas and
  on days whose lags came from holidays. The seasonal columns became a separate group at the same
  time, so that they could be tested on their own.
- 2026-12-26: I added a version of Hong's regression for short histories, without a trend and with
  a smooth yearly cycle instead of months. The original needs a full year of data and fails without
  it. Both versions stay in the tables.
- 2026-12-26: I added holiday patterns from 2015 to 2019 (group `holiday_history`). My demand data
  starts in June 2024, so on 2025 the models met their first Easter and first May weekend without
  ever having seen one, and those days had the largest errors. The older data comes from Open Power
  System Data. I take only ratios from it, for example that Easter Saturday is about 11% below an
  ordinary Saturday.
- 2026-12-26: a review found two mistakes in the new holiday features, and I fixed both. Days around
  a holiday that falls on a Sunday were treated as special, although nobody gets a day off then. The
  lag days compared a holiday with a Sunday instead of the same weekday, so a holiday in the middle
  of the week looked almost ordinary. After the fix I reran every 2025 stage that uses the features
  and tuned all four models again. 2026 stayed closed.
- 2026-12-26: I fixed what counts as the main result before opening 2026. It is the MAE over the
  whole 2026 period of the plain average of LASSO, the neural network and Chronos-2. The code now
  runs that test once, from a clean commit, and refuses to repeat it.
- 2026-12-26: the original plan had a third stage, a forward test that would publish forecasts from
  2026-12-27 before each day started. I dropped it, because I want to finish this project now. What
  I wanted from it, forecasts for days the model has never seen, is what the 2026 test does.
- 2026-12-26: I described the split in more detail, including the monthly retraining in 2026. The
  rules did not change. No error on 2026 had been computed at that point. The only things I had
  looked at were counts of missing values and the range of the weather columns.
- 2026-12-26: I froze the settings. They are the best trials in `reports/backtest_2025/tune_*.csv`
  and the 70 features in `CHOSEN`. The 2026 test runs from the commit that adds this line.

## Known limits

- The PSE API returns the latest version of its data. At 09:00 the real operator screen shows
  preliminary demand for the same morning, while my features use the values as corrected later.
- For the same reason I cannot confirm that the archived PSE forecast is the one from 09:00 on D-1
  and not a later update.
