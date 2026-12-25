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
| PSE forecast for D | not used as a feature | It is the benchmark. One separate experiment blends it in and is labelled as such |

## Three stages

1. **Backtest, 2025.** Walk-forward with an expanding window and a refit on the first day of each
   month. Every choice is made here, meaning features, target transform, sample weights,
   hyperparameters and ensemble members.
2. **Hold-out test, 2026-01-01 to 2026-12-20.** Same walk-forward. Scored once, after the
   configuration is frozen. All models are reported, including the ones that lost.
3. **Forward test, from 2026-12-27.** Dropped, see the changes below. The frozen model writes a
   forecast to `forward/` before the delivery day starts. Past files are never edited. Scoring only
   adds the actuals.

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
- 2026-12-26: there will be no forward test. I want to finish this project now instead of running it
  for another month. The 2026 hold-out year is therefore the only test on data that played no part
  in the choices.

## Known limits

- The PSE API returns the latest version of its data. At 09:00 the real operator screen shows
  preliminary demand for the same morning, while my features use the values as corrected later.
- For the same reason I cannot confirm that the archived PSE forecast is the one from 09:00 on D-1
  and not a later update.
