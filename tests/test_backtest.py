import numpy as np
import pandas as pd
import pytest

from kse_bench import backtest
from kse_bench.backtest import Setup, fit_window, walk_forward
from kse_bench.config import check_period
from kse_bench.experiments import claim_holdout, same_result
from kse_bench.features import build_features, feature_names
from kse_bench.models import MODELS, make_model


@pytest.fixture(scope="module")
def table(demand, weather) -> pd.DataFrame:
    days = pd.date_range("2025-02-15", "2025-06-30", freq="D")
    return build_features(demand, weather, days).join(demand.rename(columns={"load": "actual"}))


def test_hold_out_year_is_closed():
    check_period("2025-12-31")
    with pytest.raises(PermissionError):
        check_period("2026-01-01")
    check_period("2026-01-01", frozen=True)


def test_training_stops_two_days_before_the_first_forecast_day(table):
    window = fit_window(table, pd.Timestamp("2025-05-01"))
    assert window.day.max() == pd.Timestamp("2025-04-29")


def test_later_actuals_do_not_change_earlier_forecasts(table):
    setup = Setup("lightgbm", tuple(feature_names()), {"n_estimators": 20}, anchor="lag7")
    clean = walk_forward(table, setup, "2025-05-01", "2025-05-31", jobs=1)
    broken = table.copy()
    broken.loc[broken.day >= "2025-04-30", "actual"] = 1e6
    dirty = walk_forward(broken, setup, "2025-05-01", "2025-05-31", jobs=1)
    pd.testing.assert_series_equal(clean, dirty)


@pytest.mark.parametrize("name", MODELS)
def test_every_model_beats_a_constant(table, name):
    small = {"forest": {"n_estimators": 20}, "catboost": {"iterations": 100}, "mlp": {"members": 1}}
    train = table[table.day < "2025-06-01"].dropna(subset=["actual"])
    score = table[table.day >= "2025-06-01"].dropna(subset=["actual"])
    columns = feature_names()
    model = make_model(name, **small.get(name, {}))
    model.fit(train[columns], train.actual.to_numpy(), np.ones(len(train)))
    error = np.abs(model.predict(score[columns]) - score.actual).mean()
    assert error < 0.5 * np.abs(train.actual.mean() - score.actual).mean()


def test_scoreboard_contains_both_references(table):
    forecast = table.actual.dropna() + 10
    board = backtest.scoreboard(table, {"mine": forecast})
    assert board.index.tolist() == ["naive (same hour last week)", "PSE", "mine"]
    assert np.isclose(board.loc["mine", "MAE"], 10)


def test_hold_out_runs_once_and_from_one_commit(tmp_path):
    reports, work = tmp_path / "reports", tmp_path / "work"
    claim_holdout(reports, work, "abc")
    claim_holdout(reports, work, "abc")  # an interrupted run may continue
    with pytest.raises(RuntimeError, match="started from abc"):
        claim_holdout(reports, work, "def")
    reports.mkdir()
    (reports / "holdout.csv").touch()
    with pytest.raises(RuntimeError, match="scored once"):
        claim_holdout(reports, work, "abc")


def test_settings_tuned_on_old_features_are_refused():
    same_result(350.001, 350.0, "lasso")
    with pytest.raises(RuntimeError, match="run tune and final again"):
        same_result(352.0, 350.0, "lasso")
