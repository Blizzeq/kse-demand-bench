from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kse_bench import figures
from kse_bench.metrics import summary


def _raw(series: pd.DataFrame) -> pd.DataFrame:
    """Hourly values as the quarter-hourly rows the PSE API returns."""
    quarters = pd.DataFrame(np.repeat(series.to_numpy(), 4, axis=0), columns=series.columns)
    end = np.repeat(series.index.tz_localize(None).to_numpy(), 4)
    minutes = np.tile([15, 30, 45, 60], len(series)).astype("timedelta64[m]")
    return quarters.assign(dtime_utc=(end + minutes).astype("datetime64[s]").astype(str))


@pytest.fixture
def source(tmp_path: Path, demand: pd.DataFrame) -> Path:
    """A checkout with one finished stage in the layout `kse_bench.experiments` writes."""
    for folder in ("data/raw", "data/processed", "reports/backtest_2025"):
        (tmp_path / folder).mkdir(parents=True)
    renamed = demand.rename(columns={"load": "load_actual", "pse": "load_fcst"})
    _raw(renamed[["load_actual", "load_fcst"]]).to_parquet(
        tmp_path / "data/raw/pse_kse-load.parquet"
    )
    _raw(demand[["pv"]]).to_parquet(tmp_path / "data/raw/pse_his-wlk-cal.parquet")
    _save(tmp_path, "defaults", demand, {"lasso": 50, "lasso, no weather": 90, "catboost": 70,
                                         "mlp": 60, "hong": 4000})  # fmt: skip
    return tmp_path


def _save(root: Path, stage: str, demand: pd.DataFrame, noise: dict[str, float],
          fixed: dict[str, pd.Series] | None = None) -> None:  # fmt: skip
    rng = np.random.default_rng(0)
    # Starts in January, which is reported separately, and covers the 23-hour day in March.
    known = demand.loc["2025-01-14 23:00":"2025-04-30 21:00"]
    forecasts = pd.DataFrame({n: known.load + rng.normal(0, s, len(known))
                              for n, s in noise.items()} | (fixed or {}))  # fmt: skip
    local = demand.load.tz_convert("Europe/Warsaw").tz_localize(None)
    local = local[~local.index.duplicated()].reindex(
        pd.date_range(local.index[0], local.index[-1], freq="h")).interpolate()  # fmt: skip
    clock = known.index.tz_convert("Europe/Warsaw").tz_localize(None) - pd.Timedelta("7D")
    naive = pd.Series(local.reindex(clock).to_numpy(), known.index)
    rows = {figures.NAIVE: naive, figures.PSE: known.pse, **forecasts}
    scores = pd.DataFrame({n: summary(known.load, f, naive) for n, f in rows.items()}).T
    scores.round(4).to_csv(root / f"reports/backtest_2025/{stage}.csv", index_label="model")
    forecasts.to_parquet(root / f"data/processed/backtest_2025_{stage}.parquet")


def test_missing_stages_stay_marked_as_not_run(source: Path, tmp_path: Path) -> None:
    blocks = figures.build(source, tmp_path)
    pending = {name for name, body in blocks.items() if body == figures.NOT_RUN}
    assert pending == {"groups_added", "groups_removed", "anchors", "weights"}
    assert (tmp_path / "docs/figures/models.png").exists()


def test_score_table_is_sorted_and_keeps_both_benchmarks(source: Path) -> None:
    stage = figures.load_stage("defaults", source)
    assert stage is not None
    names = [line.split("|")[1].strip(" *") for line in figures.score_table(stage).splitlines()]
    assert names[2:] == ["LASSO per hour", "Neural net (MLP)", "CatBoost", "PSE (grid operator)",
                         "Naive (same hour last week)", "Hong regression",
                         "Chronos-2, zero-shot"]  # fmt: skip
    assert "not run yet" in figures.score_table(stage).splitlines()[-1]


def test_later_mae_leaves_january_out(source: Path) -> None:
    stage = figures.load_stage("defaults", source)
    assert stage is not None
    stage.forecasts.loc[stage.known.day < figures.LATER, "lasso"] = 0
    assert stage.later_mae()["lasso"] < 100 < stage.errors().abs().mean()["lasso"]


def test_group_charts_need_the_same_features_as_the_main_table(
    source: Path, tmp_path: Path, demand: pd.DataFrame
) -> None:
    path = source / "data/processed/backtest_2025_defaults.parquet"
    lasso = pd.read_parquet(path)["lasso"]
    names = {"lasso + lags": 90, "lasso + solar": 50, "lasso without lags": 60}
    _save(source, "groups", demand, names, {"lasso + solar": lasso})
    assert "groups_added.png" in figures.build(source, tmp_path)["groups_added"]
    _save(source, "groups", demand, names)
    assert figures.build(source, tmp_path)["groups_removed"] == figures.OUTDATED


def test_chronos_joins_the_main_table(source: Path, demand: pd.DataFrame) -> None:
    _save(source, "chronos", demand, {"chronos-2": 20, "chronos-2, no weather": 30})
    first, second = (figures.load_stage(n, source) for n in ("defaults", "chronos"))
    assert first is not None
    table = figures.score_table(figures.join_stages(first, second)).splitlines()
    assert table[2].startswith("| Chronos-2") and len(table) == 9


def test_results_from_two_different_runs_are_refused(source: Path) -> None:
    path = source / "reports/backtest_2025/defaults.csv"
    path.write_text(path.read_text().replace("lasso,", "lasso,1", 1))
    with pytest.raises(ValueError, match="disagree"):
        figures.load_stage("defaults", source)


def test_forecasts_for_the_hold_out_year_are_refused(source: Path) -> None:
    path = source / "data/processed/backtest_2025_defaults.parquet"
    forecasts = pd.read_parquet(path)
    forecasts.index = forecasts.index + pd.Timedelta("365D")
    forecasts.to_parquet(path)
    with pytest.raises(PermissionError):
        figures.load_stage("defaults", source)


def test_paired_gap_matches_the_difference_in_mae(source: Path) -> None:
    stage = figures.load_stage("defaults", source)
    assert stage is not None
    mean, half = figures.paired_gap(stage, "lasso", figures.PSE)
    whole_days = stage.errors().abs().groupby(stage.known.day).mean().mean()
    assert mean == pytest.approx(whole_days["lasso"] - whole_days[figures.PSE])
    assert mean + half < 0


def test_option_table_marks_the_best_variant(source: Path, demand: pd.DataFrame) -> None:
    _save(source, "anchors", demand, {"mlp minus nothing": 90, "mlp minus lag7": 40})
    stage = figures.load_stage("anchors", source)
    assert stage is not None
    row = figures.option_table(stage, " minus ", "MAE", figures.ANCHORS).splitlines()[-1]
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[0] == "Neural net (MLP)"
    assert cells[1].count("**") == 0 and cells[2].count("**") == 4


def test_readme_block_is_replaced_and_must_exist() -> None:
    text = "a\n<!-- x -->\nold\n<!-- /x -->\nb"
    assert figures.replace_block(text, "x", "new") == "a\n<!-- x -->\nnew\n<!-- /x -->\nb"
    with pytest.raises(ValueError, match="block"):
        figures.replace_block(text, "y", "new")


def test_readme_has_a_block_for_every_output(source: Path, tmp_path: Path) -> None:
    text = (figures.ROOT / "README.md").read_text(encoding="utf-8")
    for name, body in figures.build(source, tmp_path).items():
        text = figures.replace_block(text, name, body)
