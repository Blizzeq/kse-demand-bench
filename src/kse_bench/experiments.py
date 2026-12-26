"""The 2025 backtest, step by step. Run `python -m kse_bench.experiments <stage>`.

Stages, in the order the choices were made: defaults, chronos, groups, anchors, weights, tune,
final. Each one writes a CSV to `reports/backtest_2025/` and its forecasts to `data/processed/`.
The last stage, holdout, scores 2026 once and only after the settings are frozen.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import optuna
import pandas as pd

from .backtest import ALL_FEATURES, NO_WEATHER, Setup, load_table, scoreboard, walk_forward
from .config import (
    PROCESSED_DIR,
    REPORTS_DIR,
    ROOT,
    SELECTION_START,
    TEST_END,
    TEST_START,
    VALIDATION_END,
    VALIDATION_START,
)
from .features import GROUPS, feature_names
from .metrics import daily_mae, diebold_mariano
from .models import MODELS
from .special_days import day_keys

OUT = REPORTS_DIR / "backtest_2025"


def run_all(
    table: pd.DataFrame,
    setups: dict[str, Setup],
    start: str = VALIDATION_START,
    end: str = VALIDATION_END,
    frozen: bool = False,
) -> dict[str, pd.Series]:
    forecasts = {}
    for name, setup in setups.items():
        begin = time.time()
        forecasts[name] = walk_forward(table, setup, start, end, frozen)
        error = (forecasts[name] - table.actual).abs().mean()
        print(f"{name:45s} MAE {error:7.1f}  {time.time() - begin:5.1f} s", flush=True)
    return forecasts


def save(
    stage: str, table: pd.DataFrame, forecasts: dict[str, pd.Series], folder: Path = OUT
) -> pd.DataFrame:
    folder.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(forecasts).to_parquet(PROCESSED_DIR / f"{folder.name}_{stage}.parquet")
    board = scoreboard(table, forecasts)
    board.round(4).to_csv(folder / f"{stage}.csv", index_label="model")
    return board


def default_setups() -> dict[str, Setup]:
    setups = {}
    for model in MODELS:
        setups[model] = Setup(model, ALL_FEATURES)
        setups[f"{model}, no weather"] = Setup(model, NO_WEATHER)
    return setups


def defaults(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Every model with library defaults on the same columns, with and without weather."""
    return run_all(table, default_setups())


def chronos(table: pd.DataFrame) -> dict[str, pd.Series]:
    subprocess.run([sys.executable, "-m", "kse_bench.foundation"], check=True)
    raw = pd.read_parquet(PROCESSED_DIR / "chronos_raw.parquet")
    return {str(name): raw[name] for name in raw}


STEP_MODELS = ("lasso", "lightgbm", "catboost")


def groups(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Add feature groups one at a time, then remove each one from the full set."""
    setups = {}
    names = list(GROUPS)
    for model in STEP_MODELS:
        for count in range(2, len(names) + 1):
            label = f"{model} + {names[count - 1]}"
            setups[label] = Setup(model, tuple(feature_names(*names[:count])))
        for dropped in names[1:]:
            kept = [n for n in names if n != dropped]
            setups[f"{model} without {dropped}"] = Setup(model, tuple(feature_names(*kept)))
        for pair in (("season", "lags"), ("season", "weather_change")):
            kept = [n for n in names if n not in pair]
            label = f"{model} without {' and '.join(pair)}"
            setups[label] = Setup(model, tuple(feature_names(*kept)))
    return run_all(table, setups)


# Seasonal columns are left out because of the groups stage. With a short history they mostly say
# "recent", and LASSO then extrapolates them into months it has never seen. The trees change by less
# than 10 MW from February on, so all models keep the same columns.
CHOSEN = tuple(feature_names(*[g for g in GROUPS if g != "season"]))

ANCHORS = (None, "lag7", "lag_recent", "typical", "expected")
ANCHOR_MODELS = ("lasso", "forest", "xgboost", "lightgbm", "catboost", "mlp")


def anchors(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Predict demand itself, or its difference from a reference value known at issue time."""
    return run_all(
        table,
        {
            f"{model} minus {anchor or 'nothing'}": Setup(model, CHOSEN, anchor=anchor)
            for model in ANCHOR_MODELS
            for anchor in ANCHORS
        },
    )


# The anchors stage showed no gain above 3 MW once the seasonal columns were gone, so from here on
# every model predicts demand itself.
FINALISTS = ("lasso", "lightgbm", "catboost", "mlp")


def weights(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Let older rows count less. The half-life is in days."""
    return run_all(
        table,
        {
            f"{model}, half-life {half_life or 'none'}": Setup(model, CHOSEN, half_life=half_life)
            for model in FINALISTS
            for half_life in (None, 365, 180, 90, 45)
        },
    )


HIDDEN = {"32": (32,), "64": (64,), "128": (128,), "64-32": (64, 32), "128-64": (128, 64)}


def suggest(model: str, trial: optuna.Trial) -> dict[str, Any]:
    """Search space of one model."""
    if model == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 63, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 80, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "subsample": trial.suggest_float("subsample", 0.4, 1.0),
            "subsample_freq": 1,
            "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 50, log=True),
            "objective": trial.suggest_categorical("objective", ["l1", "l2"]),
        }
    if model == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 300, 1500, log=True),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "depth": trial.suggest_int("depth", 3, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 0.5, 30, log=True),
            "rsm": trial.suggest_float("rsm", 0.2, 1.0),
            "subsample": trial.suggest_float("subsample", 0.4, 1.0),
        }
    if model == "mlp":
        return {
            "hidden_layer_sizes": HIDDEN[trial.suggest_categorical("hidden", list(HIDDEN))],
            "alpha": trial.suggest_float("alpha", 1e-4, 10, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 3e-4, 1e-2, log=True),
            "max_iter": trial.suggest_int("max_iter", 20, 300, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        }
    if model == "lasso":
        return {
            "one_standard_error": trial.suggest_categorical("one_standard_error", [False, True])
        }
    raise ValueError(model)


def tune(table: pd.DataFrame, model: str, trials: int, jobs: int) -> None:
    """Optuna search on the backtest MAE from February to December. Every trial is kept."""
    selection = table.day >= SELECTION_START

    def objective(trial: optuna.Trial) -> float:
        half_life = trial.suggest_categorical("half_life", [0, 365, 180, 90])  # 0 means none
        setup = Setup(model, CHOSEN, suggest(model, trial), half_life=half_life or None)
        error = (walk_forward(table, setup, jobs=jobs) - table.actual).abs()
        trial.set_user_attr("mae_year", float(error.mean()))
        return float(error[selection].mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=7, multivariate=True))
    study.optimize(objective, n_trials=trials)
    rows = [
        {"MAE Feb-Dec": t.value, "MAE": t.user_attrs["mae_year"], **t.params} for t in study.trials
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"tune_{model}.csv", index_label="trial")
    print(model, round(study.best_value, 1), study.best_params, flush=True)


def tuned_setup(model: str, column: str = "MAE Feb-Dec") -> Setup:
    """The best trial of a finished search, by the given column."""
    # Without this option pandas may change the last digit, and trees react even to that.
    trials = pd.read_csv(OUT / f"tune_{model}.csv", float_precision="round_trip")
    best = trials.iloc[int(trials[column].argmin())].drop(["trial", "MAE", "MAE Feb-Dec"]).to_dict()
    half_life = best.pop("half_life")
    params = {
        str(k): int(v) if isinstance(v, float) and v.is_integer() else v for k, v in best.items()
    }
    if "hidden" in params:
        params["hidden_layer_sizes"] = HIDDEN[str(params.pop("hidden"))]
    if model == "lightgbm":
        params["subsample_freq"] = 1
    return Setup(model, CHOSEN, params, half_life=float(half_life) or None)


def _average(parts: list[pd.Series]) -> pd.Series:
    return pd.concat(parts, axis=1).mean(axis=1)


def with_averages(tuned: dict[str, pd.Series], chronos_2: pd.Series) -> dict[str, pd.Series]:
    """Tuned models, zero-shot Chronos-2 and their plain averages, without fitted weights."""
    lasso, mlp = tuned["lasso, tuned"], tuned["mlp, tuned"]
    return tuned | {
        "chronos-2": chronos_2,
        "average of lasso and mlp": _average([lasso, mlp]),
        "average of four trained models": _average(list(tuned.values())),
        "average of all five": _average([*tuned.values(), chronos_2]),
        "average of lasso, mlp and chronos-2": _average([lasso, mlp, chronos_2]),
    }


def final(table: pd.DataFrame) -> dict[str, pd.Series]:
    tuned = run_all(table, {f"{m}, tuned": tuned_setup(m) for m in FINALISTS})
    raw = pd.read_parquet(PROCESSED_DIR / "chronos_raw.parquet")
    return with_averages(tuned, raw["chronos-2"])


MAIN_MODEL = "average of lasso, mlp and chronos-2"


def blend_with_pse(table: pd.DataFrame, forecast: pd.Series) -> dict[str, pd.Series]:
    """A separate experiment. It uses the PSE forecast, so it is not one of the competing models."""
    pse = table.loc[forecast.index].pse
    return {MAIN_MODEL: forecast, "main model averaged with PSE": _average([forecast, pse])}


def current_commit() -> str:
    """The commit in use. Refuses to go on when the working tree has changes."""

    def git(*command: str) -> str:
        done = subprocess.run(["git", *command], cwd=ROOT, check=True, capture_output=True)
        return done.stdout.decode().strip()

    if git("status", "--porcelain"):
        raise RuntimeError("commit all changes first, the hold-out test runs from a clean commit")
    return git("rev-parse", "HEAD")


def claim_holdout(reports: Path, work: Path, commit: str) -> None:
    """Allow one hold-out run. An interrupted run may continue, but only from the same commit."""
    if (reports / "holdout.csv").exists():
        raise RuntimeError(f"{reports} already has a result, 2026 is scored once")
    marker = work / "commit.txt"
    if marker.exists() and marker.read_text() != commit:
        raise RuntimeError(f"a run was started from {marker.read_text()}, not from {commit}")
    work.mkdir(parents=True, exist_ok=True)
    marker.write_text(commit)


def same_result(found: float, stored: float, model: str) -> None:
    if abs(found - stored) > 0.01:
        raise RuntimeError(
            f"{model} gives {found:.2f} MW on 2025, the search stored {stored:.2f}. The features, "
            "the data or the code changed after tuning, so run tune and final again"
        )


def check_tuning_is_current() -> None:
    """Repeat the winning settings on 2025. They must give the error stored by the search."""
    table = load_table()
    selection = table.day >= SELECTION_START
    for model in FINALISTS:
        stored = pd.read_csv(OUT / f"tune_{model}.csv")["MAE Feb-Dec"].min()
        error = (walk_forward(table, tuned_setup(model)) - table.actual).abs()
        same_result(float(error[selection].mean()), stored, model)


def holdout(
    start: str = TEST_START,
    end: str = TEST_END,
    reports: Path = REPORTS_DIR / "holdout_2026",
    work: Path = PROCESSED_DIR / "holdout_2026",
) -> None:
    """The one scoring of 2026: every model with defaults, the tuned ones and the averages.

    Nothing here chooses anything. Forecasts are stored model by model and errors are computed
    only when all of them are ready, so nobody can stop halfway because of a result.
    """
    commit = current_commit()
    check_tuning_is_current()
    claim_holdout(reports, work, commit)
    raw_path = work / "chronos.parquet"
    if not raw_path.exists():
        period = ["--start", start, "--end", end, "--frozen", "--out", str(raw_path)]
        subprocess.run([sys.executable, "-m", "kse_bench.foundation", *period], check=True)
    raw = pd.read_parquet(raw_path)
    table = load_table(end=end, frozen=True)
    tuned = {f"{m}, tuned": tuned_setup(m) for m in FINALISTS}
    forecasts = {}
    for name, setup in (default_setups() | tuned).items():
        path = work / f"{name}.parquet"
        if not path.exists():
            walk_forward(table, setup, start, end, frozen=True).to_frame("mw").to_parquet(path)
        forecasts[name] = pd.read_parquet(path).mw
        print(f"{name} ready", flush=True)
    forecasts["chronos-2, no weather"] = raw["chronos-2, no weather"]
    forecasts |= with_averages({name: forecasts[name] for name in tuned}, raw["chronos-2"])
    versus = against_pse(table, forecasts)
    blend = scoreboard(table, blend_with_pse(table, forecasts[MAIN_MODEL]))
    board = save("holdout", table, forecasts, folder=reports)
    versus.round(4).to_csv(reports / "holdout_vs_pse.csv", index_label="model")
    blend.round(4).to_csv(reports / "blend_with_pse.csv", index_label="model")
    days = by_day_type(table, forecasts)
    days.round(2).to_csv(reports / "holdout_by_day_type.csv", index_label="model")
    (reports / "commit.txt").write_text(commit + "\n")
    print(board.round(2).to_string(), versus.round(3).to_string(), sep="\n\n")


def against_pse(table: pd.DataFrame, forecasts: dict[str, pd.Series]) -> pd.DataFrame:
    """Mean difference in daily MAE to the PSE forecast with a Diebold-Mariano p-value."""
    known = table.loc[next(iter(forecasts.values())).index]
    pse = daily_mae(known.actual, known.pse, known.day)
    periods = {"year": known.day.min(), "Feb-Dec": known.day.min().replace(month=2)}
    rows: dict[str, dict[str, float]] = {}
    for name, series in forecasts.items():
        loss = daily_mae(known.actual, series.loc[known.index], known.day)
        rows[name] = {}
        for label, first in periods.items():
            statistic, p_value = diebold_mariano(loss[first:], pse[first:])
            rows[name] |= {
                f"diff {label}": (loss[first:] - pse[first:]).mean(),
                f"DM {label}": statistic,
                f"p {label}": p_value,
            }
        rows[name]["days better"] = float((loss < pse).mean())
    return pd.DataFrame(rows).T


def by_day_type(table: pd.DataFrame, forecasts: dict[str, pd.Series]) -> pd.DataFrame:
    """MAE on special days, as `special_days.day_keys` names them, and on all the others."""
    known = table.loc[next(iter(forecasts.values())).index]
    names = day_keys(pd.DatetimeIndex(known.day.unique()))
    special = known.day.map(names != "").to_numpy(dtype=bool)
    later = (known.day.dt.month > 1).to_numpy()
    masks = {
        "special days": special,
        "ordinary days": ~special,
        "special days, Feb-Dec": special & later,
        "ordinary days, Feb-Dec": ~special & later,
    }
    rows = {"naive (same hour last week)": known.lag7, "PSE": known.pse} | forecasts
    errors = pd.DataFrame(rows).sub(known.actual, axis=0).abs()
    board = pd.DataFrame({label: errors[mask].mean() for label, mask in masks.items()})
    board.loc["number of days"] = [known.day[mask].nunique() for mask in masks.values()]
    return board


def main(argv: Iterable[str] | None = None) -> None:
    stages: dict[str, Callable[[pd.DataFrame], dict[str, pd.Series]]] = {
        "defaults": defaults,
        "chronos": chronos,
        "groups": groups,
        "anchors": anchors,
        "weights": weights,
        "final": final,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[*stages, "tune", "holdout"])
    parser.add_argument("--model", choices=FINALISTS, help="tune only this model")
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--frozen", action="store_true", help="the settings are final")
    args = parser.parse_args(None if argv is None else list(argv))
    if args.stage == "holdout":
        if not args.frozen:
            parser.error("the 2026 year is scored once, add --frozen when the settings are final")
        holdout()
        return
    table = load_table()
    if args.stage == "tune":
        for model in [args.model] if args.model else FINALISTS:
            tune(table, model, args.trials, args.jobs)
        return
    forecasts = stages[args.stage](table)
    print(save(args.stage, table, forecasts).round(2).to_string())
    if args.stage == "final":
        versus = against_pse(table, forecasts)
        versus.round(4).to_csv(OUT / "final_vs_pse.csv", index_label="model")
        print(versus.round(3).to_string())
        days = by_day_type(table, forecasts)
        days.round(2).to_csv(OUT / "final_by_day_type.csv", index_label="model")
        print(days.round(1).to_string())
        blend = scoreboard(table, blend_with_pse(table, forecasts[MAIN_MODEL]))
        blend.round(4).to_csv(OUT / "blend_with_pse.csv", index_label="model")
        print(blend.round(2).to_string())


if __name__ == "__main__":
    main()
