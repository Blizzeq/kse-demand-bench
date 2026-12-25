"""The 2025 backtest, step by step. Run `python -m kse_bench.experiments <stage>`.

Stages, in the order the choices were made: defaults, chronos, groups, anchors, weights, tune,
final. Each one writes a CSV to `reports/backtest_2025/` and its forecasts next to it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from typing import Any

import optuna
import pandas as pd

from .backtest import ALL_FEATURES, NO_WEATHER, Setup, load_table, scoreboard, walk_forward
from .config import PROCESSED_DIR, REPORTS_DIR, SELECTION_START
from .features import GROUPS, feature_names
from .metrics import daily_mae, diebold_mariano
from .models import MODELS

OUT = REPORTS_DIR / "backtest_2025"


def run_all(table: pd.DataFrame, setups: dict[str, Setup]) -> dict[str, pd.Series]:
    forecasts = {}
    for name, setup in setups.items():
        begin = time.time()
        forecasts[name] = walk_forward(table, setup)
        error = (forecasts[name] - table.actual).abs().mean()
        print(f"{name:45s} MAE {error:7.1f}  {time.time() - begin:5.1f} s", flush=True)
    return forecasts


def save(stage: str, table: pd.DataFrame, forecasts: dict[str, pd.Series]) -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(forecasts).to_parquet(PROCESSED_DIR / f"backtest_2025_{stage}.parquet")
    board = scoreboard(table, forecasts)
    board.round(4).to_csv(OUT / f"{stage}.csv", index_label="model")
    return board


def defaults(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Every model with library defaults on the same columns, with and without weather."""
    setups = {}
    for model in MODELS:
        setups[f"{model}"] = Setup(model, ALL_FEATURES)
        setups[f"{model}, no weather"] = Setup(model, NO_WEATHER)
    return run_all(table, setups)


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


# Picked in the anchors stage. LASSO and the neural network are best without one.
ANCHOR: dict[str, str | None] = {"lightgbm": "lag_recent", "catboost": "lag_recent"}
FINALISTS = ("lasso", "lightgbm", "catboost", "mlp")


def weights(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Let older rows count less. The half-life is in days."""
    return run_all(
        table,
        {
            f"{model}, half-life {half_life or 'none'}": Setup(
                model, CHOSEN, anchor=ANCHOR.get(model), half_life=half_life
            )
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
        setup = Setup(model, CHOSEN, suggest(model, trial), ANCHOR.get(model), half_life or None)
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
    pd.DataFrame(rows).round(6).to_csv(OUT / f"tune_{model}.csv", index_label="trial")
    print(model, round(study.best_value, 1), study.best_params, flush=True)


def tuned_setup(model: str, column: str = "MAE Feb-Dec") -> Setup:
    """The best trial of a finished search, by the given column."""
    trials = pd.read_csv(OUT / f"tune_{model}.csv")
    best = trials.iloc[int(trials[column].argmin())].drop(["trial", "MAE", "MAE Feb-Dec"]).to_dict()
    half_life = best.pop("half_life")
    params = {
        str(k): int(v) if isinstance(v, float) and v.is_integer() else v for k, v in best.items()
    }
    if "hidden" in params:
        params["hidden_layer_sizes"] = HIDDEN[str(params.pop("hidden"))]
    if model == "lightgbm":
        params["subsample_freq"] = 1
    return Setup(model, CHOSEN, params, ANCHOR.get(model), float(half_life) or None)


def _average(parts: list[pd.Series]) -> pd.Series:
    return pd.concat(parts, axis=1).mean(axis=1)


def final(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Tuned models and their plain averages."""
    forecasts = run_all(table, {f"{m}, tuned": tuned_setup(m) for m in FINALISTS})
    chronos_2 = pd.read_parquet(PROCESSED_DIR / "backtest_2025_chronos.parquet")["chronos-2"]
    forecasts["chronos-2"] = chronos_2
    trained = [forecasts[f"{m}, tuned"] for m in FINALISTS]
    forecasts["average of lasso and mlp"] = _average([trained[0], trained[3]])
    forecasts["average of four trained models"] = _average(trained)
    forecasts["average of all five"] = _average([*trained, chronos_2])
    forecasts["average of lasso, mlp and chronos-2"] = _average([trained[0], trained[3], chronos_2])
    return forecasts


def against_pse(table: pd.DataFrame, forecasts: dict[str, pd.Series]) -> pd.DataFrame:
    """Mean difference in daily MAE to the PSE forecast with a Diebold-Mariano p-value."""
    known = table.loc[next(iter(forecasts.values())).index]
    pse = daily_mae(known.actual, known.pse, known.day)
    rows: dict[str, dict[str, float]] = {}
    for name, series in forecasts.items():
        loss = daily_mae(known.actual, series.loc[known.index], known.day)
        rows[name] = {}
        for label, first in (("2025", "2025-01-01"), ("Feb-Dec", SELECTION_START)):
            statistic, p_value = diebold_mariano(loss[first:], pse[first:])
            rows[name] |= {
                f"diff {label}": (loss[first:] - pse[first:]).mean(),
                f"DM {label}": statistic,
                f"p {label}": p_value,
            }
        rows[name]["days better"] = float((loss < pse).mean())
    return pd.DataFrame(rows).T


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
    parser.add_argument("stage", choices=[*stages, "tune"])
    parser.add_argument("--model", choices=FINALISTS, help="tune only this model")
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args(None if argv is None else list(argv))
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


if __name__ == "__main__":
    main()
