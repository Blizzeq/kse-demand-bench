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

import pandas as pd

from .backtest import ALL_FEATURES, NO_WEATHER, Setup, load_table, scoreboard, walk_forward
from .config import PROCESSED_DIR, REPORTS_DIR
from .features import GROUPS, feature_names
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


ANCHORS = (None, "lag7", "lag_recent", "typical", "lag_same_type")
ANCHOR_MODELS = ("lasso", "forest", "xgboost", "lightgbm", "catboost", "mlp")


def anchors(table: pd.DataFrame) -> dict[str, pd.Series]:
    """Predict demand itself, or its difference from a reference value known at issue time."""
    return run_all(
        table,
        {
            f"{model} minus {anchor or 'nothing'}": Setup(model, ALL_FEATURES, anchor=anchor)
            for model in ANCHOR_MODELS
            for anchor in ANCHORS
        },
    )


def weights(table: pd.DataFrame, anchor: dict[str, str | None]) -> dict[str, pd.Series]:
    return run_all(
        table,
        {
            f"{model}, half-life {half_life or 'none'}": Setup(
                model, ALL_FEATURES, anchor=anchor.get(model), half_life=half_life
            )
            for model in ANCHOR_MODELS
            for half_life in (None, 365, 180, 90, 45)
        },
    )


def main(argv: Iterable[str] | None = None) -> None:
    stages: dict[str, Callable[[pd.DataFrame], dict[str, pd.Series]]] = {
        "defaults": defaults,
        "chronos": chronos,
        "groups": groups,
        "anchors": anchors,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=stages)
    args = parser.parse_args(None if argv is None else list(argv))
    table = load_table()
    print(save(args.stage, table, stages[args.stage](table)).round(2).to_string())


if __name__ == "__main__":
    main()
