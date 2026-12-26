"""Charts and README tables, drawn from the saved results of the 2025 backtest and the 2026 test.

Run `python -m kse_bench.figures`. Nothing is trained here. The input is what
`kse_bench.experiments` writes, one CSV with metrics and one parquet file with hourly forecasts
per stage. A README block whose stage has not been run stays as it is.
"""

from __future__ import annotations

import argparse
import calendar
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from numpy.typing import ArrayLike

from .config import ROOT, TEST_START
from .dataset import add_local_clock, load_demand
from .metrics import daily_mae, diebold_mariano


@dataclass(frozen=True)
class Theme:
    """Colours of one chart version. The background stays transparent, so GitHub shows through."""

    ink: str
    muted: str
    grid: str
    quiet: str
    edge: str
    blue: str
    red: str


THEMES = {
    "light": Theme("#1f2328", "#59636e", "#e4e7ea", "#a3abb3", "#ffffff",
                   "#257de0", "#e04345"),
    "dark": Theme("#f0f6fc", "#9198a1", "#262c34", "#6b737c", "#0d1117",
                  "#338ced", "#e5484d"),
}  # fmt: skip
NAIVE, PSE = "naive (same hour last week)", "PSE"
OFF_SCALE = "hong"
LABELS = {
    "hong": "Hong regression",
    "hong_short": "Hong, short history",
    "lasso": "LASSO",
    "forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "mlp": "Neural network",
    "chronos-2": "Chronos-2",
    NAIVE: "Same hour last week",
    PSE: "PSE forecast",
    "average of lasso and mlp": "Average of LASSO and neural network",
    "average of four trained models": "Average of the four tuned models",
    "average of all five": "Average of all five",
    "average of lasso, mlp and chronos-2": "Average of LASSO, neural network and Chronos-2",
}
GROUP_LABELS = {
    "lags": "demand lags",
    "holidays": "holidays",
    "typical": "typical day",
    "morning": "this morning",
    "weather": "weather",
    "inertia": "past temperature",
    "weather_change": "weather change",
    "solar": "solar output",
    "season": "season and trend",
    "special_days": "nearby days off",
    "level": "recent level",
    "vs_typical_weather": "weather vs typical",
    "holiday_history": "holiday history",
}
# Fixed in the protocol as the main result, so it is not picked again from the scores.
MAIN = "average of lasso, mlp and chronos-2"
MAIN_PARTS = ("lasso, tuned", "mlp, tuned", "chronos-2")
MAIN_LABEL = "Average of three"
HOLDOUT = "holdout"
NOT_RUN = "_Not run yet._"
OUTDATED = "_Waiting for a new run, the saved results use an older set of features._"
# In January the first fit had seen under six months of data, so both periods are reported.
LATER = "2025-02-01"


@dataclass(frozen=True)
class Stage:
    """One finished backtest stage, with the actual demand and the PSE forecast alongside."""

    scores: pd.DataFrame
    forecasts: pd.DataFrame
    known: pd.DataFrame

    @property
    def names(self) -> list[str]:
        return [str(name) for name in self.forecasts]

    def errors(self) -> pd.DataFrame:
        """Forecast minus actual for every model, PSE and the naive forecast."""
        table = self.forecasts.assign(**{PSE: self.known.pse, NAIVE: self.known.naive})
        return table.sub(self.known.load, axis=0)

    def later_mae(self) -> pd.Series:
        """MAE from February on, without the month that had almost no history behind it."""
        return self.errors()[self.known.day >= LATER].abs().mean()


def same_hour_last_week(known: pd.DataFrame) -> np.ndarray:
    """Demand at the same local hour seven days earlier, clock changes included."""
    wide = known.groupby(["day", "hour"]).load.mean().unstack().interpolate(axis=1)
    return wide.reindex(known.day - pd.Timedelta("7D")).to_numpy()[range(len(known)), known.hour]


def load_stage(name: str, source: Path) -> Stage | None:
    """Read a stage saved under `source`, or None when it has not been run."""
    folder = "holdout_2026" if name == HOLDOUT else "backtest_2025"
    csv = source / "reports" / folder / f"{name}.csv"
    parquet = source / "data" / "processed" / f"{folder}_{name}.parquet"
    if not (csv.exists() and parquet.exists()):
        return None
    scores = pd.read_csv(csv, index_col="model")
    forecasts = pd.read_parquet(parquet)
    if name != HOLDOUT and forecasts.index.max() >= pd.Timestamp(TEST_START, tz="Europe/Warsaw"):
        raise PermissionError(f"{parquet.name} reaches into the hold-out year")
    known = load_demand(source / "data" / "raw")[["load", "pse"]]
    known = known.join(add_local_clock(pd.DatetimeIndex(known.index)))
    known["naive"] = same_hour_last_week(known)
    stage = Stage(scores, forecasts, known.reindex(forecasts.index))
    # The CSV and the parquet file are separate, so make sure they come from the same run.
    recomputed = stage.errors().abs().mean()
    if not np.allclose(recomputed, scores.MAE.reindex(recomputed.index), atol=0.01):
        raise ValueError(f"{csv.name} and {parquet.name} disagree, run the {name} stage again")
    return stage


def join_stages(first: Stage, second: Stage | None) -> Stage:
    if second is None:
        return first
    return Stage(
        pd.concat([first.scores, second.scores.drop([NAIVE, PSE])]),
        first.forecasts.join(second.forecasts),
        first.known,
    )


def reference(stage: Stage, pattern: str) -> dict[str, float]:
    """MAE of the runs that should be the same model in two stages, by model name."""
    found = {n: re.fullmatch(pattern, n) for n in stage.names}
    return {match[1]: float(stage.scores.MAE[n]) for n, match in found.items() if match}


def agree(first: dict[str, float], second: dict[str, float]) -> bool:
    """Whether two stages were run on the same features, judged by the runs they share."""
    shared = first.keys() & second.keys()
    return bool(shared) and all(np.isclose(first[m], second[m]) for m in shared)


def label(name: str) -> str:
    return LABELS.get(name.removesuffix(", tuned"), name)


def _year(stage: Stage) -> int:
    return int(stage.known.day.iloc[0].year)


def with_weather(stage: Stage) -> list[str]:
    """Models that saw the weather forecast, best first."""
    names = [n for n in stage.names if not n.endswith(", no weather")]
    return list(stage.scores.MAE[names].sort_values().index)


# Charts


def _style(ax: Axes, theme: Theme, title: str = "", grid: Literal["x", "y"] = "y") -> None:
    ax.set_title(title, loc="left", fontsize=10, color=theme.ink, pad=8)
    ax.patch.set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=theme.grid, linewidth=0.8)
    ax.tick_params(colors=theme.muted, labelsize=9, length=0)
    ax.spines[:].set_visible(False)


def _finish(fig: Figure, theme: Theme, title: str, note: str = "", legend: Any = None) -> None:
    """Title, an optional second line and the legend, stacked above the plot."""
    inch = 1 / fig.get_figheight()
    top = 0.08
    fig.text(0.003, 1 - top * inch, title, fontsize=12, fontweight="bold", color=theme.ink,
             va="top")  # fmt: skip
    top += 0.28
    if note:
        fig.text(0.003, 1 - top * inch, note, fontsize=9, color=theme.muted, va="top")
        top += 0.22
    if legend:
        fig.legend(*legend, loc="upper left", bbox_to_anchor=(0, 1 - top * inch), frameon=False,
                   ncols=5, fontsize=9, labelcolor=theme.ink, borderaxespad=0, borderpad=0.35,
                   handlelength=2.1, columnspacing=1.6)  # fmt: skip
        top += 0.3
    fig.tight_layout(rect=(0, 0, 1, 1 - top * inch), pad=0.4)


def signed(value: float, _: object = None) -> str:
    """+1,234, −56 or 0, for labels and tick marks that show a difference."""
    return "0" if round(value) == 0 else f"{value:+,.0f}".replace("-", "−")


def _dots(
    ax: Axes,
    theme: Theme,
    x: ArrayLike,
    y: ArrayLike,
    color: str,
    label: str = "",
    size: float = 8.5,
) -> None:
    ax.plot(x, y, "o", color=color, markersize=size, markeredgecolor=theme.edge,
            markeredgewidth=size / 7, label=label, zorder=3)  # fmt: skip


def model_chart(stage: Stage, theme: Theme) -> Figure:
    """MAE of every model with and without the weather forecast."""
    mae = stage.scores.MAE
    # The original Hong regression would squeeze everyone else into a corner. The table has it.
    names = [n for n in with_weather(stage) if n != OFF_SCALE][::-1]
    seeing = np.array([mae[n] for n in names])
    blind = np.array([mae.get(f"{n}, no weather", np.nan) for n in names])
    rows = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8.4, 1.5 + 0.36 * len(names)))
    for value, text in ((mae[PSE], "PSE"), (mae[NAIVE], "same hour last week")):
        ax.axvline(value, color=theme.muted, linewidth=1.2, dashes=(5, 3), zorder=1.5)
        ax.annotate(f"{text} {value:,.0f}", (value, 1), (0, 3), xycoords=("data", "axes fraction"),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9,
                    color=theme.muted)  # fmt: skip
    ax.hlines(rows, seeing, blind, color=theme.quiet, linewidth=1.8, zorder=2)
    _dots(ax, theme, blind, rows, theme.quiet, "without weather")
    _dots(ax, theme, seeing, rows, theme.blue, "with the weather forecast")
    _style(ax, theme, grid="x")
    ax.set_yticks(rows, [label(n) for n in names], color=theme.ink)
    start = 100 * (min(mae[PSE], *seeing) // 100 - 1)
    ax.set_xlim(max(0, start), 1.06 * np.nanmax([mae[NAIVE], *seeing, *blind]))
    ax.set_ylim(-0.6, len(names) - 0.3)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    handles, labels = ax.get_legend_handles_labels()
    _finish(fig, theme, "Mean absolute error in 2025, MW", legend=(handles[::-1], labels[::-1]))
    return fig


STEPS = {
    NAIVE: "Same hour last week",
    "lasso, no weather": "LASSO without weather",
    "lasso": "LASSO with weather",
    "lasso, tuned": "LASSO, tuned",
    MAIN: "Average of three models",
}


def steps_chart(stage: Stage, theme: Theme) -> Figure:
    """The way from the naive forecast to the final average, with PSE as the line to beat."""
    mae = stage.scores.MAE
    values = [float(mae[n]) for n in STEPS]
    rows = np.arange(len(values))
    fig, ax = plt.subplots(figsize=(8.4, 2.7))
    colours = [theme.quiet] * (len(values) - 1) + [theme.blue]
    ax.barh(rows, values, height=0.62, color=colours)
    ax.axvline(mae[PSE], color=theme.ink, linewidth=1.4, dashes=(4, 2.5))
    ax.annotate(f"PSE {mae[PSE]:,.0f}", (mae[PSE], 1), (0, 3), xycoords=("data", "axes fraction"),
                textcoords="offset points", ha="center", va="bottom", fontsize=9,
                color=theme.ink)  # fmt: skip
    for row, value in zip(rows, values, strict=True):
        # A short bar ends close to the PSE line, so its number goes inside.
        ax.annotate(f"{value:,.0f}", (value, row), (-6, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=9.5, fontweight="bold",
                    color="#ffffff" if row == rows[-1] else theme.edge)  # fmt: skip
    _style(ax, theme, grid="x")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks(rows, list(STEPS.values()), color=theme.ink)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    _finish(fig, theme, f"Mean absolute error in {_year(stage)}, step by step, MW")
    return fig


def ranking_chart(stage: Stage, theme: Theme) -> Figure:
    """Every model against PSE with a 95% interval. The Hong rows are only in the table."""
    names = [n for n in with_weather(stage) if not n.startswith(OFF_SCALE)]
    fig, ax = plt.subplots(figsize=(8.4, 1.1 + 0.29 * len(names)))
    for row, name in enumerate(names):
        mean, half = paired_gap(stage, name, PSE)
        colour = theme.quiet if abs(mean) < half else theme.red if mean > 0 else theme.blue
        ax.hlines(row, mean - half, mean + half, color=colour, linewidth=2)
        _dots(ax, theme, [mean], [row], colour, size=8.5 if name == MAIN else 6)
    ax.axvline(0, color=theme.muted, linewidth=1)
    _style(ax, theme, grid="x")
    ax.set_yticks(range(len(names)), [_full_label(n) for n in names], color=theme.ink)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.xaxis.set_major_formatter(signed)
    _finish(fig, theme, f"Error compared with PSE in {_year(stage)}, MW",
            "Model MAE minus PSE MAE, with 95% intervals. Blue is better than PSE, red worse, "
            "grey too close to call.")  # fmt: skip
    return fig


def month_chart(stage: Stage, theme: Theme) -> Figure:
    """Monthly MAE of each model minus the monthly MAE of PSE."""
    mae = stage.errors().abs().groupby(stage.known.day.dt.month).mean()
    names = [n for n in with_weather(stage) if n.endswith(", tuned") or n == "chronos-2"]
    names = [MAIN, *names]
    gap = mae[names].sub(mae[PSE], axis=0).T
    fig, ax = plt.subplots(figsize=(8.4, 1.0 + 0.34 * len(names)))
    limit = 400
    colours = LinearSegmentedColormap.from_list("gap", [theme.blue, theme.grid, theme.red])
    ax.imshow(gap, cmap=colours, vmin=-limit, vmax=limit, aspect="auto")
    for (row, col), value in np.ndenumerate(gap.to_numpy()):
        ax.text(col, row, signed(value), ha="center", va="center", fontsize=8.5,
                color="#ffffff" if abs(value) > 0.7 * limit else theme.ink)  # fmt: skip
    _style(ax, theme)
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, gap.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color=theme.edge, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(gap.shape[1]), [calendar.month_abbr[int(m)] for m in gap.columns])
    ax.set_yticks(range(len(names)), [MAIN_LABEL, *map(label, names[1:])], color=theme.ink)
    _finish(fig, theme, f"Monthly error compared with PSE in {_year(stage)}, MW",
            "Model MAE minus PSE MAE. Blue means the model was closer than PSE.")  # fmt: skip
    return fig


def hour_chart(stage: Stage, theme: Theme) -> Figure:
    """MAE by hour of the day for the average, the three models inside it and PSE."""
    mae = stage.errors().abs().groupby(stage.known.hour).mean()
    patterns = ("-", (0, (6, 1.5)), (0, (1.2, 1.2)))
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    ax.plot(mae[PSE], color=theme.ink, linewidth=1.8, dashes=(4, 2.5), label=LABELS[PSE])
    ax.plot(mae[MAIN], color=theme.blue, linewidth=2.4, label=MAIN_LABEL.lower())
    for name, dashes in zip(MAIN_PARTS, patterns, strict=True):
        ax.plot(mae[name], color=theme.quiet, linewidth=1.4, linestyle=dashes, label=label(name),
                zorder=1.8)  # fmt: skip
    _style(ax, theme)
    ax.set_ylim(0, None)
    ax.margins(x=0.015)
    ax.tick_params(axis="x", pad=8)
    ax.set_xticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
    _finish(fig, theme, f"Mean absolute error by hour of the day in {_year(stage)}, MW",
            legend=ax.get_legend_handles_labels())  # fmt: skip
    return fig


def tuning_chart(defaults: Stage, chosen: Stage, final: Stage, theme: Theme) -> Figure:
    """MAE of the tuned models from the first run to the last, February to December."""
    before, between, after = (stage.later_mae() for stage in (defaults, chosen, final))
    models = [n.removesuffix(", tuned") for n in after.sort_values().index if ", tuned" in n]
    fig, ax = plt.subplots(figsize=(8.4, 1.5 + 0.36 * (len(models) + 1)))
    pse = after[PSE]
    ax.axvline(pse, color=theme.muted, linewidth=1.2, dashes=(5, 3), zorder=1.5)
    ax.annotate(f"PSE {pse:,.0f}", (pse, 1), (0, 3), xycoords=("data", "axes fraction"),
                textcoords="offset points", ha="center", va="bottom", fontsize=9,
                color=theme.muted)  # fmt: skip
    rows = np.arange(1, len(models) + 1)
    start = np.array([before[m] for m in models])
    middle = np.array([between[f"{m} minus nothing"] for m in models])
    end = np.array([after[f"{m}, tuned"] for m in models])
    ax.hlines(rows, end, start, color=theme.quiet, linewidth=1.8, zorder=2)
    _dots(ax, theme, start, rows, theme.quiet, "first run, default settings")
    ax.plot(middle, rows, "o", markersize=12, markerfacecolor="none", markeredgecolor=theme.blue,
            markeredgewidth=1.5, label="without season and trend", zorder=3)  # fmt: skip
    _dots(ax, theme, end, rows, theme.blue, "tuned")
    ax.plot([after[MAIN]], [0], "D", color=theme.blue, markersize=8,
            label=MAIN_LABEL.lower(), zorder=3)  # fmt: skip
    _style(ax, theme, grid="x")
    ax.set_yticks(range(len(models) + 1), [MAIN_LABEL, *map(label, models)],
                  color=theme.ink)  # fmt: skip
    ax.set_ylim(len(models) + 0.6, -0.6)
    ax.margins(x=0.06)
    _finish(fig, theme, "Mean absolute error from February to December 2025, MW",
            legend=ax.get_legend_handles_labels())  # fmt: skip
    return fig


def _group_models(stage: Stage) -> list[str]:
    return list(dict.fromkeys(n.split(" + ")[0] for n in stage.names if " + " in n))


def paired_gap(
    stage: Stage, model: str, reference: str, since: str | None = None
) -> tuple[float, float]:
    """Mean daily MAE difference and the half-width of its 95% interval, Newey-West variance."""
    known = stage.known if since is None else stage.known[stage.known.day >= since]
    forecasts = stage.forecasts.assign(**{PSE: stage.known.pse}).loc[known.index]
    ours = daily_mae(known.load, forecasts[model], known.day)
    theirs = daily_mae(known.load, forecasts[reference], known.day)
    statistic, _ = diebold_mariano(ours, theirs)
    mean = float((ours - theirs).mean())
    if mean == 0:
        return 0.0, 0.0
    return mean, 1.96 * abs(mean / statistic)


def removed_chart(stage: Stage, theme: Theme) -> Figure:
    """Change in MAE after dropping one feature group from the full set."""
    models = _group_models(stage)
    later = stage.later_mae()
    # Single groups only, in the order of what the first model loses without them.
    groups = [g for g in GROUP_LABELS if f"{models[0]} without {g}" in stage.names]
    groups.sort(key=lambda g: later[f"{models[0]} without {g}"], reverse=True)
    fig, axes = plt.subplots(1, len(models), figsize=(8.4, 1.4 + 0.26 * len(groups)), sharey=True,
                             sharex=True, squeeze=False)  # fmt: skip
    for ax, model in zip(axes[0], models, strict=True):
        full = [n for n in stage.names if n.startswith(f"{model} + ")][-1]
        for row, group in enumerate(groups):
            mean, half = paired_gap(stage, f"{model} without {group}", full, LATER)
            colour = theme.quiet if abs(mean) < half else theme.red if mean > 0 else theme.blue
            ax.hlines(row, mean - half, mean + half, color=colour, linewidth=2)
            _dots(ax, theme, [mean], [row], colour, size=5)
        ax.axvline(0, color=theme.muted, linewidth=1)
        _style(ax, theme, LABELS[model], grid="x")
        ax.set_yticks(range(len(groups)), [GROUP_LABELS[g] for g in groups], color=theme.ink)
        ax.xaxis.set_major_formatter(signed)
    axes[0][0].set_ylim(len(groups) - 0.5, -0.5)
    axes[0][0].xaxis.set_major_locator(MaxNLocator(4))
    _finish(fig, theme, "Change in error after removing one group of features, MW",
            "February to December, with 95% intervals. Red means worse without it, blue better, "
            "grey too close to call.")  # fmt: skip
    return fig


def typical_week(stage: Stage, model: str) -> pd.Timestamp:
    """Monday of the week whose error is the median one, so the example is not hand-picked."""
    error = stage.errors()[model].abs()
    monday = stage.known.day - pd.to_timedelta(stage.known.day.dt.dayofweek, unit="D")
    weekly = error.groupby(monday).agg(["mean", "size"])
    full = weekly[weekly["size"] == 168]["mean"].sort_values()
    return full.index[(len(full) - 1) // 2]


def week_chart(stage: Stage, theme: Theme) -> Figure:
    """Actual demand, the average of three models and PSE in a week of median difficulty."""
    monday = typical_week(stage, MAIN)
    days = pd.date_range(monday, periods=7)
    rows = stage.known.day.isin(days)
    known = stage.known[rows]
    clock = pd.DatetimeIndex(known.index).tz_convert("Europe/Warsaw").tz_localize(None)
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    ax.plot(clock, known.load / 1000, color=theme.ink, linewidth=1.6, label="actual demand")
    ax.plot(
        clock,
        stage.forecasts.loc[rows, MAIN] / 1000,
        linewidth=1.8,
        color=theme.blue,
        label="average of three models",
    )
    ax.plot(clock, known.pse / 1000, color=theme.muted, linewidth=1.6, dashes=(4, 2.5),
            label=LABELS[PSE])  # fmt: skip
    _style(ax, theme)
    ax.set_xticks(
        pd.date_range(monday + pd.Timedelta("12h"), periods=7), [f"{d:%a} {d.day}" for d in days]
    )
    ax.margins(x=0)
    first, last = (f"{d.day} {d:%B}" for d in (days[0], days[-1]))
    _finish(fig, theme, f"Demand and day-ahead forecasts, {first} to {last} {days[-1].year}, GW",
            legend=ax.get_legend_handles_labels())  # fmt: skip
    return fig


# README tables


def _markdown(header: list[str], rows: Iterable[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| --- " + "| ---: " * (len(header) - 1) + "|"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def score_table(stage: Stage) -> str:
    mae, later = stage.scores.MAE, stage.later_mae()
    rows = []
    for name in mae[[NAIVE, PSE, *with_weather(stage)]].sort_values().index:
        blind = mae.get(f"{name}, no weather")
        mean, half = (0.0, 0.0) if name in (NAIVE, PSE) else paired_gap(stage, name, PSE)
        rows.append([
            f"**{LABELS[name]}**" if name in (NAIVE, PSE) else label(name),
            f"{mae[name]:,.0f}", f"{stage.scores.MAPE[name]:.1f}%",
            f"{signed(mean)} ± {half:,.0f}" if half else "",
            f"{later[name]:,.0f}", "" if blind is None else f"{blind:,.0f}",
        ])  # fmt: skip
    header = ["Model", "MAE, MW", "MAPE", "vs PSE, MW", "MAE Feb-Dec", "MAE without weather"]
    return _markdown(header, rows)


def _full_label(name: str) -> str:
    """The label for tables that list a model both before and after tuning."""
    return f"{label(name)}, tuned" if name.endswith(", tuned") else label(name)


def test_table(test: Stage, backtest: Stage) -> str:
    """Every model that sees the weather, on 2026, with its 2025 error for comparison."""
    rows = []
    for name in test.scores.MAE[[NAIVE, PSE, *with_weather(test)]].sort_values().index:
        mean, half = (0.0, 0.0) if name in (NAIVE, PSE) else paired_gap(test, name, PSE)
        bold = "**" if name in (NAIVE, PSE, MAIN) else ""
        rows.append([f"{bold}{_full_label(name)}{bold}", f"{test.scores.MAE[name]:,.0f}",
                     f"{test.scores.MAPE[name]:.1f}%",
                     f"{signed(mean)} ± {half:,.0f}" if half else "",
                     f"{backtest.scores.MAE[name]:,.0f}"])  # fmt: skip
    return _markdown(
        ["Model", "MAE 2026, MW", "MAPE 2026", "vs PSE 2026, MW", "MAE 2025, MW"], rows
    )


def metric_table(stage: Stage) -> str:
    """The remaining metrics from the protocol, folded away in the README."""
    table = stage.scores.loc[[NAIVE, PSE, *with_weather(stage)]].sort_values("MAE")
    rows = [[_full_label(str(name)), f"{row.RMSE:,.0f}", signed(row.bias),
             f"{row.rMAE:.2f}"] for name, row in table.iterrows()]  # fmt: skip
    return _markdown(["Model", "RMSE, MW", "Bias, MW", "MAE relative to last week"], rows)


def day_table(source: Path) -> str:
    """Error on public holidays and the days around them next to all other days, both years."""
    paths = {
        2026: "holdout_2026/holdout_by_day_type.csv",
        2025: "backtest_2025/final_by_day_type.csv",
    }
    names = [PSE, MAIN, *MAIN_PARTS, "catboost, tuned", "lightgbm, tuned"]
    columns = {}
    for year, path in paths.items():
        if not (source / "reports" / path).exists():
            return NOT_RUN
        table = pd.read_csv(source / "reports" / path, index_col="model")
        for kind in ("special days", "ordinary days"):
            columns[f"{kind.split()[0]} {year}".capitalize()] = table[kind][names]
    both = pd.DataFrame(columns).sort_values(next(iter(columns)))
    rows = [[f"**{LABELS[PSE]}**" if n == PSE else MAIN_LABEL if n == MAIN else label(str(n)),
             *(f"{v:,.0f}" for v in row)] for n, row in both.iterrows()]  # fmt: skip
    return _markdown(["MAE, MW", *both], rows)


def option_table(stage: Stage, separator: str, options: dict[str, str]) -> str:
    """February to December MAE for stages whose names read `<model><separator><option>`."""
    later = stage.later_mae()
    models = list(dict.fromkeys(n.rsplit(separator, 1)[0] for n in stage.names))
    used = [o for o in options if f"{models[0]}{separator}{o}" in stage.names]
    rows = []
    for model in sorted(models, key=lambda m: later[f"{m}{separator}{used[0]}"]):
        values = [later[f"{model}{separator}{o}"] for o in used]
        cells = [f"**{v:,.0f}**" if v == min(values) else f"{v:,.0f}" for v in values]
        rows.append([LABELS[model], *cells])
    return _markdown(["MAE Feb-Dec, MW", *(options[o] for o in used)], rows)


ANCHORS = {
    "nothing": "demand itself",
    "lag_recent": "minus latest known day",
    "lag7": "minus same day last week",
    "typical": "minus typical day",
    "expected": "minus a simple estimate",
}
HALF_LIVES = {
    "none": "equal weights",
    **{str(d): f"half-life {d} days" for d in (365, 180, 90, 45)},
}


def replace_block(text: str, name: str, body: str) -> str:
    """Swap what stands between `<!-- name -->` and `<!-- /name -->`."""
    pattern = re.compile(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", re.DOTALL)
    if len(pattern.findall(text)) != 1:
        raise ValueError(f"README needs exactly one {name!r} block")
    return pattern.sub(lambda m: f"{m[1]}{body}\n{m[2]}", text)


def fill(text: str, blocks: dict[str, str]) -> str:
    """Put the blocks into the README. A block without saved results keeps what it has.

    The hourly 2026 forecasts are not in the repository, so a fresh clone cannot redraw them.
    """
    for name, body in blocks.items():
        if body != NOT_RUN and f"<!-- {name} -->" in text:
            text = replace_block(text, name, body)
    return text


def build(source: Path, target: Path) -> dict[str, str]:
    """Draw every chart the saved results allow and return the README blocks."""
    figures = target / "docs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    def draw(name: str, chart: Callable[[Theme], Figure]) -> str:
        for version, theme in THEMES.items():
            fig = chart(theme)
            fig.savefig(figures / f"{name}-{version}.png", dpi=200, transparent=True)
            plt.close(fig)
        path = f"docs/figures/{name}"
        return (f'<picture>\n  <source media="(prefers-color-scheme: dark)" '
                f'srcset="{path}-dark.png">\n  <img alt="{alt[name]}" src="{path}-light.png">\n'
                f"</picture>")  # fmt: skip

    alt = {
        "week": "Actual demand, the average of three models and the PSE forecast over one week",
        "models": "Mean absolute error of each model with and without the weather forecast",
        "steps": "Error from the naive forecast to the final average, next to PSE",
        "ranking": "Error of every model minus the error of PSE, with 95% intervals",
        "months": "Error of each model minus the error of PSE, for each month of 2026",
        "hours": "Mean absolute error of PSE, the average and its three models by hour of the day",
        "groups": "Change in error after removing one group of features",
        "tuning": "Error of four models with default settings, with fewer inputs and after tuning",
    }
    names = ("week", "steps", "ranking", "test", "months", "hours", "holidays", "scores", "models",
             "groups", "tuning", "anchors", "weights", "metrics")  # fmt: skip
    blocks = dict.fromkeys(names, NOT_RUN)
    defaults, chronos, groups, anchors, weights, final, test = (
        load_stage(n, source)
        for n in ("defaults", "chronos", "groups", "anchors", "weights", "final", HOLDOUT)
    )
    if test:
        blocks |= {
            "week": draw("week", partial(week_chart, test)),
            "steps": draw("steps", partial(steps_chart, test)),
            "ranking": draw("ranking", partial(ranking_chart, test)),
            "months": draw("months", partial(month_chart, test)),
            "hours": draw("hours", partial(hour_chart, test)),
            "holidays": day_table(source),
            "metrics": metric_table(test),
        }
    if defaults is None:
        return blocks
    if test and final:
        blocks["test"] = test_table(test, join_stages(defaults, final))
    first = join_stages(defaults, chronos)
    blocks |= {"scores": score_table(first), "models": draw("models", partial(model_chart, first))}
    if groups is None:
        return blocks
    # The chosen features are all of them without the season group. Later stages build on that.
    chosen = reference(groups, "(.+) without season")
    last = [n for n in groups.names if " + " in n][-1].split(" + ")[1]
    if not agree(reference(defaults, r"(\w+)"), reference(groups, rf"(.+) \+ {last}")):
        return blocks | dict.fromkeys(("groups", "tuning", "anchors", "weights"), OUTDATED)
    blocks["groups"] = draw("groups", partial(removed_chart, groups))
    if anchors:
        same = agree(chosen, reference(anchors, "(.+) minus nothing"))
        blocks["anchors"] = option_table(anchors, " minus ", ANCHORS) if same else OUTDATED
        if final and same:
            blocks["tuning"] = draw("tuning", partial(tuning_chart, defaults, anchors, final))
    if weights:
        same = agree(chosen, reference(weights, "(.+), half-life none"))
        blocks["weights"] = option_table(weights, ", half-life ", HALF_LIVES) if same else OUTDATED
    return blocks


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=ROOT, help="checkout that holds data/ and reports/"
    )
    source = parser.parse_args(argv).source
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    blocks = build(source, ROOT)
    for name, body in blocks.items():
        status = body.strip("_") if body in (NOT_RUN, OUTDATED) else "ok"
        if f"<!-- {name} -->" not in text:
            status += " (no place for it in the README)"
        print(f"{name:10s} {status}")
    readme.write_text(fill(text, blocks), encoding="utf-8")


if __name__ == "__main__":
    main()
