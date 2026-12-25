"""Charts and README tables, drawn from the saved 2025 backtest results.

Run `python -m kse_bench.figures`. Nothing is trained here. The input is what
`kse_bench.experiments` writes, one CSV with metrics and one parquet file with hourly forecasts
per stage. A stage that has not been run yet leaves a visible note in the README, not a number.
"""

from __future__ import annotations

import argparse
import calendar
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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

from .calendar import calendar_table
from .config import ROOT, TEST_START
from .dataset import add_local_clock, load_demand
from .metrics import daily_mae, diebold_mariano

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
# One model per family where several models share an axis, always in these colours.
FAMILY = {"lasso": BLUE, "catboost": ORANGE, "mlp": AQUA}
NAIVE, PSE = "naive (same hour last week)", "PSE"
OFF_SCALE = "hong"
LABELS = {
    "hong": "Hong regression",
    "lasso": "LASSO per hour",
    "forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "mlp": "Neural net (MLP)",
    "chronos-2": "Chronos-2, zero-shot",
    NAIVE: "Naive (same hour last week)",
    PSE: "PSE (grid operator)",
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
    "special_days": "days off nearby",
    "level": "recent level",
    "vs_typical_weather": "weather vs typical",
}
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
    csv = source / "reports" / "backtest_2025" / f"{name}.csv"
    parquet = source / "data" / "processed" / f"backtest_2025_{name}.parquet"
    if not (csv.exists() and parquet.exists()):
        return None
    scores = pd.read_csv(csv, index_col="model")
    forecasts = pd.read_parquet(parquet)
    if forecasts.index.max() >= pd.Timestamp(TEST_START, tz="Europe/Warsaw"):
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


def same_features(defaults: Stage, other: Stage) -> bool:
    """Whether the full feature set scores the same in both stages, so they can share a page."""
    full = {re.split(r" \+ | minus |, half-life ", n)[0]: n for n in other.names
            if re.search(r" \+ | minus nothing$", n)}  # fmt: skip
    return all(np.isclose(other.scores.MAE[n], defaults.scores.MAE[m]) for m, n in full.items())


def with_weather(stage: Stage) -> list[str]:
    """Models that saw the weather forecast, best first."""
    names = [n for n in stage.names if not n.endswith(", no weather")]
    return list(stage.scores.MAE[names].sort_values().index)


# Charts


def _style(ax: Axes, title: str, grid: Literal["x", "y"] = "y") -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK, pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    ax.spines[:].set_visible(False)


def _finish(fig: Figure, title: str, subtitle: str, legend: bool = False) -> None:
    """Heading above the plot, with room kept below it for a legend when there is one."""
    inch = 1 / fig.get_figheight()
    fig.text(0.01, 1 - 0.12 * inch, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 1 - 0.42 * inch, subtitle, fontsize=9, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0.32 * inch if legend else 0, 1, 1 - 0.62 * inch))


def signed(value: float, _: object = None) -> str:
    """+1,234, −56 or 0, for labels and tick marks that show a difference."""
    return "0" if round(value) == 0 else f"{value:+,.0f}".replace("-", "−")


def _dots(ax: Axes, x: ArrayLike, y: ArrayLike, color: str, label: str | None = None) -> None:
    ax.plot(x, y, "o", color=color, markersize=8, markeredgecolor=SURFACE, markeredgewidth=1.2,
            label=label, zorder=3)  # fmt: skip


def model_chart(stage: Stage) -> Figure:
    """MAE of every model with and without the weather forecast."""
    mae = stage.scores.MAE
    names = with_weather(stage)[::-1]
    fig, ax = plt.subplots(figsize=(8.4, 1.7 + 0.42 * len(names)))
    blind = [mae.get(f"{n}, no weather", np.nan) for n in names]
    seeing = [mae[n] for n in names]
    rows = np.arange(len(names))
    # Regression without demand history is so far off that it would flatten everyone else.
    limit = 1.08 * max(mae[NAIVE], *(mae[n] for n in names if n != OFF_SCALE))
    limit = max([limit, *(1.04 * b for n, b in zip(names, blind, strict=True)
                          if n != OFF_SCALE and b == b)])  # fmt: skip
    for value, text in ((mae[PSE], "PSE"), (mae[NAIVE], "naive")):
        ax.axvline(value, color=MUTED, linewidth=1.5, dashes=(6, 4), zorder=1.5)
        ax.annotate(f"{text} {value:,.0f}", (value, 1), (0, 3), xycoords=("data", "axes fraction"),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8.5,
                    color=MUTED)  # fmt: skip
    ax.hlines(rows, seeing, blind, color="#c2c2c2", linewidth=2, zorder=2)
    _dots(ax, seeing, rows, BLUE, "with the weather forecast")
    _dots(ax, blind, rows, ORANGE, "calendar and past demand only")
    box = {"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5}
    for row, value in enumerate(seeing):
        if value > limit:
            ax.text(limit, row, f"off the scale at {value:,.0f}", ha="right", va="center",
                    fontsize=8.5, color=MUTED, bbox=box, zorder=4)  # fmt: skip
        else:
            ax.annotate(f"{value:,.0f}", (value, row), (-9, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=8.5, color=INK, bbox=box)  # fmt: skip
    _style(ax, "", grid="x")
    ax.set_yticks(rows, [LABELS.get(n, n) for n in names], color=INK)
    ax.set_xlim(0, limit)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel("mean absolute error, MW", fontsize=8.5, color=MUTED)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    fig.legend(loc="lower left", ncols=2, frameon=False, fontsize=8.5, labelcolor=MUTED)
    _finish(fig, "Same data, same backtest, library default settings",
            "Average error over all hours of 2025. Lower is better.", legend=True)  # fmt: skip
    return fig


def month_chart(stage: Stage) -> Figure:
    """Monthly MAE of each model minus the monthly MAE of PSE."""
    month = stage.known.day.dt.month
    mae = stage.errors().abs().groupby(month).mean()
    names = with_weather(stage)
    gap = mae[names].sub(mae[PSE], axis=0).T
    fig, ax = plt.subplots(figsize=(8.4, 1.7 + 0.4 * len(names)))
    limit = 400
    colours = LinearSegmentedColormap.from_list("gap", [BLUE, "#efefef", RED])
    ax.imshow(gap, cmap=colours, vmin=-limit, vmax=limit, aspect="auto")
    for (row, col), value in np.ndenumerate(gap.to_numpy()):
        strong = abs(value) > 0.75 * limit
        ax.text(col, row, signed(value), ha="center", va="center", fontsize=8,
                color=SURFACE if strong else INK)  # fmt: skip
    _style(ax, "")
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, gap.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(gap.shape[1]), [calendar.month_abbr[int(m)] for m in gap.columns])
    ax.set_yticks(range(len(names)), [LABELS.get(n, n) for n in names], color=INK)
    _finish(fig, "Where each model beats the grid operator, and where it does not",
            "Model MAE minus PSE MAE in MW, by month of 2025. Blue means the model was more "
            "accurate. Colour stops at 400 MW.")  # fmt: skip
    return fig


def profile_chart(stage: Stage) -> Figure:
    """MAE by hour of the day and by type of day, one model per family next to PSE."""
    errors = stage.errors().abs()
    kinds = calendar_table(pd.DatetimeIndex(stage.known.day.unique())).day_type
    kind = stage.known.day.map(kinds)
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 4.1), sharey=True, width_ratios=(1.7, 1))
    for place, (name, colour) in enumerate((FAMILY | {PSE: MUTED}).items()):
        style = {"color": colour, "linewidth": 2, "label": LABELS[name]}
        if name == PSE:
            style |= {"linewidth": 1.8, "dashes": (4, 2.5)}
        left.plot(errors[name].groupby(stage.known.hour).mean(), **style)
        by_kind = errors[name].groupby(kind).mean()
        _dots(right, by_kind.index + 0.16 * (place - 1.5), by_kind, colour)
    _style(left, "By hour of the day")
    _style(right, "By type of day")
    left.set_ylim(0, None)
    left.set_xticks(range(0, 24, 3), [f"{h}:00" for h in range(0, 24, 3)])
    right.set_xlim(-0.5, 2.5)
    right.set_xticks([0, 1, 2], ["working day", "Saturday", "Sunday\nor holiday"])
    left.set_ylabel("mean absolute error, MW", fontsize=8.5, color=MUTED)
    handles, names = left.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower left", ncols=4, frameon=False, fontsize=8.5,
               labelcolor=MUTED)  # fmt: skip
    _finish(fig, "When the errors happen", "One model per family, default settings, 2025.",
            legend=True)  # fmt: skip
    return fig


def _group_models(stage: Stage) -> list[str]:
    return list(dict.fromkeys(n.split(" + ")[0] for n in stage.names if " + " in n))


def _group_label(name: str) -> str:
    group = re.split(" \\+ | without ", name)[1]
    return GROUP_LABELS.get(group, group)


def added_chart(stage: Stage) -> Figure:
    """MAE while feature groups are added one after another."""
    models = _group_models(stage)
    whole, later = stage.scores.MAE, stage.later_mae()
    fig, axes = plt.subplots(1, len(models), figsize=(8.4, 4.6), sharey=True, squeeze=False)
    for ax, model in zip(axes[0], models, strict=True):
        steps = [n for n in stage.names if n.startswith(f"{model} + ")]
        mae = later[steps].to_numpy()
        pse = later[PSE]
        ax.axhline(pse, color=MUTED, linewidth=1.5, dashes=(6, 4))
        ax.annotate(f"PSE {pse:,.0f}", (0, pse), (-4, 4), textcoords="offset points", va="bottom",
                    fontsize=8.5, color=MUTED)  # fmt: skip
        ax.plot(whole[steps].to_numpy(), color="#9c9c9c", linewidth=1.5, label="whole year")
        ax.plot(mae, color=BLUE, linewidth=2, marker="o", markersize=7,
                label="February to December", markeredgecolor=SURFACE,
                markeredgewidth=1.2)  # fmt: skip
        # The last value sits under both the line and the PSE mark, so it never crosses either.
        for i, height in ((0, mae[0]), (len(mae) - 1, min(mae[-1], pse))):
            ax.annotate(f"{mae[i]:,.0f}", (i, height), (0, -8), textcoords="offset points",
                        ha="center", va="top", fontsize=8.5, color=INK)  # fmt: skip
        _style(ax, LABELS[model])
        groups = [_group_label(n) for n in steps]
        groups[0] = f"calendar, {groups[0]}"
        ax.set_xticks(range(len(steps)), [groups[0], *(f"+ {g}" for g in groups[1:])],
                      rotation=60, ha="right", rotation_mode="anchor")  # fmt: skip
    axes[0][0].set_ylabel("mean absolute error, MW", fontsize=8.5, color=MUTED)
    axes[0][0].yaxis.set_major_formatter("{x:,.0f}")
    axes[0][0].set_ylim(0, 1.1 * whole.filter(like=" + ").max())
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower left", ncols=2, frameon=False, fontsize=8.5,
               labelcolor=MUTED)  # fmt: skip
    _finish(fig, "What each group of features adds",
            "Groups added from left to right, default settings, 2025.", legend=True)  # fmt: skip
    return fig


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


def _intervals(ax: Axes, gaps: list[tuple[float, float]]) -> None:
    """Dots with 95% intervals. Grey when the interval includes zero."""
    for row, (mean, half) in enumerate(gaps):
        clear = abs(mean) >= half
        colour = (RED if mean > 0 else BLUE) if clear else "#9c9c9c"
        ax.hlines(row, mean - half, mean + half, color=colour, linewidth=2)
        _dots(ax, [mean], [row], colour)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_ylim(len(gaps) - 0.5, -0.5)


def removed_chart(stage: Stage) -> Figure:
    """Change in MAE after dropping one feature group from the full set."""
    models = _group_models(stage)
    fig, axes = plt.subplots(1, len(models), figsize=(8.4, 4.1), sharey=True, sharex=True,
                             squeeze=False)  # fmt: skip
    for ax, model in zip(axes[0], models, strict=True):
        full = [n for n in stage.names if n.startswith(f"{model} + ")][-1]
        cuts = [n for n in stage.names if n.startswith(f"{model} without ")]
        _intervals(ax, [paired_gap(stage, n, full, LATER) for n in cuts])
        _style(ax, LABELS[model], grid="x")
        ax.set_yticks(range(len(cuts)), [_group_label(n) for n in cuts],
                      color=INK)  # fmt: skip
        ax.xaxis.set_major_formatter(signed)
    axes[0][0].xaxis.set_major_locator(MaxNLocator(4))
    axes[0][len(models) // 2].set_xlabel("change in MAE, MW", fontsize=8.5, color=MUTED)
    _finish(fig, "What happens when one group is taken away",
            "Change against the full set, February to December, 95% interval. Red is worse without "
            "the group, blue better, grey unclear.")  # fmt: skip
    return fig


def pse_chart(stage: Stage) -> Figure:
    """Daily MAE difference to PSE with a 95% interval, with and without January."""
    names = with_weather(stage)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 1.7 + 0.38 * len(names)), sharex=True, sharey=True)
    periods = {"Whole year": None, "February to December": LATER}
    gaps = {since: [paired_gap(stage, n, PSE, since) for n in names] for since in periods.values()}
    others = [sum(g) for column in gaps.values() for n, g in zip(names, column, strict=True)
              if n != OFF_SCALE]  # fmt: skip
    limit = 1.1 * max(others)
    lowest = min(mean - half for column in gaps.values() for mean, half in column)
    for ax, (title, since) in zip(axes, periods.items(), strict=True):
        _intervals(ax, gaps[since])
        _style(ax, title, grid="x")
        for row, (mean, _) in enumerate(gaps[since]):
            if mean > limit:
                ax.text(limit, row, f"off the scale at {signed(mean)}", ha="right", va="center",
                        fontsize=8.5, color=MUTED,
                        bbox={"facecolor": SURFACE, "edgecolor": "none"})  # fmt: skip
        ax.set_xlabel("MAE minus PSE MAE, MW", fontsize=8.5, color=MUTED)
    axes[0].set_xlim(min(1.2 * lowest, -0.1 * limit), limit)
    axes[0].xaxis.set_major_formatter(signed)
    axes[0].set_yticks(range(len(names)), [LABELS.get(n, n) for n in names], color=INK)
    _finish(fig, "Is the difference from PSE real or luck?",
            "Average daily difference in 2025 with a 95% interval. Red favours PSE, blue favours "
            "the model, grey is too close to call.")  # fmt: skip
    return fig


def typical_week(stage: Stage, model: str) -> pd.Timestamp:
    """Monday of the week whose error is the median one, so the example is not hand-picked."""
    error = stage.errors()[model].abs()
    monday = stage.known.day - pd.to_timedelta(stage.known.day.dt.dayofweek, unit="D")
    weekly = error.groupby(monday).agg(["mean", "size"])
    full = weekly[weekly["size"] == 168]["mean"].sort_values()
    return full.index[(len(full) - 1) // 2]


def week_chart(stage: Stage) -> Figure:
    """Actual demand, the best model and PSE in a week of median difficulty."""
    model = with_weather(stage)[0]
    monday = typical_week(stage, model)
    days = pd.date_range(monday, periods=7)
    rows = stage.known.day.isin(days)
    known = stage.known[rows]
    clock = pd.DatetimeIndex(known.index).tz_convert("Europe/Warsaw").tz_localize(None)
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    ax.plot(clock, known.pse / 1000, color=MUTED, linewidth=1.5, dashes=(4, 2.5),
            label="PSE forecast")  # fmt: skip
    ax.plot(clock, stage.forecasts.loc[rows, model] / 1000, color=FAMILY.get(model, BLUE),
            linewidth=2, label=f"{LABELS.get(model, model)} forecast")  # fmt: skip
    ax.plot(clock, known.load / 1000, color=INK, linewidth=1.5, label="actual demand")
    _style(ax, "")
    ax.set_xticks(
        pd.date_range(monday + pd.Timedelta("12h"), periods=7), [f"{d:%a %d %b}" for d in days]
    )
    ax.margins(x=0)
    ax.set_ylabel("GW", fontsize=8.5, color=MUTED)
    fig.legend(loc="lower left", ncols=3, frameon=False, fontsize=8.5, labelcolor=MUTED)
    _finish(fig, "An ordinary week",
            f"The week of 2025 with the median error of the best model. The axis starts at "
            f"{ax.get_ylim()[0]:.0f} GW.", legend=True)  # fmt: skip
    return fig


# README tables


def _markdown(header: list[str], rows: Iterable[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "| --- " + "| ---: " * (len(header) - 1) + "|"]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def score_table(stage: Stage) -> str:
    scores = stage.scores
    names = [NAIVE, PSE, *with_weather(stage)]
    later = stage.later_mae()
    rows = []
    for name in scores.MAE[names].sort_values().index:
        row = scores.loc[name]
        blind = scores.MAE.get(f"{name}, no weather")
        rows.append([
            f"**{LABELS[name]}**" if name in (NAIVE, PSE) else LABELS.get(name, name),
            f"{row.MAE:,.0f}", f"{later[name]:,.0f}",
            f"{row.MAPE:.2f}%", f"{row.RMSE:,.0f}", signed(row.bias), f"{row.rMAE:.2f}",
            "" if blind is None else f"{blind:,.0f}",
        ])  # fmt: skip
    if "chronos-2" not in stage.names:
        rows.append([LABELS["chronos-2"], "not run yet", *[""] * 6])
    return _markdown(
        [
            "Model",
            "MAE, MW",
            "MAE Feb-Dec",
            "MAPE",
            "RMSE, MW",
            "Bias, MW",
            "MAE / naive",
            "MAE without weather",
        ],  # fmt: skip
        rows,
    )


def option_table(stage: Stage, separator: str, first: str, options: dict[str, str]) -> str:
    """MAE by model and option, for stages whose names read `<model><separator><option>`.

    Each cell holds the whole year and February to December, the lowest of each in bold.
    """
    periods = (stage.scores.MAE, stage.later_mae())
    models = list(dict.fromkeys(n.rsplit(separator, 1)[0] for n in stage.names))
    used = [o for o in options if f"{models[0]}{separator}{o}" in stage.names]
    rows = []
    for model in sorted(models, key=lambda m: periods[0][f"{m}{separator}{used[0]}"]):
        names = [f"{model}{separator}{o}" for o in used]
        best = [mae[names].min() for mae in periods]
        cells = [
            " / ".join(
                f"**{mae[n]:,.0f}**" if mae[n] == low else f"{mae[n]:,.0f}"
                for mae, low in zip(periods, best, strict=True)
            )
            for n in names
        ]
        rows.append([LABELS[model], *cells])
    return _markdown([first, *(options[o] for o in used)], rows)


ANCHORS = {
    "nothing": "demand itself",
    "lag_recent": "minus latest known day",
    "lag7": "minus same day last week",
    "typical": "minus typical day",
    "lag_same_type": "minus last similar day",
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


def build(source: Path, target: Path) -> dict[str, str]:
    """Draw every chart the saved results allow and return the README blocks."""
    figures = target / "docs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    def draw(name: str, alt: str, fig: Figure) -> str:
        fig.savefig(figures / f"{name}.png", dpi=200, facecolor=SURFACE)
        plt.close(fig)
        return f"![{alt}](docs/figures/{name}.png)"

    names = ("models", "scores", "months", "profile", "versus_pse", "week", "groups_added",
            "groups_removed", "anchors", "weights")  # fmt: skip
    blocks = dict.fromkeys(names, NOT_RUN)
    defaults = load_stage("defaults", source)
    if defaults:
        stage = join_stages(defaults, load_stage("chronos", source))
        blocks |= {
            "models": draw("models", "MAE of every model in 2025", model_chart(stage)),
            "scores": score_table(stage),
            "months": draw("months", "MAE relative to PSE by month", month_chart(stage)),
            "profile": draw("profile", "MAE by hour and type of day", profile_chart(stage)),
            "versus_pse": draw("versus_pse", "MAE difference from PSE", pse_chart(stage)),
            "week": draw("week", "Actual demand and forecasts in one week", week_chart(stage)),
        }
    groups, anchors, weights = (load_stage(n, source) for n in ("groups", "anchors", "weights"))
    if groups and defaults and not same_features(defaults, groups):
        blocks |= {"groups_added": OUTDATED, "groups_removed": OUTDATED}
    elif groups:
        blocks |= {
            "groups_added": draw("groups_added", "MAE by feature set", added_chart(groups)),
            "groups_removed": draw(
                "groups_removed", "MAE change without a group", removed_chart(groups)
            ),
        }
    if anchors and defaults and not same_features(defaults, anchors):
        blocks["anchors"] = OUTDATED
    elif anchors:
        blocks["anchors"] = option_table(anchors, " minus ", "MAE, MW", ANCHORS)
    if weights:
        blocks["weights"] = option_table(weights, ", half-life ", "MAE, MW", HALF_LIVES)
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
    for name, body in build(source, ROOT).items():
        text = replace_block(text, name, body)
        print(f"{name:15s} {body.strip('_') if body in (NOT_RUN, OUTDATED) else 'ok'}")
    readme.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
