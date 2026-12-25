"""Candidate models behind one small interface: `fit(x, y, weight)` and `predict(x)`.

Tree models read the feature table as it is. Linear models and the neural network get one-hot
calendar columns, filled gaps and standardised inputs, because they cannot work without that.
"""

from __future__ import annotations

import warnings
from typing import Any, Protocol

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoCV, LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

SEED = 7
ONE_HOT = ("hour", "dow", "month", "day_type")


class Model(Protocol):
    def fit(self, x: pd.DataFrame, y: np.ndarray, weight: np.ndarray | None) -> Model: ...

    def predict(self, x: pd.DataFrame) -> np.ndarray: ...


class Trees:
    """Wrapper for libraries that accept missing values and raw integer categories."""

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def fit(self, x: pd.DataFrame, y: np.ndarray, weight: np.ndarray | None) -> Trees:
        self.estimator.fit(x, y, sample_weight=weight)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.estimator.predict(x))


class Encoder:
    """One-hot calendar columns, median fill and scaling, all learned on the training window."""

    def fit(self, x: pd.DataFrame) -> Encoder:
        self.medians = x.median()
        dense = self._dense(x)
        self.columns = dense.columns[dense.std() > 0]
        self.scaler = StandardScaler().fit(dense[self.columns])
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        dense = self._dense(x).reindex(columns=self.columns, fill_value=0.0)
        # A value far outside the training range would otherwise blow up a linear extrapolation.
        return np.clip(self.scaler.transform(dense), -6, 6)

    def _dense(self, x: pd.DataFrame) -> pd.DataFrame:
        present = [c for c in ONE_HOT if c in x]
        return pd.get_dummies(x.fillna(self.medians), columns=present, dtype=float)


class HourlyLasso:
    """A separate LASSO for each hour, the usual LEAR-style benchmark in load forecasting."""

    def __init__(self, one_standard_error: bool = False) -> None:
        # Take the strongest penalty whose cross-validated error is within one standard error of
        # the best. With 200 rows per hour the error curve is flat and its minimum is mostly noise.
        self.one_standard_error = one_standard_error

    def fit(self, x: pd.DataFrame, y: np.ndarray, weight: np.ndarray | None) -> HourlyLasso:
        self.parts: dict[int, tuple[Encoder, Any, float]] = {}
        for hour in range(24):
            mask = (x.hour == hour).to_numpy()
            encoder = Encoder().fit(x[mask])
            scale = float(y[mask].std())
            model: Any = LassoCV(cv=5, alphas=40, max_iter=5000)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(
                    encoder.transform(x[mask]),
                    y[mask] / scale,
                    sample_weight=None if weight is None else weight[mask],
                )
                if self.one_standard_error:
                    model = Lasso(alpha=_one_standard_error(model), max_iter=5000).fit(
                        encoder.transform(x[mask]),
                        y[mask] / scale,
                        sample_weight=None if weight is None else weight[mask],
                    )
            self.parts[hour] = (encoder, model, scale)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        out = np.empty(len(x))
        for hour, (encoder, model, scale) in self.parts.items():
            mask = (x.hour == hour).to_numpy()
            if mask.any():
                out[mask] = model.predict(encoder.transform(x[mask])) * scale
        return out


def _one_standard_error(search: LassoCV) -> float:
    mean = search.mse_path_.mean(axis=1)
    spread = search.mse_path_.std(axis=1, ddof=1) / np.sqrt(search.mse_path_.shape[1])
    best = mean.argmin()
    return float(search.alphas_[mean <= mean[best] + spread[best]].max())


class HongRegression:
    """Tao Hong's vanilla benchmark: calendar and temperature interactions, no demand lags."""

    def fit(self, x: pd.DataFrame, y: np.ndarray, weight: np.ndarray | None) -> HongRegression:
        design = self._design(x)
        self.columns = design.columns
        self.model = LinearRegression().fit(design, y, sample_weight=weight)
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        design = self._design(x).reindex(columns=self.columns, fill_value=0.0)
        return self.model.predict(design)

    def _design(self, x: pd.DataFrame) -> pd.DataFrame:
        hour = pd.get_dummies(x.hour, prefix="h", dtype=float)
        # Public holidays are treated as Sundays, otherwise the model has no way to see them.
        dow = pd.get_dummies(x.dow.where(x.is_holiday == 0, 6), prefix="d", dtype=float)
        month = pd.get_dummies(x.month, prefix="m", dtype=float)
        parts = [x[["trend"]] / 365, month, _cross(dow, hour)]
        if "temp" in x:
            for power in (1, 2, 3):
                scaled = (x.temp / 10) ** power
                parts += [
                    month.mul(scaled, axis=0).add_suffix(f"_t{power}"),
                    hour.mul(scaled, axis=0).add_suffix(f"_t{power}"),
                ]
        return pd.concat(parts, axis=1)


class ShortHistoryHong(HongRegression):
    """The same idea without the trend and with a smooth yearly cycle instead of months.

    The original needs a full year of data. With less, a month it has never seen gets no level and
    no temperature response, and the trend mistakes the season for growth.
    """

    def _design(self, x: pd.DataFrame) -> pd.DataFrame:
        hour = pd.get_dummies(x.hour, prefix="h", dtype=float)
        dow = pd.get_dummies(x.dow.where(x.is_holiday == 0, 6), prefix="d", dtype=float)
        parts = [x[["doy_sin", "doy_cos"]], _cross(dow, hour)]
        if "temp" in x:
            parts += [hour.mul((x.temp / 10) ** p, axis=0).add_suffix(f"_t{p}") for p in (1, 2, 3)]
        return pd.concat(parts, axis=1)


def _cross(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([b.mul(a[c], axis=0).add_prefix(f"{c}_") for c in a], axis=1)


class NeuralNet:
    """Average of a few small MLPs, since a single one depends a lot on its random start."""

    def __init__(self, members: int = 5, **params: Any) -> None:
        self.members = members
        self.params = {"early_stopping": False, "max_iter": 200} | params

    def fit(self, x: pd.DataFrame, y: np.ndarray, weight: np.ndarray | None) -> NeuralNet:
        self.encoder = Encoder().fit(x)
        self.mean, self.scale = float(y.mean()), float(y.std())
        inputs = self.encoder.transform(x)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.nets = [
                MLPRegressor(random_state=SEED + i, **self.params).fit(
                    inputs, (y - self.mean) / self.scale, sample_weight=weight
                )
                for i in range(self.members)
            ]
        return self

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        inputs = self.encoder.transform(x)
        return np.mean([n.predict(inputs) for n in self.nets], axis=0) * self.scale + self.mean


MODELS = ("hong", "hong_short", "lasso", "forest", "xgboost", "lightgbm", "catboost", "mlp")


def make_model(name: str, **params: Any) -> Model:
    """Library defaults plus `params`. Every model runs on one thread, months run in parallel."""
    if name == "hong":
        return HongRegression()
    if name == "hong_short":
        return ShortHistoryHong()
    if name == "lasso":
        return HourlyLasso(**params)
    if name == "forest":
        return Trees(RandomForestRegressor(**{"random_state": SEED, "n_jobs": 1} | params))
    if name == "xgboost":
        return Trees(XGBRegressor(**{"random_state": SEED, "n_jobs": 1} | params))
    if name == "lightgbm":
        defaults: dict[str, Any] = {"random_state": SEED, "n_jobs": 1, "verbose": -1}
        return Trees(LGBMRegressor(**defaults | params))
    if name == "catboost":
        defaults = {"random_seed": SEED, "thread_count": 1, "verbose": 0}
        return Trees(CatBoostRegressor(**defaults | {"allow_writing_files": False} | params))
    if name == "mlp":
        return NeuralNet(**params)
    raise ValueError(f"unknown model {name!r}")
