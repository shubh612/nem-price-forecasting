"""Forecasting models with one interface: fit(X, y), then predict(X) -> (point, quantiles).

Prices run from -$1,000 to above $20,000/MWh, so all models learn on asinh((price - median) / MAD),
a log-like transform that accepts negative prices. Its constants come from the training window.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import PRICE_CAP, PRICE_FLOOR, QUANTILES
from .features import PRICE_COLS


class AsinhScaler:
    def fit(self, y):
        self.centre = np.nanmedian(y)
        self.scale = max(np.nanmedian(np.abs(y - self.centre)), 1.0)
        return self

    def forward(self, y):
        return np.arcsinh((y - self.centre) / self.scale)

    def inverse(self, z):
        price = np.sinh(np.clip(z, -20, 20)) * self.scale + self.centre
        return np.clip(price, PRICE_FLOOR, PRICE_CAP)


class ResidualQuantileModel:
    """Turns a point forecaster into a probabilistic one, using past errors for the same hour."""

    def fit(self, X, y):
        self.scaler = AsinhScaler().fit(y)
        self._fit_point(X, y)
        error = pd.Series(self.scaler.forward(y) - self._point_z(X), index=X.index)
        self.error_q = error.groupby(X["hour"]).quantile(QUANTILES).unstack()
        return self

    def predict(self, X):
        z = self._point_z(X)
        q = self.scaler.inverse(z[:, None] + self.error_q.loc[X["hour"]].to_numpy())
        return self.scaler.inverse(z), q


class Naive(ResidualQuantileModel):
    """Same hour yesterday (lag 24) or same hour last week (lag 168)."""

    def __init__(self, lag):
        self.column = f"price_lag_{lag}"

    def _fit_point(self, X, y):
        pass

    def _point_z(self, X):
        filled = X[self.column].fillna(X["price_same_hour_7d"])
        return self.scaler.forward(filled.to_numpy())


class HourlyRidge(ResidualQuantileModel):
    """One ridge regression per hour of day; the penalty is chosen on time-ordered folds."""

    def _design(self, X):
        A = X.drop(columns=["hour", "local_hour", "dayofweek", "month", "season"]).copy()
        A[PRICE_COLS] = self.scaler.forward(A[PRICE_COLS])
        for d in range(1, 7):
            A[f"dow_{d}"] = (X["dayofweek"] == d).astype(float)
        angle = 2 * np.pi * (X.index.dayofyear.to_numpy() / 365.25)
        A["year_sin"], A["year_cos"] = np.sin(angle), np.cos(angle)
        return A

    def _fit_point(self, X, y):
        A, z = self._design(X), pd.Series(self.scaler.forward(y), index=X.index)
        self.by_hour = {}
        for h, rows in A.groupby(X["hour"]):
            model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler(),
                                  RidgeCV(alphas=np.logspace(-1, 4, 11), cv=TimeSeriesSplit(5),
                                          scoring="neg_mean_absolute_error"))
            self.by_hour[h] = model.fit(rows, z.loc[rows.index])

    def _point_z(self, X):
        A, out = self._design(X), pd.Series(index=X.index, dtype=float)
        for h, rows in A.groupby(X["hour"]):
            out.loc[rows.index] = self.by_hour[h].predict(rows)
        return out.to_numpy()


class LightGBMQuantile:
    """One LightGBM model per quantile. The median is the point forecast.

    Hyperparameters were fixed in advance and never tuned on the test period.
    """
    PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=100,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=0,
                  deterministic=True, force_row_wise=True, verbose=-1)

    def fit(self, X, y):
        self.scaler = AsinhScaler().fit(y)
        z = self.scaler.forward(y)
        self.models = [lgb.LGBMRegressor(objective="quantile", alpha=a, **self.PARAMS).fit(X, z)
                       for a in QUANTILES]
        return self

    def predict(self, X):
        z = np.column_stack([m.predict(X) for m in self.models])
        q = self.scaler.inverse(np.sort(z, axis=1))  # sorting removes quantile crossing
        return q[:, QUANTILES.index(0.50)], q


def make_models() -> dict:
    return {"naive_24h": Naive(24), "naive_168h": Naive(168),
            "ridge": HourlyRidge(), "lightgbm": LightGBMQuantile()}
