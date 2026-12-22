"""Rolling out-of-sample backtest and forecast metrics."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from .config import MARKET_TZ, MODELS, QUANTILES, SPIKE, Config
from .models import make_models

Q_COLS = [f"q{int(q * 100):02d}" for q in QUANTILES]


def rolling_backtest(X: pd.DataFrame, y: pd.Series, cfg: Config, verbose=True) -> pd.DataFrame:
    """Refit every `refit_days` on the previous `train_days`, then forecast the next block.

    Every training row is strictly earlier than every test row in the block.
    """
    start = pd.Timestamp(cfg.test_start, tz=MARKET_TZ)
    usable = y.notna() & X["price_lag_168"].notna()
    out = []
    while start <= X.index[-1]:
        stop = start + pd.Timedelta(days=cfg.refit_days)
        past = (X.index >= start - pd.Timedelta(days=cfg.train_days)) & (X.index < start) & usable
        block = (X.index >= start) & (X.index < stop)
        assert X.index[past].max() < X.index[block].min()
        for name, model in make_models().items():
            point, q = model.fit(X[past], y[past].to_numpy()).predict(X[block])
            part = pd.DataFrame(q, index=X.index[block], columns=Q_COLS)
            out.append(part.assign(point=point, actual=y[block], model=name))
        if verbose:
            print(f"  trained on {past.sum():,} hours, forecast {start:%Y-%m-%d} onward")
        start = stop
    return pd.concat(out).rename_axis("time").reset_index()


def pinball(actual, forecast, q):
    error = actual - forecast
    return np.maximum(q * error, (q - 1) * error)


def score(g: pd.DataFrame) -> pd.Series:
    g = g.dropna(subset=["actual"])
    error = g["point"] - g["actual"]
    size = g["point"].abs() + g["actual"].abs()
    losses = [pinball(g["actual"], g[c], q).mean() for c, q in zip(Q_COLS, QUANTILES)]
    return pd.Series({
        "MAE": error.abs().mean(), "RMSE": np.sqrt((error ** 2).mean()),
        "sMAPE (%)": (200 * error.abs() / size.where(size > 0)).fillna(0).mean(),
        "Pinball": np.mean(losses),
        "90% interval coverage (%)": 100 * g["actual"].between(g["q05"], g["q95"]).mean()})


def metrics_table(fc: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({m: score(fc[fc["model"] == m]) for m in MODELS}).T


def regime_table(fc: pd.DataFrame) -> pd.DataFrame:
    """MAE split by the price that actually occurred, with the number of hours in each group."""
    fc = fc.dropna(subset=["actual"])
    regime = pd.cut(fc["actual"], [-np.inf, 0, SPIKE, np.inf], right=False,
                    labels=["Negative", "Normal", "Spike"])
    error = (fc["point"] - fc["actual"]).abs()
    table = error.groupby([fc["model"], regime], observed=False).mean().unstack().loc[list(MODELS)]
    table.loc["hours"] = regime[fc["model"] == MODELS[0]].value_counts()
    return table


def diebold_mariano(fc: pd.DataFrame, a: str, b: str, lags: int = 7) -> tuple[float, float]:
    """Test on daily mean absolute error, with Newey-West variance. Negative favours `a`."""
    err = (fc["point"] - fc["actual"]).abs()
    daily = err.groupby([fc["model"], fc["time"].dt.normalize()]).mean()
    diff = (daily[a] - daily[b]).dropna().to_numpy()
    n, c = len(diff), diff - diff.mean()
    var = c @ c / n + 2 * sum((1 - k / (lags + 1)) * (c[k:] @ c[:-k]) / n for k in range(1, lags + 1))
    stat = diff.mean() / np.sqrt(var / n)
    return float(stat), float(2 * norm.sf(abs(stat)))
