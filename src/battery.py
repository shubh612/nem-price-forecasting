"""Decision value: what does each forecast earn for a 1 MW / 2 MWh battery?

Each day, pick the 2 cheapest forecast hours to charge and the 2 dearest to discharge, with all
charging before all discharging so the plan is physically possible. Settle at actual prices.
"""
import numpy as np
import pandas as pd

from .config import MODELS

POWER_MW, HOURS, EFFICIENCY = 1.0, 2, 0.85  # 2 h at 1 MW = 2 MWh; round-trip efficiency assumed


def schedule(forecast: np.ndarray) -> np.ndarray:
    """Hourly grid position in MW: negative = charge, positive = discharge, 0 = idle."""
    best_value, plan = 0.0, np.zeros(len(forecast))  # staying idle is always allowed
    for split in range(HOURS, len(forecast) - HOURS + 1):
        charge = np.argsort(forecast[:split], kind="stable")[:HOURS]
        discharge = split + np.argsort(-forecast[split:], kind="stable")[:HOURS]
        value = POWER_MW * (EFFICIENCY * forecast[discharge].sum() - forecast[charge].sum())
        if value > best_value:
            best_value, plan = value, np.zeros(len(forecast))
            plan[charge], plan[discharge] = -POWER_MW, POWER_MW * EFFICIENCY
    return plan


def daily_revenue(fc: pd.DataFrame) -> pd.DataFrame:
    """Revenue in $ per day for each model, plus the perfect-foresight oracle."""
    revenue = {}
    for (model, day), g in fc.groupby(["model", fc["time"].dt.normalize()]):
        if len(g) == 24 and g["actual"].notna().all():
            actual = g["actual"].to_numpy()
            revenue[(day, model)] = schedule(g["point"].to_numpy()) @ actual
            revenue[(day, "oracle")] = schedule(actual) @ actual
    return pd.Series(revenue).unstack()


def value_table(daily: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Total revenue and share of the oracle, with and without the `top` best oracle days."""
    daily = daily[[*MODELS, "oracle"]]
    usual = daily.drop(daily["oracle"].nlargest(top).index)
    return pd.DataFrame({
        "Revenue ($)": daily.sum(), "% of oracle": 100 * daily.sum() / daily["oracle"].sum(),
        f"% of oracle, excl. top {top} days": 100 * usual.sum() / usual["oracle"].sum(),
        "Loss-making days": (daily < 0).sum()})


def revenue_gap(daily: pd.DataFrame, a: str, b: str, block: int = 7, draws: int = 5000) -> tuple:
    """Revenue of `a` minus `b` with a 95% interval, from resampling whole weeks of days."""
    gap = (daily[a] - daily[b]).to_numpy()
    starts = np.random.default_rng(0).integers(0, len(gap) - block + 1, (draws, len(gap) // block))
    means = gap[starts[:, :, None] + np.arange(block)].mean(axis=(1, 2))
    low, high = np.percentile(means, [2.5, 97.5]) * len(gap)
    return gap.sum(), low, high
