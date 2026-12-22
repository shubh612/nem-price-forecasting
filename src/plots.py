"""The three README figures."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from .config import FIGURES, LABELS, MARKET_TZ, MODELS

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed colour per model in every figure (colour-blind-checked order).
COLOR = dict(zip(MODELS, ("#257de0", "#f47230", "#00b894", "#6a4ce2")))
STYLE = {"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
         "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
         "axes.titlelocation": "left", "axes.titleweight": "bold", "savefig.dpi": 160,
         "figure.constrained_layout.use": True}


def _save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name)
    return fig


def forecast_example(fc: pd.DataFrame, region: str, days: int = 10):
    """Forecast against actual for the block of days with the most typical LightGBM error."""
    g = fc[fc["model"] == "lightgbm"].set_index("time")
    block = (g.index - g.index[0]).days // days
    mae = (g["point"] - g["actual"]).abs().groupby(block).mean()
    g = g[block == (mae - mae.median()).abs().idxmin()]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 3.8))
        ax.fill_between(g.index, g["q05"], g["q95"], color=COLOR["lightgbm"], alpha=0.18, lw=0,
                        label="LightGBM 90% interval")
        ax.plot(g.index, g["actual"], color=INK, lw=1.4, label="Actual")
        ax.plot(g.index, g["point"], color=COLOR["lightgbm"], lw=2, label="LightGBM median")
        lo, hi = g[["actual", "point"]].min().min(), g[["actual", "point"]].max().max()
        ax.set_ylim(min(lo, g["q05"].min()) * 1.05 - 10, max(hi, g["q95"].quantile(0.98)) * 1.1)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=MARKET_TZ))
        ax.set(title=f"{region}: day-ahead forecast in a typical {days}-day period of {g.index[0]:%Y}",
               ylabel="Price ($/MWh)")
        fig.legend(ncols=3, loc="outside lower center", frameon=False)
    return _save(fig, f"{region}_forecast_example.png")


def error_by_hour(fc: pd.DataFrame, region: str):
    error = (fc["point"] - fc["actual"]).abs()
    table = error.groupby([fc["time"].dt.hour, fc["model"]]).mean().unstack()
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 3.8))
        for m in MODELS:
            ax.plot(table.index, table[m], color=COLOR[m], lw=2, label=LABELS[m])
        ax.set(title=f"{region}: forecast error by hour of day", xlabel="Hour starting (AEST)",
               ylabel="MAE ($/MWh)", xticks=range(0, 24, 3), xlim=(0, 23))
        ax.set_ylim(bottom=0)
        fig.legend(ncols=4, loc="outside lower center", frameon=False)
    return _save(fig, f"{region}_error_by_hour.png")


def battery_value(value: pd.DataFrame, region: str):
    share = value["% of oracle"].loc[list(MODELS)][::-1]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(9, 2.8))
        bars = ax.barh([LABELS[m] for m in share.index], share, height=0.55,
                       color=[COLOR[m] for m in share.index])
        ax.bar_label(bars, labels=[f"{v:.1f}%  (${value.loc[m, 'Revenue ($)']:,.0f})"
                                   for m, v in share.items()], padding=5, color=INK)
        ax.axvline(100, color=INK, lw=1.2)
        ax.annotate("Perfect foresight", (100, 1), xycoords=("data", "axes fraction"),
                    xytext=(-5, 2), textcoords="offset points", ha="right", color=MUTED)
        ax.set(title=f"{region}: battery revenue captured, 1 MW / 2 MWh",
               xlabel="Share of perfect-foresight revenue (%)", xlim=(min(0, share.min() * 1.1), 104))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0, labelcolor=INK)
    return _save(fig, f"{region}_battery_value.png")
