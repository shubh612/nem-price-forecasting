"""Run everything: python -m src.run_pipeline [--region NSW1 --start 2023-12 --end 2026-11 ...]"""
import argparse
from dataclasses import fields

import matplotlib

from . import battery, evaluate, plots
from .config import LABELS, RESULTS, ROOT, Config
from .data import load_hourly
from .features import build_features

START, END = "<!-- results:start -->", "<!-- results:end -->"


def markdown(table, index_name, decimals=1):
    table = table.rename(index={**LABELS, "oracle": "Perfect foresight", "hours": "Number of hours"})
    lines = [f"| {index_name} | " + " | ".join(table.columns) + " |",
             "|---|" + "---:|" * len(table.columns)]
    for name, row in table.iterrows():
        cells = [f"{v:,.0f}" if c in ("Revenue ($)", "Loss-making days") or name == "Number of hours"
                 else f"{v:,.{decimals}f}" for c, v in row.items()]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_results(cfg, fc, metrics, regimes, value, daily):
    """Save the tables and put the default run in the README between its markers."""
    tests = []
    for rival in ("naive_24h", "naive_168h", "ridge"):
        stat, p = evaluate.diebold_mariano(fc, "lightgbm", rival)
        tests.append(f"{LABELS[rival]}: {stat:.2f} (p {'< 0.001' if p < 0.001 else f'= {p:.3f}'})")
    gaps = []
    for rival in ("naive_24h", "naive_168h", "ridge"):
        gap, low, high = battery.revenue_gap(daily, "lightgbm", rival)
        gaps.append(f"{LABELS[rival]}: {gap:,.0f} ({low:,.0f} to {high:,.0f})")
    text = "\n\n".join([
        f"Region {cfg.region}, out-of-sample from {fc['time'].min():%d %B %Y} to "
        f"{fc['time'].max():%d %B %Y}, {len(daily)} complete days. Prices in $/MWh.",
        "**Forecast accuracy**", markdown(metrics, "Model"),
        "**Battery value**", markdown(value, "Schedule based on"),
        "Extra revenue in $ from LightGBM over each rival, with a 95% weekly block-bootstrap "
        "interval. " + "; ".join(gaps) + ".",
        "**MAE by actual price regime**", markdown(regimes, "Model"),
        "Diebold-Mariano statistic on daily MAE, LightGBM against each rival (negative favours "
        "LightGBM). " + "; ".join(tests) + "."])
    (RESULTS / f"{cfg.region}_results.md").write_text(text + "\n", encoding="utf-8")
    readme = ROOT / "README.md"
    if cfg == Config() and readme.exists():
        old = readme.read_text(encoding="utf-8")
        if START in old and END in old:
            new = old.split(START)[0] + f"{START}\n{text}\n{END}" + old.split(END)[1]
            readme.write_text(new, encoding="utf-8")
    return text


def run(cfg: Config):
    RESULTS.mkdir(exist_ok=True)
    print("1/4 Loading AEMO data")
    df, quality = load_hourly(cfg)
    quality.to_csv(RESULTS / f"{cfg.region}_data_quality.csv")
    print(f"  {len(df):,} hours, {quality['duplicates'].sum()} duplicates removed, "
          f"{quality['missing_intervals'].sum()} intervals missing")
    print("2/4 Building features")
    X = build_features(df, cfg.region)
    print("3/4 Rolling backtest")
    fc = evaluate.rolling_backtest(X, df["price"], cfg)
    fc.to_parquet(RESULTS / f"{cfg.region}_forecasts.parquet")
    print("4/4 Scoring, battery check and figures")
    metrics, regimes = evaluate.metrics_table(fc), evaluate.regime_table(fc)
    daily = battery.daily_revenue(fc)
    value = battery.value_table(daily)
    metrics.to_csv(RESULTS / f"{cfg.region}_metrics.csv")
    value.to_csv(RESULTS / f"{cfg.region}_battery_value.csv")
    print("\n" + write_results(cfg, fc, metrics, regimes, value, daily))
    plots.forecast_example(fc, cfg.region)
    plots.error_by_hour(fc, cfg.region)
    plots.battery_value(value, cfg.region)
    return fc, metrics, regimes, value


if __name__ == "__main__":
    matplotlib.use("Agg")
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        parser.add_argument("--" + f.name.replace("_", "-"), type=f.type, default=f.default)
    run(Config(**vars(parser.parse_args())))
