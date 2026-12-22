"""Download AEMO price and demand files and turn them into a clean hourly table.

Timestamp rules that matter:
* AEMO stamps are AEST (UTC+10) all year. There is no daylight saving in market time.
* AEMO stamps mark the END of an interval: 00:05 covers 00:00-00:05. We shift to the interval
  START before resampling, otherwise the last interval of each hour lands in the next hour.
* Dispatch data is 5-minute from 1 October 2021 and 30-minute before. Both are handled.
"""
import pandas as pd
import requests

from .config import MARKET_TZ, PROCESSED, RAW, Config

URL = "https://www.aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{ym}_{region}.csv"
MAX_FILL_MINUTES = 15  # longer gaps stay missing


def download_month(month: pd.Period, region: str) -> pd.DataFrame:
    """Return one raw monthly file, downloading it only if it is not already in data/raw."""
    ym = month.strftime("%Y%m")
    path = RAW / f"PRICE_AND_DEMAND_{ym}_{region}.csv"
    if not path.exists():
        url = URL.format(ym=ym, region=region)
        reply = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
        reply.raise_for_status()
        if not reply.text.lstrip().startswith("REGION"):
            raise ValueError(f"{url} did not return a price and demand CSV")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(reply.content)
    return pd.read_csv(path)


def clean_month(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean one month and average it to hours, indexed by hour start in AEST."""
    df = raw.rename(columns={"RRP": "price", "TOTALDEMAND": "demand"})
    end = pd.to_datetime(df["SETTLEMENTDATE"], format="%Y/%m/%d %H:%M:%S")
    df = df.assign(end=end)[["end", "price", "demand"]].sort_values("end", kind="stable")

    n_dup = int(df["end"].duplicated().sum())
    df = df.drop_duplicates("end", keep="last").set_index("end")  # last row = latest revision
    step = df.index.to_series().diff().mode()[0]
    df.index = (df.index - step).tz_localize(MARKET_TZ)           # interval end -> interval start

    # A complete grid makes gaps visible. It covers the whole month, so missing edges show too.
    first = df.index[len(df) // 2].normalize().replace(day=1)
    grid = pd.date_range(first, first + pd.offsets.MonthBegin(1), freq=step, inclusive="left")
    df = df.reindex(grid)
    n_missing = int(df["price"].isna().sum())

    # Forward fill uses past values only; interpolation would pull in the future.
    fill = int(pd.Timedelta(minutes=MAX_FILL_MINUTES) / step)  # 3 for 5-minute data, 0 for 30-minute
    if fill:
        df = df.ffill(limit=fill)
    per_hour = int(pd.Timedelta(hours=1) / step)
    hourly = df.resample("1h").mean().where(df.resample("1h").count() == per_hour)
    return hourly, {"duplicates": n_dup, "missing_intervals": n_missing,
                    "missing_hours": int(hourly["price"].isna().sum())}


def load_hourly(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full hourly table plus a data-quality report with one row per month."""
    frames, report = [], {}
    for month in pd.period_range(cfg.start, cfg.end, freq="M"):
        hourly, report[str(month)] = clean_month(download_month(month, cfg.region))
        frames.append(hourly)
    df = pd.concat(frames)
    df.index.name = "time"
    if not (df.index.is_unique and df.index.is_monotonic_increasing):
        raise ValueError("Hourly index is not unique and sorted")
    df = df.asfreq("1h")
    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED / f"{cfg.region}_hourly.parquet")
    return df, pd.DataFrame(report).T.rename_axis("month")
