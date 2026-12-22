import pandas as pd

from src import data
from src.config import Config
from src.data import clean_month


def test_interval_end_becomes_hour_start(raw_month):
    hourly, _ = clean_month(raw_month)
    assert len(hourly) == 31 * 24
    assert hourly.index[0] == pd.Timestamp("2025-01-01 00:00", tz="Australia/Brisbane")
    assert hourly["price"].iloc[0] == sum(range(12)) / 12  # 00:05 to 01:00, nothing else


def test_market_time_has_no_daylight_saving(raw_month):
    hourly, _ = clean_month(raw_month)
    assert {ts.utcoffset().total_seconds() for ts in hourly.index} == {36000}


def test_duplicates_keep_latest_revision(raw_month):
    revised = raw_month.iloc[[0]].assign(RRP=1200.0)
    hourly, report = clean_month(pd.concat([raw_month, revised]))
    assert report["duplicates"] == 1
    assert hourly["price"].iloc[0] == (1200 + sum(range(1, 12))) / 12


def test_short_gap_filled_from_past_and_long_gap_left_missing(raw_month):
    raw = raw_month.drop(index=[5, 6, *range(24, 36)])
    hourly, report = clean_month(raw)
    assert report["missing_intervals"] == 14 and report["missing_hours"] == 1
    assert hourly["price"].iloc[0] == (sum(range(12)) - 5 - 6 + 4 + 4) / 12
    assert pd.isna(hourly["price"].iloc[2])


def test_missing_month_edges_are_reported(raw_month):
    hourly, report = clean_month(raw_month.iloc[24:-24])
    assert len(hourly) == 31 * 24 and report["missing_hours"] == 4


def test_thirty_minute_files_work(raw_month):
    hourly, _ = clean_month(raw_month.iloc[5::6])
    assert len(hourly) == 31 * 24 and hourly["price"].iloc[0] == (5 + 11) / 2


def test_download_builds_the_aemo_url_and_caches(raw_month, tmp_path, monkeypatch):
    calls = []

    class Reply:
        text = raw_month.to_csv(index=False)
        content = text.encode()

        def raise_for_status(self):
            pass

    monkeypatch.setattr(data, "RAW", tmp_path / "raw")
    monkeypatch.setattr(data, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(data.requests, "get", lambda url, **kw: calls.append(url) or Reply())
    cfg = Config(start="2025-01", end="2025-01")
    data.load_hourly(cfg)
    df, _ = data.load_hourly(cfg)
    assert len(df) == 31 * 24
    assert calls == ["https://www.aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_202501_SA1.csv"]
