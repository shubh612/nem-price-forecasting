import pandas as pd

from src.config import Config
from src.evaluate import rolling_backtest
from src.features import build_features


def test_no_feature_sees_the_forecast_day(hourly):
    """Corrupt everything from midnight on day D. Features for day D must not change."""
    origin = pd.Timestamp("2025-03-15", tz="Australia/Brisbane")
    corrupted = hourly.copy()
    corrupted.loc[origin:] = 99999.0
    before, after = build_features(hourly, "SA1"), build_features(corrupted, "SA1")
    until = origin + pd.Timedelta(hours=23)
    pd.testing.assert_frame_equal(before.loc[:until], after.loc[:until])


def test_forecasts_do_not_depend_on_later_prices(hourly):
    """The same check through model fitting, for the whole first forecast day."""
    cfg = Config(test_start="2025-04-01", train_days=80, refit_days=60)
    changed = hourly.copy()
    changed.loc["2025-04-01":, "price"] = 5000.0
    a, b = (rolling_backtest(build_features(d, "SA1"), d["price"], cfg, verbose=False)
            for d in (hourly, changed))
    day = a["time"] < pd.Timestamp("2025-04-02", tz="Australia/Brisbane")
    pd.testing.assert_frame_equal(a[day].drop(columns="actual"), b[day].drop(columns="actual"))
