import numpy as np
import pandas as pd
import pytest

from src.battery import EFFICIENCY, revenue_gap, schedule
from src.evaluate import Q_COLS, pinball, score


def test_schedule_is_feasible_for_random_prices():
    rng = np.random.default_rng(1)
    for _ in range(200):
        plan = schedule(rng.normal(80, 100, 24))
        stored = np.cumsum(np.where(plan < 0, -plan, -plan / EFFICIENCY))
        assert stored.min() > -1e-9 and stored.max() < 2 + 1e-9 and abs(stored[-1]) < 1e-9


def test_known_day_and_idle_day():
    price = np.full(24, 50.0)
    assert not schedule(price).any()  # flat prices cannot pay for the losses
    price[[2, 3]], price[[18, 19]] = 10, 200
    assert schedule(price) @ price == pytest.approx(EFFICIENCY * 400 - 20)


def test_oracle_is_never_beaten():
    rng = np.random.default_rng(2)
    for _ in range(100):
        actual, forecast = rng.normal(80, 100, (2, 24))
        assert schedule(forecast) @ actual <= schedule(actual) @ actual + 1e-9


def test_metrics_by_hand():
    assert pinball(10, 6, 0.9) == pytest.approx(3.6)
    assert pinball(6, 10, 0.9) == pytest.approx(0.4)
    g = pd.DataFrame({"actual": [100.0, -50.0], "point": [110.0, -30.0], **{c: [0.0, 0.0] for c in Q_COLS}})
    s = score(g)
    assert s["MAE"] == 15 and s["RMSE"] == pytest.approx(np.sqrt(250))
    assert s["sMAPE (%)"] == pytest.approx((200 * 10 / 210 + 200 * 20 / 80) / 2)


def test_revenue_gap_interval_contains_a_constant_gap():
    daily = pd.DataFrame({"a": np.full(70, 3.0), "b": np.full(70, 1.0)})
    assert revenue_gap(daily, "a", "b") == pytest.approx((140, 140, 140))
