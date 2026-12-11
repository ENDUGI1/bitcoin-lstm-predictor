"""Technical indicators and key levels used by the Toolkit view."""
import numpy as np
import pandas as pd
import pytest

import market_intel as mi


@pytest.mark.parametrize("prices, expected", [
    (np.arange(100.0, 130.0), 100.0),     # only gains
    (np.arange(130.0, 100.0, -1), 0.0),   # only losses
    (np.full(30, 100.0), 50.0),           # no movement
])
def test_rsi_edge_cases(prices, expected):
    assert mi.rsi(pd.Series(prices)).iloc[-1] == pytest.approx(expected)


def test_rsi_stays_within_bounds_on_noisy_data():
    rng = np.random.default_rng(7)
    r = mi.rsi(pd.Series(100 + rng.normal(0, 1, 500).cumsum()))

    assert r.between(0, 100).all()


def test_atr_of_constant_range_candles_equals_the_range(klines):
    df = klines(np.full(50, 100.0), spread=2.0)   # every candle spans 4.0, no gaps

    assert mi.atr(df).iloc[-1] == pytest.approx(4.0)


def test_bollinger_bands_are_symmetric_around_the_mean():
    close = pd.Series(np.sin(np.linspace(0, 6, 60)) + 100)
    mid, upper, lower = mi.bollinger(close, n=20, k=2)

    assert (upper - mid).dropna().values == pytest.approx((mid - lower).dropna().values)
    assert mid.iloc[-1] == pytest.approx(close.iloc[-20:].mean())


def test_session_vwap_resets_at_midnight_utc(klines):
    df = klines([100.0] * 24 + [200.0] * 24, spread=0.0, start="2026-03-01")
    vwap = mi.session_vwap(df)

    assert vwap.iloc[23] == pytest.approx(100.0)   # last bar of day one
    assert vwap.iloc[24] == pytest.approx(200.0)   # first bar of day two starts fresh


def test_key_levels_are_sorted_and_measured_from_price(klines):
    d1 = klines(np.linspace(90, 110, 30), freq="D", start="2026-03-01")
    w1 = klines([95.0, 105.0], freq="W", start="2026-03-01")
    levels = mi.key_levels(d1, w1, None, price=100.0)

    prices = [lv["price"] for lv in levels]
    assert prices == sorted(prices, reverse=True)
    assert {"Today open", "Yesterday high", "Yesterday low", "Month open",
            "Week open", "Last week high", "Last week low"} <= {lv["name"] for lv in levels}
    week_open = next(lv for lv in levels if lv["name"] == "Week open")
    assert week_open["dist_pct"] == pytest.approx(5.0)


def test_key_levels_tolerate_missing_frames():
    assert mi.key_levels(None, None, None, price=100.0) == []
