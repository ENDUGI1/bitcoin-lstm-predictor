"""Order-book depth profile and the estimated liquidation heatmap."""
import numpy as np
import pandas as pd
import pytest

import market_intel as mi


# ---------- order book ----------

def _book(bid_qty=1.0, ask_qty=1.0, wall_at=None, wall_qty=0.0):
    bid_px = 99.9 - np.arange(400) * 0.01          # reaches ~4% below mid
    ask_px = 100.1 + np.arange(400) * 0.01
    bids = np.column_stack([bid_px, np.full(400, bid_qty)])
    asks = np.column_stack([ask_px, np.full(400, ask_qty)])
    if wall_at is not None:
        bids[np.argmin(np.abs(bid_px - wall_at)), 1] += wall_qty
    return {"bids": bids, "asks": asks}


def test_depth_profile_basics():
    d = mi.depth_profile(_book(), range_pct=1.0, n_bins=20)

    assert d["mid"] == pytest.approx(100.0)
    assert d["spread"] == pytest.approx(0.2)
    assert len(d["centers"]) == len(d["bid_usd"]) == len(d["ask_usd"]) == 20
    assert d["bands"][1.0]["imbalance"] == pytest.approx(0.0, abs=0.02)


def test_depth_profile_imbalance_leans_toward_the_heavier_side():
    d = mi.depth_profile(_book(bid_qty=3.0, ask_qty=1.0))

    assert d["bands"][0.5]["imbalance"] > 0.4


def test_depth_profile_finds_a_planted_wall():
    d = mi.depth_profile(_book(wall_at=99.5, wall_qty=500.0))
    top_bid = max((w for w in d["walls"] if w["side"] == "bid"), key=lambda w: w["usd"])

    assert top_bid["price"] == pytest.approx(99.5, abs=0.05)


def test_depth_profile_trims_the_range_to_what_the_book_covers():
    d = mi.depth_profile(_book(), range_pct=10.0)

    assert d["range_pct"] <= min(d["reach_bid"], d["reach_ask"]) + 1e-9
    assert 2.0 not in d["bands"] or d["reach_bid"] >= 2.0


# ---------- liquidation heatmap ----------

def _bin_of(h, price):
    return int(np.argmin(np.abs(h["centers"] - price)))


def test_heatmap_output_is_normalised(klines):
    h = mi.liquidation_heatmap(klines(np.full(48, 100.0)))

    assert h["heat"].shape == (48, len(h["centers"]))
    assert h["heat"].min() >= 0
    assert max(h["heat"].max(), h["long_now"].max(), h["short_now"].max()) == pytest.approx(1.0)
    assert h["method"] == "volume"


def test_heatmap_puts_longs_below_and_shorts_above_price(klines):
    h = mi.liquidation_heatmap(klines(np.full(48, 100.0)))

    assert h["top_long"] and all(c["price"] < h["ref"] for c in h["top_long"])
    assert h["top_short"] and all(c["price"] > h["ref"] for c in h["top_short"])
    # The 10x tier liquidates ~10% away from entry.
    assert h["long_now"][_bin_of(h, 100 * (1 - 0.1 + mi.MAINT_MARGIN))] > 0
    assert h["short_now"][_bin_of(h, 100 * (1 + 0.1 - mi.MAINT_MARGIN))] > 0


def test_heatmap_clears_levels_that_price_traded_through(klines):
    kl = klines(np.full(48, 100.0))
    kl.iloc[-2, kl.columns.get_loc("Low")] = 85.0      # a wick through every long tier
    h = mi.liquidation_heatmap(kl)

    long_10x = h["long_now"][_bin_of(h, 90.4)]
    short_10x = h["short_now"][_bin_of(h, 109.6)]      # untouched mirror level
    assert long_10x < 0.1 * short_10x


def test_heatmap_uses_open_interest_when_available(klines):
    kl = klines(np.full(48, 100.0))
    oi = pd.DataFrame({"oi_usd": np.linspace(1e9, 1.2e9, 48)}, index=kl.index)

    assert mi.liquidation_heatmap(kl, oi=oi)["method"] == "oi"


def test_heatmap_falls_back_to_volume_when_oi_is_sparse(klines):
    kl = klines(np.full(48, 100.0))
    oi = pd.DataFrame({"oi_usd": [1e9]}, index=kl.index[:1])   # covers ~2% of candles

    assert mi.liquidation_heatmap(kl, oi=oi)["method"] == "volume"
