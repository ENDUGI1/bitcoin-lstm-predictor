"""Position sizing: the one calculator where a wrong number costs real money."""
import pytest

import market_intel as mi


def test_long_position_matches_hand_calculation():
    r = mi.position_size(account=1000, risk_pct=1, entry=100, stop=95, leverage=5, side="long")

    assert r["ok"]
    assert r["risk_usd"] == pytest.approx(10)
    assert r["qty"] == pytest.approx(2)            # $10 risk / $5 stop distance
    assert r["notional"] == pytest.approx(200)
    assert r["margin"] == pytest.approx(40)
    assert r["effective_leverage"] == pytest.approx(0.2)
    assert r["liq_price"] == pytest.approx(100 * (1 - 1 / 5 + mi.MAINT_MARGIN))
    assert r["stop_before_liq"]
    assert [price for _, price in r["targets"]] == pytest.approx([105, 110, 115])


def test_short_position_mirrors_the_long():
    r = mi.position_size(account=1000, risk_pct=1, entry=100, stop=105, leverage=5, side="short")

    assert r["ok"]
    assert r["qty"] == pytest.approx(2)
    assert r["liq_price"] == pytest.approx(100 * (1 + 1 / 5 - mi.MAINT_MARGIN))
    assert [price for _, price in r["targets"]] == pytest.approx([95, 90, 85])


@pytest.mark.parametrize("side, entry, stop", [
    ("long", 100, 90), ("long", 64_000, 63_100), ("short", 100, 104), ("short", 64_000, 65_500),
])
@pytest.mark.parametrize("risk_pct", [0.5, 1, 2])
def test_loss_at_stop_equals_the_risk_budget(side, entry, stop, risk_pct):
    r = mi.position_size(account=2500, risk_pct=risk_pct, entry=entry, stop=stop, leverage=10, side=side)

    assert r["qty"] * abs(entry - stop) == pytest.approx(2500 * risk_pct / 100)


def test_flags_a_stop_that_sits_beyond_liquidation():
    # 20x long liquidates near 95.4, so a stop at 90 would never be reached.
    r = mi.position_size(account=1000, risk_pct=1, entry=100, stop=90, leverage=20, side="long")

    assert r["ok"]
    assert not r["stop_before_liq"]


def test_flags_margin_larger_than_the_account():
    # A tight stop forces a large size; at 1x the margin is the full notional.
    r = mi.position_size(account=100, risk_pct=5, entry=100, stop=99.9, leverage=1, side="long")

    assert r["margin_exceeds_account"]


@pytest.mark.parametrize("side, stop", [("long", 100), ("long", 101), ("short", 100), ("short", 99)])
def test_rejects_a_stop_on_the_wrong_side(side, stop):
    r = mi.position_size(account=1000, risk_pct=1, entry=100, stop=stop, leverage=5, side=side)

    assert not r["ok"]
    assert "stop" in r["error"]


@pytest.mark.parametrize("field", ["account", "risk_pct", "entry", "stop", "leverage"])
def test_rejects_non_positive_inputs(field):
    args = dict(account=1000, risk_pct=1, entry=100, stop=95, leverage=5)
    args[field] = 0

    assert not mi.position_size(**args, side="long")["ok"]
