"""Investor maths, checked by hand: DCA, drawdowns, the 200-week average, holding odds, cycles."""
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import investor as inv


def daily(values, start="2024-01-01", tz="UTC"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D", tz=tz),
                     dtype=float)


# ---------- dollar-cost averaging ----------

def test_dca_on_a_flat_price_breaks_even():
    r = inv.dca(daily([100.0] * 30), amount=10, start="2024-01-01")

    assert r.buys == 5                                     # days 0, 7, 14, 21, 28
    assert (r.invested, r.btc, r.value) == pytest.approx((50, 0.5, 50))
    assert r.avg_cost == pytest.approx(100) and r.total_return == pytest.approx(0)
    assert r.lump_value == pytest.approx(50) and r.worst_return == pytest.approx(0)


def test_dca_against_lump_sum_after_a_rally():
    prices = daily([100.0] * 14 + [200.0])                 # doubles on the last day (a buy day)

    r = inv.dca(prices, amount=100, start="2024-01-01")

    assert r.buys == 3 and r.btc == pytest.approx(1 + 1 + 0.5)
    assert r.invested == pytest.approx(300) and r.value == pytest.approx(500)
    assert r.avg_cost == pytest.approx(120) and r.total_return == pytest.approx(2 / 3)
    assert r.lump_value == pytest.approx(600)              # all 300 at 100, now worth 200


def test_a_buy_day_without_a_price_buys_on_the_next_day():
    prices = daily([100.0] * 10).drop(pd.Timestamp("2024-01-08", tz="UTC"))
    prices[pd.Timestamp("2024-01-09", tz="UTC")] = 50.0

    r = inv.dca(prices, amount=100, start="2024-01-01")

    assert r.btc == pytest.approx(1 + 2)                   # day 0 at 100, day 8 at 50


def test_worst_moment_is_the_deepest_point_below_what_was_put_in():
    r = inv.dca(daily([100, 80, 50, 70, 100, 100]), amount=100, start="2024-01-01")

    assert r.worst_return == pytest.approx(-0.5)
    assert r.worst_date == pd.Timestamp("2024-01-03")


def test_monthly_buys_keep_the_day_of_the_month_where_they_can():
    assert list(inv.buy_dates("2024-01-31", "2024-04-30", "Monthly")) == [
        pd.Timestamp(d) for d in ("2024-01-31", "2024-02-29", "2024-03-31", "2024-04-30")]


def test_dca_needs_prices_in_the_window():
    with pytest.raises(ValueError, match="no prices"):
        inv.dca(daily([100.0] * 5), amount=10, start="2030-01-01")


# ---------- drawdowns and trend ----------

def test_drawdowns_and_all_time_high():
    prices = daily([1, 2, 4, 3, 2])

    assert list(inv.drawdowns(prices)) == pytest.approx([0, 0, 0, -0.25, -0.5])
    ath = inv.ath_status(prices)
    assert (ath.ath, ath.days_since, ath.drawdown) == (4, 2, pytest.approx(-0.5))
    assert ath.ath_date == pd.Timestamp("2024-01-03")


def test_200_week_average_needs_200_weeks():
    ma = inv.ma_200_week(daily([10.0] * 1500, start="2020-01-01"))

    assert np.isnan(ma.iloc[0]) and ma.iloc[-1] == pytest.approx(10)
    assert ma.first_valid_index() >= pd.Timestamp("2020-01-01") + timedelta(weeks=199)


# ---------- holding periods ----------

def test_holding_odds_count_every_buy_day_with_enough_history():
    days = pd.date_range("2014-01-01", "2016-12-31", freq="D", tz="UTC")
    price = np.select([days.year == 2014, days.year == 2015], [100.0, 200.0], 50.0)

    [one_year] = inv.holding_odds(pd.Series(price, index=days), years=(1,))

    assert one_year.starts == 365 + 365                    # 2016 buys have no year after them
    assert one_year.profitable == pytest.approx(0.5)       # 2014 doubled, 2015 lost 75%
    assert one_year.median_return == pytest.approx((1.0 - 0.75) / 2)
    assert one_year.worst_return == pytest.approx(-0.75)


# ---------- halving cycles ----------

def test_cycle_paths_start_at_one_on_each_halving_day():
    days = pd.date_range("2019-01-01", "2026-12-01", freq="D", tz="UTC")
    prices = pd.Series(np.exp(np.arange(len(days)) / 1000), index=days)

    paths = inv.cycle_paths(prices)

    assert list(paths.columns) == [2020, 2024]             # 2012 and 2016 predate the data
    assert paths[2020].iloc[0] == pytest.approx(1) and paths[2024].iloc[0] == pytest.approx(1)
    assert paths[2020].index.max() == inv.CYCLE_DAYS
    assert paths[2020][1000] == pytest.approx(np.exp(1.0))


def test_cycle_position_dates_the_next_halving_from_the_block_height():
    now = datetime(2026, 12, 12, tzinfo=timezone.utc)

    estimated = inv.cycle_position(now)
    from_height = inv.cycle_position(now, block_height=inv.NEXT_HALVING_BLOCK - 144)   # a day of blocks

    assert estimated.last_halving == date(2024, 4, 20) and estimated.days_since == 966
    assert estimated.next_halving == date(2024, 4, 20) + timedelta(days=inv.CYCLE_DAYS)
    assert from_height.next_halving == date(2026, 12, 13)
    assert from_height.progress == pytest.approx(966 / 967)


def test_trend_reading_ranks_today_against_its_own_history():
    days = pd.date_range("2018-01-01", periods=2000, freq="D", tz="UTC")
    prices = pd.Series(100.0, index=days)
    prices.iloc[-1] = 50.0                                 # one day at half the long-term average

    reading = inv.trend_reading(prices)

    assert reading.average == pytest.approx(100) and reading.multiple == pytest.approx(0.5)
    assert reading.share_at_or_below == pytest.approx(1 / len(inv.daily_prices(prices).loc[reading.since:]))


def test_trend_reading_needs_200_weeks():
    assert inv.trend_reading(daily([100.0] * 500)) is None


# ---------- smart DCA ----------

def test_a_multiplier_scales_each_buy_on_its_own_day():
    prices = daily([100.0] * 7 + [50.0] * 8)                              # buys on days 0, 7, 14
    cheap = pd.Series(prices < 75, index=prices.index)

    plain = inv.dca(prices, amount=100, start="2024-01-01")
    smart = inv.dca(prices, amount=100, start="2024-01-01", multiplier=inv.boost_when(cheap))

    assert plain.invested == pytest.approx(300) and smart.invested == pytest.approx(500)
    assert smart.btc == pytest.approx(1 + 4 + 4) and smart.boosted_buys == 2 and plain.boosted_buys == 0
    assert smart.avg_cost < plain.avg_cost


def test_days_the_multiplier_does_not_cover_buy_the_normal_amount():
    prices = daily([100.0] * 10)
    partial = pd.Series([3.0], index=[pd.Timestamp("2024-01-08", tz="UTC")])  # only the second buy

    r = inv.dca(prices, amount=10, start="2024-01-01", multiplier=partial)

    assert r.invested == pytest.approx(10 + 30) and r.boosted_buys == 1


def test_below_200_week_is_false_until_the_average_exists():
    days = pd.date_range("2018-01-01", periods=1500, freq="D", tz="UTC")
    prices = pd.Series(100.0, index=days)
    prices.iloc[-1] = 50.0

    below = inv.below_200_week(prices)

    assert not below.iloc[:1000].any() and bool(below.iloc[-1])
    assert list(inv.boost_when(below).iloc[[0, -1]]) == [1.0, inv.SMART_BOOST]


# ---------- base rates ----------

def _daily(values, start="2024-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"), dtype=float)


def test_base_rates_count_each_finished_calendar_period_once():
    # 2024-01-01 is a Monday: 21 days are three full Monday-to-Sunday weeks; the 22nd starts a fourth
    prices = _daily(100 * 1.01 ** np.arange(22))                         # up 1% every day

    day, week = inv.base_rates(prices, periods=(("1 day", "D"), ("1 week", "W-SUN")), since="2024-01-01")

    assert (day.n, day.up_share) == (21, 1.0) and day.median == pytest.approx(0.01)
    assert week.n == 2                                                   # the running fourth week is left out
    assert week.median == pytest.approx(1.01 ** 7 - 1)
    assert day.up_ci[1] == pytest.approx(1.0) and day.up_ci[0] < 0.9           # 21 for 21 is still a small sample


def test_base_rates_split_ups_and_downs_and_report_the_spread():
    moves = np.tile([0.02, -0.01], 50)                                    # alternate up 2%, down 1%
    prices = _daily(100 * np.cumprod(np.r_[1, 1 + moves]))

    day, = inv.base_rates(prices, periods=(("1 day", "D"),), since="2000-01-01")

    assert day.n == 100 and day.up_share == pytest.approx(0.5)
    assert day.low == pytest.approx(-0.01) and day.high == pytest.approx(0.02)


def test_monthly_base_rates_start_at_since_and_skip_the_running_month():
    prices = _daily(np.linspace(100, 200, 100), start="2024-01-01")       # Jan 1 .. Apr 9

    month, = inv.base_rates(prices, periods=(("1 month", "M"),), since="2024-03-01")

    assert month.n == 1 and month.up_share == 1.0                         # March only; April is still running
