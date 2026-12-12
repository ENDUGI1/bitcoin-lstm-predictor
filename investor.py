"""Long-horizon maths for spot investors: DCA, drawdowns, base rates, holding periods, halving cycles.

Pure functions over a daily price series (UTC dates, e.g. CoinMetrics PriceUSD).
No Streamlit and no network: ``investor_view`` fetches and renders.

Everything here describes the past. Bitcoin has had only four halving cycles,
so cycle comparisons are a small sample, and none of this predicts the next one.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from track_record import wilson_interval

HALVINGS = (date(2012, 11, 28), date(2016, 7, 9), date(2020, 5, 11), date(2024, 4, 20))
NEXT_HALVING_BLOCK = 1_050_000
BLOCK_TIME = timedelta(minutes=10)
CYCLE_DAYS = 1460                        # about four years, one halving to the next
WEEKS_200 = 200
FREQUENCIES = {"Weekly": pd.DateOffset(weeks=1), "Monthly": pd.DateOffset(months=1)}
SMART_BOOST = 2.0                        # a valuation rule buys this many times the normal amount


def _on_days(series: pd.Series) -> pd.Series:
    """The series on a tz-naive, sorted, de-duplicated daily index."""
    s = series.copy()
    idx = pd.DatetimeIndex(s.index)
    s.index = (idx.tz_convert(None) if idx.tz is not None else idx).normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def daily_prices(prices: pd.Series) -> pd.Series:
    """Positive prices on a tz-naive, sorted, de-duplicated daily index."""
    s = prices.dropna()
    return _on_days(s[s > 0])


# ==============================================================================
# DOLLAR-COST AVERAGING
# ==============================================================================

@dataclass(frozen=True)
class DcaResult:
    buys: int
    invested: float
    btc: float
    value: float                         # holdings at the last price
    lump_value: float                    # the same total, all invested on the first buy date
    worst_return: float                  # deepest point underwater along the way (≤ 0 if ever)
    worst_date: pd.Timestamp
    path: pd.DataFrame = None            # daily "invested" and "value"
    boosted_buys: int = 0                # buys a valuation rule scaled above the normal amount

    @property
    def avg_cost(self) -> float:
        return self.invested / self.btc

    @property
    def total_return(self) -> float:
        return self.value / self.invested - 1

    @property
    def lump_return(self) -> float:
        return self.lump_value / self.invested - 1


def buy_dates(start, end, every: str) -> pd.DatetimeIndex:
    """Scheduled buys from ``start`` to ``end``: weekly, or monthly on the same day of the month."""
    step = FREQUENCIES[every]
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    dates, k = [], 0
    while (d := start + step * k) <= end:
        dates.append(d)
        k += 1
    return pd.DatetimeIndex(dates)


def dca(prices: pd.Series, amount: float, start, end=None, every: str = "Weekly",
        multiplier: pd.Series | None = None) -> DcaResult:
    """Buy ``amount`` dollars of BTC on each scheduled date, at that day's price.

    A scheduled day without a price buys on the next day that has one. No
    fees or slippage, so real results would be slightly worse. ``multiplier``
    scales each buy by its value on the buy day (days it doesn't cover buy the
    normal amount), for rules that buy more when BTC looks cheap.
    """
    s = daily_prices(prices)
    end = pd.Timestamp(end).normalize() if end is not None else s.index[-1]
    s = s[(s.index >= pd.Timestamp(start).normalize()) & (s.index <= end)]
    if s.empty or amount <= 0:
        raise ValueError("no prices in the chosen window")
    filled = s.index[s.index.searchsorted(buy_dates(s.index[0], end, every))
                     .clip(max=len(s) - 1)]
    scale = (np.ones(len(filled)) if multiplier is None
             else _on_days(multiplier).reindex(filled).fillna(1.0).to_numpy(dtype=float))
    spend = amount * scale
    bought = pd.Series(spend / s.loc[filled].values, index=filled).groupby(level=0).sum()
    spent = pd.Series(spend, index=filled).groupby(level=0).sum()
    btc = bought.reindex(s.index, fill_value=0.0).cumsum()
    invested = spent.reindex(s.index, fill_value=0.0).cumsum()
    path = pd.DataFrame({"invested": invested, "value": btc * s})
    underwater = path["value"] / path["invested"] - 1
    total = float(invested.iloc[-1])
    return DcaResult(
        buys=len(filled), invested=total, btc=float(btc.iloc[-1]), value=float(path["value"].iloc[-1]),
        lump_value=total / float(s.iloc[0]) * float(s.iloc[-1]),
        worst_return=float(underwater.min()), worst_date=underwater.idxmin(), path=path,
        boosted_buys=int((scale > 1).sum()),
    )


def boost_when(condition: pd.Series, boost: float = SMART_BOOST) -> pd.Series:
    """A ``dca`` multiplier: ``boost`` times the normal buy on days the condition holds."""
    return condition.astype(float) * (boost - 1.0) + 1.0


def below_200_week(prices: pd.Series) -> pd.Series:
    """Days the price closed under its 200-week average (False before the average exists)."""
    s = daily_prices(prices)
    return s < ma_200_week(s)


# ==============================================================================
# DRAWDOWNS AND LONG-TERM TREND
# ==============================================================================

@dataclass(frozen=True)
class AthStatus:
    ath: float
    ath_date: pd.Timestamp
    drawdown: float                      # last price vs the all-time high (≤ 0)
    days_since: int


def drawdowns(prices: pd.Series) -> pd.Series:
    s = daily_prices(prices)
    return s / s.cummax() - 1


def ath_status(prices: pd.Series) -> AthStatus:
    s = daily_prices(prices)
    ath_date = s.idxmax()
    return AthStatus(ath=float(s.max()), ath_date=ath_date, drawdown=float(s.iloc[-1] / s.max() - 1),
                     days_since=int((s.index[-1] - ath_date).days))


def ma_200_week(prices: pd.Series) -> pd.Series:
    """200-week simple moving average of weekly (Sunday) closes, carried onto the days after."""
    s = daily_prices(prices)
    weekly = s[s.index.dayofweek == 6].rolling(WEEKS_200, min_periods=WEEKS_200).mean()
    return weekly.reindex(s.index, method="ffill")


@dataclass(frozen=True)
class TrendReading:
    average: float                       # 200-week average today
    multiple: float                      # last price ÷ that average
    share_at_or_below: float             # share of days since `since` with a multiple this low or lower
    since: pd.Timestamp


def trend_reading(prices: pd.Series) -> TrendReading | None:
    """Where the price sits against its 200-week average, ranked against its own history."""
    s = daily_prices(prices)
    ma = ma_200_week(s)
    multiple = (s / ma).dropna()
    if multiple.empty:
        return None
    now = float(multiple.iloc[-1])
    return TrendReading(float(ma.iloc[-1]), now, float((multiple <= now).mean()), multiple.index[0])


# ==============================================================================
# HOLDING PERIODS
# ==============================================================================

@dataclass(frozen=True)
class HoldingOdds:
    years: int
    starts: int                          # buy days with that much history after them
    profitable: float                    # share of those buy days that were up after `years`
    median_return: float
    worst_return: float


def holding_odds(prices: pd.Series, years=(1, 2, 3, 4), since: str = "2014-01-01") -> list[HoldingOdds]:
    """For every buy day since ``since``: how holding for N years turned out."""
    s = daily_prices(prices)
    out = []
    for n in years:
        later = s.reindex(s.index + pd.DateOffset(years=n))
        ret = pd.Series(later.values / s.values - 1, index=s.index)
        ret = ret[(ret.index >= pd.Timestamp(since))].dropna()
        if ret.empty:
            continue
        out.append(HoldingOdds(n, len(ret), float((ret > 0).mean()), float(ret.median()),
                               float(ret.min())))
    return out


# ==============================================================================
# BASE RATES
# ==============================================================================

# Calendar periods as pandas period frequencies: weeks run Monday to Sunday,
# like Binance's weekly candle.
BASE_RATE_PERIODS = (("1 day", "D"), ("1 week", "W-SUN"), ("1 month", "M"))


@dataclass(frozen=True)
class BaseRate:
    period: str
    n: int                               # finished periods, none overlapping
    up_share: float                      # closed above the previous period's close
    up_ci: tuple[float, float]           # 95% Wilson interval of up_share
    median: float                        # median close-to-close change
    low: float                           # 10th percentile change
    high: float                          # 90th percentile change


def base_rates(prices: pd.Series, periods=BASE_RATE_PERIODS, since: str = "2014-01-01") -> list[BaseRate]:
    """How every finished day, week and month since ``since`` closed against the one before.

    Calendar periods do not overlap, so each one is an independent count. The
    period still running is left out: its label falls after the last close.
    """
    s = daily_prices(prices)
    out = []
    for label, freq in periods:
        closes = s.groupby(s.index.to_period(freq)).last()
        closes.index = closes.index.end_time.normalize()          # each period at its last day
        closes = closes[closes.index <= s.index[-1]]
        change = (closes / closes.shift(1) - 1).dropna()
        change = change[change.index >= pd.Timestamp(since)]
        if change.empty:
            continue
        up = int((change > 0).sum())
        out.append(BaseRate(label, len(change), up / len(change), wilson_interval(up, len(change)),
                            float(change.median()), float(change.quantile(0.1)),
                            float(change.quantile(0.9))))
    return out


# ==============================================================================
# HALVING CYCLES
# ==============================================================================

def cycle_paths(prices: pd.Series, halvings=HALVINGS, days: int = CYCLE_DAYS) -> pd.DataFrame:
    """Price as a multiple of its halving-day price, by days since each halving."""
    s = daily_prices(prices)
    paths = {}
    for h in halvings:
        t0 = pd.Timestamp(h)
        if t0 < s.index[0] or t0 > s.index[-1]:
            continue
        window = s[(s.index >= t0) & (s.index <= t0 + timedelta(days=days))]
        paths[h.year] = pd.Series(window.values / window.iloc[0], index=(window.index - t0).days)
    return pd.DataFrame(paths)


@dataclass(frozen=True)
class CyclePosition:
    last_halving: date
    days_since: int
    next_halving: date                   # estimated
    progress: float                      # share of the way to the next halving


def next_halving_estimate(block_height: int | None, now: datetime) -> date:
    """From the current block height at ten minutes a block, or four years after the last halving."""
    if block_height is None:
        return HALVINGS[-1] + timedelta(days=CYCLE_DAYS)
    return (now + (NEXT_HALVING_BLOCK - block_height) * BLOCK_TIME).date()


def cycle_position(now: datetime, block_height: int | None = None) -> CyclePosition:
    last = max(h for h in HALVINGS if h <= now.date())
    nxt = next_halving_estimate(block_height, now)
    since = (now.date() - last).days
    return CyclePosition(last, since, nxt, float(np.clip(since / max((nxt - last).days, 1), 0, 1)))
