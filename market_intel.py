# ==============================================================================
# MARKET INTEL — data + quant computations for the Market pulse, Liquidity and
# Toolkit views. No layout code lives here; intel_views.py renders the results.
#
# Contract
#   * Every public fetcher RAISES on failure. Streamlit never caches exceptions,
#     so a flaky venue is retried on the next run instead of being pinned as
#     "unavailable" for the whole TTL. Views wrap calls with safe() and degrade
#     card-by-card.
#   * Only `requests` + numpy/pandas — no new dependencies.
#   * Every source is free and keyless. Venues that geo-block (Binance Futures
#     and Bybit refuse US IPs, which is where Streamlit Cloud runs) always have
#     a fallback venue.
# ==============================================================================

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st

import config

logger = logging.getLogger(__name__)

HTTP_TIMEOUT = 6
_HEADERS = {"User-Agent": "btc-lstm-dashboard/1.0"}
SPOT_URL = config.BINANCE_BASE_URL            # https://data-api.binance.vision
FAPI_URL = "https://fapi.binance.com"
OKX_URL = "https://www.okx.com/api/v5"
BYBIT_URL = "https://api.bybit.com/v5"
HYPERLIQUID_URL = "https://api.hyperliquid.xyz/info"
FNG_URL = "https://api.alternative.me/fng/"
COINMETRICS_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
# Plain-text block height, tried in order. mempool.space is blocked on some networks.
BLOCK_HEIGHT_URLS = ("https://blockchain.info/q/getblockcount",
                     "https://mempool.space/api/blocks/tip/height")

# Typical maintenance-margin rate for the BTC perp first tier (≈0.4–0.5%).
MAINT_MARGIN = 0.004
# In volume mode (no OI history) open positions decay with this half-life.
VOLUME_HALFLIFE_H = 72.0


# ==============================================================================
# HTTP + concurrency helpers
# ==============================================================================

def _get_json(url, params=None, timeout=HTTP_TIMEOUT):
    r = requests.get(url, params=params, headers=_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _post_json(url, body, timeout=HTTP_TIMEOUT):
    r = requests.post(url, json=body, headers=_HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _okx_data(path, params):
    j = _get_json(f"{OKX_URL}{path}", params)
    if str(j.get("code")) != "0" or not j.get("data"):
        raise ValueError(f"OKX {path}: {j.get('msg') or 'empty payload'}")
    return j["data"]


def describe_error(e: Exception) -> str:
    """Short, human-readable reason for a failed fetch."""
    if isinstance(e, requests.exceptions.HTTPError) and e.response is not None:
        code = e.response.status_code
        if code in (403, 451):
            return f"blocked in this region (HTTP {code})"
        if code == 429:
            return "rate-limited (HTTP 429)"
        return f"HTTP {code}"
    if isinstance(e, requests.exceptions.Timeout):
        return "timed out"
    if isinstance(e, requests.exceptions.ConnectionError):
        return "unreachable from this network"
    return f"{type(e).__name__}: {str(e)[:80]}"


def safe(fn, *args, **kwargs):
    """Call fn and return (value, None) or (None, reason)."""
    try:
        return fn(*args, **kwargs), None
    except Exception as e:  # noqa: BLE001 — every failure degrades to a card state
        logger.warning(f"{getattr(fn, '__name__', fn)} failed: {e}")
        return None, describe_error(e)


def run_parallel(tasks: dict) -> dict:
    """Run zero-arg callables concurrently. Returns name -> (value, error|None).

    Worker threads get the current ScriptRunContext attached so st.cache_data
    works inside them without "missing ScriptRunContext" warnings.
    """
    if not tasks:
        return {}
    try:
        from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
        ctx = get_script_run_ctx()
    except Exception:  # pragma: no cover — bare-mode / older Streamlit
        ctx, add_script_run_ctx = None, None

    def _init():
        if ctx is not None and add_script_run_ctx is not None:
            add_script_run_ctx(threading.current_thread(), ctx)

    out = {}
    with ThreadPoolExecutor(max_workers=min(8, len(tasks)), initializer=_init) as ex:
        futures = {name: ex.submit(safe, fn) for name, fn in tasks.items()}
        for name, fut in futures.items():
            out[name] = fut.result()
    return out


# ==============================================================================
# FETCHERS — sentiment & on-chain
# ==============================================================================

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_fear_greed() -> pd.DataFrame:
    """Full daily Crypto Fear & Greed history (alternative.me, since Feb 2018)."""
    j = _get_json(FNG_URL, params={"limit": 0, "format": "json"}, timeout=10)
    rows = j.get("data") or []
    if not rows:
        raise ValueError("empty Fear & Greed payload")
    df = pd.DataFrame({
        "date": pd.to_datetime([int(r["timestamp"]) for r in rows], unit="s", utc=True).normalize(),
        "value": [int(r["value"]) for r in rows],
        "label": [r["value_classification"] for r in rows],
    })
    return df.drop_duplicates("date").set_index("date").sort_index()


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_block_height() -> int:
    """Current Bitcoin block height, for dating the next halving. First source that answers wins."""
    errors = []
    for url in BLOCK_HEIGHT_URLS:
        try:
            r = requests.get(url, headers=_HEADERS, timeout=(3, HTTP_TIMEOUT))
            r.raise_for_status()
            height = int(r.text.strip())
            if height <= 0:
                raise ValueError(f"implausible block height {height}")
            return height
        except (requests.RequestException, ValueError) as e:
            errors.append(f"{url.split('/')[2]}: {type(e).__name__}")
    raise RuntimeError("; ".join(errors))


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_onchain_history() -> pd.DataFrame:
    """Daily MVRV, price and market cap from the CoinMetrics community API."""
    params = {
        "assets": "btc",
        "metrics": "CapMVRVCur,PriceUSD,CapMrktCurUSD",
        "frequency": "1d",
        "page_size": 10000,
        "start_time": "2011-01-01",
    }
    j = _get_json(COINMETRICS_URL, params=params, timeout=20)
    rows = list(j.get("data") or [])
    next_url, pages = j.get("next_page_url"), 0
    while next_url and pages < 3:
        j = _get_json(next_url, timeout=20)
        rows += j.get("data") or []
        next_url, pages = j.get("next_page_url"), pages + 1
    if not rows:
        raise ValueError("empty CoinMetrics payload")

    raw = pd.DataFrame(rows)
    raw.index = pd.to_datetime(raw["time"], utc=True).dt.normalize()
    df = pd.DataFrame({
        "mvrv": pd.to_numeric(raw["CapMVRVCur"], errors="coerce"),
        "price": pd.to_numeric(raw["PriceUSD"], errors="coerce"),
        "mcap": pd.to_numeric(raw.get("CapMrktCurUSD"), errors="coerce"),
    }, index=raw.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["mvrv", "price"])
    df["nupl"] = 1.0 - 1.0 / df["mvrv"]
    df["sma200"] = df["price"].rolling(200, min_periods=200).mean()
    df["mayer"] = df["price"] / df["sma200"]
    return df


# ==============================================================================
# FETCHERS — derivatives (multi-venue, each venue independently fallible)
# ==============================================================================

def _venue_binance():
    p = _get_json(f"{FAPI_URL}/fapi/v1/premiumIndex", {"symbol": "BTCUSDT"})
    oi = _get_json(f"{FAPI_URL}/fapi/v1/openInterest", {"symbol": "BTCUSDT"})
    mark = float(p["markPrice"])
    return {"venue": "Binance", "funding_8h": float(p["lastFundingRate"]),
            "oi_usd": float(oi["openInterest"]) * mark,
            "mark": mark, "index": float(p["indexPrice"]), "interval": "8h"}


def _venue_okx():
    inst = {"instId": "BTC-USDT-SWAP"}
    fr = _okx_data("/public/funding-rate", inst)[0]
    oi = _okx_data("/public/open-interest", {"instType": "SWAP", **inst})[0]
    mk = _okx_data("/public/mark-price", {"instType": "SWAP", **inst})[0]
    ix = _okx_data("/market/index-tickers", {"instId": "BTC-USDT"})[0]
    return {"venue": "OKX", "funding_8h": float(fr["fundingRate"]),
            "oi_usd": float(oi["oiUsd"]), "mark": float(mk["markPx"]),
            "index": float(ix["idxPx"]), "interval": "8h"}


def _venue_bybit():
    j = _get_json(f"{BYBIT_URL}/market/tickers", {"category": "linear", "symbol": "BTCUSDT"})
    t = j["result"]["list"][0]
    return {"venue": "Bybit", "funding_8h": float(t["fundingRate"]),
            "oi_usd": float(t["openInterestValue"]), "mark": float(t["markPrice"]),
            "index": float(t["indexPrice"]), "interval": "8h"}


def _venue_hyperliquid():
    j = _post_json(HYPERLIQUID_URL, {"type": "metaAndAssetCtxs"})
    names = [u["name"] for u in j[0]["universe"]]
    c = j[1][names.index("BTC")]
    mark = float(c["markPx"])
    # Hyperliquid funds hourly — scale to an 8h-equivalent so venues compare.
    return {"venue": "Hyperliquid", "funding_8h": float(c["funding"]) * 8,
            "oi_usd": float(c["openInterest"]) * mark, "mark": mark,
            "index": float(c["oraclePx"]), "interval": "1h"}


DERIV_VENUES = {
    "Binance": _venue_binance,
    "OKX": _venue_okx,
    "Bybit": _venue_bybit,
    "Hyperliquid": _venue_hyperliquid,
}


@st.cache_data(ttl=120, show_spinner=False)
def fetch_derivatives() -> dict:
    """Funding, open interest and basis for BTC perps across venues."""
    rows, failed = [], {}
    with ThreadPoolExecutor(max_workers=len(DERIV_VENUES)) as ex:
        futures = {name: ex.submit(fn) for name, fn in DERIV_VENUES.items()}
        for name, fut in futures.items():
            try:
                rows.append(fut.result())
            except Exception as e:  # noqa: BLE001
                failed[name] = describe_error(e)
    if not rows:
        raise ConnectionError("no derivatives venue reachable")
    df = pd.DataFrame(rows).set_index("venue")
    df["premium_pct"] = (df["mark"] / df["index"] - 1.0) * 100.0
    df["funding_ann"] = df["funding_8h"] * 3 * 365
    total_oi = df["oi_usd"].sum()
    w_funding = float((df["funding_8h"] * df["oi_usd"]).sum() / total_oi) if total_oi else float("nan")
    return {"venues": df, "failed": failed, "total_oi": float(total_oi),
            "funding_8h": w_funding, "funding_ann": w_funding * 3 * 365,
            "asof": pd.Timestamp.now(tz="UTC")}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_oi_history() -> tuple:
    """Hourly open interest (USD), ~30 days. OKX first, Binance as fallback."""
    try:
        data = _okx_data("/rubik/stat/contracts/open-interest-volume", {"ccy": "BTC", "period": "1H"})
        df = pd.DataFrame(data, columns=["ts", "oi_usd", "vol_usd"]).astype(float)
        source = "OKX"
    except Exception as okx_err:  # noqa: BLE001
        logger.info(f"OKX OI history failed ({okx_err}); trying Binance")
        data = _get_json(f"{FAPI_URL}/futures/data/openInterestHist",
                         {"symbol": "BTCUSDT", "period": "1h", "limit": 500})
        df = pd.DataFrame({"ts": [float(d["timestamp"]) for d in data],
                           "oi_usd": [float(d["sumOpenInterestValue"]) for d in data]})
        source = "Binance"
    df.index = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.sort_index()
    return df[["oi_usd"]], source


@st.cache_data(ttl=300, show_spinner=False)
def fetch_long_short() -> tuple:
    """Hourly global long/short account ratio. Binance first, OKX fallback."""
    try:
        data = _get_json(f"{FAPI_URL}/futures/data/globalLongShortAccountRatio",
                         {"symbol": "BTCUSDT", "period": "1h", "limit": 72})
        df = pd.DataFrame({"ts": [float(d["timestamp"]) for d in data],
                           "ratio": [float(d["longShortRatio"]) for d in data]})
        source = "Binance"
    except Exception as bn_err:  # noqa: BLE001
        logger.info(f"Binance L/S failed ({bn_err}); trying OKX")
        data = _okx_data("/rubik/stat/contracts/long-short-account-ratio", {"ccy": "BTC", "period": "1H"})
        df = pd.DataFrame(data, columns=["ts", "ratio"]).astype(float)
        source = "OKX"
    df.index = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.sort_index()
    df["long_pct"] = df["ratio"] / (1.0 + df["ratio"]) * 100.0
    return df[["ratio", "long_pct"]], source


# ==============================================================================
# FETCHERS — spot market (Binance data mirror, reachable from US too)
# ==============================================================================

@st.cache_data(ttl=90, show_spinner=False)
def fetch_klines(interval: str, limit: int = 500) -> pd.DataFrame:
    raw = _get_json(f"{SPOT_URL}/api/v3/klines",
                    {"symbol": config.BINANCE_SYMBOL, "interval": interval, "limit": int(limit)},
                    timeout=8)
    cols = ["open_time", "Open", "High", "Low", "Close", "Volume", "close_time",
            "QuoteVolume", "Trades", "TakerBuyBase", "TakerBuyQuote", "_ignore"]
    df = pd.DataFrame(raw, columns=cols)
    num = ["Open", "High", "Low", "Close", "Volume", "QuoteVolume", "TakerBuyBase", "TakerBuyQuote"]
    df[num] = df[num].astype(float)
    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    if df.empty:
        raise ValueError(f"no {interval} klines returned")
    return df[num]


@st.cache_data(ttl=20, show_spinner=False)
def fetch_order_book(limit: int = 5000) -> dict:
    j = _get_json(f"{SPOT_URL}/api/v3/depth",
                  {"symbol": config.BINANCE_SYMBOL, "limit": int(limit)}, timeout=8)
    bids = np.asarray(j["bids"], dtype=float)
    asks = np.asarray(j["asks"], dtype=float)
    if bids.size == 0 or asks.size == 0:
        raise ValueError("empty order book")
    return {"bids": bids, "asks": asks, "asof": pd.Timestamp.now(tz="UTC")}


# ==============================================================================
# TECHNICAL ANALYSIS — pure functions on OHLCV frames
# ==============================================================================

def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI (EWM smoothing, alpha = 1/n).

    Converges to the forecast model's RSI feature after the warm-up bars; that
    one seeds with an SMA, this one doesn't. Only gains → loss is 0, rs is inf
    and RSI is 100. No movement at all → 0/0 → neutral 50.
    """
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss
    return (100 - 100 / (1 + rs)).fillna(50)


def macd_hist(close: pd.Series, fast=12, slow=26, signal=9) -> pd.Series:
    line = ema(close, fast) - ema(close, slow)
    return line - ema(line, signal)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df["Close"].shift(1)
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - prev).abs(),
                    (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std(ddof=0)
    return mid, mid + k * sd, mid - k * sd


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """VWAP that resets at 00:00 UTC each day."""
    tp = (df["High"] + df["Low"] + df["Close"]) / 3.0
    pv = tp * df["Volume"]
    day = pd.Series(df.index.normalize(), index=df.index)
    return pv.groupby(day).cumsum() / df["Volume"].groupby(day).cumsum().replace(0, np.nan)


def realized_vol(close: pd.Series, periods_per_year: float, window: int) -> float:
    r = np.log(close).diff().dropna().iloc[-window:]
    return float(r.std(ddof=1) * np.sqrt(periods_per_year)) if len(r) > 2 else float("nan")


# ==============================================================================
# STATISTICS — sentiment & valuation regimes vs forward returns
# ==============================================================================

FNG_ORDER = ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]

MVRV_ZONES = [
    ("Below 1.0", 0.0, 1.0),
    ("1.0 – 2.0", 1.0, 2.0),
    ("2.0 – 3.0", 2.0, 3.0),
    ("Above 3.0", 3.0, np.inf),
]


def _forward_return(price: pd.Series, h: int) -> pd.Series:
    return price.shift(-h) / price - 1.0


def _forward_max_drawdown(price: pd.Series, h: int) -> pd.Series:
    """Worst close in the next h days relative to today's close."""
    fwd_min = price.shift(-1).rolling(h, min_periods=h).min().shift(-(h - 1))
    return fwd_min / price - 1.0


def _episodes(dates: pd.DatetimeIndex, gap_days: int = 30) -> int:
    """Count distinct regimes: runs of days separated by more than gap_days."""
    if len(dates) == 0:
        return 0
    gaps = np.diff(dates.values).astype("timedelta64[D]").astype(int)
    return int(1 + (gaps > gap_days).sum())


def fng_bucket_stats(fng: pd.DataFrame, price: pd.Series, horizons=(30, 90)) -> pd.DataFrame:
    """Forward BTC returns grouped by the Fear & Greed classification of the day."""
    fwd = {h: _forward_return(price, h).reindex(fng.index) for h in horizons}
    rows = []
    for label in FNG_ORDER:
        mask = fng["label"] == label
        row = {"Regime": label, "Days": int(mask.sum())}
        for h in horizons:
            v = fwd[h][mask].dropna()
            row[f"Median {h}D"] = float(v.median()) if len(v) else np.nan
            row[f"Positive {h}D"] = float((v > 0).mean()) if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def mvrv_zone_stats(onchain: pd.DataFrame, since: str | None = "2014-01-01",
                    horizons=(180, 365)) -> pd.DataFrame:
    """Forward returns and drawdowns after days spent in each MVRV zone."""
    price = onchain["price"]
    fwd = {h: _forward_return(price, h) for h in horizons}
    long_h = max(horizons)
    mdd = _forward_max_drawdown(price, long_h)
    sample = onchain if since is None else onchain.loc[since:]
    rows = []
    for label, lo, hi in MVRV_ZONES:
        mask = (sample["mvrv"] >= lo) & (sample["mvrv"] < hi)
        idx = sample.index[mask]
        row = {"Zone": label, "Days": int(mask.sum()), "Episodes": _episodes(idx)}
        for h in horizons:
            v = fwd[h].reindex(idx).dropna()
            row[f"Median {h}D"] = float(v.median()) if len(v) else np.nan
            row[f"Positive {h}D"] = float((v > 0).mean()) if len(v) else np.nan
        dd = mdd.reindex(idx).dropna()
        row[f"Median worst {long_h}D"] = float(dd.median()) if len(dd) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def mvrv_zone_label(mvrv: float) -> str:
    for label, lo, hi in MVRV_ZONES:
        if lo <= mvrv < hi:
            return label
    return "—"


# ==============================================================================
# REGIME — a composite "market temperature" (descriptive, not a signal)
# ==============================================================================

def market_temperature(fng_value=None, mvrv_pct=None, funding_ann=None, mayer=None) -> dict:
    """Blend four independent lenses into one -1 (cold) … +1 (hot) reading.

    Each component is clipped to [-1, 1] and the result is their mean, mapped to
    0–100. Missing inputs are skipped, so a source outage narrows the reading
    instead of breaking it.
    """
    parts = []
    if fng_value is not None:
        parts.append(("Sentiment", float(np.clip((fng_value - 50) / 50, -1, 1))))
    if mvrv_pct is not None:
        parts.append(("Valuation", float(np.clip((mvrv_pct - 0.5) * 2, -1, 1))))
    if funding_ann is not None and np.isfinite(funding_ann):
        # ≈ +10%/yr is the long-run neutral carry on BTC perps.
        parts.append(("Leverage", float(np.clip((funding_ann - 0.10) / 0.30, -1, 1))))
    if mayer is not None and np.isfinite(mayer) and mayer > 0:
        parts.append(("Trend", float(np.clip(np.log(mayer) / np.log(2.2), -1, 1))))
    if not parts:
        return {"score": None, "parts": []}
    mean = float(np.mean([p[1] for p in parts]))
    score = (mean + 1) * 50
    if score < 20:
        label = "Cold"
    elif score < 40:
        label = "Cool"
    elif score <= 60:
        label = "Neutral"
    elif score <= 80:
        label = "Warm"
    else:
        label = "Hot"
    return {"score": score, "label": label, "parts": parts}


# ==============================================================================
# LIQUIDITY — order-book depth profile
# ==============================================================================

def depth_profile(book: dict, range_pct: float = 1.0, n_bins: int = 40) -> dict:
    bids, asks = book["bids"], book["asks"]
    best_bid, best_ask = bids[0, 0], asks[0, 0]
    mid = (best_bid + best_ask) / 2.0
    reach_bid = (mid - bids[-1, 0]) / mid * 100
    reach_ask = (asks[-1, 0] - mid) / mid * 100
    rng = min(range_pct, reach_bid, reach_ask)

    lo, hi = mid * (1 - rng / 100), mid * (1 + rng / 100)
    edges = np.linspace(lo, hi, n_bins + 1)
    b = bids[bids[:, 0] >= lo]
    a = asks[asks[:, 0] <= hi]
    bid_usd = np.histogram(b[:, 0], bins=edges, weights=b[:, 0] * b[:, 1])[0]
    ask_usd = np.histogram(a[:, 0], bins=edges, weights=a[:, 0] * a[:, 1])[0]
    centers = (edges[:-1] + edges[1:]) / 2

    bands = {}
    for p in (0.25, 0.5, 1.0, 2.0):
        if p > min(reach_bid, reach_ask):
            continue
        bb = bids[bids[:, 0] >= mid * (1 - p / 100)]
        aa = asks[asks[:, 0] <= mid * (1 + p / 100)]
        bu, au = float((bb[:, 0] * bb[:, 1]).sum()), float((aa[:, 0] * aa[:, 1]).sum())
        bands[p] = {"bid_usd": bu, "ask_usd": au,
                    "imbalance": (bu - au) / (bu + au) if (bu + au) else 0.0}

    # Walls: aggregate into 0.05% buckets so a wall isn't split across ticks.
    def _walls(levels, side):
        if len(levels) == 0:
            return []
        width = mid * 0.0005
        keys = np.floor(levels[:, 0] / width)
        notional = pd.Series(levels[:, 0] * levels[:, 1]).groupby(keys).sum()
        top = notional.sort_values(ascending=False).head(3)
        out = []
        for k, usd in top.items():
            px = (k + 0.5) * width
            out.append({"side": side, "price": float(px), "usd": float(usd),
                        "dist_pct": (px / mid - 1) * 100})
        return out

    return {
        "mid": mid, "spread": best_ask - best_bid, "range_pct": rng,
        "centers": centers, "bid_usd": bid_usd, "ask_usd": ask_usd,
        "bands": bands, "walls": _walls(b, "bid") + _walls(a, "ask"),
        "reach_bid": reach_bid, "reach_ask": reach_ask,
    }


# ==============================================================================
# LIQUIDITY — estimated liquidation heatmap
# ==============================================================================

LEVERAGE_TIERS = ((10, 0.35), (25, 0.30), (50, 0.20), (100, 0.15))


def liquidation_heatmap(kl: pd.DataFrame, oi: pd.DataFrame | None = None,
                        tiers=LEVERAGE_TIERS, bin_pct: float = 0.0015,
                        span_pct: float = 0.10, halflife_h: float = VOLUME_HALFLIFE_H) -> dict:
    """Estimate where leveraged positions would be force-closed.

    Model (the same family of heuristics public liquidation maps use):
      1. Every candle opens new positions at its typical price. Size is the rise
         in open interest when OI history is available, otherwise quote volume.
      2. The long/short split follows the candle's taker-buy share of volume.
      3. Positions spread across leverage tiers; each tier liquidates at
         entry × (1 ∓ 1/L ± maintenance margin).
      4. A level disappears once price trades through it. Falling OI (or, in
         volume mode, a 72h half-life) shrinks every open level proportionally.
    The output is RELATIVE intensity (0–1). It is an estimate, never a ledger.
    """
    n = len(kl)
    high, low, close = kl["High"].values, kl["Low"].values, kl["Close"].values
    tp = (kl["High"] + kl["Low"] + kl["Close"]).values / 3.0
    qv = kl["QuoteVolume"].replace(0, np.nan)
    taker = (kl["TakerBuyQuote"] / qv).fillna(0.5).clip(0.2, 0.8).values

    method = "volume"
    weight = kl["QuoteVolume"].values.astype(float)
    retain = np.full(n, 0.5 ** (1.0 / halflife_h))
    if oi is not None and len(oi) > 0:
        oi_al = oi["oi_usd"].reindex(kl.index)
        if oi_al.notna().mean() >= 0.8:
            oi_al = oi_al.ffill().bfill()
            d = oi_al.diff().fillna(0.0).values
            prev = oi_al.shift(1).bfill().values
            weight = np.clip(d, 0.0, None)
            retain = np.where(d < 0, np.clip(1.0 + d / prev, 0.0, 1.0), 1.0)
            method = "oi"

    lev = np.array([t[0] for t in tiers], dtype=float)
    share = np.array([t[1] for t in tiers], dtype=float)
    long_px = tp[:, None] * (1 - 1 / lev[None, :] + MAINT_MARGIN)
    short_px = tp[:, None] * (1 + 1 / lev[None, :] - MAINT_MARGIN)
    long_sz = (weight * taker)[:, None] * share[None, :]
    short_sz = (weight * (1 - taker))[:, None] * share[None, :]

    # First candle AFTER creation whose range trades through each level.
    j = np.arange(n)
    after = j[None, :] > j[:, None]
    long_hit = np.full(long_px.shape, n, dtype=int)
    short_hit = np.full(short_px.shape, n, dtype=int)
    for k in range(len(lev)):
        m = (low[None, :] <= long_px[:, k][:, None]) & after
        long_hit[:, k] = np.where(m.any(axis=1), m.argmax(axis=1), n)
        m = (high[None, :] >= short_px[:, k][:, None]) & after
        short_hit[:, k] = np.where(m.any(axis=1), m.argmax(axis=1), n)

    ref = close[-1]
    lo = min(ref * (1 - span_pct), low.min() * 0.99)
    hi = max(ref * (1 + span_pct), high.max() * 1.01)
    step = ref * bin_pct
    edges = np.arange(lo, hi + step, step)
    centers = edges[:-1] + step / 2
    n_bins = len(centers)

    decay = np.maximum(np.cumprod(retain), 1e-300)
    heat = np.zeros((n, n_bins))
    long_now = np.zeros(n_bins)
    short_now = np.zeros(n_bins)

    for px, sz, hit, now in ((long_px, long_sz, long_hit, long_now),
                             (short_px, short_sz, short_hit, short_now)):
        b = np.searchsorted(edges, px, side="right") - 1
        valid = (b >= 0) & (b < n_bins) & (sz > 0)
        base = sz / decay[:, None]               # undo decay up to creation
        for i in range(n):
            for k in range(len(lev)):
                if not valid[i, k]:
                    continue
                start, end = i + 1, hit[i, k]
                if start < end:
                    heat[start:end, b[i, k]] += base[i, k]
                if end >= n:                     # still open right now
                    now[b[i, k]] += base[i, k]
    heat *= decay[:, None]
    long_now *= decay[-1]
    short_now *= decay[-1]

    scale = max(heat.max(), long_now.max(), short_now.max(), 1e-12)
    heat, long_now, short_now = heat / scale, long_now / scale, short_now / scale

    def _top(profile, below: bool, k=3):
        mask = centers < ref if below else centers > ref
        idx = np.flatnonzero(mask & (profile > 0))
        if idx.size == 0:
            return []
        best = idx[np.argsort(profile[idx])[::-1][:k]]
        return [{"price": float(centers[i]), "intensity": float(profile[i]),
                 "dist_pct": (centers[i] / ref - 1) * 100} for i in best]

    return {
        "times": kl.index, "centers": centers, "heat": heat, "close": close,
        "high": high, "low": low, "ref": ref, "method": method,
        "long_now": long_now, "short_now": short_now,
        "top_long": _top(long_now, below=True), "top_short": _top(short_now, below=False),
        "tiers": tiers,
    }


# ==============================================================================
# TOOLKIT — multi-timeframe trend, volatility, key levels, position sizing
# ==============================================================================

MTF_FRAMES = (("15m", "15M"), ("1h", "1H"), ("4h", "4H"), ("1d", "1D"), ("1w", "1W"))


def mtf_snapshot(frames: dict) -> list:
    rows = []
    for tf, label in MTF_FRAMES:
        df = frames.get(tf)
        if df is None or len(df) < 60:
            rows.append({"tf": label, "ok": False})
            continue
        c = df["Close"]
        e50, e200 = ema(c, 50), ema(c, 200)
        last, a, b = float(c.iloc[-1]), float(e50.iloc[-1]), float(e200.iloc[-1])
        if last > a > b:
            trend = "Up"
        elif last < a < b:
            trend = "Down"
        else:
            trend = "Mixed"
        rows.append({
            "tf": label, "ok": True, "trend": trend,
            "rsi": float(rsi(c).iloc[-1]),
            "macd_hist": float(macd_hist(c).iloc[-1]),
            "dist_ema50": (last / a - 1) * 100,
            "dist_ema200": (last / b - 1) * 100,
            "roc": (last / float(c.iloc[-11]) - 1) * 100 if len(c) > 11 else float("nan"),
            "ema200_reliable": len(df) >= 400,
        })
    return rows


def key_levels(d1: pd.DataFrame, w1: pd.DataFrame | None, h1: pd.DataFrame | None, price: float) -> list:
    levels = []

    def add(name, value):
        if value is not None and np.isfinite(value):
            levels.append({"name": name, "price": float(value), "dist_pct": (value / price - 1) * 100})

    if d1 is not None and len(d1) >= 2:
        add("Today open", d1["Open"].iloc[-1])
        add("Yesterday high", d1["High"].iloc[-2])
        add("Yesterday low", d1["Low"].iloc[-2])
        idx = d1.index.tz_convert(None) if d1.index.tz is not None else d1.index
        this_month = d1[(idx.year == idx[-1].year) & (idx.month == idx[-1].month)]
        if len(this_month):
            add("Month open", this_month["Open"].iloc[0])
        if len(d1) >= 200:
            add("200-day SMA", d1["Close"].rolling(200).mean().iloc[-1])
    if w1 is not None and len(w1) >= 2:
        add("Week open", w1["Open"].iloc[-1])
        add("Last week high", w1["High"].iloc[-2])
        add("Last week low", w1["Low"].iloc[-2])
    if h1 is not None and len(h1):
        add("Session VWAP", session_vwap(h1).iloc[-1])
    return sorted(levels, key=lambda x: x["price"], reverse=True)


def position_size(account: float, risk_pct: float, entry: float, stop: float,
                  leverage: float, side: str = "long") -> dict:
    """Fixed-fractional sizing: lose exactly risk_pct of the account at the stop."""
    if account <= 0 or entry <= 0 or stop <= 0 or leverage <= 0 or risk_pct <= 0:
        return {"ok": False, "error": "All inputs must be positive."}
    is_long = side == "long"
    if is_long and stop >= entry:
        return {"ok": False, "error": "For a long, the stop must sit below the entry."}
    if not is_long and stop <= entry:
        return {"ok": False, "error": "For a short, the stop must sit above the entry."}

    risk_usd = account * risk_pct / 100.0
    stop_dist = abs(entry - stop)
    qty = risk_usd / stop_dist
    notional = qty * entry
    margin = notional / leverage
    liq = entry * (1 - 1 / leverage + MAINT_MARGIN) if is_long else entry * (1 + 1 / leverage - MAINT_MARGIN)
    stop_before_liq = (stop > liq) if is_long else (stop < liq)
    sign = 1 if is_long else -1
    return {
        "ok": True, "risk_usd": risk_usd, "stop_pct": stop_dist / entry * 100,
        "qty": qty, "notional": notional, "margin": margin,
        "effective_leverage": notional / account, "margin_exceeds_account": margin > account,
        "liq_price": liq, "stop_before_liq": stop_before_liq,
        "targets": [(r, entry + sign * r * stop_dist) for r in (1, 2, 3)],
    }
