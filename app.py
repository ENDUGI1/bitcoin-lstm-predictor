import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence
import base64
import streamlit.components.v1 as components
import plotly.graph_objects as go
import logging
import time

# Import configuration
import config

# Design system (Quiet Quant — see styles.py)
import styles
from styles import TOKENS, PLOTLY_THEME, PLOTLY_AXIS, ICONS

# Market intelligence views (sentiment, on-chain, derivatives, liquidity, toolkit)
import market_intel as mi
import intel_views
import cache_guard
import track_record as tr
import track_record_view
import macro_view
import investor_view
import forecaster as fc
import forecast_view
import owner
import owner_view
import scoreboard
import timeframes

VIEWS = ["Forecast", "Investor", "Market pulse", "Liquidity", "Toolkit", "Macro"]
CHART_OVERLAYS = ["EMA 21", "EMA 55", "EMA 200", "Bollinger 20·2", "VWAP"]

# ==================== LOGGING SETUP ====================
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format=config.LOG_FORMAT,
    datefmt=config.LOG_DATE_FORMAT
)
logger = logging.getLogger(__name__)
logger.info("BTC forecaster dashboard started")

# ==================== KONFIGURASI PAGE ====================
@st.cache_resource(show_spinner=False)
def _page_icon():
    """The 2000-px logo shrunk once; given the file, Streamlit resized it on every run."""
    from PIL import Image
    with Image.open(config.PAGE_ICON) as logo:
        return logo.resize((64, 64), Image.LANCZOS)


st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=_page_icon(),
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ... (CSS Injection remains checks out, skip to Feature Engineering)

# ==================== MANUAL INDICATOR FUNCTIONS (NO DEPENDENCIES) ====================
def calculate_rsi(series, period=14):
    """
    Calculate RSI using Wilder's Smoothing Method.
    This matches pandas_ta library used in model training.
    """
    delta = series.diff()
    gain = delta.where(delta > 0, 0).fillna(0)
    loss = (-delta.where(delta < 0, 0)).fillna(0)
    
    # First average using SMA for initial value
    first_avg_gain = gain.iloc[:period].mean()
    first_avg_loss = loss.iloc[:period].mean()
    
    # Wilder's Smoothing: avg = (prev_avg * (n-1) + current) / n
    avg_gain = gain.copy()
    avg_loss = loss.copy()
    
    avg_gain.iloc[:period] = np.nan
    avg_loss.iloc[:period] = np.nan
    avg_gain.iloc[period-1] = first_avg_gain
    avg_loss.iloc[period-1] = first_avg_loss
    
    for i in range(period, len(series)):
        avg_gain.iloc[i] = (avg_gain.iloc[i-1] * (period - 1) + gain.iloc[i]) / period
        avg_loss.iloc[i] = (avg_loss.iloc[i-1] * (period - 1) + loss.iloc[i]) / period
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(series, fast=12, slow=26, signal=9):
    """Calculate MACD manually using Pandas"""
    exp1 = series.ewm(span=fast, adjust=False).mean()
    exp2 = series.ewm(span=slow, adjust=False).mean()
    macd_line = exp1 - exp2
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

# ==================== CUSTOM CSS — QUIET QUANT DESIGN SYSTEM ====================
# All styling lives in styles.py (tokens, CSS, Plotly theme, SVG icons, helpers).
# This wrapper keeps the original API stable; the implementation is delegated.
def inject_custom_css():
    styles.inject()

inject_custom_css()

# ==================== TRACK RECORD ====================
def secret_section(name: str) -> dict:
    """One ``[name]`` table of the Streamlit secrets, re-read on every run; empty if unset."""
    try:
        return dict(st.secrets.get(name) or {})
    except FileNotFoundError:          # no secrets.toml, i.e. local development
        return {}


def owner_secrets() -> owner.OwnerSecrets:
    return owner.OwnerSecrets.from_sections(secret_section("owner"), secret_section("telegram"))


def get_prediction_store() -> tr.PredictionStore:
    """Supabase when its secrets are configured, a local JSON file otherwise.

    The secrets are re-read on every run and the store is cached per setting,
    so secrets edited in Streamlit Cloud take effect without a reboot.
    """
    section = secret_section("supabase")
    return _store_for(section.get("url", ""), section.get("key", ""))


@st.cache_resource(show_spinner=False, max_entries=2)
def _store_for(url: str, key: str) -> tr.PredictionStore:
    store = tr.make_store({"supabase": {"url": url, "key": key}}, config.TRACK_RECORD_FALLBACK_PATH)
    logger.info(f"Track record store: {store.label}")
    return store


def _binance_closes(targets):
    return tr.binance_closes(targets, config.BINANCE_BASE_URL, config.BINANCE_SYMBOL)


@st.cache_data(ttl=config.TRACK_RECORD_TTL, show_spinner=False, max_entries=12)
def load_track_record(model_version: str, slot: int):
    """(record newest first, error reason or None), scoring forecasts that have come due.

    ``slot`` (``Timeframe.slot``) is part of the key, so the first run after a
    close reads the record again; in between, one read serves every visitor for
    ``TRACK_RECORD_TTL``. Each read returns up to 500 rows, and Supabase's free
    plan meters that egress.
    """
    record, err = mi.safe(tr.load_record, get_prediction_store(), model_version,
                          config.TRACK_RECORD_WINDOW, _binance_closes)
    return record or [], err


def track_record_for(tf: timeframes.Timeframe):
    """``load_track_record`` for the candle forming now on ``tf``."""
    return load_track_record(tf.version, tf.slot(datetime.now(timezone.utc)))


@st.cache_data(ttl=config.ARCHIVE_TTL, show_spinner=False)
def load_archived(version: str):
    """(record summary of a retired model or None, error reason or None)."""
    record, err = mi.safe(tr.load_record, get_prediction_store(), version,
                          config.ARCHIVE_WINDOW, _binance_closes)
    return (tr.archived(version, record), None) if record is not None else (None, err)


def scoreboard_rows(tfs: Sequence[timeframes.Timeframe]) -> list[scoreboard.ScoreRow]:
    """Testing and live scores for every timeframe (models and records are cached)."""
    rows = []
    for t in tfs:
        model, _ = mi.safe(load_forecaster, t.artifact)
        record, _ = track_record_for(t)
        rows.append(scoreboard.score_row(t, model, record))
    return rows


# ==================== FORECAST ====================
@st.cache_resource(show_spinner=False)
def load_forecaster(artifact: str) -> fc.Forecaster:
    """Cached per file, so a release (new file name) loads fresh instead of reusing the old model."""
    model = fc.Forecaster.load(artifact)
    logger.info(f"Forecaster {model.version} loaded, trained until {model.trained_until}")
    return model


def restart_if_cache_outlived_modules(*cached: object) -> None:
    """Clear Streamlit's caches and rerun once cached resources predate a code change.

    Without this, a push left the forecast and the track record failing until a
    manual reboot (see cache_guard). Pass objects of top-level classes only, such
    as the store and the models, or a run that can never pass the check would loop.
    """
    if any(obj is not None and cache_guard.outlived_its_module(obj) for obj in cached):
        logger.warning("Local modules were re-imported after a code change; clearing Streamlit's caches")
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()


@st.cache_data(show_spinner=False, max_entries=16)
def _forecast_after(version: str, last_closed: pd.Timestamp,
                    _model: fc.Forecaster, _candles: pd.DataFrame, _as_of: datetime) -> fc.Forecast:
    """The forecast that follows one finished candle, computed once.

    It reads finished candles only, so it cannot change until the next candle
    closes; the model version and that candle are the whole cache key.
    """
    return _model.predict(_candles, _as_of)


def compute_forecast(model: fc.Forecaster, live: "LiveCandles"):
    """(forecast for the forming candle's close, None) or (None, why it is unavailable)."""
    if live.source != "binance":
        return None, ("The model reads Binance order flow (taker volume and trade counts), and "
                      "Binance is unreachable right now, so prices are coming from Yahoo Finance. "
                      "Use Force refresh data in the sidebar to try Binance again.")
    done = fc.finished_candles(live.raw, live.as_of, model.candle)
    if done.empty:
        return None, "The forecast couldn't be computed: no finished candle yet."
    forecast, err = mi.safe(_forecast_after, model.version, done.index[-1], model, live.raw, live.as_of)
    if err:
        return None, f"The forecast couldn't be computed: {err}."
    return forecast, None


@st.cache_data(ttl=config.TRACK_RECORD_TTL, show_spinner=False, max_entries=8)
def _log_forecast_once(version: str, target, base: float, median: float, p_up: float,
                       low: float, high: float):
    """Write one candle's forecast at most once per TTL per server.

    Every visitor during a candle gets the same forecast and the store keeps the
    first write, so repeating the call is harmless; caching only saves requests.
    """
    prediction = tr.Prediction(model_version=version, target_time=target, base_price=base,
                               predicted_close=median, p_up=p_up, range_low=low, range_high=high)
    result, err = mi.safe(tr.log_forecast, get_prediction_store(), prediction)
    if result is tr.LogResult.LOGGED:
        load_track_record.clear()
        logger.info(f"Forecast for the {target:%H:%M} UTC close logged")
    return result, err


def record_forecast(forecast: fc.Forecast, version: str) -> str:
    """Log the forecast to the track record. Returns the status line shown under it."""
    result, err = _log_forecast_once(version, forecast.target_time, forecast.base_price,
                                     forecast.median, forecast.p_up, forecast.low, forecast.high)
    if err:
        return track_record_view.log_status(None, forecast.target_time,
                                            f"the track record is {err}")
    return track_record_view.log_status(result, forecast.target_time)


# ==================== FUNGSI AMBIL DATA LIVE ====================
def get_binance_btc_data(interval: str) -> tuple[pd.DataFrame, datetime] | None:
    """
    Fetch real-time BTCUSDT candles of one interval from Binance Public API.
    Returns (candles, request time) or None. The candles are OHLCV plus Trades
    and TakerBuyBase (the forecaster's order-flow inputs); the last row is the
    candle still forming. Retries on failure.
    """
    import requests

    max_retries = 3
    retry_delay = 1 # seconds
    
    for attempt in range(max_retries):
        try:
            logger.info(f"Fetching Bitcoin data from Binance (attempt {attempt + 1}/{max_retries})")
            
            # Every candle that had closed by this moment is final in the response.
            requested_at = datetime.now(timezone.utc)
            url = f"{config.BINANCE_BASE_URL}/api/v3/klines"
            params = {
                "symbol": config.BINANCE_SYMBOL,
                "interval": interval,
                "limit": config.BINANCE_LIMIT
            }
            
            # 6s timeout — long enough for slow connections, short enough to fail
            # fast and fall through to yfinance instead of hanging the whole render.
            response = requests.get(url, params=params, timeout=6)
            response.raise_for_status()
            data = response.json()
            
            if not data:
                logger.warning("Binance API returned empty data")
                continue
            
            # Convert to DataFrame
            # Binance klines format: [OpenTime, Open, High, Low, Close, Volume, CloseTime, ...]
            df = pd.DataFrame(data, columns=[
                'OpenTime', 'Open', 'High', 'Low', 'Close', 'Volume',
                'CloseTime', 'QuoteVolume', 'Trades', 'TakerBuyBase', 'TakerBuyQuote', 'Ignore'
            ])
            
            # Convert to proper types
            df['Open'] = df['Open'].astype(float)
            df['High'] = df['High'].astype(float)
            df['Low'] = df['Low'].astype(float)
            df['Close'] = df['Close'].astype(float)
            df['Volume'] = df['Volume'].astype(float)
            df['Trades'] = df['Trades'].astype(float)
            df['TakerBuyBase'] = df['TakerBuyBase'].astype(float)
            
            # Convert timestamp to datetime index
            df['OpenTime'] = pd.to_datetime(df['OpenTime'], unit='ms')
            df.set_index('OpenTime', inplace=True)
            
            # OHLCV like yfinance, plus the order flow the forecaster reads
            df = df[['Open', 'High', 'Low', 'Close', 'Volume', 'Trades', 'TakerBuyBase']]

            logger.info(f" Binance data fetched successfully: {len(df)} candles")
            return df, requested_at
            
        except requests.exceptions.Timeout:
            logger.warning(f"Binance API timeout (attempt {attempt + 1}/{max_retries})")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
        except requests.exceptions.RequestException as e:
            logger.error(f"Binance API request failed: {str(e)}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
        except Exception as e:
            logger.error(f"Error processing Binance data: {str(e)}")
            break
    
    logger.warning("All Binance API attempts failed")
    return None




def _yahoo_candles(interval: str) -> pd.DataFrame:
    """Yahoo Finance candles for the fallback path; 4h is resampled from hourly candles."""
    period, yf_interval = config.YF_INTERVALS[interval]
    df = yf.download(config.TICKER_SYMBOL, period=period, interval=yf_interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):     # yf.download returns MultiIndex columns
        df.columns = df.columns.get_level_values(0)
    if not df.empty and yf_interval != interval:
        df = df.resample(interval, origin="epoch").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return df


class MarketDataUnavailable(RuntimeError):
    """Neither Binance nor Yahoo Finance returned candles."""


@dataclass(frozen=True)
class LiveCandles:
    """One fetch of a timeframe's candles, shared by every run that reads them."""
    raw: pd.DataFrame          # OHLCV (+ order flow from Binance); the last row is still forming
    full: pd.DataFrame         # raw plus RSI and MACD, warm-up rows dropped
    source: str                # "binance" or "yfinance"
    as_of: datetime            # request time: every candle closed by then is final


def fetch_live_candles(interval: str) -> tuple[pd.DataFrame, str, datetime]:
    """(candles, source, request time): Binance first, Yahoo Finance (delayed ~15 min) as fallback."""
    if config.DATA_SOURCE == "binance":
        fetched = get_binance_btc_data(interval)
        if fetched is not None and not fetched[0].empty:
            return fetched[0], "binance", fetched[1]
        logger.warning(" Binance failed, falling back to yfinance...")

    logger.info(f"Fetching Bitcoin data from yfinance: {config.TICKER_SYMBOL}, interval {interval}")
    last_error = "empty data"
    for attempt in range(config.MAX_RETRIES):
        try:
            requested_at = datetime.now(timezone.utc)
            df = _yahoo_candles(interval)
            if not df.empty:
                logger.info(f" yfinance data fetched successfully: {len(df)} candles")
                return df, "yfinance", requested_at
            logger.warning(f"Attempt {attempt + 1}/{config.MAX_RETRIES}: empty data from yfinance")
        except Exception as e:
            last_error = str(e)
            logger.error(f"Attempt {attempt + 1}/{config.MAX_RETRIES} failed: {last_error}")
        if attempt < config.MAX_RETRIES - 1:
            time.sleep(config.RETRY_DELAY_SECONDS)
    raise MarketDataUnavailable(f"Binance and Yahoo Finance both failed ({last_error})")


@st.cache_data(ttl=config.CACHE_TTL_DATA, show_spinner=False, max_entries=12)
def _live_candle_values(interval: str, slot: int) -> tuple[pd.DataFrame, pd.DataFrame, str, datetime]:
    """LiveCandles' fields, cached as plain values.

    Streamlit runs this script as a fresh ``__main__`` module on every run, so
    pickle cannot rely on a class defined here while two sessions run at once.
    """
    raw, source, as_of = fetch_live_candles(interval)
    return raw, calculate_technical_indicators(raw), source, as_of


def load_live_candles(interval: str, slot: int) -> LiveCandles:
    """Candles and indicators for one timeframe, reused for a few seconds across runs.

    Every click reruns the script, and fetching 1000 candles each time made the
    page lag. ``slot`` (``Timeframe.slot``) is part of the key, so the first
    run after a close still fetches at once and the new forecast is never late.
    """
    return LiveCandles(*_live_candle_values(interval, slot))


@st.cache_data(ttl=config.CACHE_TTL_CONTEXT, show_spinner=False, max_entries=6)
def load_context_candles(interval: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(raw, with indicators) for a longer context candle size on the chart."""
    raw = mi.fetch_klines(interval, config.CONTEXT_CANDLE_LIMIT)
    return raw, calculate_technical_indicators(raw)


# ==================== FEATURE ENGINEERING ====================
def calculate_technical_indicators(df):
    """
    RSI(14) and MACD(12, 26, 9) for the chart, the metric cards and the alerts.
    Not cached itself: the loaders that call it are.
    """
    logger.info(f"Calculating technical indicators for {len(df)} candles")
    
    df_features = df.copy()
    
    # RSI (14) using manual function
    df_features['RSI_14'] = calculate_rsi(df_features['Close'], period=config.RSI_LENGTH)
    logger.debug(f"RSI calculated: {df_features['RSI_14'].iloc[-1]:.2f}")
    
    # MACD (12, 26, 9) using manual function
    macd_line, signal_line, histogram = calculate_macd(
        df_features['Close'], 
        fast=config.MACD_FAST, 
        slow=config.MACD_SLOW, 
        signal=config.MACD_SIGNAL
    )
    
    df_features['MACD_12_26_9'] = macd_line
    df_features['MACDs_12_26_9'] = signal_line
    logger.debug(f"MACD calculated: {macd_line.iloc[-1]:.4f}")
    
    df_features = df_features.dropna()
    logger.info(f"Technical indicators calculated. {len(df_features)} rows")
    return df_features

# ==================== ASSETS ====================
def get_bitcoin_logo_base64():
    # SVG string content
    svg = """<svg xmlns="http://www.w3.org/2000/svg" xml:space="preserve" width="100%" height="100%" version="1.1" shape-rendering="geometricPrecision" text-rendering="geometricPrecision" image-rendering="optimizeQuality" fill-rule="evenodd" clip-rule="evenodd" viewBox="0 0 4091.27 4091.73" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:xodm="http://www.corel.com/coreldraw/odm/2003"><g id="Layer_x0020_1"><metadata id="CorelCorpID_0Corel-Layer"/><g id="_1421344023328"><path fill="#F7931A" fill-rule="nonzero" d="M4030.06 2540.77c-273.24,1096.01 -1383.32,1763.02 -2479.46,1489.71 -1095.68,-273.24 -1762.69,-1383.39 -1489.33,-2479.31 273.12,-1096.13 1383.2,-1763.19 2479,-1489.95 1096.06,273.24 1763.03,1383.51 1489.76,2479.57l0.02 -0.02z"/><path fill="white" fill-rule="nonzero" d="M2947.77 1754.38c40.72,-272.26 -166.56,-418.61 -450,-516.24l91.95 -368.8 -224.5 -55.94 -89.51 359.09c-59.02,-14.72 -119.63,-28.59 -179.87,-42.34l90.16 -361.46 -224.36 -55.94 -92 368.68c-48.84,-11.12 -96.81,-22.11 -143.35,-33.69l0.26 -1.16 -309.59 -77.31 -59.72 239.78c0,0 166.56,38.18 163.05,40.53 90.91,22.69 107.35,82.87 104.62,130.57l-104.74 420.15c6.26,1.59 14.38,3.89 23.34,7.49 -7.49,-1.86 -15.46,-3.89 -23.73,-5.87l-146.81 588.57c-11.11,27.62 -39.31,69.07 -102.87,53.33 2.25,3.26 -163.17,-40.72 -163.17,-40.72l-111.46 256.98 292.15 72.83c54.35,13.63 107.61,27.89 160.06,41.3l-92.9 373.03 224.24 55.94 92 -369.07c61.26,16.63 120.71,31.97 178.91,46.43l-91.69 367.33 224.51 55.94 92.89 -372.33c382.82,72.45 670.67,43.24 791.83,-303.02 97.63,-278.78 -4.86,-439.58 -206.26,-544.44 146.69,-33.83 257.18,-130.31 286.64,-329.61l-0.07 -0.05zm-512.93 719.26c-69.38,278.78 -538.76,128.08 -690.94,90.29l123.28 -494.2c152.17,37.99 640.17,113.17 567.67,403.91zm69.43 -723.3c-63.29,253.58 -453.96,124.75 -580.69,93.16l111.77 -448.21c126.73,31.59 534.85,90.55 468.94,355.05l-0.02 0z"/></g></g></svg>"""
    return base64.b64encode(svg.encode('utf-8')).decode('utf-8')


# ==================== TRADINGVIEW INTERACTIVE CHART ====================
def render_tradingview_widget():
    """
    Render TradingView Advanced Chart widget for interactive charting.
    Features: Real-time data, drawing tools, technical indicators.
    """
    # Get config values with fallbacks
    symbol = getattr(config, 'TRADINGVIEW_SYMBOL', 'BINANCE:BTCUSDT')
    theme = getattr(config, 'TRADINGVIEW_THEME', 'dark')
    height = getattr(config, 'TRADINGVIEW_HEIGHT', 500)
    allow_symbol_change = str(getattr(config, 'TRADINGVIEW_ALLOW_SYMBOL_CHANGE', False)).lower()
    
    widget_html = f'''
    <!-- TradingView Widget BEGIN -->
    <div class="tradingview-widget-container" style="height:{height}px; width:100%;">
        <div id="tradingview_btc" style="height:100%; width:100%;"></div>
        <script type="text/javascript" src="https://s3.tradingview.com/tv.js"></script>
        <script type="text/javascript">
        new TradingView.widget({{
            "autosize": true,
            "symbol": "{symbol}",
            "interval": "15",
            "timezone": "Etc/UTC",
            "theme": "{theme}",
            "style": "1",
            "locale": "en",
            "enable_publishing": false,
            "allow_symbol_change": {allow_symbol_change},
            "hide_top_toolbar": false,
            "hide_legend": false,
            "save_image": true,
            "container_id": "tradingview_btc",
            "studies": [
                "RSI@tv-basicstudies",
                "MACD@tv-basicstudies"
            ]
        }});
        </script>
    </div>
    <!-- TradingView Widget END -->
    '''
    
    components.html(widget_html, height=height + 20)
    logger.info("TradingView widget rendered successfully")




# ==================== VISUALISASI CHART UTAMA ====================
def _add_price_overlays(fig, df, overlays, n_last=100):
    """Overlay trend/volatility studies on the price panel.

    Computed on the full 500-candle frame, then sliced to the visible window, so
    long lookbacks (EMA 200) are warmed up instead of starting mid-chart.
    """
    close = df['Close']
    x = df.index[-n_last:]

    def _line(series, name, color, width=1.2, dash=None):
        fig.add_trace(go.Scatter(
            x=x, y=series.iloc[-n_last:], name=name, mode='lines',
            line=dict(color=color, width=width, dash=dash),
            hovertemplate=f'{name} <b>$%{{y:,.0f}}</b><extra></extra>',
        ), row=1, col=1)

    if "Bollinger 20·2" in overlays:
        mid, upper, lower = mi.bollinger(close, 20, 2.0)
        band_line = dict(color="rgba(241,239,236,0.22)", width=1)
        fig.add_trace(go.Scatter(x=x, y=upper.iloc[-n_last:], name='BB upper', mode='lines',
                                 line=band_line, showlegend=False,
                                 hovertemplate='BB upper <b>$%{y:,.0f}</b><extra></extra>'),
                      row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=lower.iloc[-n_last:], name='Bollinger 20·2', mode='lines',
                                 line=band_line, fill='tonexty',
                                 fillcolor="rgba(241,239,236,0.035)",
                                 hovertemplate='BB lower <b>$%{y:,.0f}</b><extra></extra>'),
                      row=1, col=1)
    if "EMA 21" in overlays:
        _line(mi.ema(close, 21), "EMA 21", TOKENS["text_secondary"])
    if "EMA 55" in overlays:
        _line(mi.ema(close, 55), "EMA 55", TOKENS["text_muted"])
    if "EMA 200" in overlays:
        _line(mi.ema(close, 200), "EMA 200", TOKENS["accent"], width=1.4)
    if "VWAP" in overlays and 'Volume' in df.columns:
        _line(mi.session_vwap(df), "VWAP", TOKENS["text_primary"], width=1.1, dash='dot')


def create_main_chart(df, df_features, overlays=(), interval: str = "15m"):
    # Slice last 100 candles
    df_viz = df.iloc[-100:]
    df_feat = df_features.iloc[-100:]

    from plotly.subplots import make_subplots

    # 3 stacked panels: price (dominant) → RSI → MACD.
    # Subtitles styled as eyebrow caps (handled by update_annotations below).
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.045,
        row_heights=[0.52, 0.24, 0.24],
        subplot_titles=(f'PRICE  ·  {interval.upper()} CANDLES', 'RSI 14', 'MACD 12·26·9'),
    )

    # 1. CANDLESTICK — desaturated direction tints, no wick noise.
    fig.add_trace(go.Candlestick(
        x=df_viz.index,
        open=df_viz['Open'], high=df_viz['High'],
        low=df_viz['Low'],  close=df_viz['Close'],
        name='BTC/USDT',
        increasing=dict(line=dict(color=TOKENS["up"],   width=1),
                        fillcolor=TOKENS["up"]),
        decreasing=dict(line=dict(color=TOKENS["down"], width=1),
                        fillcolor=TOKENS["down"]),
        showlegend=False,
    ), row=1, col=1)

    if overlays:
        _add_price_overlays(fig, df, overlays)

    # 2. RSI line — muted secondary, thin. Threshold guides are dashed faint lines.
    fig.add_trace(go.Scatter(
        x=df_feat.index, y=df_feat['RSI_14'],
        name='RSI',
        line=dict(color=TOKENS["text_secondary"], width=1.4),
        hovertemplate='RSI <b>%{y:.1f}</b><extra></extra>',
        showlegend=False,
    ), row=2, col=1)

    fig.add_hline(y=70, line_dash="dot", line_width=1,
                  line_color="rgba(200,96,122,0.45)", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_width=1,
                  line_color="rgba(90,159,208,0.45)", row=2, col=1)
    fig.add_hline(y=50, line_dash="dot", line_width=1,
                  line_color="rgba(241,239,236,0.06)", row=2, col=1)

    # 3. MACD — histogram (direction tint), MACD line (accent), signal (faint).
    histogram = df_feat['MACD_12_26_9'] - df_feat['MACDs_12_26_9']
    hist_colors = [TOKENS["up"] if v >= 0 else TOKENS["down"] for v in histogram]
    fig.add_trace(go.Bar(
        x=df_feat.index, y=histogram,
        name='Histogram',
        marker_color=hist_colors,
        opacity=0.55,
        hovertemplate='Histogram <b>%{y:.2f}</b><extra></extra>',
        showlegend=False,
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=df_feat.index, y=df_feat['MACD_12_26_9'],
        name='MACD',
        line=dict(color=TOKENS["accent"], width=1.6),
        hovertemplate='MACD <b>%{y:.2f}</b><extra></extra>',
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=df_feat.index, y=df_feat['MACDs_12_26_9'],
        name='Signal',
        line=dict(color=TOKENS["text_secondary"], width=1.2, dash='dot'),
        hovertemplate='Signal <b>%{y:.2f}</b><extra></extra>',
    ), row=3, col=1)

    # Apply shared axis style to all subplots
    for r in (1, 2, 3):
        fig.update_xaxes(**PLOTLY_AXIS, row=r, col=1)
        fig.update_yaxes(**PLOTLY_AXIS, row=r, col=1)

    # Y-axis formatting per panel
    fig.update_yaxes(tickprefix="$", row=1, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)

    # Hide weekend gaps? BTC trades 24/7, so leave x as-is.

    # Subtitle annotations — eyebrow caps aligned left
    fig.update_annotations(
        font=dict(family="JetBrains Mono, monospace", size=10, color=TOKENS["text_muted"]),
        xanchor='left', x=0,
    )

    # Disable Plotly's built-in range slider (visual clutter for our minimal frame)
    fig.update_layout(xaxis_rangeslider_visible=False)

    # Build a layout override that includes a chart-specific legend (overrides theme default)
    main_chart_layout = {
        **PLOTLY_THEME,
        "height": 640,
        "showlegend": True,
        "legend": dict(orientation="h", y=-0.08, x=0.5, xanchor="center",
                       bgcolor="rgba(0,0,0,0)",
                       font=dict(family="JetBrains Mono, monospace",
                                 size=10, color=TOKENS["text_muted"])),
    }
    fig.update_layout(**main_chart_layout)
    return fig

# ==================== VIEW HELPERS ====================
def _keep_view_selected():
    """Clicking the active segment deselects it; restore the previous view instead."""
    if st.session_state.get("qq_view") is None:
        st.session_state["qq_view"] = st.session_state.get("qq_view_last", "Forecast")


def _keep_timeframe_selected():
    if st.session_state.get("qq_tf") is None:
        st.session_state["qq_tf"] = st.session_state.get("qq_tf_last", timeframes.DEFAULT.key)
    st.session_state["qq_tf_last"] = st.session_state["qq_tf"]


def selected_timeframe(tfs: Sequence[timeframes.Timeframe]) -> timeframes.Timeframe:
    """The timeframe picked in the Forecast view, kept while other views are open.

    Read at the top of the run, before the picker renders, because the market
    data and model above it depend on it.
    """
    return timeframes.get(st.session_state.get("qq_tf") or
                          st.session_state.get("qq_tf_last", timeframes.DEFAULT.key), tfs)


REFRESH_SECONDS = 60
_FULL_RUN_AT = "qq_full_run_at"


@st.fragment(run_every=REFRESH_SECONDS)
def _live_refresh():
    """Re-run the whole app about once a minute while Auto-refresh is on.

    A fragment also runs once inside every full run; that run is recognised by
    the fresh timestamp ``main`` just stored, and skipped.
    """
    if time.monotonic() - st.session_state.get(_FULL_RUN_AT, 0.0) >= REFRESH_SECONDS - 5:
        st.rerun()


def _span_label(index: pd.DatetimeIndex) -> str:
    """Time covered from the first to the last candle shown: "25h", "17d", "1.9y"."""
    hours = (index[-1] - index[0]).total_seconds() / 3600 if len(index) > 1 else 0.0
    if hours < 48:
        return f"{hours:.0f}h"
    days = hours / 24
    return f"{days:.0f}d" if days < 365 else f"{days / 365.25:.1f}y"


FORECAST_CANDLES = "forecast"           # the chart follows the forecast's own candle size


def chart_interval(tf: timeframes.Timeframe, choice: str | None) -> str:
    """Candle size for the Market activity chart: a longer one picked for context, else the forecast's."""
    return choice if choice in config.CONTEXT_CANDLES else tf.key


def _keep_candles_selected():
    if st.session_state.get("chart_candles") is None:
        st.session_state["chart_candles"] = FORECAST_CANDLES


def _candles_label(tf: timeframes.Timeframe):
    return lambda choice: f"{tf.key.upper()} · FORECAST" if choice == FORECAST_CANDLES else choice.upper()


@st.fragment
def render_market_activity(tf: timeframes.Timeframe, live: LiveCandles):
    """Candle picker, overlays and the price chart.

    A fragment: changing the candles or overlays reruns only this section, not
    the forecast, track record and scoreboard below it.
    """
    # The candle picker is read before it renders, because the header above it names the span.
    interval = chart_interval(tf, st.session_state.get("chart_candles"))
    if interval == tf.key:
        (chart_raw, chart_full), chart_err = (live.raw, live.full), None
    else:
        candles, chart_err = mi.safe(load_context_candles, interval)
        chart_raw, chart_full = candles or (None, None)
    span = f" · {_span_label(chart_raw.index[-100:])}" if chart_raw is not None else ""
    st.markdown(styles.section_header("Market activity", f"PAST 100 CANDLES{span}"),
                unsafe_allow_html=True)
    st.session_state.setdefault("chart_candles", FORECAST_CANDLES)
    st.segmented_control(
        "Candles", [FORECAST_CANDLES, *config.CONTEXT_CANDLES], key="chart_candles",
        format_func=_candles_label(tf), on_change=_keep_candles_selected, label_visibility="collapsed",
    )
    overlays = st.pills(
        "Overlays", CHART_OVERLAYS, selection_mode="multi",
        default=["EMA 21", "EMA 55"], key="chart_overlays", label_visibility="collapsed",
    ) or []
    if chart_raw is None:
        st.markdown(styles.empty_state(f"{interval.upper()} candles unavailable",
                                       f"Binance — {chart_err}. Retried on the next refresh."),
                    unsafe_allow_html=True)
    else:
        st.plotly_chart(create_main_chart(chart_raw, chart_full, overlays, interval), width="stretch",
                        config={"displayModeBar": False})
    if interval != tf.key:
        st.markdown(styles.note(
            f"{interval.upper()} candles are here for the longer view and carry no forecast. The "
            f"forecast below stays on {tf.name} candles: models for days, weeks and months were tested "
            f"on price histories back to 2011 and with sentiment, on-chain and funding data added, "
            f"and none called the direction better than expecting the more common side. The Investor view shows how often each period has closed higher."),
            unsafe_allow_html=True)


def _copyright_years() -> str:
    """'2025' during the first year, '2025–2026' afterwards, so it never goes stale."""
    now = datetime.now(timezone.utc).year
    start = config.COPYRIGHT_START_YEAR
    return str(start) if now <= start else f"{start}–{now}"


def render_footer():
    """Shared footer for every view."""
    st.markdown(f"""
        <div style="margin-top:80px; padding:32px 0 24px 0;
                    border-top:1px solid var(--qq-border-subtle);">
            <div style="display:flex; flex-wrap:wrap; gap:32px;
                        justify-content:space-between; align-items:flex-start;">
                <div style="max-width:48ch;">
                    <div class="qq-eyebrow" style="margin-bottom:10px;">Project</div>
                    <div style="font-family:var(--qq-font-sans); font-size:15px;
                                font-weight:600; color:var(--qq-text-primary);
                                line-height:1.4;">
                        Probabilistic Bitcoin forecasting · 15m · 1h · 4h
                    </div>
                    <div style="font-family:var(--qq-font-sans); font-size:13px;
                                color:var(--qq-text-muted); margin-top:6px; line-height:1.55;">
                        {config.APP_SUBTITLE}
                    </div>
                </div>
                <div>
                    <div class="qq-eyebrow" style="margin-bottom:10px;">Author</div>
                    <div style="font-family:var(--qq-font-sans); font-size:14px;
                                font-weight:600; color:var(--qq-text-primary);">
                        {config.AUTHOR_NAME}
                    </div>
                </div>
                <div>
                    <div class="qq-eyebrow" style="margin-bottom:10px;">Stack</div>
                    <div style="font-family:var(--qq-font-mono); font-size:12px;
                                color:var(--qq-text-secondary); line-height:1.7;">
                        Streamlit · scikit-learn · Plotly · Supabase<br/>
                        Binance · OKX · Hyperliquid<br/>
                        CoinMetrics · alternative.me · NY Fed · blockchain.info
                    </div>
                </div>
            </div>
            <div style="margin-top:32px; padding-top:18px;
                        border-top:1px solid var(--qq-border-subtle);
                        display:flex; justify-content:space-between; flex-wrap:wrap; gap:12px;
                        font-family:var(--qq-font-mono); font-size:11px;
                        color:var(--qq-text-faint); letter-spacing:0.04em;">
                <span>© {_copyright_years()} · {config.AUTHOR_NAME}</span>
                <span>Educational use · not financial advice</span>
            </div>
        </div>
    """, unsafe_allow_html=True)


# ==================== MAIN APP LAYOUT ====================
def main():
    st.session_state[_FULL_RUN_AT] = time.monotonic()
    tfs = timeframes.live()          # read every run: a merged retrain needs no restart
    tf = selected_timeframe(tfs)
    model, model_err = mi.safe(load_forecaster, tf.artifact)
    restart_if_cache_outlived_modules(get_prediction_store(), model)

    # --- Sidebar ---
    with st.sidebar:
        # Compact brand block — small static logo, eyebrow caps, no spin/dance.
        logo_b64 = get_bitcoin_logo_base64()
        st.markdown(f"""
            <div style="display:flex; align-items:center; gap:12px;
                        padding:4px 0 24px 0;">
                <img src="data:image/svg+xml;base64,{logo_b64}"
                     alt="Bitcoin"
                     style="width:28px; height:28px; opacity:0.95;" />
                <div style="font-family:'JetBrains Mono', monospace; font-size:11px;
                            letter-spacing:0.18em; text-transform:uppercase;
                            color:var(--qq-text-muted); line-height:1.4;">
                    BTC<br/>
                    <span style="color:var(--qq-text-faint);">Forecaster</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        # Model meta — terse, mono labels
        if model is not None:
            trained = pd.Timestamp(model.trained_until)
            model_lines = (f"<div>{tf.name} model · gradient boosting</div>"
                           f"<div>{len(model.features)} features</div>"
                           "<div>Price, volatility, order flow</div>"
                           "<div>Output · P(higher) + 80% range</div>"
                           f"<div>Trained to · {trained:%d %b %Y}</div>")
        else:
            model_lines = "<div>Model unavailable</div>"
        st.markdown(
            '<div class="qq-eyebrow" style="margin-bottom:8px;">Model</div>'
            '<div style="font-family:var(--qq-font-mono); font-size:12px; '
            f'color:var(--qq-text-secondary); line-height:1.85;">{model_lines}</div>',
            unsafe_allow_html=True)

        st.markdown("<hr/>", unsafe_allow_html=True)
        st.markdown('<div class="qq-eyebrow">Tools</div>', unsafe_allow_html=True)

        # Force Refresh Button
        if st.button("Force refresh data", width="stretch"):
            st.cache_data.clear()
            st.success("Cache cleared. Reloading fresh data…")
            st.rerun()

        # Auto-Refresh Toggle
        st.markdown('<div class="qq-eyebrow" style="margin-top:14px;">Mode</div>',
                    unsafe_allow_html=True)
        refresh = st.checkbox("Auto-refresh (live)", value=False, key="qq_auto_refresh",
                              help=f"Reload the data every {REFRESH_SECONDS} seconds.")

        # Author Credit — quiet, no gradients, mono labels
        st.write("---")
        st.markdown(f"""
            <div style="padding:14px 0 4px 0; line-height:1.6;">
                <div class="qq-eyebrow" style="margin-bottom:8px;">Author</div>
                <div style="font-family:var(--qq-font-sans); font-size:13.5px;
                            font-weight:600; color:var(--qq-text-primary);">
                    {config.AUTHOR_NAME}
                </div>
            </div>
        """, unsafe_allow_html=True)

    if refresh:
        _live_refresh()

    # ===== DATA LOAD ===== (above the header, which shows the latest candle and source)
    with st.spinner("Fetching market data from Binance…"):
        try:
            live = load_live_candles(tf.key, tf.slot(datetime.now(timezone.utc)))
        except MarketDataUnavailable as e:
            st.error(f"Market data is unavailable right now: {e}. Use Force refresh data to retry.")
            st.stop()
    df_raw, df_full = live.raw, live.full

    # ===== HEADER ===== (Quiet Quant: hero strip + page header)
    current_price = df_raw['Close'].iloc[-1]
    prev_price    = df_raw['Close'].iloc[-2]
    delta         = current_price - prev_price
    delta_pct     = (delta / prev_price) * 100 if prev_price else 0.0

    last_candle_time = df_raw.index[-1]
    next_candle_time = last_candle_time + tf.candle

    # 1. HERO STRIP — small logo + status row
    logo_b64 = get_bitcoin_logo_base64()
    source_label = "BINANCE · BTCUSDT" if live.source == "binance" else "YFINANCE · BTC-USD"
    status_html = (
        styles.live_dot("LIVE")
        + '<span class="qq-divider"></span>'
        + f'<span>{source_label}</span>'
        + '<span class="qq-divider"></span>'
        + f'<span>{last_candle_time.strftime("%Y-%m-%d · %H:%M UTC")}</span>'
    )
    st.markdown(
        styles.hero_strip(
            brand_label="BTC FORECASTER",
            logo_b64=logo_b64,
            status_html=status_html,
        ),
        unsafe_allow_html=True,
    )

    # Indicator readings for the Forecast view's KPI cards.
    rsi_val    = df_full['RSI_14'].iloc[-1]
    macd_val   = df_full['MACD_12_26_9'].iloc[-1]
    signal_val = df_full['MACDs_12_26_9'].iloc[-1]
    hist       = macd_val - signal_val

    if owner_view.is_requested():
        reading, _ = mi.safe(owner.reading_from_indicators, df_full, current_price)
        owner_view.render(owner_secrets(), get_prediction_store(), tfs, reading,
                          tf.key, datetime.now(timezone.utc), config.APP_URL)
        return

    # VIEW SWITCHER — each view only fetches what it renders.
    # Seeded through Session State (not `default=`) so the selection survives the
    # widget being skipped on runs that return early.
    st.session_state.setdefault("qq_view", "Forecast")
    view = st.segmented_control(
        "View", VIEWS, key="qq_view",
        on_change=_keep_view_selected, label_visibility="collapsed",
    ) or st.session_state.get("qq_view_last", "Forecast")
    st.session_state["qq_view_last"] = view

    if view != "Forecast":
        if view == "Investor":
            investor_view.render_investor()
        elif view == "Market pulse":
            intel_views.render_market_pulse()
        elif view == "Liquidity":
            intel_views.render_liquidity()
        elif view == "Toolkit":
            intel_views.render_toolkit(current_price)
        elif view == "Macro":
            macro_view.render_macro()
        render_footer()
        return

    # TIMEFRAME — drives the data, chart, forecast, track record and model card below.
    st.session_state.setdefault("qq_tf", tf.key)
    st.session_state["qq_tf_last"] = tf.key
    st.segmented_control(
        "Timeframe", [t.key for t in tfs], key="qq_tf", format_func=str.upper,
        on_change=_keep_timeframe_selected, label_visibility="collapsed",
    )

    # 2. PAGE HEADER — h1 + subtitle + meta (timestamps)
    meta_html = (
        f'<div>Last candle&nbsp;&nbsp;{last_candle_time.strftime("%H:%M")} UTC</div>'
        f'<div>Next forecast&nbsp;&nbsp;{next_candle_time.strftime("%H:%M")} UTC</div>'
    )
    st.markdown(
        styles.page_header(
            eyebrow_text=f"Bitcoin · {tf.name} candles",
            title="Intraday price forecast.",
            subtitle="Gradient-boosted trees read price, volatility and Binance order flow to "
                     "estimate the chance of a higher next close and the range it will likely "
                     "land in.",
            meta_html=meta_html,
        ),
        unsafe_allow_html=True,
    )

    # ===== METRICS ROW =====
    # Custom HTML cards so the primary one can carry the accent border-left.
    # (rsi_val / macd_val / signal_val / hist are computed above the view switcher.)
    if   rsi_val > 70: rsi_label, rsi_variant = "Overbought", "down"
    elif rsi_val < 30: rsi_label, rsi_variant = "Oversold",   "up"
    else:              rsi_label, rsi_variant = "Neutral",    "neutral"

    macd_label   = "Bullish" if hist > 0 else "Bearish"
    macd_variant = "up"      if hist > 0 else "down"

    delta_variant = "up" if delta >= 0 else "down"
    delta_icon    = ICONS["arrow_up"] if delta >= 0 else ICONS["arrow_down"]

    def _metric_card_html(eyebrow, value, sub_html, primary=False):
        return f"""
            <div class="{'qq-card-primary' if primary else 'qq-card'}"
                 style="height:100%;">
              <div class="qq-eyebrow">{eyebrow}</div>
              <div class="qq-metric-hero" style="font-size:34px; margin:10px 0 8px 0;">{value}</div>
              <div>{sub_html}</div>
            </div>
        """

    m1, m2, m3 = st.columns(3, gap="medium")
    with m1:
        sub = (
            f'<span class="qq-pill qq-pill-{delta_variant}">'
            f'  <span style="display:inline-flex">{delta_icon}</span>'
            f'  {delta:+,.2f}  ·  {delta_pct:+.2f}%'
            f'</span>'
        )
        st.markdown(_metric_card_html(
            "BITCOIN  ·  USD",
            f"${current_price:,.2f}",
            sub,
            primary=True,
        ), unsafe_allow_html=True)

    with m2:
        sub = (
            f'<span class="qq-pill qq-pill-{rsi_variant}">'
            f'  {rsi_label}'
            f'</span>'
            f'<span style="margin-left:8px; font-family:var(--qq-font-mono); '
            f'font-size:11px; color:var(--qq-text-faint);">14-period</span>'
        )
        st.markdown(_metric_card_html("RSI", f"{rsi_val:.1f}", sub), unsafe_allow_html=True)

    with m3:
        hist_icon = ICONS["arrow_up"] if hist >= 0 else ICONS["arrow_down"]
        sub = (
            f'<span class="qq-pill qq-pill-{macd_variant}">'
            f'  <span style="display:inline-flex">{hist_icon}</span>'
            f'  {macd_label}'
            f'</span>'
            f'<span style="margin-left:8px; font-family:var(--qq-font-mono); '
            f'font-size:11px; color:var(--qq-text-faint);">hist {hist:+.2f}</span>'
        )
        st.markdown(_metric_card_html("MACD  ·  12·26·9", f"{macd_val:.2f}", sub),
                    unsafe_allow_html=True)

    # (Timestamps and data source live in the hero strip + page header already.)

    # ===== MARKET ACTIVITY =====
    render_market_activity(tf, live)

    # TradingView Interactive Chart — LAZY MOUNT.
    # st.expander still executes its body when collapsed, so previously the iframe was
    # loading on every render. Now we gate the iframe behind an explicit toggle so the
    # initial page render never waits on tradingview.com's CDN.
    with st.expander("Open interactive TradingView chart", expanded=False):
        st.caption(
            "Loads the full TradingView widget (trendlines, Fibonacci, drawing tools). "
            "Pulled from tradingview.com — may take a few seconds the first time."
        )
        if st.button("Load TradingView widget", key="load_tv_widget"):
            st.session_state["tv_widget_loaded"] = True

        if st.session_state.get("tv_widget_loaded", False):
            render_tradingview_widget()
        else:
            st.markdown(
                '<div style="padding:24px; border:1px dashed var(--qq-border-default);'
                'border-radius:var(--qq-radius-md); color:var(--qq-text-muted);'
                'font-size:13px; text-align:center;">'
                'Click <strong style="color:var(--qq-text-primary);">Load TradingView widget</strong> '
                'above to mount the iframe on demand.'
                '</div>',
                unsafe_allow_html=True,
            )

        st.markdown("""
            <a href="https://www.tradingview.com/chart/?symbol=BINANCE:BTCUSDT"
               target="_blank" rel="noopener"
               style="display:inline-flex; align-items:center; gap:8px;
                      padding:8px 14px; border-radius:var(--qq-radius-sm);
                      background:var(--qq-surface-overlay);
                      border:1px solid var(--qq-border-default);
                      color:var(--qq-text-primary);
                      font-family:var(--qq-font-sans); font-size:12.5px; font-weight:500;
                      text-decoration:none; margin-top:10px;">
                Or open in TradingView (full app) →
            </a>
        """, unsafe_allow_html=True)


    # ===== FORECAST =====
    # Automatic and deterministic per candle: it is computed from finished candles
    # only, so every visitor sees the same forecast and it is logged without a button.
    st.markdown(
        styles.section_header("Next-candle forecast",
                              f"+{tf.horizon} HORIZON · {next_candle_time.strftime('%H:%M UTC')}"),
        unsafe_allow_html=True,
    )
    macro_view.render_event_risk(ahead=max(timedelta(hours=1), tf.candle))
    if model is None:
        forecast_view.render_unavailable(f"The model file couldn't be loaded: {model_err}.")
    else:
        forecast, forecast_err = compute_forecast(model, live)
        if forecast is None:
            forecast_view.render_unavailable(forecast_err)
        else:
            log_html = record_forecast(forecast, model.version)
            forecast_view.render_forecast(forecast, current_price, log_html, model.meta.get("lean"))

    # ===== TRACK RECORD =====
    record, record_err = track_record_for(tf)
    track_record_view.render(record, record_err, config.TRACK_RECORD_TABLE_ROWS,
                             lean_threshold=model.lean_threshold if model else None)
    track_record_view.render_archive([(v, *load_archived(v)) for v in tf.retired[:config.ARCHIVE_MODELS]])

    # ===== MODEL CARD =====
    if model is not None:
        forecast_view.render_model_card(model, datetime.now(timezone.utc),
                                        config.FORECASTER_STALE_DAYS)
    track_record_view.render_scoreboard(scoreboard_rows(tfs), tf.key)

    render_footer()

if __name__ == "__main__":
    main()
