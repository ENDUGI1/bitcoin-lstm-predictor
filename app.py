import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import base64
import streamlit.components.v1 as components
import plotly.graph_objects as go
import logging

# Import configuration
import config

# Design system (Quiet Quant — see styles.py)
import styles
from styles import TOKENS, PLOTLY_THEME, PLOTLY_AXIS, ICONS

# Market intelligence views (sentiment, on-chain, derivatives, liquidity, toolkit)
import market_intel as mi
import intel_views
import track_record as tr
import track_record_view
import macro_view
import forecaster as fc
import forecast_view

VIEWS = ["Forecast", "Market pulse", "Liquidity", "Toolkit", "Macro"]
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
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="bitcoin-btc-logo.png", # Custom Bitcoin logo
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
@st.cache_resource(show_spinner=False)
def get_prediction_store() -> tr.PredictionStore:
    """Supabase when its secrets are configured, a local JSON file otherwise."""
    try:
        secrets = st.secrets.to_dict()
    except FileNotFoundError:          # no secrets.toml, i.e. local development
        secrets = {}
    return tr.make_store(secrets, config.TRACK_RECORD_FALLBACK_PATH)


def _binance_closes(targets):
    return tr.binance_closes(targets, config.BINANCE_BASE_URL, config.BINANCE_SYMBOL)


@st.cache_data(ttl=config.TRACK_RECORD_TTL, show_spinner=False)
def load_track_record(model_version: str):
    """(record newest first, error reason or None), scoring forecasts that have come due."""
    record, err = mi.safe(tr.load_record, get_prediction_store(), model_version,
                          config.TRACK_RECORD_WINDOW, _binance_closes)
    return record or [], err


# ==================== FORECAST ====================
@st.cache_resource(show_spinner=False)
def load_forecaster() -> fc.Forecaster:
    model = fc.Forecaster.load(config.FORECASTER_PATH)
    logger.info(f"Forecaster {model.version} loaded, trained until {model.trained_until}")
    return model


def compute_forecast(model: fc.Forecaster, df_raw: pd.DataFrame):
    """(forecast for the forming candle's close, None) or (None, why it is unavailable)."""
    if st.session_state.get('data_source_used') != 'binance':
        return None, ("The model reads Binance order flow (taker volume and trade counts), and "
                      "Binance is unreachable right now, so prices are coming from Yahoo Finance. "
                      "Use Force refresh data in the sidebar to try Binance again.")
    as_of = st.session_state.get('data_as_of') or datetime.now(timezone.utc)
    forecast, err = mi.safe(model.predict, df_raw, as_of)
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


def send_forecast_alert(forecast: fc.Forecast) -> None:
    """Telegram the forecast once per candle per session, if the user turned it on."""
    if not st.session_state.get('alert_settings', {}).get('prediction'):
        return
    bot_token = st.session_state.get('telegram_bot_token', '')
    chat_id = st.session_state.get('telegram_chat_id', '')
    if not (bot_token and chat_id) or st.session_state.get('alerted_target') == forecast.target_time:
        return
    lean = {"up": "Leans higher", "down": "Leans lower", None: "No lean (coin-flip zone)"}
    base_close = forecast.base_time + fc.CANDLE
    message = f"""
<b>BTC 15M FORECAST · {forecast.target_time:%H:%M} UTC close</b>

Chance of a higher close: {forecast.p_up:.1%}
Signal: {lean[forecast.lean]}

From: ${forecast.base_price:,.2f} ({base_close:%H:%M} UTC close)
80% range: ${forecast.low:,.0f} – ${forecast.high:,.0f}
Median: ${forecast.median:,.0f}

For reference only, not financial advice.
"""
    sent, _ = send_telegram_message(bot_token, chat_id, message)
    if sent:
        st.session_state['alerted_target'] = forecast.target_time


# ==================== FUNGSI AMBIL DATA LIVE ====================
def get_binance_btc_data():
    """
    Fetch real-time BTCUSDT data from Binance Public API.
    Returns OHLCV plus Trades and TakerBuyBase (the forecaster's order-flow
    inputs). The last row is the candle still forming. Retries on failure.
    """
    import requests
    import time
    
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
                "interval": config.BINANCE_INTERVAL,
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
            st.session_state['data_as_of'] = requested_at
            
            logger.info(f" Binance data fetched successfully: {len(df)} candles")
            return df
            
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




def get_live_bitcoin_data():
    """
    Fetch live Bitcoin data with fallback mechanism.
    Primary: Binance API (real-time)
    Fallback: Yahoo Finance (delayed ~15 min)
    """
    import time
    
    # Try Binance first if configured
    data_source = getattr(config, 'DATA_SOURCE', 'yfinance')
    
    if data_source == "binance":
        df = get_binance_btc_data()
        if df is not None and not df.empty:
            logger.info(" Using Binance data (real-time)")
            # Track data source for UI indicator
            st.session_state['data_source_used'] = 'binance'
            return df
        else:
            logger.warning(" Binance failed, falling back to yfinance...")
    
    # Track that we're using yfinance
    st.session_state['data_source_used'] = 'yfinance'
    
    # Fallback to yfinance
    logger.info(f"Fetching Bitcoin data from yfinance: {config.TICKER_SYMBOL}, Period: {config.DATA_PERIOD}, Interval: {config.DATA_INTERVAL}")
    
    for i in range(config.MAX_RETRIES):
        try:
            # Try fetching with yf.download wrapper which proved more stable
            df = yf.download(config.TICKER_SYMBOL, period=config.DATA_PERIOD, interval=config.DATA_INTERVAL, progress=False)
            
            if not df.empty:
                # Flatten MultiIndex columns if present (yf.download returns MultiIndex)
                # This prevents "unsupported format string passed to Series.__format__" errors
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                
                logger.info(f" yfinance data fetched successfully: {len(df)} candles")
                return df
                
            # If empty, wait and retry
            logger.warning(f"Attempt {i+1}/{config.MAX_RETRIES}: Empty data received, retrying...")
            time.sleep(config.RETRY_DELAY_SECONDS)
            
        except Exception as e:
            logger.error(f"Attempt {i+1}/{config.MAX_RETRIES} failed: {str(e)}")
            if i == config.MAX_RETRIES - 1: # Last attempt
                st.error(f" Failed to fetch data after {config.MAX_RETRIES} attempts: {str(e)}")
                st.stop()
            time.sleep(1)
            
    st.error(" Failed to fetch data from Yahoo Finance (Empty Data)")
    st.stop()

# ==================== FEATURE ENGINEERING ====================
@st.cache_data(ttl=config.CACHE_TTL_INDICATORS, show_spinner=False,
               hash_funcs={pd.DataFrame: lambda df: df.to_json()})
def calculate_technical_indicators(df):
    """
    RSI(14) and MACD(12, 26, 9) for the chart, the metric cards and the alerts.
    Cached for 5 minutes to improve performance.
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

# ==================== TELEGRAM ALERT SYSTEM ====================
def send_telegram_message(bot_token, chat_id, message):
    """Send message via Telegram Bot API"""
    if not bot_token or not chat_id:
        logger.warning("Telegram credentials not set")
        return False, "Bot Token or Chat ID not configured"
    
    try:
        import requests
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": message,
            "parse_mode": "HTML"
        }
        response = requests.post(url, data=payload, timeout=5)
        
        if response.status_code == 200:
            logger.info(f"Telegram message sent successfully to {chat_id}")
            return True, "Message sent!"
        else:
            logger.error(f"Telegram API error: {response.text}")
            return False, f"API Error: {response.status_code}"
            
    except Exception as e:
        logger.error(f"Failed to send Telegram message: {str(e)}")
        return False, str(e)

def check_and_send_alerts(bot_token, chat_id, rsi_val, macd_val, signal_val, current_price, alert_settings):
    """Check conditions and send alerts if triggered"""
    if not bot_token or not chat_id:
        return
    
    alerts_sent = []
    
    # RSI Overbought Alert
    if alert_settings.get('rsi_overbought', False) and rsi_val > config.ALERT_RSI_OVERBOUGHT:
        message = f"""
 <b>RSI OVERBOUGHT ALERT</b>

 RSI: {rsi_val:.1f} (>{config.ALERT_RSI_OVERBOUGHT})
 BTC Price: ${current_price:,.2f}

 Market mungkin jenuh beli. Potensi koreksi turun.

 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} UTC
"""
        success, _ = send_telegram_message(bot_token, chat_id, message)
        if success:
            alerts_sent.append("RSI Overbought")
    
    # RSI Oversold Alert
    if alert_settings.get('rsi_oversold', False) and rsi_val < config.ALERT_RSI_OVERSOLD:
        message = f"""
 <b>RSI OVERSOLD ALERT</b>

 RSI: {rsi_val:.1f} (<{config.ALERT_RSI_OVERSOLD})
 BTC Price: ${current_price:,.2f}

 Market mungkin jenuh jual. Potensi rebound naik.

 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} UTC
"""
        success, _ = send_telegram_message(bot_token, chat_id, message)
        if success:
            alerts_sent.append("RSI Oversold")
    
    # MACD Crossover Alert
    if alert_settings.get('macd_crossover', False):
        hist = macd_val - signal_val
        if abs(hist) < 5: # Close to crossover
            trend = "BULLISH " if hist > 0 else "BEARISH "
            message = f"""
 <b>MACD SIGNAL</b>

 MACD: {macd_val:.2f}
 Signal: {signal_val:.2f}
 Histogram: {hist:.2f}

{trend}

 BTC Price: ${current_price:,.2f}

 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} UTC
"""
            success, _ = send_telegram_message(bot_token, chat_id, message)
            if success:
                alerts_sent.append("MACD Signal")
    
    return alerts_sent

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


def create_main_chart(df, df_features, overlays=()):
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
        subplot_titles=('PRICE  ·  15M CANDLES', 'RSI 14', 'MACD 12·26·9'),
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
                        Probabilistic 15-minute Bitcoin forecasting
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
                    <div style="font-family:var(--qq-font-mono); font-size:12px; margin-top:4px;">
                        <a href="{config.REPO_URL}" target="_blank" rel="noopener">Source on GitHub ↗</a>
                    </div>
                </div>
                <div>
                    <div class="qq-eyebrow" style="margin-bottom:10px;">Stack</div>
                    <div style="font-family:var(--qq-font-mono); font-size:12px;
                                color:var(--qq-text-secondary); line-height:1.7;">
                        Streamlit · scikit-learn · Plotly · Supabase<br/>
                        Binance · OKX · Hyperliquid<br/>
                        CoinMetrics · alternative.me · FRED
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
    model, model_err = mi.safe(load_forecaster)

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
                    BTC · 15M<br/>
                    <span style="color:var(--qq-text-faint);">Forecaster</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

        # Model meta — terse, mono labels
        if model is not None:
            trained = pd.Timestamp(model.trained_until)
            model_lines = (f"<div>Gradient boosting · {len(model.features)} features</div>"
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

        # Telegram Alert Settings
        st.write("---")
        st.markdown('<div class="qq-eyebrow">Alerts</div>', unsafe_allow_html=True)

        # Bot Credentials
        with st.expander("Telegram credentials", expanded=False):
            bot_token = st.text_input(
                "Bot token",
                value="",
                type="password",
                help="Get from @BotFather on Telegram",
                key="telegram_bot_token"
            )
            chat_id = st.text_input(
                "Chat ID",
                value="",
                help="Get from @userinfobot on Telegram",
                key="telegram_chat_id"
            )

            # Test Connection Button
            if st.button("Test connection", width="stretch"):
                if bot_token and chat_id:
                    test_msg = f"""
<b>Connection test successful</b>

Bot is connected to your Telegram account.
You will receive alerts here.

{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} UTC
"""
                    success, msg = send_telegram_message(bot_token, chat_id, test_msg)
                    if success:
                        st.success("Test message sent. Check your Telegram.")
                    else:
                        st.error(f"Failed: {msg}")
                else:
                    st.warning("Please enter both Bot Token and Chat ID.")

        # Alert Toggles
        st.markdown('<div class="qq-eyebrow" style="margin-top:14px;">Triggers</div>',
                    unsafe_allow_html=True)
        alert_rsi_overbought = st.checkbox("RSI overbought (>70)", value=False, key="alert_rsi_ob")
        alert_rsi_oversold   = st.checkbox("RSI oversold (<30)",   value=False, key="alert_rsi_os")
        alert_macd           = st.checkbox("MACD signal cross",    value=False, key="alert_macd")
        alert_prediction     = st.checkbox("New forecast (each candle)", value=False, key="alert_pred")
        
        # Store alert settings in session state
        if 'alert_settings' not in st.session_state:
            st.session_state['alert_settings'] = {}
        
        st.session_state['alert_settings'] = {
            'rsi_overbought': alert_rsi_overbought,
            'rsi_oversold': alert_rsi_oversold,
            'macd_crossover': alert_macd,
            'prediction': alert_prediction
        }
        
        # Note: bot_token and chat_id are automatically stored in session_state
        # by Streamlit widgets with key="telegram_bot_token" and key="telegram_chat_id"
        # No need to manually assign them here
        
        # Auto-Refresh Toggle
        st.markdown('<div class="qq-eyebrow" style="margin-top:14px;">Mode</div>',
                    unsafe_allow_html=True)
        refresh = st.checkbox("Auto-refresh (live)", value=False,
                              help="Re-run the app on every interaction tick.")
        if refresh:
            st.rerun()

        # Author Credit — quiet, no gradients, mono labels
        st.write("---")
        st.markdown(f"""
            <div style="padding:14px 0 4px 0; line-height:1.6;">
                <div class="qq-eyebrow" style="margin-bottom:8px;">Author</div>
                <div style="font-family:var(--qq-font-sans); font-size:13.5px;
                            font-weight:600; color:var(--qq-text-primary);">
                    {config.AUTHOR_NAME}
                </div>
                <div style="font-family:var(--qq-font-mono); font-size:11.5px; margin-top:2px;">
                    <a href="{config.REPO_URL}" target="_blank" rel="noopener">Source on GitHub ↗</a>
                </div>
            </div>
        """, unsafe_allow_html=True)

    # ===== DATA LOAD ===== (moved above the header so we have authoritative timestamps)
    # Split into two spinners so the user can SEE which phase is slow
    # (network vs. indicator computation). Helps diagnose hangs.
    _t0 = datetime.now()
    with st.spinner("Fetching market data from Binance…"):
        df_raw = get_live_bitcoin_data()
    _t1 = datetime.now()
    with st.spinner("Computing technical indicators…"):
        df_full = calculate_technical_indicators(df_raw)
    _t2 = datetime.now()
    logger.info(
        f"Render phase timing — fetch: {(_t1 - _t0).total_seconds():.2f}s, "
        f"indicators: {(_t2 - _t1).total_seconds():.2f}s"
    )

    # ===== HEADER ===== (Quiet Quant: hero strip + page header)
    current_price = df_raw['Close'].iloc[-1]
    prev_price    = df_raw['Close'].iloc[-2]
    delta         = current_price - prev_price
    delta_pct     = (delta / prev_price) * 100 if prev_price else 0.0

    last_candle_time = df_raw.index[-1]
    next_candle_time = last_candle_time + timedelta(minutes=15)
    data_source_used = st.session_state.get('data_source_used', 'unknown')

    # 1. HERO STRIP — small logo + status row
    logo_b64 = get_bitcoin_logo_base64()
    source_label = "BINANCE · BTCUSDT" if data_source_used == "binance" else "YFINANCE · BTC-USD"
    status_html = (
        styles.live_dot("LIVE")
        + '<span class="qq-divider"></span>'
        + f'<span>{source_label}</span>'
        + '<span class="qq-divider"></span>'
        + f'<span>{last_candle_time.strftime("%Y-%m-%d · %H:%M UTC")}</span>'
    )
    st.markdown(
        styles.hero_strip(
            brand_label="BTC · 15M FORECASTER",
            logo_b64=logo_b64,
            status_html=status_html,
        ),
        unsafe_allow_html=True,
    )

    # Indicator readings — needed by Telegram alerts regardless of the active view.
    rsi_val    = df_full['RSI_14'].iloc[-1]
    macd_val   = df_full['MACD_12_26_9'].iloc[-1]
    signal_val = df_full['MACDs_12_26_9'].iloc[-1]
    hist       = macd_val - signal_val

    # Check and send Telegram alerts (if enabled)
    if 'alert_settings' in st.session_state and st.session_state.get('alert_settings'):
        bot_token = st.session_state.get('telegram_bot_token', '')
        chat_id = st.session_state.get('telegram_chat_id', '')

        if bot_token and chat_id:
            alerts_sent = check_and_send_alerts(
                bot_token,
                chat_id,
                rsi_val,
                macd_val,
                signal_val,
                current_price,
                st.session_state['alert_settings']
            )

            if alerts_sent:
                logger.info(f"Alerts sent: {', '.join(alerts_sent)}")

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
        if view == "Market pulse":
            intel_views.render_market_pulse()
        elif view == "Liquidity":
            intel_views.render_liquidity()
        elif view == "Toolkit":
            intel_views.render_toolkit(current_price)
        elif view == "Macro":
            macro_view.render_macro()
        render_footer()
        return

    # 2. PAGE HEADER — h1 + subtitle + meta (timestamps)
    meta_html = (
        f'<div>Last candle&nbsp;&nbsp;{last_candle_time.strftime("%H:%M")} UTC</div>'
        f'<div>Next forecast&nbsp;&nbsp;{next_candle_time.strftime("%H:%M")} UTC</div>'
    )
    st.markdown(
        styles.page_header(
            eyebrow_text="Bitcoin · 15-minute intraday",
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
    st.markdown(
        styles.section_header("Market activity", "PAST 100 CANDLES · 25h"),
        unsafe_allow_html=True,
    )
    overlays = st.pills(
        "Overlays", CHART_OVERLAYS, selection_mode="multi",
        default=["EMA 21", "EMA 55"], key="chart_overlays", label_visibility="collapsed",
    ) or []
    st.plotly_chart(create_main_chart(df_raw, df_full, overlays), width="stretch",
                    config={"displayModeBar": False})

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
                              f"+15 MIN HORIZON · {next_candle_time.strftime('%H:%M UTC')}"),
        unsafe_allow_html=True,
    )
    macro_view.render_event_risk()
    if model is None:
        forecast_view.render_unavailable(f"The model file couldn't be loaded: {model_err}.")
    else:
        forecast, forecast_err = compute_forecast(model, df_raw)
        if forecast is None:
            forecast_view.render_unavailable(forecast_err)
        else:
            log_html = record_forecast(forecast, model.version)
            send_forecast_alert(forecast)
            forecast_view.render_forecast(forecast, current_price, log_html, model.meta.get("lean"))

    # ===== TRACK RECORD =====
    record, record_err = load_track_record(config.FORECASTER_VERSION)
    track_record_view.render(record, record_err, config.TRACK_RECORD_TABLE_ROWS,
                             lean_threshold=model.lean_threshold if model else None)

    # ===== MODEL CARD =====
    if model is not None:
        forecast_view.render_model_card(model, datetime.now(timezone.utc),
                                        config.FORECASTER_STALE_DAYS)

    render_footer()

if __name__ == "__main__":
    main()
