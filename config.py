# ==================== CONFIGURATION FILE ====================
# Bitcoin forecaster dashboard (15m, 1h and 4h candles)
# Author: Ahmad Nur Fauzan
# ============================================================

# ==================== FORECASTER ====================
# One model per timeframe: versions, artifacts and training windows live in
# timeframes.py. scripts/train_forecaster.py writes each artifact and its model
# card (.json). A version is also that timeframe's track-record key: bump it
# whenever the features or training change, so a new model starts a fresh
# record instead of inheriting one.
FORECASTER_STALE_DAYS = 30   # the model card asks for a retrain after this

# ==================== TECHNICAL INDICATORS ====================
# RSI Configuration
RSI_LENGTH = 14  # Standard RSI period

# MACD Configuration
MACD_FAST = 12   # Fast EMA period
MACD_SLOW = 26   # Slow EMA period
MACD_SIGNAL = 9  # Signal line period



# ==================== DATA FETCHING ====================
# Yahoo Finance Configuration (Fallback)
TICKER_SYMBOL = "BTC-USD"
# Yahoo has no 4h candles: that timeframe is resampled from hourly ones.
YF_INTERVALS = {"15m": ("5d", "15m"), "1h": ("60d", "1h"), "4h": ("60d", "1h")}
MAX_RETRIES = 3  # Number of retry attempts for data fetching
RETRY_DELAY_SECONDS = 1  # Delay between retries

# ==================== BINANCE API CONFIGURATION ====================
# Primary data source for real-time BTC data
# Note: Using data.binance.com instead of api.binance.com 
# because api.binance.com is blocked from US IPs (Streamlit Cloud)
DATA_SOURCE = "binance"  # Options: "binance", "yfinance"
BINANCE_BASE_URL = "https://data-api.binance.vision"  # Alternative endpoint that works from US
BINANCE_SYMBOL = "BTCUSDT"
# 1000 (the per-request maximum) so the forecaster's EMA-200 feature matches
# training within ~1%; with 500 it can be off by more than 100%.
BINANCE_LIMIT = 1000

# ==================== TRADINGVIEW WIDGET ====================
# Interactive chart widget settings
TRADINGVIEW_SYMBOL = "BINANCE:BTCUSDT"
TRADINGVIEW_THEME = "dark"
TRADINGVIEW_HEIGHT = 500
TRADINGVIEW_ALLOW_SYMBOL_CHANGE = False

# ==================== CACHING ====================
# Cache TTL (Time To Live) in seconds. Every click reruns the script, so these
# decide how often a click waits on the network.
CACHE_TTL_DATA = 30         # live candles; a candle close always refetches (Timeframe.slot)
CACHE_TTL_CONTEXT = 90      # 1D/1W/1M context candles on the chart

# ==================== TRACK RECORD ====================
# Production stores forecasts in Supabase (``[supabase] url/key`` in Streamlit
# secrets). Without those secrets they go to this local file instead.
TRACK_RECORD_FALLBACK_PATH = "prediction_log.json"
TRACK_RECORD_WINDOW = 500   # most recent forecasts the statistics cover
TRACK_RECORD_TTL = 300      # seconds a record read is reused between closes (each read costs egress)
TRACK_RECORD_TABLE_ROWS = 12

# ==================== CHART CONTEXT ====================
# Longer candles the Market activity chart can show for context. They carry no
# forecast: models for days, weeks and months found no edge (README, "Why no
# daily or longer forecast").
CONTEXT_CANDLES = ("1d", "1w", "1M")
CONTEXT_CANDLE_LIMIT = 500
# Models a retrain replaced: their records no longer grow, so a long cache is fine.
ARCHIVE_WINDOW = 20_000     # forecasts read per retired model (about seven months of 15m candles)
ARCHIVE_MODELS = 6          # most recent retired versions listed per timeframe
ARCHIVE_TTL = 86_400        # a retired record is frozen; 20k rows hourly would use up the egress quota

# ==================== VISUALIZATION ====================
# Chart Configuration
MAIN_CHART_HEIGHT = 700  # Main chart height in pixels
PATTERN_CHART_HEIGHT = 500  # Pattern chart height in pixels
CHART_CANDLES_DISPLAY = 100  # Number of candles to display in main chart

# Color Scheme — Quiet Quant design system (Linear/Vercel-inspired restraint)
# Single accent + desaturated direction tints. Authoritative source is styles.TOKENS.
COLOR_ACCENT      = "#E07856"  # Clay — single accent (CTA, focus, live)
COLOR_TEXT        = "#F1EFEC"  # Cream paper text
COLOR_TEXT_MUTED  = "#7D8088"  # Slate muted
COLOR_SURFACE     = "#0F1011"  # App base
COLOR_ELEVATED    = "#16181B"  # Card surface
COLOR_UP          = "#5A9FD0"  # Direction up (steel blue, CVD-safe vs down)
COLOR_DOWN        = "#C8607A"  # Direction down (muted rose)
COLOR_WARNING_NEW = "#C9A06E"  # Warm warning

# Legacy aliases — kept so any existing reference still resolves.
# Mapped onto the new palette; do NOT use these in new code.
COLOR_PRIMARY   = COLOR_ACCENT
COLOR_SECONDARY = COLOR_TEXT_MUTED
COLOR_SUCCESS   = COLOR_UP
COLOR_DANGER    = COLOR_DOWN
COLOR_WARNING   = COLOR_WARNING_NEW

# ==================== LOGGING ====================
# Logging Configuration
LOG_LEVEL = "INFO"  # Logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# ==================== TELEGRAM ALERTS ====================
# Credentials are secrets, never code: [telegram] bot_token / chat_id in the
# Streamlit secrets for the owner page, and repository secrets for the job.
ALERT_RSI_OVERBOUGHT = 70  # owner page RSI triggers
ALERT_RSI_OVERSOLD = 30

# ==================== APP METADATA ====================
# Application Information
APP_TITLE = "BTC Forecaster"
PAGE_ICON = "bitcoin-btc-logo.png"   # browser tab icon (2000 px; app.py shrinks it once)
APP_SUBTITLE = ("Probabilistic 15-minute, 1-hour and 4-hour forecasts with a public track record, "
                "long-term tools for spot holders, and market regime, liquidity, macro and risk "
                "context for Bitcoin, in one dashboard.")
AUTHOR_NAME = "Ahmad Nur Fauzan"
APP_URL = "https://btc-predict-lstm-057.streamlit.app/"
COPYRIGHT_START_YEAR = 2025
