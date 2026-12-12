# ==================== CONFIGURATION FILE ====================
# Bitcoin 15-minute forecaster dashboard
# Author: Ahmad Nur Fauzan
# ============================================================

# ==================== FORECASTER ====================
# scripts/train_forecaster.py writes the artifact and its model card (.json).
# The version is also the track-record key: bump it whenever the features or
# training change, so a new model starts a fresh record instead of inheriting one.
FORECASTER_VERSION = "gbm-q-v1"
FORECASTER_PATH = "models/forecaster_v1.joblib"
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
DATA_PERIOD = "5d"  # Historical data period
DATA_INTERVAL = "15m"  # Candle interval
MAX_RETRIES = 3  # Number of retry attempts for data fetching
RETRY_DELAY_SECONDS = 1  # Delay between retries

# ==================== BINANCE API CONFIGURATION ====================
# Primary data source for real-time BTC data
# Note: Using data.binance.com instead of api.binance.com 
# because api.binance.com is blocked from US IPs (Streamlit Cloud)
DATA_SOURCE = "binance"  # Options: "binance", "yfinance"
BINANCE_BASE_URL = "https://data-api.binance.vision"  # Alternative endpoint that works from US
BINANCE_SYMBOL = "BTCUSDT"
BINANCE_INTERVAL = "15m"  # Match with DATA_INTERVAL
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
# Cache TTL (Time To Live) in seconds
CACHE_TTL_DATA = 60  # 1 minute for live data
CACHE_TTL_INDICATORS = 300  # 5 minutes for calculated indicators

# ==================== TRACK RECORD ====================
# Production stores forecasts in Supabase (``[supabase] url/key`` in Streamlit
# secrets). Without those secrets they go to this local file instead.
TRACK_RECORD_FALLBACK_PATH = "prediction_log.json"
TRACK_RECORD_WINDOW = 500   # most recent forecasts the statistics cover
TRACK_RECORD_TTL = 60       # seconds between verification passes per server
TRACK_RECORD_TABLE_ROWS = 12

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
# Telegram Bot Configuration
TELEGRAM_BOT_TOKEN = ""  # Set via sidebar (keep empty for security)
TELEGRAM_CHAT_ID = ""  # Set via sidebar (keep empty for security)

# Alert Thresholds
ALERT_RSI_OVERBOUGHT = 70  # RSI threshold for overbought alert
ALERT_RSI_OVERSOLD = 30  # RSI threshold for oversold alert
ALERT_MACD_CROSSOVER_ENABLED = True  # Enable MACD crossover detection

# Alert Cooldown (prevent spam)
ALERT_COOLDOWN_SECONDS = 300  # 5 minutes cooldown between same alert type

# ==================== APP METADATA ====================
# Application Information
APP_TITLE = "BTC 15-Minute Forecaster"
APP_SUBTITLE = ("Probabilistic 15-minute forecast with a public track record, plus market regime, "
                "liquidity, macro and risk tools for Bitcoin, in one dashboard.")
AUTHOR_NAME = "Ahmad Nur Fauzan"
REPO_URL = "https://github.com/ENDUGI1/bitcoin-lstm-predictor"
APP_URL = "https://btc-predict-lstm-057.streamlit.app/"
COPYRIGHT_START_YEAR = 2025
