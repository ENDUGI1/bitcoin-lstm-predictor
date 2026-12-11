"""Shared fixtures. Tests are offline: they exercise maths, never the network."""
import warnings

import numpy as np
import pandas as pd
import pytest

# st.cache_data warns about a missing ScriptRunContext outside `streamlit run`.
warnings.filterwarnings("ignore", message=".*ScriptRunContext.*")


def make_klines(close, spread: float = 0.5, start: str = "2026-01-01", freq: str = "1h",
                taker_share: float = 0.5, volume: float = 1_000_000.0) -> pd.DataFrame:
    """Candles shaped like market_intel.fetch_klines output."""
    close = np.asarray(close, dtype=float)
    idx = pd.date_range(start, periods=len(close), freq=freq, tz="UTC")
    qv = np.full(len(close), volume)
    return pd.DataFrame({
        "Open": close, "High": close + spread, "Low": close - spread, "Close": close,
        "Volume": qv / close, "QuoteVolume": qv,
        "TakerBuyBase": qv * taker_share / close, "TakerBuyQuote": qv * taker_share,
    }, index=idx)


@pytest.fixture
def klines():
    return make_klines
