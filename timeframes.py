"""The forecasting horizons: one model, artifact and track record per candle size.

Every timeframe runs the same recipe (``forecaster``) on its own Binance
candles. Each keeps its own track-record key, so their records never mix.
The 15-minute entry keeps the original key and artifact path, so its history
carries on.

How each is trained:

* ``train_start``: longer candles need more calendar time for a usable sample.
* ``fold_days``: each walk-forward test window, sized to hold several hundred
  calls.
* ``min_samples_leaf``: chosen per timeframe on the two older walk-forward
  folds; the newest fold was only used as a final check.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta


@dataclass(frozen=True)
class Timeframe:
    key: str                         # Binance interval and the label in the UI, e.g. "1h"
    name: str                        # "1-hour"
    minutes: int
    version: str                     # track-record key
    artifact: str                    # model file, relative to the repo root
    train_start: str                 # first training candle (UTC date)
    fold_days: int                   # length of each walk-forward test window
    min_samples_leaf: int

    @property
    def candle(self) -> timedelta:
        return timedelta(minutes=self.minutes)

    @property
    def horizon(self) -> str:
        """Short horizon label: "15 MIN", "1 HOUR", "4 HOURS"."""
        if self.minutes < 60:
            return f"{self.minutes} MIN"
        hours = self.minutes // 60
        return f"{hours} HOUR{'S' if hours > 1 else ''}"


TIMEFRAMES: tuple[Timeframe, ...] = (
    Timeframe("15m", "15-minute", 15, "gbm-q-v1", "models/forecaster_v1.joblib",
              train_start="2024-06-01", fold_days=30, min_samples_leaf=1500),
    Timeframe("1h", "1-hour", 60, "gbm-q-v1-1h", "models/forecaster_1h_v1.joblib",
              train_start="2020-01-01", fold_days=90, min_samples_leaf=300),
    Timeframe("4h", "4-hour", 240, "gbm-q-v1-4h", "models/forecaster_4h_v1.joblib",
              train_start="2018-01-01", fold_days=180, min_samples_leaf=100),
)
DEFAULT = TIMEFRAMES[0]
_BY_KEY = {tf.key: tf for tf in TIMEFRAMES}


def get(key: str) -> Timeframe:
    try:
        return _BY_KEY[key]
    except KeyError:
        raise ValueError(f"unknown timeframe {key!r}; expected one of {sorted(_BY_KEY)}") from None
