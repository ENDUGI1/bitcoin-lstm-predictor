"""The timeframe registry: every lane has its own key, model file and record."""
import os
from datetime import timedelta

import pytest

import timeframes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_each_timeframe_has_its_own_record_and_model_file():
    tfs = timeframes.TIMEFRAMES
    for attr in ("key", "version", "artifact"):
        values = [getattr(tf, attr) for tf in tfs]
        assert len(set(values)) == len(values), attr
    assert all(os.path.exists(os.path.join(ROOT, tf.artifact)) for tf in tfs)


def test_the_15_minute_record_keeps_its_original_key():
    assert timeframes.DEFAULT.key == "15m"
    assert timeframes.DEFAULT.version == "gbm-q-v1"
    assert timeframes.DEFAULT.artifact == "models/forecaster_v1.joblib"


@pytest.mark.parametrize("key, candle, horizon", [
    ("15m", timedelta(minutes=15), "15 MIN"),
    ("1h", timedelta(hours=1), "1 HOUR"),
    ("4h", timedelta(hours=4), "4 HOURS"),
])
def test_candle_and_horizon_labels(key, candle, horizon):
    tf = timeframes.get(key)
    assert (tf.candle, tf.horizon) == (candle, horizon)


def test_unknown_timeframe_is_rejected():
    with pytest.raises(ValueError, match="unknown timeframe"):
        timeframes.get("1w")
