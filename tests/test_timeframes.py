"""The timeframe registry: every lane has its own key, model file and record."""
import os
from datetime import datetime, timedelta, timezone

import pytest

import timeframes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_each_timeframe_has_its_own_record_and_model_file():
    tfs = timeframes.TIMEFRAMES
    for attr in ("key", "version", "artifact"):
        values = [getattr(tf, attr) for tf in tfs]
        assert len(set(values)) == len(values), attr
    assert all(os.path.exists(os.path.join(ROOT, tf.artifact)) for tf in tfs)


def test_the_15_minute_lane_is_the_default():
    assert timeframes.DEFAULT.key == "15m"


def test_live_reads_the_registry_file_each_call(tmp_path):
    path = tmp_path / "registry.json"
    entry = lambda v: {k: {"version": f"gbm-q-v{v}-{k}", "artifact": f"m_{k}_v{v}.joblib"} for k in ("15m", "1h", "4h")}
    timeframes.save_registry(entry(1), str(path))
    before = timeframes.live(str(path))
    timeframes.save_registry(entry(2), str(path))

    assert timeframes.get("1h", before).version == "gbm-q-v1-1h"
    assert timeframes.get("1h", timeframes.live(str(path))).version == "gbm-q-v2-1h"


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


def test_the_slot_changes_exactly_when_a_candle_closes():
    hour = timeframes.get("1h")
    t = lambda hh, mm, ss=0: datetime(2026, 12, 12, hh, mm, ss, tzinfo=timezone.utc)
    assert hour.slot(t(13, 0)) == hour.slot(t(13, 59, 59))
    assert hour.slot(t(14, 0)) == hour.slot(t(13, 59, 59)) + 1


def test_slots_follow_utc_candle_opens_for_every_timeframe():
    for tf in timeframes.TIMEFRAMES:
        open_time = datetime(2026, 12, 12, 8, 0, tzinfo=timezone.utc)      # a 4h, 1h and 15m open
        assert tf.slot(open_time) != tf.slot(open_time - timedelta(seconds=1))
        assert tf.slot(open_time) == tf.slot(open_time + tf.candle - timedelta(seconds=1))
