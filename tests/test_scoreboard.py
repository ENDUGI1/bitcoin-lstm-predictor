"""Scoreboard rows: testing scores from the model card next to the live record."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

import scoreboard
import timeframes
from track_record import Prediction, Verdict

T0 = datetime(2026, 12, 12, tzinfo=timezone.utc)
FOLD = {"n": 100, "hit_rate": 0.53, "majority_rate": 0.51, "interval_coverage": 0.8,
        "interval_width_pct": 0.5, "mae_skill": 0.001}


def model(**meta):
    return SimpleNamespace(meta=meta, lean_threshold=0.05)


def scored(p_up: float, closed_up: bool, hours: int) -> Prediction:
    target = T0 + timedelta(hours=hours)
    return Prediction(model_version="v", target_time=target, base_price=100.0, predicted_close=100.0,
                      p_up=p_up, actual_close=101.0 if closed_up else 99.0, verified_at=target)


def test_row_joins_testing_scores_and_the_live_record():
    m = model(walk_forward=[FOLD, FOLD], lean={"hit_rate": 0.54, "hit_ci": [0.5, 0.58]},
              reliability=[{"p_mean": 0.45, "up_rate": 0.47, "n": 50}, {"p_mean": 0.55, "up_rate": 0.55, "n": 50}])
    record = [scored(0.6, True, 1), scored(0.6, False, 2), scored(0.4, False, 3)]

    row = scoreboard.score_row(timeframes.get("1h"), m, record)

    assert row.timeframe.key == "1h"
    assert row.tested["n"] == 200 and row.tested["hit_rate"] == pytest.approx(0.53)
    assert row.lean["hit_rate"] == 0.54
    assert row.calibration_gap == pytest.approx(0.01)
    assert 0 < row.chance_gap < 0.1                       # 50 calls a bin: a few points of pure noise
    assert (row.live.n, row.live.hits) == (3, 2) and row.live.lean_n == 3
    assert row.live.verdict is Verdict.UNPROVEN


def test_row_without_a_model_or_closes_is_empty_but_valid():
    row = scoreboard.score_row(timeframes.get("4h"), None, [])

    assert (row.tested, row.lean, row.calibration_gap, row.chance_gap, row.live) == (None,) * 5


def test_models_trained_before_calibration_existed_have_no_gap():
    row = scoreboard.score_row(timeframes.get("15m"), model(walk_forward=[FOLD]), [])

    assert row.calibration_gap is None and row.chance_gap is None and row.tested is not None
