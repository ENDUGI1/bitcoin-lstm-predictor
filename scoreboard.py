"""One row per timeframe: how its model did in testing and how its live record is going.

Pure assembly over a loaded model and its track record; no Streamlit, no
network. ``forecast_view.render_scoreboard`` draws it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import forecaster as fc
import track_record as tr
from timeframes import Timeframe


@dataclass(frozen=True)
class ScoreRow:
    timeframe: Timeframe
    tested: dict | None                  # pooled walk-forward scores (fc.summarize_folds)
    lean: dict | None                    # high-conviction calls in testing
    calibration_gap: float | None        # call-weighted |predicted − observed| in testing
    live: tr.TrackStats | None           # forecasts scored since the model went live


def score_row(tf: Timeframe, model: fc.Forecaster | None,
              record: Sequence[tr.Prediction]) -> ScoreRow:
    meta = model.meta if model else {}
    folds = meta.get("walk_forward") or []
    return ScoreRow(
        timeframe=tf,
        tested=fc.summarize_folds(folds) if folds else None,
        lean=meta.get("lean"),
        calibration_gap=fc.calibration_error(meta.get("reliability") or []),
        live=tr.summarize(record, model.lean_threshold if model else None),
    )
