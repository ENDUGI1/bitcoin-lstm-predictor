"""The forecasting horizons: one model, artifact and track record per candle size.

Every timeframe runs the same recipe (``forecaster``) on its own Binance
candles. Each keeps its own track-record key, so their records never mix.

Which model is live, its version (the track-record key) and its file, is data,
not code: ``models/registry.json``. A release (``scripts/train_forecaster.py
--release``) bumps the version, writes the new file and updates the registry,
so a retrained model starts a fresh record instead of inheriting the old one's.
The versions it replaced stay listed under ``retired``, newest first, so their
records remain public.

How each is trained:

* ``train_start``: longer candles need more calendar time for a usable sample.
* ``fold_days``: each walk-forward test window, sized to hold several hundred
  calls.
* ``min_samples_leaf``: chosen per timeframe on the two older walk-forward
  folds; the newest fold was only used as a final check.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Mapping, Sequence

REGISTRY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "registry.json")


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
    retired: tuple[str, ...] = ()    # versions this timeframe ran before, newest first

    @property
    def candle(self) -> timedelta:
        return timedelta(minutes=self.minutes)

    def slot(self, now: datetime) -> int:
        """Index of the candle forming at ``now`` (aware); it changes the moment a candle closes."""
        return int(now.timestamp() // (self.minutes * 60))

    @property
    def horizon(self) -> str:
        """Short horizon label: "15 MIN", "1 HOUR", "4 HOURS"."""
        if self.minutes < 60:
            return f"{self.minutes} MIN"
        hours = self.minutes // 60
        return f"{hours} HOUR{'S' if hours > 1 else ''}"


# How each timeframe is trained. Version and artifact come from the registry.
_SPECS: tuple[Timeframe, ...] = (
    Timeframe("15m", "15-minute", 15, "", "", train_start="2024-06-01", fold_days=30, min_samples_leaf=1500),
    Timeframe("1h", "1-hour", 60, "", "", train_start="2020-01-01", fold_days=90, min_samples_leaf=300),
    Timeframe("4h", "4-hour", 240, "", "", train_start="2018-01-01", fold_days=180, min_samples_leaf=100),
)


def load_registry(path: str = REGISTRY_PATH) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_registry(registry: Mapping[str, Mapping], path: str = REGISTRY_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("{\n" + ",\n".join(f'  "{k}": {json.dumps(dict(v))}' for k, v in registry.items()) + "\n}\n")


def build(registry: Mapping[str, Mapping]) -> tuple[Timeframe, ...]:
    """The timeframes with each one's live version and artifact filled in."""
    missing = [s.key for s in _SPECS if s.key not in registry]
    if missing:
        raise ValueError(f"model registry has no entry for {missing}")
    return tuple(replace(s, version=registry[s.key]["version"], artifact=registry[s.key]["artifact"],
                         retired=tuple(registry[s.key].get("retired", ())))
                 for s in _SPECS)


def _bump(text: str, pattern: str) -> str:
    match = re.search(pattern, text)
    if not match:
        raise ValueError(f"no version number in {text!r}")
    start, end = match.span(1)
    return f"{text[:start]}{int(match.group(1)) + 1}{text[end:]}"


def release_entry(tf: Timeframe, version: str, artifact: str) -> dict:
    """The registry entry that makes a new model live and keeps the old one's record listed."""
    return {"version": version, "artifact": artifact, "retired": [tf.version, *tf.retired]}


def next_release(tf: Timeframe) -> tuple[str, str]:
    """(version, artifact) for the next model of a timeframe: gbm-q-v1-1h → gbm-q-v2-1h."""
    return _bump(tf.version, r"-v(\d+)"), _bump(tf.artifact, r"_v(\d+)\.joblib$")


def live(path: str = REGISTRY_PATH) -> tuple[Timeframe, ...]:
    """The timeframes as the registry reads right now.

    A long-running process (the Streamlit app) calls this every run, so a
    merged release takes effect without a restart; ``TIMEFRAMES`` is fixed at
    import and suits one-shot scripts.
    """
    return build(load_registry(path))


TIMEFRAMES: tuple[Timeframe, ...] = live()
DEFAULT = TIMEFRAMES[0]


def get(key: str, among: Sequence[Timeframe] | None = None) -> Timeframe:
    """The timeframe with this key, from ``among`` (defaults to ``TIMEFRAMES``)."""
    pool = TIMEFRAMES if among is None else among
    for tf in pool:
        if tf.key == key:
            return tf
    raise ValueError(f"unknown timeframe {key!r}; expected one of {sorted(t.key for t in pool)}")
