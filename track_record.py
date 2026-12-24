"""The forecaster's track record: where forecasts are stored, how they are verified,
and what the record honestly says about the model.

A forecast targets one close: the close of the candle (15m, 1h or 4h) that was
still forming when the forecast was made. It is verified against that candle's real
close once the candle has finished, never against whatever the price happens
to be when somebody next opens the page.

Storage sits behind the small ``PredictionStore`` protocol:

* ``SupabaseStore`` is used in production, where the filesystem is wiped on
  every restart. The table's row-level security only lets this app insert new
  forecasts and fill in each outcome once. It can never delete or rewrite one.
* ``JsonFileStore`` is used for local development when no database is
  configured.

No Streamlit in this module. The app picks a store with ``make_store`` and
renders whatever ``summarize`` and ``cumulative`` return.
"""
from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Callable, Iterable, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

CANDLE = timedelta(minutes=15)
HTTP_TIMEOUT = 8
BINANCE_KLINE_LIMIT = 1000
# The base rate comes from the same closes it is compared with, and on a handful
# of them it is inflated by construction: after one close, the side that happened
# is 100% of the sample. Below this many closes no verdict is given either way.
MIN_CLOSES_FOR_VERDICT = 30


def to_utc(ts) -> datetime:
    """Timezone-aware UTC datetime. Naive inputs are taken to already be UTC."""
    ts = pd.Timestamp(ts)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.to_pydatetime()


# ==============================================================================
# MODEL
# ==============================================================================

@dataclass(frozen=True)
class Prediction:
    """One forecast of one candle close, plus its outcome once known."""

    model_version: str
    target_time: datetime            # UTC time of the close being forecast
    base_price: float                # price when the forecast was made
    predicted_close: float
    confidence: float | None = None
    data_source: str = "binance"
    created_at: datetime | None = None
    actual_close: float | None = None
    verified_at: datetime | None = None
    p_up: float | None = None        # probabilistic models: chance the close ends above base
    range_low: float | None = None   # ... and the 80% range they expect it to land in
    range_high: float | None = None

    @property
    def is_verified(self) -> bool:
        return self.actual_close is not None

    @property
    def predicted_up(self) -> bool:
        """The call: p_up > 50% when the model gives one, else the point forecast's side."""
        if self.p_up is not None:
            return self.p_up > 0.5
        return self.predicted_close > self.base_price

    @property
    def in_range(self) -> bool | None:
        if self.actual_close is None or self.range_low is None or self.range_high is None:
            return None
        return self.range_low <= self.actual_close <= self.range_high

    def is_lean(self, threshold: float) -> bool:
        """A high-conviction call: p_up at least ``threshold`` away from 50%."""
        return self.p_up is not None and abs(self.p_up - 0.5) >= threshold

    @property
    def actual_up(self) -> bool | None:
        """A close equal to the base price counts as "not up"."""
        return None if self.actual_close is None else self.actual_close > self.base_price

    @property
    def direction_correct(self) -> bool | None:
        return None if self.actual_close is None else self.predicted_up == self.actual_up

    @property
    def error(self) -> float | None:
        """Signed miss: positive means the forecast was too high."""
        return None if self.actual_close is None else self.predicted_close - self.actual_close

    @property
    def naive_error(self) -> float | None:
        """Miss of the "no change" baseline, which forecasts the base price."""
        return None if self.actual_close is None else self.base_price - self.actual_close

    # --- serialisation shared by both stores ---

    def to_record(self) -> dict:
        rec = asdict(self)
        for key in ("target_time", "created_at", "verified_at"):
            if rec[key] is not None:
                rec[key] = to_utc(rec[key]).isoformat()
        return rec

    @classmethod
    def from_record(cls, rec: Mapping) -> "Prediction":
        def _time(key):
            return to_utc(rec[key]) if rec.get(key) else None

        def _num(key):
            return None if rec.get(key) is None else float(rec[key])

        return cls(
            model_version=rec["model_version"], target_time=_time("target_time"),
            base_price=float(rec["base_price"]), predicted_close=float(rec["predicted_close"]),
            confidence=_num("confidence"), data_source=rec.get("data_source") or "binance",
            created_at=_time("created_at"), actual_close=_num("actual_close"),
            verified_at=_time("verified_at"), p_up=_num("p_up"),
            range_low=_num("range_low"), range_high=_num("range_high"),
        )


# ==============================================================================
# STORAGE
# ==============================================================================

class PredictionStore(Protocol):
    label: str

    def add(self, prediction: Prediction) -> bool:
        """Log a forecast. False when that target already has one (the first counts)."""

    def pending(self, now: datetime) -> list[Prediction]:
        """Unverified forecasts whose target close is in the past, oldest first."""

    def record_outcome(self, prediction: Prediction, actual_close: float, verified_at: datetime) -> None:
        """Fill in a forecast's outcome. A no-op if it was already verified."""

    def recent(self, model_version: str, limit: int) -> list[Prediction]:
        """Latest forecasts for one model, newest first."""


class JsonFileStore:
    """Single-file store for local development. Writes are atomic."""

    label = "local file"

    def __init__(self, path: str):
        self.path = path

    def _load(self) -> list[Prediction]:
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        return [Prediction.from_record(r) for r in data.get("predictions", [])]

    def _save(self, predictions: list[Prediction]) -> None:
        payload = {"version": 2, "predictions": [p.to_record() for p in predictions]}
        folder = os.path.dirname(os.path.abspath(self.path))
        fd, tmp = tempfile.mkstemp(dir=folder, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=1)
            os.replace(tmp, self.path)            # never leaves a half-written file
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    @staticmethod
    def _key(p: Prediction):
        return p.model_version, to_utc(p.target_time)

    def add(self, prediction: Prediction) -> bool:
        rows = self._load()
        if any(self._key(r) == self._key(prediction) for r in rows):
            return False
        stamped = replace(prediction, created_at=prediction.created_at or datetime.now(timezone.utc))
        self._save(rows + [stamped])
        return True

    def pending(self, now: datetime) -> list[Prediction]:
        due = [p for p in self._load() if not p.is_verified and p.target_time <= now]
        return sorted(due, key=lambda p: p.target_time)

    def record_outcome(self, prediction: Prediction, actual_close: float, verified_at: datetime) -> None:
        rows = self._load()
        key = self._key(prediction)
        updated = [replace(r, actual_close=float(actual_close), verified_at=verified_at)
                   if self._key(r) == key and not r.is_verified else r for r in rows]
        self._save(updated)

    def recent(self, model_version: str, limit: int) -> list[Prediction]:
        rows = [p for p in self._load() if p.model_version == model_version]
        return sorted(rows, key=lambda p: p.target_time, reverse=True)[:limit]


class SupabaseStore:
    """Talks to the ``predictions`` table through Supabase's REST API (PostgREST)."""

    label = "Supabase"
    TABLE = "predictions"
    # Reads fetch only what scoring and the views use. Every byte returned counts
    # against the free plan's 5 GB monthly egress, and these reads repeat all day.
    COLUMNS = "model_version,target_time,base_price,predicted_close,actual_close,p_up,range_low,range_high"

    def __init__(self, url: str, key: str, session: requests.Session | None = None):
        self.endpoint = f"{url.rstrip('/')}/rest/v1/{self.TABLE}"
        self.session = session or requests.Session()
        self.headers = {"apikey": key, "Content-Type": "application/json"}
        if key.startswith("eyJ"):                 # legacy JWT keys also go in Authorization
            self.headers["Authorization"] = f"Bearer {key}"

    def _call(self, method: str, params=None, body=None, prefer: str | None = None):
        headers = {**self.headers, **({"Prefer": prefer} if prefer else {})}
        r = self.session.request(method, self.endpoint, params=params, json=body,
                                 headers=headers, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        return r.json() if r.content else None

    def add(self, prediction: Prediction) -> bool:
        body = prediction.to_record()
        for server_side in ("created_at", "actual_close", "verified_at"):
            body.pop(server_side)
        rows = self._call("POST", params={"on_conflict": "model_version,target_time"}, body=body,
                          prefer="resolution=ignore-duplicates,return=representation")
        return bool(rows)                         # [] means the target was already taken

    def pending(self, now: datetime) -> list[Prediction]:
        rows = self._call("GET", params={
            "select": self.COLUMNS,
            "actual_close": "is.null", "target_time": f"lte.{to_utc(now).isoformat()}",
            "order": "target_time.asc", "limit": "500",
        })
        return [Prediction.from_record(r) for r in rows]

    def record_outcome(self, prediction: Prediction, actual_close: float, verified_at: datetime) -> None:
        self._call("PATCH", params={
            "model_version": f"eq.{prediction.model_version}",
            "target_time": f"eq.{to_utc(prediction.target_time).isoformat()}",
            "actual_close": "is.null",
        }, body={"actual_close": float(actual_close), "verified_at": to_utc(verified_at).isoformat()},
            prefer="return=minimal")

    PAGE = 1000                                   # Supabase returns at most this many rows a request

    def recent(self, model_version: str, limit: int) -> list[Prediction]:
        """Newest first, paged so that limits above the server's row cap are honoured."""
        rows: list[dict] = []
        while len(rows) < limit:
            size = min(self.PAGE, limit - len(rows))
            page = self._call("GET", params={
                "select": self.COLUMNS,
                "model_version": f"eq.{model_version}", "order": "target_time.desc",
                "limit": str(size), "offset": str(len(rows)),
            })
            rows += page
            if len(page) < size:
                break
        return [Prediction.from_record(r) for r in rows]


def make_store(secrets: Mapping, fallback_path: str) -> PredictionStore:
    """Supabase when ``[supabase] url`` and ``key`` are configured, else a local file."""
    cfg = (secrets or {}).get("supabase") or {}
    if cfg.get("url") and cfg.get("key"):
        return SupabaseStore(cfg["url"], cfg["key"])
    logger.info("No [supabase] secrets configured; logging forecasts to %s", fallback_path)
    return JsonFileStore(fallback_path)


# ==============================================================================
# LOGGING
# ==============================================================================

class LogResult(Enum):
    LOGGED = "logged"
    DUPLICATE = "duplicate"          # that target already has a forecast; the first counts
    TOO_LATE = "too_late"            # the target close has passed, so it is no forecast


def log_forecast(store: PredictionStore, prediction: Prediction,
                 now: datetime | None = None) -> LogResult:
    """Add a forecast to the record if its target close is still in the future."""
    now = to_utc(now or datetime.now(timezone.utc))
    if to_utc(prediction.target_time) <= now:
        return LogResult.TOO_LATE
    return LogResult.LOGGED if store.add(prediction) else LogResult.DUPLICATE


# ==============================================================================
# VERIFICATION
# ==============================================================================

CloseFetcher = Callable[[Sequence[datetime]], "dict[datetime, float]"]


def binance_closes(targets: Sequence[datetime], base_url: str, symbol: str = "BTCUSDT",
                   now: datetime | None = None, session=None) -> dict[datetime, float]:
    """Real close for each target time, read from the 15-minute candle ending there.

    That is also the close of a 1h or 4h candle ending at the same time (same
    last trade), so one lookup scores every timeframe.

    Only finished candles count. A candle still forming has a moving "close",
    so its target stays pending until the next check. One request covers up
    to 1,000 candles (about ten days) of targets.
    """
    http = session or requests
    now_ms = int(to_utc(now or datetime.now(timezone.utc)).timestamp() * 1000)
    opens = sorted({int((to_utc(t) - CANDLE).timestamp() * 1000) for t in targets})
    closes: dict[datetime, float] = {}
    i = 0
    while i < len(opens):
        r = http.get(f"{base_url}/api/v3/klines", timeout=HTTP_TIMEOUT, params={
            "symbol": symbol, "interval": "15m", "startTime": opens[i], "limit": BINANCE_KLINE_LIMIT,
        })
        r.raise_for_status()
        rows = r.json()
        if not rows:
            break                                 # nothing published from here on yet
        finished = {int(k[0]): float(k[4]) for k in rows if int(k[6]) < now_ms}
        last_open = int(rows[-1][0])
        while i < len(opens) and opens[i] <= last_open:
            if opens[i] in finished:
                open_time = datetime.fromtimestamp(opens[i] / 1000, tz=timezone.utc)
                closes[open_time + CANDLE] = finished[opens[i]]
            i += 1
    return closes


def verify_pending(store: PredictionStore, fetch_closes: CloseFetcher,
                   now: datetime | None = None) -> int:
    """Fill in every due forecast whose real close is available. Returns how many."""
    now = to_utc(now or datetime.now(timezone.utc))
    due = store.pending(now)
    if not due:
        return 0
    closes = fetch_closes([p.target_time for p in due])
    verified = 0
    for p in due:
        close = closes.get(to_utc(p.target_time))
        if close is not None:
            store.record_outcome(p, close, now)
            verified += 1
    if verified:
        logger.info("Verified %d forecast(s) against real closes", verified)
    return verified


def load_record(store: PredictionStore, model_version: str, limit: int,
                fetch_closes: CloseFetcher, now: datetime | None = None) -> list[Prediction]:
    """Latest forecasts for one model, newest first, scoring any that have come due.

    One read when nothing is due, so an unreachable store fails after a single
    request. A failed scoring pass (network) only leaves forecasts pending until
    the next pass. Store read errors propagate.
    """
    now = to_utc(now or datetime.now(timezone.utc))
    record = store.recent(model_version, limit)
    if not any(not p.is_verified and p.target_time <= now for p in record):
        return record
    try:
        scored = verify_pending(store, fetch_closes, now)
    except requests.RequestException as e:
        logger.warning("Scoring pass failed, will retry: %s", e)
        return record
    return store.recent(model_version, limit) if scored else record


# ==============================================================================
# STATISTICS
# ==============================================================================

def wilson_interval(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a hit rate. Well behaved for small n, unlike p ± 2σ."""
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


class Verdict(Enum):
    """Whether the hit rate is distinguishable, at 95% confidence, from always
    calling the side that happened more often in the same sample."""
    EDGE = "beats the base rate"
    UNPROVEN = "not yet distinguishable from the base rate"
    BELOW_BASE = "below the base rate"


@dataclass(frozen=True)
class TrackStats:
    n: int                                   # verified forecasts
    hits: int                                # right direction
    hit_rate: float
    hit_rate_ci: tuple[float, float]
    majority_rate: float                     # hit rate of always calling the more frequent side
    mae: float
    rmse: float
    naive_mae: float                         # "price stays where it is" baseline
    bias: float                              # mean(predicted − actual)
    range_n: int = 0                         # verified forecasts that came with a range
    range_hits: int = 0                      # ... whose close landed inside it
    lean_n: int = 0                          # verified high-conviction calls
    lean_hits: int = 0

    @property
    def skill(self) -> float:
        """Share of the naive baseline's error the model removes (> 0 means it adds value)."""
        return 1.0 - self.mae / self.naive_mae if self.naive_mae > 0 else 0.0

    @property
    def coverage(self) -> float | None:
        return self.range_hits / self.range_n if self.range_n else None

    @property
    def lean_hit_rate(self) -> float | None:
        return self.lean_hits / self.lean_n if self.lean_n else None

    @property
    def verdict(self) -> Verdict:
        if self.n < MIN_CLOSES_FOR_VERDICT:
            return Verdict.UNPROVEN
        lo, hi = self.hit_rate_ci
        if lo > self.majority_rate:
            return Verdict.EDGE
        if hi < self.majority_rate:
            return Verdict.BELOW_BASE
        return Verdict.UNPROVEN


@dataclass(frozen=True)
class ArchivedModel:
    """A model a retrain replaced, and the record it left behind."""
    version: str
    first: datetime | None                   # first close it was scored on
    last: datetime | None                    # last close it was scored on
    stats: TrackStats | None                 # None when none of its forecasts was scored


def archived(version: str, record: Iterable[Prediction]) -> ArchivedModel:
    done = _verified(record)
    return ArchivedModel(version, done[0].target_time if done else None,
                         done[-1].target_time if done else None, summarize(done))


def _verified(predictions: Iterable[Prediction]) -> list[Prediction]:
    return sorted((p for p in predictions if p.is_verified), key=lambda p: p.target_time)


def summarize(predictions: Iterable[Prediction],
              lean_threshold: float | None = None) -> TrackStats | None:
    done = _verified(predictions)
    if not done:
        return None
    err = np.array([p.error for p in done])
    naive = np.array([p.naive_error for p in done])
    hits = sum(bool(p.direction_correct) for p in done)
    up_share = sum(bool(p.actual_up) for p in done) / len(done)
    ranged = [p.in_range for p in done if p.in_range is not None]
    leans = [p for p in done if lean_threshold is not None and p.is_lean(lean_threshold)]
    return TrackStats(
        n=len(done), hits=hits, hit_rate=hits / len(done),
        hit_rate_ci=wilson_interval(hits, len(done)),
        majority_rate=max(up_share, 1 - up_share),
        mae=float(np.abs(err).mean()), rmse=float(np.sqrt((err ** 2).mean())),
        naive_mae=float(np.abs(naive).mean()), bias=float(err.mean()),
        range_n=len(ranged), range_hits=sum(ranged),
        lean_n=len(leans), lean_hits=sum(bool(p.direction_correct) for p in leans),
    )


def cumulative(predictions: Iterable[Prediction]) -> pd.DataFrame:
    """Running statistics in target-time order, one row per verified forecast."""
    done = _verified(predictions)
    cols = ["n", "hit_rate", "ci_low", "ci_high", "base_rate", "mae", "naive_mae", "coverage"]
    if not done:
        return pd.DataFrame(columns=cols)
    n = np.arange(1, len(done) + 1)
    hits = np.cumsum([bool(p.direction_correct) for p in done])
    ci = [wilson_interval(int(h), int(k)) for h, k in zip(hits, n)]
    up_share = np.cumsum([bool(p.actual_up) for p in done]) / n
    ranged = np.cumsum([p.in_range is not None for p in done])
    inside = np.cumsum([bool(p.in_range) for p in done])
    return pd.DataFrame({
        "n": n,
        "hit_rate": hits / n,
        "ci_low": [c[0] for c in ci],
        "ci_high": [c[1] for c in ci],
        "base_rate": np.maximum(up_share, 1 - up_share),
        "mae": np.cumsum([abs(p.error) for p in done]) / n,
        "naive_mae": np.cumsum([abs(p.naive_error) for p in done]) / n,
        "coverage": np.where(ranged > 0, inside / np.maximum(ranged, 1), np.nan),
    }, index=pd.DatetimeIndex([p.target_time for p in done], name="target_time"))
