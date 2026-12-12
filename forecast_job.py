"""The scheduled forecast job: log each timeframe's forecast, score past ones, notify.

GitHub Actions runs it every 15 minutes (``scripts/run_forecast_job.py``), so
the track records keep growing while nobody has the dashboard open, and the
owner gets Telegram alerts and a daily brief.

Every step is safe to repeat. The store keeps the first forecast per candle and
fills each outcome once, and an alert is sent only by the run that logged the
forecast, so overlapping or late runs never double up. A 1h or 4h forecast
stays the same for its whole candle, so most runs just find it already logged.

Missing a run only leaves a gap. Runs are skipped or delayed by the scheduler,
never by what the market did, so gaps can't flatter the record.

Each timeframe is a separate lane: one that fails (a data hiccup) is reported
without stopping the others. No Streamlit and no environment access here: the
runner wires the real sources in, and tests pass fakes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Sequence

import pandas as pd
import requests

import briefing
import macro
import track_record as tr

logger = logging.getLogger(__name__)

BRIEF_LOOKBACK = timedelta(hours=24)

Notifier = Callable[[str], "tuple[bool, str]"]
KlineFetcher = Callable[[], "tuple[pd.DataFrame, datetime]"]   # recent candles + when requested


@dataclass(frozen=True)
class Lane:
    """One timeframe: its model, its track-record key and where its candles come from."""

    key: str                              # "15m", "1h", "4h"
    model: object                         # forecaster.Forecaster
    version: str
    klines: KlineFetcher


@dataclass(frozen=True)
class Sources:
    """What every lane shares from the outside world."""

    closes: tr.CloseFetcher
    calendar: Callable[[], Sequence]      # macro.EconEvent list
    fomc: Callable[[], Sequence]          # macro.FomcMeeting list


@dataclass(frozen=True)
class LaneResult:
    key: str
    version: str
    forecast: object                      # forecaster.Forecast
    candles: pd.DataFrame = field(repr=False)
    logged: tr.LogResult
    alert: str | None = None              # None when no alert was due

    def summary(self) -> str:
        f = self.forecast
        parts = [f"{self.key} {f.target_time:%Y-%m-%d %H:%M} UTC", f"p_up {f.p_up:.3f}",
                 briefing.LEAN_TEXT[f.lean], self.logged.value]
        return " · ".join(parts + ([f"alert {self.alert}"] if self.alert else []))


@dataclass(frozen=True)
class JobReport:
    lanes: tuple[LaneResult, ...]
    failed: tuple[str, ...]               # "4h: HTTPError ..." for lanes that couldn't forecast
    verified: int | None                  # None when the scoring pass failed
    brief: str | None = None              # None when no brief was asked for

    @property
    def problems(self) -> list[str]:
        """Steps that went wrong but didn't stop the run."""
        issues = [f"lane {failure}" for failure in self.failed]
        issues += [] if self.verified is not None else ["scoring pass failed"]
        issues += [f"{lane.key} alert {lane.alert}" for lane in self.lanes
                   if lane.alert and lane.alert != "sent"]
        issues += [f"brief {self.brief}"] if self.brief and self.brief != "sent" else []
        return issues

    def summary(self) -> str:
        scored = "scoring failed" if self.verified is None else f"{self.verified} scored"
        lines = [lane.summary() for lane in self.lanes] + [f"failed: {f}" for f in self.failed]
        return "\n".join(lines + [scored] + ([f"brief {self.brief}"] if self.brief else []))


def to_prediction(forecast, model_version: str) -> tr.Prediction:
    return tr.Prediction(model_version=model_version, target_time=forecast.target_time,
                         base_price=forecast.base_price, predicted_close=forecast.median,
                         p_up=forecast.p_up, range_low=forecast.low, range_high=forecast.high)


def change_over_day(candles: pd.DataFrame, finished_until: datetime) -> float | None:
    """Return over the 24 hours to ``finished_until``, or None with too little history."""
    close = candles.loc[candles.index <= finished_until, "Close"]
    earlier = close[close.index <= finished_until - BRIEF_LOOKBACK]
    if close.empty or earlier.empty:
        return None
    return float(close.iloc[-1] / earlier.iloc[-1] - 1)


def _attempt(label: str, fetch: Callable):
    """The fetched value, or None if the source failed. For optional brief inputs only."""
    try:
        return fetch()
    except Exception as e:                          # one flaky source mustn't cancel the brief
        logger.warning("%s unavailable: %s", label, e)
        return None


def _deliver(notify: Notifier | None, text: str) -> str:
    if notify is None:
        return "skipped (Telegram not configured)"
    sent, status = notify(text)
    return "sent" if sent else f"failed ({status})"


def forecast_lane(lane: Lane, store: tr.PredictionStore) -> LaneResult:
    candles, as_of = lane.klines()
    forecast = lane.model.predict(candles, as_of)
    logged = tr.log_forecast(store, to_prediction(forecast, lane.version), as_of)
    return LaneResult(lane.key, lane.version, forecast, candles, logged)


def build_brief(store: tr.PredictionStore, sources: Sources, results: Sequence[LaneResult],
                window: int, now: datetime, app_url: str | None = None) -> briefing.DailyBrief:
    since = now - BRIEF_LOOKBACK
    rows = []
    for result in results:
        record = store.recent(result.version, window)
        threshold = result.forecast.lean_threshold
        rows.append(briefing.TimeframeBrief(
            forecast=result.forecast,
            last_day=tr.summarize([p for p in record if p.target_time > since], threshold),
            overall=tr.summarize(record, threshold)))
    events = _attempt("economic calendar", sources.calendar)
    meetings = _attempt("FOMC calendar", sources.fomc)
    shortest = results[0]                           # lanes run shortest candle first
    return briefing.DailyBrief(
        now=now, price=shortest.forecast.base_price,
        change_24h=change_over_day(shortest.candles, shortest.forecast.base_time),
        timeframes=rows,
        events=None if events is None else [
            e for e in macro.us_events(events, ("High",)) if now <= e.time < now + BRIEF_LOOKBACK],
        next_fomc=None if meetings is None else macro.next_meeting(meetings, now),
        app_url=app_url,
    )


def run(lanes: Sequence[Lane], store: tr.PredictionStore, sources: Sources, notify: Notifier | None,
        now: datetime, *, brief: bool = False, window: int = 500,
        app_url: str | None = None) -> JobReport:
    """One pass over every lane. Raises only if no lane could forecast."""
    results, failed = [], []
    for lane in lanes:
        try:
            results.append(forecast_lane(lane, store))
        except Exception as e:                      # isolate lanes; reported, and the run exits 1
            logger.error("%s lane failed: %s", lane.key, e)
            failed.append(f"{lane.key}: {type(e).__name__}: {e}")
    if not results:
        raise RuntimeError("no timeframe could be forecast: " + "; ".join(failed))

    try:
        verified = tr.verify_pending(store, sources.closes, now)
    except requests.RequestException as e:
        logger.warning("Scoring pass failed, the next run retries: %s", e)
        verified = None

    results = [
        LaneResult(r.key, r.version, r.forecast, r.candles, r.logged,
                   alert=_deliver(notify, briefing.forecast_alert(r.forecast, app_url)))
        if r.logged is tr.LogResult.LOGGED and r.forecast.lean else r
        for r in results
    ]

    brief_status = None
    if brief:
        daily = build_brief(store, sources, results, window, now, app_url)
        brief_status = _deliver(notify, briefing.daily_brief(daily))

    return JobReport(lanes=tuple(results), failed=tuple(failed), verified=verified, brief=brief_status)
