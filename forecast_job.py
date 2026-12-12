"""The scheduled forecast job: log this candle's forecast, score past ones, notify.

GitHub Actions runs it every 15 minutes (``scripts/run_forecast_job.py``), so
the track record keeps growing while nobody has the dashboard open, and the
owner gets Telegram alerts and a daily brief.

Every step is safe to repeat. The store keeps the first forecast per candle and
fills each outcome once, and an alert is sent only by the run that logged the
forecast, so overlapping or late runs never double up.

Missing a run only leaves a gap. Runs are skipped or delayed by the scheduler,
never by what the market did, so gaps can't flatter the record.

No Streamlit and no environment access here: the runner wires the real
sources in, and tests pass fakes.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Sequence

import pandas as pd
import requests

import briefing
import macro
import track_record as tr

logger = logging.getLogger(__name__)

BRIEF_LOOKBACK = timedelta(hours=24)
DAY_CANDLES = 96

Notifier = Callable[[str], "tuple[bool, str]"]


@dataclass(frozen=True)
class Sources:
    """What the job reads from the outside world."""

    klines: Callable[[], "tuple[pd.DataFrame, datetime]"]   # recent candles + when requested
    closes: tr.CloseFetcher
    calendar: Callable[[], Sequence]                        # macro.EconEvent list
    fomc: Callable[[], Sequence]                            # macro.FomcMeeting list


@dataclass(frozen=True)
class JobReport:
    target_time: datetime
    p_up: float
    lean: str | None
    logged: tr.LogResult
    verified: int | None                  # None when the scoring pass failed
    alert: str | None = None              # None when no alert was due
    brief: str | None = None              # None when no brief was asked for

    @property
    def problems(self) -> list[str]:
        """Steps that went wrong but didn't stop the run."""
        issues = [] if self.verified is not None else ["scoring pass failed"]
        issues += [f"{name} {status}" for name, status in (("alert", self.alert), ("brief", self.brief))
                   if status and status != "sent"]
        return issues

    def summary(self) -> str:
        verified = "scoring failed" if self.verified is None else f"{self.verified} scored"
        parts = [f"{self.target_time:%Y-%m-%d %H:%M} UTC close", f"p_up {self.p_up:.3f}",
                 briefing.LEAN_TEXT[self.lean], self.logged.value, verified]
        parts += [f"{name} {status}" for name, status in (("alert", self.alert), ("brief", self.brief))
                  if status]
        return " · ".join(parts)


def to_prediction(forecast, model_version: str) -> tr.Prediction:
    return tr.Prediction(model_version=model_version, target_time=forecast.target_time,
                         base_price=forecast.base_price, predicted_close=forecast.median,
                         p_up=forecast.p_up, range_low=forecast.low, range_high=forecast.high)


def change_over_day(candles: pd.DataFrame, finished_until: datetime) -> float | None:
    """Return over the last 24 hours of finished candles, or None with too little history."""
    close = candles.loc[candles.index <= finished_until, "Close"]
    if len(close) <= DAY_CANDLES:
        return None
    return float(close.iloc[-1] / close.iloc[-1 - DAY_CANDLES] - 1)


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


def build_brief(store: tr.PredictionStore, sources: Sources, forecast, candles: pd.DataFrame,
                model_version: str, window: int, now: datetime,
                app_url: str | None = None) -> briefing.DailyBrief:
    record = store.recent(model_version, window)
    threshold = forecast.lean_threshold
    since = now - BRIEF_LOOKBACK
    events = _attempt("economic calendar", sources.calendar)
    meetings = _attempt("FOMC calendar", sources.fomc)
    return briefing.DailyBrief(
        now=now, forecast=forecast,
        change_24h=change_over_day(candles, forecast.base_time),
        last_day=tr.summarize([p for p in record if p.target_time > since], threshold),
        overall=tr.summarize(record, threshold),
        events=None if events is None else [
            e for e in macro.us_events(events, ("High",)) if now <= e.time < now + BRIEF_LOOKBACK],
        next_fomc=None if meetings is None else macro.next_meeting(meetings, now),
        app_url=app_url,
    )


def run(model, store: tr.PredictionStore, sources: Sources, notify: Notifier | None,
        model_version: str, *, brief: bool = False, window: int = 500,
        app_url: str | None = None) -> JobReport:
    """One pass. Raises only if no forecast could be made or logged."""
    candles, as_of = sources.klines()
    forecast = model.predict(candles, as_of)
    logged = tr.log_forecast(store, to_prediction(forecast, model_version), as_of)

    try:
        verified = tr.verify_pending(store, sources.closes, as_of)
    except requests.RequestException as e:
        logger.warning("Scoring pass failed, the next run retries: %s", e)
        verified = None

    alert = None
    if logged is tr.LogResult.LOGGED and forecast.lean:
        alert = _deliver(notify, briefing.forecast_alert(forecast, app_url))

    brief_status = None
    if brief:
        daily = build_brief(store, sources, forecast, candles, model_version, window, as_of, app_url)
        brief_status = _deliver(notify, briefing.daily_brief(daily))

    return JobReport(target_time=forecast.target_time, p_up=forecast.p_up, lean=forecast.lean,
                     logged=logged, verified=verified, alert=alert, brief=brief_status)
