"""Owner console logic: who gets in, whether the scheduled job keeps up, indicator alerts.

No Streamlit and no network: ``owner_view`` renders it. The page is not linked
from the public dashboard and stays locked until a password is configured.
"""
from __future__ import annotations

import hmac
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Collection, Mapping, Sequence

import config
from track_record import Prediction, to_utc

LATE_AFTER = timedelta(minutes=30)       # GitHub's own schedule often starts runs 5 to 20 minutes late
STOPPED_AFTER = timedelta(hours=2)
DAY = timedelta(days=1)


# ==============================================================================
# ACCESS
# ==============================================================================

@dataclass(frozen=True)
class OwnerSecrets:
    """The ``[owner]`` and ``[telegram]`` secrets. Empty strings mean not configured."""

    password: str = ""
    bot_token: str = ""
    chat_id: str = ""

    @classmethod
    def from_sections(cls, owner: Mapping, telegram: Mapping) -> "OwnerSecrets":
        return cls(str(owner.get("password", "")), str(telegram.get("bot_token", "")),
                   str(telegram.get("chat_id", "")))

    @property
    def locked(self) -> bool:
        """No password configured, so nobody gets in."""
        return not self.password

    @property
    def telegram_ready(self) -> bool:
        return bool(self.bot_token and self.chat_id)


def password_matches(given: str, expected: str) -> bool:
    """Constant-time comparison; an unset password never matches."""
    return bool(expected) and hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


# ==============================================================================
# SCHEDULED JOB HEALTH
# ==============================================================================

class JobState(Enum):
    ON_SCHEDULE = "On schedule"
    LATE = "Late"
    STOPPED = "Stopped"
    NO_DATA = "No forecasts yet"


@dataclass(frozen=True)
class LaneHealth:
    key: str
    version: str
    state: JobState
    latest_target: datetime | None
    pending: int                          # logged, not scored yet (normally the forming candle)
    scored_day: int                       # closes scored in the last 24 hours
    hits_day: int
    logged_day: int = 0                   # closes in the last 24 hours that got a forecast
    closes_day: int = 0                   # closes in the last 24 hours

    @property
    def hit_rate_day(self) -> float | None:
        return self.hits_day / self.scored_day if self.scored_day else None

    @property
    def coverage_day(self) -> float | None:
        """Share of the last day's closes that got a forecast; gaps mean runs were missed."""
        return self.logged_day / self.closes_day if self.closes_day else None


def lane_health(key: str, version: str, record: Sequence[Prediction], now: datetime,
                candle: timedelta) -> LaneHealth:
    """How one timeframe's forecasts are keeping up.

    Every run logs the close of the candle forming at the time, which is still
    ahead. While the job runs, the newest target is in the future or only just
    past; once it stops, the newest target falls further and further behind.
    Coverage counts the gaps that the newest target alone can't show.
    """
    closes_day = DAY // candle
    if not record:
        return LaneHealth(key, version, JobState.NO_DATA, None, 0, 0, 0, 0, closes_day)
    now = to_utc(now)
    latest = max(p.target_time for p in record)
    lag = now - latest
    state = (JobState.ON_SCHEDULE if lag <= LATE_AFTER
             else JobState.LATE if lag <= STOPPED_AFTER else JobState.STOPPED)
    past_day = [p for p in record if timedelta(0) <= now - p.target_time < DAY]
    scored = [p for p in past_day if p.is_verified]
    return LaneHealth(key, version, state, latest,
                      pending=sum(not p.is_verified for p in record),
                      scored_day=len(scored), hits_day=sum(bool(p.direction_correct) for p in scored),
                      logged_day=len({p.target_time for p in past_day}), closes_day=closes_day)


# ==============================================================================
# INDICATOR ALERTS
# ==============================================================================

class Trigger(Enum):
    RSI_OVERBOUGHT = f"RSI above {config.ALERT_RSI_OVERBOUGHT}"
    RSI_OVERSOLD = f"RSI below {config.ALERT_RSI_OVERSOLD}"
    MACD_CROSS = "MACD crossed its signal line"


@dataclass(frozen=True)
class IndicatorReading:
    candle_time: datetime                 # the candle the reading belongs to
    price: float
    rsi: float
    macd: float
    signal: float
    previous_hist: float                  # MACD minus signal one candle earlier

    @property
    def hist(self) -> float:
        return self.macd - self.signal


def reading_from_indicators(df, price: float) -> IndicatorReading:
    """The latest reading from a frame with the dashboard's RSI_14 / MACD columns."""
    last, prev = df.iloc[-1], df.iloc[-2]
    return IndicatorReading(
        candle_time=to_utc(df.index[-1]), price=float(price), rsi=float(last["RSI_14"]),
        macd=float(last["MACD_12_26_9"]), signal=float(last["MACDs_12_26_9"]),
        previous_hist=float(prev["MACD_12_26_9"] - prev["MACDs_12_26_9"]),
    )


def fired(reading: IndicatorReading, enabled: Collection[Trigger],
          overbought: float = config.ALERT_RSI_OVERBOUGHT,
          oversold: float = config.ALERT_RSI_OVERSOLD) -> list[Trigger]:
    """The enabled triggers whose condition holds now. A MACD cross is a change of side."""
    holds = {
        Trigger.RSI_OVERBOUGHT: reading.rsi > overbought,
        Trigger.RSI_OVERSOLD: reading.rsi < oversold,
        Trigger.MACD_CROSS: (reading.hist > 0) != (reading.previous_hist > 0),
    }
    return [t for t in Trigger if t in enabled and holds[t]]
