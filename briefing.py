"""Telegram text for forecast alerts and the daily brief.

Pure functions over already-fetched data: no network, no clock, no Streamlit.
Telegram's HTML mode is used, so anything that comes from an outside source
(event titles) is escaped before it goes into a message.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from html import escape
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:                    # type hints only; keeps this module free of model imports
    from forecaster import Forecast
    from macro import EconEvent, FomcMeeting
    from track_record import TrackStats

CANDLE = timedelta(minutes=15)
DISCLAIMER = "Not financial advice."
LEAN_TEXT = {"up": "Leans higher", "down": "Leans lower", None: "No lean · coin-flip zone"}
MAX_EVENTS = 8


def _text(value: str) -> str:
    return escape(value, quote=False)


def _link(url: str | None, label: str) -> str:
    return f'<a href="{escape(url, quote=True)}">{label}</a>' if url else ""


def _called_side(forecast: "Forecast") -> tuple[str, float]:
    """("higher" | "lower", chance) for a lean; the chance of a higher close otherwise."""
    if forecast.lean == "down":
        return "lower", 1 - forecast.p_up
    return "higher", forecast.p_up


def _footer(app_url: str | None) -> str:
    link = _link(app_url, "Open the dashboard")
    return f"{link} · {DISCLAIMER}" if link else DISCLAIMER


# ==============================================================================
# FORECAST ALERT
# ==============================================================================

def forecast_alert(forecast: "Forecast", app_url: str | None = None) -> str:
    side, chance = _called_side(forecast)
    base_close = forecast.base_time + CANDLE
    return "\n".join([
        f"<b>BTC 15M · {forecast.target_time:%H:%M} UTC close</b>",
        f"<b>{LEAN_TEXT[forecast.lean]}</b> · {chance:.1%} chance of a {side} close",
        "",
        f"From ${forecast.base_price:,.2f} ({base_close:%H:%M} UTC close)",
        f"80% range ${forecast.low:,.0f} – ${forecast.high:,.0f} · median ${forecast.median:,.0f}",
        "",
        _footer(app_url),
    ])


# ==============================================================================
# DAILY BRIEF
# ==============================================================================

@dataclass(frozen=True)
class DailyBrief:
    """Everything the morning message reports. ``None`` means that part couldn't be fetched."""

    now: datetime                                 # UTC
    forecast: "Forecast"
    change_24h: float | None                      # BTC return over the last 24 hours
    last_day: "TrackStats | None"                 # forecasts scored in the last 24 hours
    overall: "TrackStats | None"                  # the whole window the dashboard shows
    events: "Sequence[EconEvent] | None"          # high-impact US releases in the next 24 hours
    next_fomc: "FomcMeeting | None"
    app_url: str | None = None


def _price_line(brief: DailyBrief) -> str:
    change = "" if brief.change_24h is None else f" · {brief.change_24h:+.2%} in 24h"
    return f"<b>Price</b> ${brief.forecast.base_price:,.0f}{change}"


def _forecast_lines(forecast: "Forecast") -> list[str]:
    side, chance = _called_side(forecast)
    return [
        f"<b>Next 15m close</b> ({forecast.target_time:%H:%M} UTC): {chance:.1%} chance {side} · "
        f"{LEAN_TEXT[forecast.lean].lower()}",
        f"80% range ${forecast.low:,.0f} – ${forecast.high:,.0f}",
    ]


def _record_lines(day: "TrackStats | None", overall: "TrackStats | None") -> list[str]:
    lines = ["<b>Track record · last 24h</b>"]
    if day is None:
        lines.append("No forecasts were scored in the last 24 hours. Check the scheduled job.")
    else:
        lines.append(f"{day.hits} of {day.n} calls right ({day.hit_rate:.1%}) · "
                     f"base rate {day.majority_rate:.1%}")
        if day.lean_n:
            lines.append(f"High-conviction: {day.lean_hits} of {day.lean_n} right")
        if day.range_n:
            lines.append(f"80% range held {day.range_hits} of {day.range_n} ({day.coverage:.0%})")
    if overall is not None:
        lines.append(f"<b>Overall</b> {overall.hit_rate:.1%} over {overall.n} calls, "
                     f"{overall.verdict.value}")
    return lines


def _event_lines(events: "Sequence[EconEvent] | None") -> list[str]:
    lines = ["<b>US data · next 24h (UTC)</b>"]
    if events is None:
        return lines + ["Economic calendar unavailable."]
    if not events:
        return lines + ["No high-impact US releases."]
    for e in list(events)[:MAX_EVENTS]:
        detail = " · ".join(part for part in (
            f"fcst {e.forecast}" if e.forecast else "", f"prev {e.previous}" if e.previous else "",
        ) if part)
        lines.append(f"{e.time:%H:%M}  {_text(e.title)}" + (f" · {_text(detail)}" if detail else ""))
    return lines


def _fomc_line(meeting: "FomcMeeting | None", now: datetime) -> str | None:
    if meeting is None:
        return None
    days = (meeting.decision_time.date() - now.date()).days
    when = {0: "today", 1: "tomorrow"}.get(days, f"in {days} days")
    return f"<b>Next FOMC decision</b> {meeting.decision_time:%a %d %b, %H:%M} UTC ({when})"


def daily_brief(brief: DailyBrief) -> str:
    sections = [
        [f"<b>BTC daily brief · {brief.now:%a %d %b %Y}</b>"],
        [_price_line(brief), *_forecast_lines(brief.forecast)],
        _record_lines(brief.last_day, brief.overall),
        _event_lines(brief.events) + [line for line in [_fomc_line(brief.next_fomc, brief.now)] if line],
        [_footer(brief.app_url)],
    ]
    return "\n\n".join("\n".join(section) for section in sections)
