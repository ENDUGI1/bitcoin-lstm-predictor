"""Telegram text for forecast alerts, indicator alerts and the daily brief.

Pure functions over already-fetched data: no network, no clock, no Streamlit.
Each forecast carries its candle size, so one alert format serves 15m, 1h and 4h.
Telegram's HTML mode is used, so anything that comes from an outside source
(event titles) is escaped before it goes into a message.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from html import escape
from typing import TYPE_CHECKING, Sequence

from forecaster import interval_key

if TYPE_CHECKING:                    # type hints only
    from forecaster import Forecast
    from macro import EconEvent, FomcMeeting
    from owner import IndicatorReading
    from track_record import TrackStats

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


def _label(forecast: "Forecast") -> str:
    return interval_key(forecast.candle)


# ==============================================================================
# FORECAST ALERT
# ==============================================================================

def forecast_alert(forecast: "Forecast", app_url: str | None = None) -> str:
    side, chance = _called_side(forecast)
    base_close = forecast.base_time + forecast.candle
    return "\n".join([
        f"<b>BTC {_label(forecast).upper()} · {forecast.target_time:%H:%M} UTC close</b>",
        f"<b>{LEAN_TEXT[forecast.lean]}</b> · {chance:.1%} chance of a {side} close",
        "",
        f"From ${forecast.base_price:,.2f} ({base_close:%H:%M} UTC close)",
        f"80% range ${forecast.low:,.0f} – ${forecast.high:,.0f} · median ${forecast.median:,.0f}",
        "",
        _footer(app_url),
    ])


def indicator_alert(what: str, reading: "IndicatorReading", interval: str,
                    app_url: str | None = None) -> str:
    """An owner's in-app indicator alert, e.g. ``what`` = "RSI above 70"."""
    return "\n".join([
        f"<b>BTC {interval.upper()} · {_text(what)}</b>",
        f"Price ${reading.price:,.2f} · candle {reading.candle_time:%H:%M} UTC",
        f"RSI {reading.rsi:.1f} · MACD {reading.macd:,.2f} vs signal {reading.signal:,.2f}",
        "",
        _footer(app_url),
    ])


def connection_test(now: datetime) -> str:
    return "\n".join([
        "<b>Connection test</b>",
        "The dashboard can reach this chat.",
        f"{now:%Y-%m-%d %H:%M} UTC",
    ])


# ==============================================================================
# DAILY BRIEF
# ==============================================================================

@dataclass(frozen=True)
class TimeframeBrief:
    forecast: "Forecast"
    last_day: "TrackStats | None"                 # forecasts scored in the last 24 hours
    overall: "TrackStats | None"                  # the whole window the dashboard shows


@dataclass(frozen=True)
class DailyBrief:
    """Everything the morning message reports. ``None`` means that part couldn't be fetched."""

    now: datetime                                 # UTC
    price: float
    change_24h: float | None                      # BTC return over the last 24 hours
    timeframes: Sequence[TimeframeBrief]
    events: "Sequence[EconEvent] | None"          # high-impact US releases in the next 24 hours
    next_fomc: "FomcMeeting | None"
    app_url: str | None = None


def _price_line(brief: DailyBrief) -> str:
    change = "" if brief.change_24h is None else f" · {brief.change_24h:+.2%} in 24h"
    return f"<b>Price</b> ${brief.price:,.0f}{change}"


def _forecast_lines(rows: Sequence[TimeframeBrief]) -> list[str]:
    lines = ["<b>Next closes</b>"]
    for row in rows:
        f = row.forecast
        side, chance = _called_side(f)
        lines.append(f"{_label(f)} · {f.target_time:%H:%M} UTC  {chance:.1%} {side} · "
                     f"{LEAN_TEXT[f.lean].lower()}")
    return lines


def _day_line(label: str, day: "TrackStats | None") -> str:
    if day is None:
        return f"{label}  nothing scored"
    parts = [f"{day.hits}/{day.n} right ({day.hit_rate:.1%})", f"base {day.majority_rate:.1%}"]
    if day.lean_n:
        parts.append(f"high-conviction {day.lean_hits}/{day.lean_n}")
    if day.range_n:
        parts.append(f"range held {day.coverage:.0%}")
    return f"{label}  " + " · ".join(parts)


def _record_lines(rows: Sequence[TimeframeBrief]) -> list[str]:
    lines = ["<b>Track record · last 24h</b>"]
    lines += [_day_line(_label(row.forecast), row.last_day) for row in rows]
    if all(row.last_day is None for row in rows):
        lines.append("No forecasts were scored in the last 24 hours. Check the scheduled job.")
    overall = [row for row in rows if row.overall is not None]
    if overall:
        lines.append("<b>Overall</b>")
        lines += [f"{_label(row.forecast)}  {row.overall.hit_rate:.1%} over {row.overall.n} calls, "
                  f"{row.overall.verdict.value}" for row in overall]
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
    fomc = _fomc_line(brief.next_fomc, brief.now)
    sections = [
        [f"<b>BTC daily brief · {brief.now:%a %d %b %Y}</b>"],
        [_price_line(brief)],
        _forecast_lines(brief.timeframes),
        _record_lines(brief.timeframes),
        _event_lines(brief.events) + ([fomc] if fomc else []),
        [_footer(brief.app_url)],
    ]
    return "\n\n".join("\n".join(section) for section in sections)
