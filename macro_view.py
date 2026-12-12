# ==============================================================================
# MACRO VIEW: Fed policy, this week's calendar, headlines, BTC around FOMC.
# Rendering and cached data access only. Data and maths live in macro.py;
# tokens and chart helpers in styles.py. Each section degrades on its own when
# its source is down.
# ==============================================================================

from __future__ import annotations

import html
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
import macro as mc
import market_intel as mi
import styles
from styles import PLOTLY_MONO, TOKENS

FUTURES_MONTHS_AHEAD = 12
HEADLINE_LIMIT = 14
FOMC_HISTORY_START = datetime(2021, 1, 1, tzinfo=timezone.utc)


def _md(html_str: str):
    st.markdown(html_str, unsafe_allow_html=True)


def _unavailable(source: str, reason: str):
    _md(styles.empty_state("Source unavailable",
                           f"{source}: {reason}. It is retried automatically on the next refresh."))


def _countdown(delta: timedelta) -> str:
    minutes = int(delta.total_seconds() // 60)
    days, rem = divmod(minutes, 24 * 60)
    hours, mins = divmod(rem, 60)
    if days:
        return f"{days}d {hours}h"
    return f"{hours}h {mins:02d}m" if hours else f"{mins} min"


def _ago(delta: timedelta) -> str:
    minutes = int(delta.total_seconds() // 60)
    if minutes < 60:
        return f"{max(minutes, 1)}m ago"
    if minutes < 48 * 60:
        return f"{minutes // 60}h ago"
    return f"{minutes // (24 * 60)}d ago"


def _month_label(month: pd.Period) -> str:
    return month.strftime("%b %Y")


# ==============================================================================
# CACHED DATA ACCESS
# ==============================================================================

def _futures_months() -> pd.PeriodIndex:
    this_month = pd.Period(datetime.now(timezone.utc).date(), freq="M")
    return pd.period_range(this_month, this_month + FUTURES_MONTHS_AHEAD, freq="M")


def _fetch_reactions() -> tuple[list[mc.Reaction], float]:
    """BTC's 24h move after every past decision since 2021, plus a normal day's move."""
    meetings = [m for m in load_fomc() if m.decision_time >= FOMC_HISTORY_START]
    rate, _ = mi.safe(load_policy_rate)
    now = datetime.now(timezone.utc)
    with ThreadPoolExecutor(max_workers=2) as ex:
        reactions = ex.submit(
            mc.fomc_reactions, meetings, rate.upper_history if rate else None,
            lambda t: mc.fetch_btc_hourly(t, config.BINANCE_BASE_URL, config.BINANCE_SYMBOL), now)
        closes = ex.submit(mc.fetch_btc_daily_closes, FOMC_HISTORY_START,
                           config.BINANCE_BASE_URL, config.BINANCE_SYMBOL)
        return reactions.result(), mc.typical_daily_move(closes.result())


@st.cache_resource(show_spinner=False)
def _sources() -> dict[str, mc.CachedSource]:
    """One copy of each source per server process, shared by every session."""
    minutes, hours = (lambda n: timedelta(minutes=n)), (lambda n: timedelta(hours=n))
    return {
        # ForexFactory rate-limits hard: refresh twice an hour, back off 10 min on a 429.
        "calendar": mc.CachedSource(mc.fetch_calendar, minutes(30), backoff=minutes(10)),
        "rate": mc.CachedSource(mc.fetch_policy_rate, hours(6), backoff=minutes(5)),
        "fomc": mc.CachedSource(mc.fetch_fomc_calendar, hours(24), backoff=minutes(5)),
        "futures": mc.CachedSource(lambda: mc.fetch_implied_rates(_futures_months()),
                                   hours(1), backoff=minutes(5)),
        "news": mc.CachedSource(lambda: mc.fetch_headlines(datetime.now(timezone.utc),
                                                           limit=HEADLINE_LIMIT),
                                minutes(10), backoff=minutes(5)),
        "reactions": mc.CachedSource(_fetch_reactions, hours(24), backoff=minutes(15)),
    }


def load_calendar() -> list[mc.EconEvent]:
    return _sources()["calendar"].get()


def load_policy_rate() -> mc.PolicyRate:
    return _sources()["rate"].get()


def load_fomc() -> list[mc.FomcMeeting]:
    return _sources()["fomc"].get()


def load_implied() -> pd.Series:
    return _sources()["futures"].get()


def load_headlines() -> tuple[list[mc.Headline], list[str]]:
    return _sources()["news"].get()


def load_reactions() -> tuple[list[mc.Reaction], float]:
    return _sources()["reactions"].get()


# ==============================================================================
# FED POLICY
# ==============================================================================

def _rate_card(rate: mc.PolicyRate | None, err: str | None, last_decision: mc.FomcMeeting | None) -> str:
    if rate is None:
        return styles.unavailable_card("TARGET RANGE", f"Rate data {err}")
    foot = f"As of {rate.as_of:%d %b %Y} · {rate.source}"
    if last_decision and last_decision.decision_time.date() >= rate.as_of.date():
        foot += (f"<br/>The {last_decision.decision_time:%d %b} decision isn't in the {rate.source} "
                 f"data yet. It posts within a day or two.")
    return styles.kpi_card("FED FUNDS TARGET RANGE", f"{rate.lower:.2f}–{rate.upper:.2f}%",
                           styles.pill(f"EFFR {rate.effr:.2f}%"), foot, primary=True)


def _next_meeting_card(meeting: mc.FomcMeeting | None, err: str | None, now: datetime) -> str:
    if meeting is None:
        return styles.unavailable_card("NEXT FOMC", err or "no meeting scheduled on the calendar")
    t = meeting.decision_time
    foot = f"Statement {t:%H:%M} UTC, press conference 30 min later"
    if meeting.has_projections:
        foot += "<br/>With new projections and the dot plot"
    return styles.kpi_card("NEXT FOMC DECISION", f"{t:%d %b %Y}",
                           styles.pill(f"in {_countdown(t - now)}", "accent"), foot)


def _odds_card(odds: mc.MeetingOdds | None, err: str | None) -> str:
    if odds is None:
        return styles.unavailable_card("MARKET ODDS · NEXT MEETING", err or "no futures data")
    (top_bp, top_p), *_ = odds.outcomes
    spread = " · ".join(f"{mc.outcome_label(bp)} {p:.0%}" for bp, p in odds.outcomes)
    return styles.kpi_card("MARKET ODDS · NEXT MEETING", f"{top_p:.0%}",
                           styles.pill(mc.outcome_label(top_bp), "neutral" if top_bp == 0 else "accent"),
                           f"{spread}<br/>Implied move {odds.expected_bp:+.1f}bp")


def _priced_card(odds: mc.MeetingOdds | None, implied: pd.Series | None) -> str:
    if odds is None or implied is None:
        return styles.unavailable_card("PRICED OVER 12 MONTHS", "needs the futures strip")
    last_month, last_rate = implied.index[-1], float(implied.iloc[-1])
    bp = (last_rate - odds.start_rate) * 100
    moves = abs(bp) / mc.RATE_STEP_BP
    word = "hike" if bp > 0 else "cut"
    pill = styles.pill("≈ no change") if moves < 0.5 else styles.pill(
        f"≈ {moves:.1f} {word}{'s' if moves >= 1.5 else ''}", "accent")
    return styles.kpi_card(f"PRICED THROUGH {_month_label(last_month).upper()}", f"{bp:+.0f}bp", pill,
                           f"Futures-implied {last_rate:.2f}% vs {odds.start_rate:.2f}% going "
                           f"into the next meeting")


def _fig_path(implied: pd.Series, rate: mc.PolicyRate | None, meetings: list[mc.FomcMeeting]) -> go.Figure:
    x = [m.to_timestamp() for m in implied.index]
    fig = go.Figure()
    if rate is not None:
        fig.add_hrect(y0=rate.lower, y1=rate.upper, fillcolor=TOKENS["neutral_soft"], line_width=0,
                      layer="below")
        fig.add_annotation(text="CURRENT TARGET RANGE", xref="x domain", yref="y", x=0.005,
                           y=rate.upper, xanchor="left", yanchor="bottom", showarrow=False,
                           font=dict(family=PLOTLY_MONO, size=9, color=TOKENS["text_faint"]))
    for m in meetings:
        t = pd.Timestamp(m.decision_time).tz_convert(None)
        if x[0] <= t <= x[-1] + pd.offsets.MonthEnd(0):
            fig.add_vline(x=t, line=dict(color=TOKENS["text_faint"], width=1, dash="dot"))
    fig.add_trace(go.Scatter(
        x=x, y=implied.values, mode="lines+markers", line_shape="hv", name="Implied rate",
        line=dict(color=TOKENS["accent"], width=2),
        marker=dict(size=8, color=TOKENS["accent"], line=dict(color=TOKENS["surface_base"], width=2)),
        customdata=[_month_label(m) for m in implied.index],
        hovertemplate="%{customdata} · %{y:.2f}%<extra>Futures-implied</extra>"))
    styles.style_axes(fig)
    fig.update_yaxes(ticksuffix="%", tickformat=".2f")
    fig.update_xaxes(dtick="M1", tickformat="%b<br>%Y")
    fig.update_layout(**styles.chart_layout(320, hovermode="closest"))
    return fig


def _section_fed(rate, rate_err, meetings, fomc_err, implied, fut_err, now):
    _md(styles.section_header("Fed policy", "NY FED · FEDERALRESERVE.GOV · CME FUTURES"))
    upcoming = mc.next_meeting(meetings, now) if meetings else None
    last_decision = next((m for m in reversed(meetings or []) if m.decision_time <= now), None)

    odds, odds_err = None, fut_err or fomc_err or rate_err
    if upcoming and implied is not None and rate is not None:
        odds, odds_err = mi.safe(mc.meeting_odds, upcoming, implied,
                                 {m.month for m in meetings}, rate.effr, now)

    _md(styles.kpi_grid([_rate_card(rate, rate_err, last_decision),
                         _next_meeting_card(upcoming, fomc_err, now),
                         _odds_card(odds, odds_err), _priced_card(odds, implied)]))
    if implied is not None:
        _md(f'<div class="qq-eyebrow" style="margin:28px 0 12px 0;">'
            f'Market-implied policy path · monthly average fed funds rate</div>')
        st.plotly_chart(_fig_path(implied, rate, meetings or []), width="stretch",
                        config=styles.CHART_CONFIG)
    _md(styles.note(
        "Odds come from 30-day Fed funds futures (CME, via Yahoo Finance, delayed), read with the "
        "CME FedWatch method: a meeting-free month prices one rate for the whole month, and a "
        "meeting month averages the rates before and after the decision. Dotted lines mark FOMC "
        "decisions. These are market prices, not a forecast of what the Fed will do."))


# ==============================================================================
# THIS WEEK
# ==============================================================================

def _impact_pill(impact: str) -> str:
    return styles.pill(impact, "accent" if impact == "High" else "neutral")


def _section_calendar(events, err, now):
    _md(styles.section_header("This week", "US RELEASES · HIGH & MEDIUM IMPACT · UTC"))
    if events is None:
        _unavailable("ForexFactory calendar", err)
        return
    us = mc.us_events(events)
    if not us:
        _md(styles.empty_state("Quiet week", "No high or medium impact US releases are scheduled "
                                             "for the rest of this week."))
        return
    next_high = next((e for e in us if e.impact == "High" and e.time > now), None)
    rows, classes = [], []
    for e in us:
        released = e.time <= now
        rows.append([f"{e.time:%a %d %b · %H:%M}", html.escape(e.title), _impact_pill(e.impact),
                     html.escape(e.forecast) or "—", html.escape(e.previous) or "—",
                     "Released" if released else f"in {_countdown(e.time - now)}"])
        classes.append("qq-row-muted" if released else ("qq-row-hl" if e is next_high else ""))
    _md(styles.table(["Time (UTC)", "Event", "Impact", "Forecast", "Previous", "When"],
                     rows, numeric=(3, 4, 5), row_classes=classes))
    _md(styles.note("ForexFactory's weekly calendar. Next week's releases appear when it "
                    "publishes them over the weekend. CPI, payrolls (NFP) and FOMC days are "
                    "typically BTC's most volatile sessions."))


# ==============================================================================
# HEADLINES
# ==============================================================================

def _headline_cell(h: mc.Headline) -> str:
    tags = "".join(styles.pill(t, "accent" if t in ("Fed", "Macro") else "neutral") for t in h.tags)
    return (f'<div class="qq-cell-wrap"><a href="{html.escape(h.link, quote=True)}" target="_blank" '
            f'rel="noopener noreferrer">{html.escape(h.title)}</a><div style="margin-top:6px; '
            f'display:flex; gap:6px; flex-wrap:wrap;">{tags}</div></div>')


def _section_headlines(pack, err, now):
    _md(styles.section_header("Headlines", "BITCOIN · FED · MACRO · LAST 48H"))
    if pack is None:
        _unavailable("News feeds", err)
        return
    headlines, failed = pack
    if not headlines:
        _md(styles.empty_state("Nothing new", "No Bitcoin, Fed or macro headlines in the last 48 hours."))
        return
    rows = [[_ago(now - h.published), _headline_cell(h), html.escape(h.source)] for h in headlines]
    _md(styles.table(["When", "Headline", "Source"], rows))
    sources = ", ".join(s for s, _ in (mc.FED_PRESS_FEED, *mc.NEWS_FEEDS) if s not in failed)
    gap = f" Unreachable right now: {', '.join(failed)}." if failed else ""
    _md(styles.note(f"Headlines link to the original article. From: {sources}.{gap} Filtered to "
                    f"Bitcoin, Fed, macro, ETF and regulation stories."))


# ==============================================================================
# BTC AROUND FOMC DECISIONS
# ==============================================================================

def _decision_text(bp: int | None) -> str:
    return "Decision pending in the rate data" if bp is None else mc.outcome_label(bp)


def _fig_reactions(reactions: list[mc.Reaction], typical: float) -> go.Figure:
    x = [pd.Timestamp(r.meeting.decision_time).tz_convert(None) for r in reactions]
    y = [r.move * 100 for r in reactions]
    fig = go.Figure()
    fig.add_hrect(y0=-typical * 100, y1=typical * 100, fillcolor=TOKENS["neutral_soft"],
                  line_width=0, layer="below")
    fig.add_annotation(text=f"NORMAL DAY ±{typical:.1%}", xref="x domain", yref="y", x=0.005,
                       y=typical * 100, xanchor="left", yanchor="bottom", showarrow=False,
                       font=dict(family=PLOTLY_MONO, size=9, color=TOKENS["text_faint"]))
    fig.add_trace(go.Bar(
        x=x, y=y, marker_color=[TOKENS["up"] if v >= 0 else TOKENS["down"] for v in y],
        marker_line_width=0, width=1000 * 3600 * 24 * 12,
        customdata=[_decision_text(r.decision_bp) for r in reactions],
        hovertemplate="%{x|%d %b %Y} · %{customdata}<br>BTC %{y:+.1f}% in 24h<extra></extra>"))
    styles.style_axes(fig)
    fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinecolor=TOKENS["border_strong"])
    fig.update_layout(**styles.chart_layout(320, hovermode="closest", bargap=0.2))
    return fig


def _by_decision_foot(summary: mc.ReactionSummary) -> str:
    parts = [f"After {kind.lower()}s {median:+.1%} (n={n})"
             for kind, (n, median) in sorted(summary.by_decision.items())]
    return "<br/>".join(parts) or "Decision sizes unavailable"


def _section_fomc_btc(pack, err):
    _md(styles.section_header("FOMC and Bitcoin", "24H AFTER EACH DECISION · SINCE 2021"))
    if pack is None:
        _unavailable("Binance candles", err)
        return
    reactions, typical = pack
    s = mc.summarize_reactions(reactions, typical)
    if s is None:
        _md(styles.empty_state("No history", "No past decision has a full 24-hour window yet."))
        return
    louder = s.ratio >= 1.2
    _md(styles.kpi_grid([
        styles.kpi_card("MEDIAN 24H MOVE AFTER A DECISION", f"±{s.median_abs:.1%}",
                        styles.pill(f"{s.ratio:.1f}× a normal day", "accent" if louder else "neutral"),
                        f"Normal day ±{s.typical_abs:.1%}<br/>{s.n} decisions since 2021", primary=True),
        styles.kpi_card("BTC HIGHER 24H LATER", f"{s.ups} of {s.n}", styles.pill(f"{s.ups / s.n:.0%}"),
                        "Decisions followed by a gain"),
        styles.kpi_card("MEDIAN MOVE BY DECISION", f"{len(s.by_decision)} types",
                        styles.pill("Signed, 24h"), _by_decision_foot(s)),
    ], columns=3))
    st.plotly_chart(_fig_reactions(reactions, typical), width="stretch", config=styles.CHART_CONFIG)
    _md(styles.note(
        "Return from the open of the hour of the 2 p.m. ET statement to 24 hours later, Binance "
        "BTCUSDT. A normal day is the median absolute daily move over the same period. The "
        "sample is small and every meeting has its own context, so this describes the past and "
        "is not a trading signal."))


# ==============================================================================
# PAGE
# ==============================================================================

def _render_header(slot, now: datetime, results: dict, loading: int = 0) -> None:
    live = sum(err is None for _, err in results.values())
    status = f"{live}/{len(results)} sources live" + (f" · {loading} loading" if loading else "")
    slot.markdown(styles.page_header(
        eyebrow_text="Bitcoin · macro",
        title="The Fed, the calendar, the news.",
        subtitle="Rate expectations, scheduled US releases and headlines: the macro forces a "
                 "price-only model can't see coming.",
        meta_html=f"<div>{now:%H:%M} UTC</div><div>{status}</div>",
    ), unsafe_allow_html=True)


def render_macro():
    """Fast sources render first; headlines and the FOMC history follow under their own spinner."""
    now = datetime.now(timezone.utc)
    header = st.empty()
    with st.spinner("Loading Fed policy and the calendar…"):
        fast = mi.run_parallel({"rate": load_policy_rate, "fomc": load_fomc,
                                "futures": load_implied, "calendar": load_calendar})
    slow_sources = {"news": load_headlines, "reactions": load_reactions}
    _render_header(header, now, fast, loading=len(slow_sources))
    rate, rate_err = fast["rate"]
    meetings, fomc_err = fast["fomc"]
    implied, fut_err = fast["futures"]
    _section_fed(rate, rate_err, meetings, fomc_err, implied, fut_err, now)
    _section_calendar(*fast["calendar"], now)

    with st.spinner("Loading headlines and Bitcoin's FOMC history…"):
        slow = mi.run_parallel(slow_sources)
    _render_header(header, now, {**fast, **slow})
    _section_headlines(*slow["news"], now)
    _section_fomc_btc(*slow["reactions"])


def render_event_risk(now: datetime | None = None, ahead: timedelta = timedelta(hours=1)) -> None:
    """Warn next to the forecast when a high-impact US release falls before its target close."""
    now = now or datetime.now(timezone.utc)
    events, _ = mi.safe(load_calendar)
    near = mc.events_near(events or [], now, after=ahead)
    if not near:
        return
    by_time: dict[datetime, list[str]] = {}
    for e in near:
        by_time.setdefault(e.time, []).append(html.escape(e.title))
    when = []
    for t, titles in by_time.items():
        rel = f"in {_countdown(t - now)}" if t > now else f"{_ago(now - t)}"
        when.append(f"US {', '.join(titles)} at {t:%H:%M} UTC ({rel})")
    _md(styles.callout(
        f"<strong>Event risk.</strong> {'; '.join(when)}. Scheduled releases can move BTC well "
        f"beyond its usual range, and the model only sees price, volatility and order flow.",
        "warning"))
