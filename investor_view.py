"""Investor view: Bitcoin for spot holders rather than traders. Rendering only.

The maths lives in ``investor``; prices are CoinMetrics daily closes (shared,
and cached, with Market pulse); the next halving is dated from the current
block height. The view says what happened in the past and how often, never
what will happen next.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import investor as inv
import market_intel as mi
import styles
from styles import PLOTLY_MONO, TOKENS

DCA_DEFAULT_AMOUNT = 100
PAST_CYCLE_COLOURS = (TOKENS["text_faint"], TOKENS["text_muted"], TOKENS["text_secondary"])

DISCLAIMER = (
    "<strong>Not financial advice.</strong> Every number here is a description of the past. "
    "Bitcoin has had four halving cycles, which is far too few to rely on, and each cycle's gains "
    "have been smaller than the last. Simulations ignore fees, taxes and the risk of losing access "
    "to your coins. Only invest what you could hold through a 70–80% fall, because it has "
    "happened more than once."
)


def _md(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


def _usd(x: float) -> str:
    return f"${x:,.0f}"


def _pct(x: float, signed: bool = True) -> str:
    return f"{x:+.1%}" if signed else f"{x:.1%}"


def _share(x: float) -> str:
    """Rounded share that never rounds 99.6% up to a misleading 100%."""
    return "100%" if x >= 1 else f"{min(x, 0.999):.1%}" if x > 0.99 else f"{x:.0%}"


# ==============================================================================
# CHARTS
# ==============================================================================

def _fig_dca(path: pd.DataFrame) -> go.Figure:
    x = path.index
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=path["invested"], name="Total invested", mode="lines",
                             line=dict(color=TOKENS["text_muted"], width=1.4, dash="dot", shape="hv"),
                             hovertemplate="$%{y:,.0f}<extra>Invested</extra>"))
    fig.add_trace(go.Scatter(x=x, y=path["value"], name="Portfolio value", mode="lines",
                             line=dict(color=TOKENS["accent"], width=2),
                             hovertemplate="$%{y:,.0f}<extra>Value</extra>"))
    styles.style_axes(fig)
    fig.update_yaxes(tickprefix="$", rangemode="tozero")
    fig.update_layout(**styles.chart_layout(360, show_legend=True))
    return fig


def _fig_cycles(paths: pd.DataFrame, today_day: int) -> go.Figure:
    current = paths.columns.max()
    fig = go.Figure()
    for colour, year in zip(PAST_CYCLE_COLOURS[-(len(paths.columns) - 1):], sorted(paths.columns)[:-1]):
        s = paths[year].dropna()
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=f"{year} cycle", mode="lines",
                                 line=dict(color=colour, width=1.3),
                                 hovertemplate=f"%{{y:.2f}}×<extra>{year}</extra>"))
        fig.add_trace(go.Scatter(x=[s.index[-1]], y=[s.values[-1]], mode="text", text=[f" {year}"],
                                 textposition="middle right", hoverinfo="skip", showlegend=False,
                                 textfont=dict(family=PLOTLY_MONO, size=10, color=TOKENS["text_muted"])))
    s = paths[current].dropna()
    fig.add_trace(go.Scatter(x=s.index, y=s.values, name=f"{current} cycle (now)", mode="lines",
                             line=dict(color=TOKENS["accent"], width=2.4),
                             hovertemplate=f"%{{y:.2f}}×<extra>{current}</extra>"))
    fig.add_trace(go.Scatter(x=[s.index[-1]], y=[s.values[-1]], mode="markers", hoverinfo="skip",
                             showlegend=False,
                             marker=dict(size=9, color=TOKENS["accent"],
                                         line=dict(color=TOKENS["surface_base"], width=2))))
    fig.add_vline(x=today_day, line_width=1, line_dash="dot", line_color=TOKENS["border_strong"])
    fig.add_hline(y=1, line_width=1, line_color=TOKENS["border_default"])
    styles.style_axes(fig)
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 100) if t <= max(1.0, float(paths.max().max())) * 2]
    fig.update_yaxes(type="log", tickvals=ticks, ticktext=[f"{t:g}×" for t in ticks],
                     title_text="Price ÷ halving-day price")
    fig.update_xaxes(title_text="Days since the halving", range=[0, inv.CYCLE_DAYS + 90])
    fig.update_layout(**styles.chart_layout(400, show_legend=True, hovermode="x"))
    return fig


def _fig_long_term(prices: pd.Series, ma200w: pd.Series, dd: pd.Series) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.62, 0.38],
                        subplot_titles=("BTC PRICE AND ITS 200-WEEK AVERAGE  ·  LOG SCALE",
                                        "DISTANCE BELOW THE ALL-TIME HIGH"))
    styles.style_subplot_titles(fig)
    fig.add_trace(go.Scatter(x=prices.index, y=prices.values, name="BTC price", mode="lines",
                             line=dict(color=TOKENS["text_secondary"], width=1.3),
                             hovertemplate="$%{y:,.0f}<extra>BTC</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=ma200w.index, y=ma200w.values, name="200-week average", mode="lines",
                             line=dict(color=TOKENS["accent"], width=1.8),
                             hovertemplate="$%{y:,.0f}<extra>200W avg</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values * 100, name="Below ATH", mode="lines",
                             line=dict(color=TOKENS["down"], width=1.2), fill="tozeroy",
                             fillcolor=TOKENS["down_soft"], showlegend=False,
                             hovertemplate="%{y:.1f}%<extra>Below ATH</extra>"), row=2, col=1)
    styles.style_axes(fig)
    fig.update_yaxes(type="log", tickprefix="$", row=1, col=1)
    fig.update_yaxes(ticksuffix="%", range=[-100, 2], row=2, col=1)
    fig.update_layout(**styles.chart_layout(520, show_legend=True, legend=dict(
        orientation="h", y=1.07, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)",
        font=dict(family=PLOTLY_MONO, size=10, color=TOKENS["text_muted"]))))
    return fig


# ==============================================================================
# SECTIONS
# ==============================================================================

def _snapshot(ath: inv.AthStatus, trend: inv.TrendReading | None, cycle: inv.CyclePosition,
              odds: list[inv.HoldingOdds]) -> None:
    cards = [styles.kpi_card(
        "BELOW THE ALL-TIME HIGH", _pct(ath.drawdown) if ath.drawdown < 0 else "At the high",
        styles.pill(f"ATH {_usd(ath.ath)}", "down" if ath.drawdown < -0.2 else "neutral"),
        f"Set {ath.ath_date:%d %b %Y}, {ath.days_since:,} days ago", primary=True)]
    if trend:
        below = trend.multiple < 1
        cards.append(styles.kpi_card(
            "PRICE VS 200-WEEK AVERAGE", f"{trend.multiple:.2f}×",
            styles.pill(f"Average {_usd(trend.average)}", "up" if below else "neutral"),
            f"{'Lower' if below else 'Higher'} than on "
            f"{_share(1 - trend.share_at_or_below if below else trend.share_at_or_below)} "
            f"of days since {trend.since:%Y}"))
    cards.append(styles.kpi_card(
        "HALVING CYCLE", f"Day {cycle.days_since:,}",
        styles.pill(f"{cycle.progress:.0%} to the next"),
        f"Last {cycle.last_halving:%d %b %Y} · next ≈ {cycle.next_halving:%b %Y}"))
    four = next((o for o in odds if o.years == 4), None)
    if four:
        cards.append(styles.kpi_card(
            "HELD FOR 4 YEARS", f"{_share(four.profitable)} up",
            styles.pill(f"{four.starts:,} overlapping windows"),
            f"Median {_pct(four.median_return)} · worst {_pct(four.worst_return)}<br/>"
            "Buy days since 2014, about three cycles"))
    _md(styles.kpi_grid(cards, columns=len(cards)))


def _section_dca(prices: pd.Series, today: date) -> None:
    _md(styles.section_header("Dollar-cost averaging", "BUY A FIXED AMOUNT ON A SCHEDULE"))
    c1, c2, c3 = st.columns([1, 1, 1.2], gap="medium")
    with c1:
        amount = st.number_input("Amount per buy (USD)", min_value=10, max_value=1_000_000,
                                 value=DCA_DEFAULT_AMOUNT, step=50, key="dca_amount")
    with c2:
        every = st.segmented_control("Every", list(inv.FREQUENCIES), default="Weekly",
                                     key="dca_every") or "Weekly"
    with c3:
        first = prices.index[0].date()
        start = st.date_input("Starting", value=today - timedelta(days=4 * 365),
                              min_value=max(first, date(2012, 1, 1)),
                              max_value=today - timedelta(days=30), key="dca_start")

    result = inv.dca(prices, float(amount), start, every=every)
    ahead = result.value >= result.lump_value
    cards = [
        styles.kpi_card("VALUE TODAY", _usd(result.value),
                        styles.pill(_pct(result.total_return), "up" if result.total_return >= 0 else "down"),
                        f"{_usd(result.invested)} invested over {result.buys:,} buys", primary=True),
        styles.kpi_card("BTC ACCUMULATED", f"{result.btc:.4f}",
                        styles.pill(f"Avg cost {_usd(result.avg_cost)}"),
                        f"Daily close {_usd(float(prices.iloc[-1]))} on {prices.index[-1]:%d %b}"),
        styles.kpi_card("ALL AT ONCE INSTEAD", _usd(result.lump_value),
                        styles.pill("DCA did better" if ahead else "Lump sum did better",
                                    "up" if ahead else "neutral"),
                        f"The same {_usd(result.invested)} invested on {pd.Timestamp(start):%d %b %Y}"),
        styles.kpi_card("WORST MOMENT", _pct(min(result.worst_return, 0.0)),
                        styles.pill(f"{result.worst_date:%b %Y}", "down" if result.worst_return < 0 else "neutral"),
                        "The deepest the portfolio sat below what had been put in"),
    ]
    _md(styles.kpi_grid(cards))
    st.plotly_chart(_fig_dca(result.path), width="stretch", config=styles.CHART_CONFIG)
    _md(styles.note(
        "Each buy uses that day's closing price; a buy on a day with no price moves to the next one. "
        "No fees or taxes. Change the start date to see how much the result depends on timing: "
        "DCA mostly reduces regret about timing, not risk."))


def _section_cycles(prices: pd.Series, cycle: inv.CyclePosition) -> None:
    _md(styles.section_header("Halving cycles, side by side",
                              f"DAY {cycle.days_since:,} OF ABOUT {inv.CYCLE_DAYS:,}"))
    paths = inv.cycle_paths(prices)
    if paths.shape[1] < 2:
        _md(styles.empty_state("Not enough history", "The price history is too short to compare cycles."))
        return
    st.plotly_chart(_fig_cycles(paths, cycle.days_since), width="stretch", config=styles.CHART_CONFIG)
    rows = []
    for year in sorted(paths.columns):
        s = paths[year].dropna()
        at_today = s[s.index <= cycle.days_since]
        rows.append([f"{year}", f"{s.max():.1f}×", f"day {int(s.idxmax()):,}",
                     f"{at_today.iloc[-1]:.2f}×" if len(at_today) else "—"])
    _md(styles.table(["Cycle", "Peak multiple", "Peak reached", f"At day {cycle.days_since:,}"],
                     rows, numeric=(1, 2, 3)))
    _md(styles.note(
        "Every line starts at 1× on its halving day. Each cycle so far has peaked lower than the "
        "one before, and four cycles are too few to call a pattern: read this as context, not a "
        "roadmap."))


def _section_holding(prices: pd.Series, ma200w: pd.Series, odds: list[inv.HoldingOdds]) -> None:
    _md(styles.section_header("Patience, measured", "EVERY BUY DAY SINCE 2014"))
    rows = [[f"{o.years} year{'s' if o.years > 1 else ''}", f"{o.starts:,}", _share(o.profitable),
             _pct(o.median_return), _pct(o.worst_return)] for o in odds]
    _md(styles.table(["Held for", "Buy days tested", "Ended in profit", "Median return", "Worst return"],
                     rows, numeric=(1, 2, 3, 4)))
    _md(styles.note(
        "Each row buys on every day since 2014 and checks the price N years later. The windows overlap, "
        "so thousands of buy days amount to only a few independent cycles. Longer holds have recovered "
        "from every fall so far; that is history, not a guarantee."))
    _md('<div style="height:16px"></div>')
    st.plotly_chart(_fig_long_term(prices, ma200w, inv.drawdowns(prices)), width="stretch",
                    config=styles.CHART_CONFIG)


# ==============================================================================
# VIEW
# ==============================================================================

def render_investor() -> None:
    with st.spinner("Loading the full price history…"):
        res = mi.run_parallel({"onchain": mi.fetch_onchain_history, "height": mi.fetch_block_height})
    oc, oc_err = res["onchain"]
    height, _ = res["height"]
    now = datetime.now(timezone.utc)

    _md(styles.page_header(
        eyebrow_text="Bitcoin · long-term holding",
        title="For holders, not traders.",
        subtitle="How buying and holding spot Bitcoin has gone: a dollar-cost averaging "
                 "simulator, where the halving cycle stands, and how long patience has taken.",
        meta_html=(f"<div>Daily closes to {oc.index[-1]:%d %b %Y}</div>" if oc is not None else "")
                  + f"<div>{now:%H:%M} UTC</div>",
    ))
    if oc is None:
        _md(styles.empty_state("Price history unavailable",
                               f"CoinMetrics community API — {oc_err}. It will be retried on the next refresh."))
        return

    prices = inv.daily_prices(oc["price"])
    ma200w = inv.ma_200_week(prices)
    odds = inv.holding_odds(prices)
    cycle = inv.cycle_position(now, height)
    _snapshot(inv.ath_status(prices), inv.trend_reading(prices), cycle, odds)
    _md('<div style="height:8px"></div>')
    _md(styles.callout(DISCLAIMER, "warning"))
    _section_dca(prices, now.date())
    _section_cycles(prices, cycle)
    _section_holding(prices, ma200w, odds)
    _md(styles.source_line("SOURCE · COINMETRICS COMMUNITY API (DAILY CLOSE) · BLOCKCHAIN.INFO (BLOCK HEIGHT)"))
