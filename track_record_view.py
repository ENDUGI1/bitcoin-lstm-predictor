# ==============================================================================
# TRACK RECORD VIEW: rendering only.
# Storage, verification and statistics live in track_record.py; tokens and
# chart helpers in styles.py.
# ==============================================================================

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import styles
import track_record as tr
from styles import ICONS, PLOTLY_MONO, TOKENS

if TYPE_CHECKING:                    # type hints only
    from scoreboard import ScoreRow

MIN_POINTS_FOR_CHART = 2
BIAS_TOLERANCE = 0.25            # |bias| under this share of the MAE reads as balanced
RANGE_TARGET = 0.8               # the forecast range is the 10th–90th percentile

_VERDICT_PILL = {
    tr.Verdict.EDGE:       ("Beats the base rate", "up"),
    tr.Verdict.UNPROVEN:   ("Not proven yet", "neutral"),
    tr.Verdict.BELOW_BASE: ("Below the base rate", "down"),
}

_LOG_MESSAGE = {
    tr.LogResult.LOGGED:    "Logged to the track record · scored after the {t} close",
    tr.LogResult.DUPLICATE: "In the track record · scored after the {t} close",
    tr.LogResult.TOO_LATE:  "Not logged · the {t} candle had already closed",
}


def _md(html: str):
    st.markdown(html, unsafe_allow_html=True)


def _usd(x: float | None, decimals: int = 0) -> str:
    return "—" if x is None else f"${x:,.{decimals}f}"


def _signed_usd(x: float | None, decimals: int = 0) -> str:
    return "—" if x is None else f"{'+' if x >= 0 else '−'}${abs(x):,.{decimals}f}"


def _clock(ts: datetime) -> str:
    return f"{ts:%H:%M} UTC"


# ---------- Status line under a fresh forecast ----------

def log_status(result: tr.LogResult | None, target: datetime, reason: str | None = None) -> str:
    """One-line note on whether a forecast made it into the track record."""
    text = f"Not logged · {reason}" if reason else _LOG_MESSAGE[result].format(t=_clock(target))
    return f'<div class="qq-kpi-foot" style="margin-top:14px;">{text}</div>'


# ---------- Cards ----------

def _hit_rate_card(s: tr.TrackStats) -> str:
    label, variant = _VERDICT_PILL[s.verdict]
    lo, hi = s.hit_rate_ci
    return styles.kpi_card(
        "DIRECTION HIT RATE", f"{s.hit_rate:.1%}", styles.pill(label, variant),
        f"{s.hits} of {s.n} calls right · 95% interval {lo:.0%} – {hi:.0%}<br/>"
        f"Base rate {s.majority_rate:.1%}: always calling the side that happened more often",
        primary=True)


def _lean_card(s: tr.TrackStats, threshold: float) -> str:
    foot = (f"Calls with at least a {0.5 + threshold:.1%} chance on one side. "
            f"Only these carried an edge in testing")
    if not s.lean_n:
        return styles.kpi_card("HIGH-CONVICTION CALLS", "—", styles.pill("None yet"), foot)
    return styles.kpi_card("HIGH-CONVICTION CALLS", f"{s.lean_hit_rate:.1%}",
                           styles.pill(f"{s.lean_hits} of {s.lean_n} right"), foot)


def _coverage_card(s: tr.TrackStats) -> str:
    lo, hi = tr.wilson_interval(s.range_hits, s.range_n)
    if lo > RANGE_TARGET:
        pill = styles.pill("Ranges too wide", "warning")
    elif hi < RANGE_TARGET:
        pill = styles.pill("Ranges too narrow", "warning")
    else:
        pill = styles.pill("Consistent with 80%")
    return styles.kpi_card(
        "80% RANGE COVERAGE", f"{s.coverage:.1%}", pill,
        f"{s.range_hits} of {s.range_n} closes landed inside the forecast range. "
        f"A calibrated range catches 80%")


def _error_card(s: tr.TrackStats) -> str:
    return styles.kpi_card(
        "MEAN ABSOLUTE ERROR", _usd(s.mae), styles.pill(f"RMSE {_usd(s.rmse)}"),
        "Average miss per forecast, in USD")


def _skill_card(s: tr.TrackStats) -> str:
    adds_value = s.skill > 0
    pill = styles.pill("Adds value" if adds_value else "No added value",
                       "up" if adds_value else "down")
    return styles.kpi_card(
        "SKILL VS NO-CHANGE", f"{s.skill:+.1%}", pill,
        f"Forecast MAE {_usd(s.mae)} · no-change {_usd(s.naive_mae)}<br/>"
        f"Share of the no-change error the forecast removes")


def _bias_card(s: tr.TrackStats) -> str:
    if abs(s.bias) < BIAS_TOLERANCE * s.mae:
        pill = styles.pill("Balanced")
    else:
        pill = styles.pill("Runs high" if s.bias > 0 else "Runs low", "warning")
    return styles.kpi_card("BIAS", _signed_usd(s.bias), pill, "Average of forecast − actual")


# ---------- Chart ----------

def _fig_cumulative(cum: pd.DataFrame) -> go.Figure:
    """Hit rate against the base rate; below it range coverage, or MAE for point forecasts."""
    has_range = cum["coverage"].notna().any()
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.14,
                        subplot_titles=("DIRECTION HIT RATE  ·  CUMULATIVE, WITH 95% INTERVAL",
                                        "80% RANGE COVERAGE  ·  CUMULATIVE" if has_range
                                        else "MEAN ABSOLUTE ERROR  ·  CUMULATIVE, USD"))
    styles.style_subplot_titles(fig)
    x = cum["n"]
    when = [f"{t:%d %b %H:%M} UTC" for t in cum.index]
    model_line = dict(color=TOKENS["accent"], width=2)
    reference_line = dict(color=TOKENS["text_muted"], width=1.5, dash="dash")

    fig.add_trace(go.Scatter(x=x, y=cum["ci_high"] * 100, mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=cum["ci_low"] * 100, mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=TOKENS["accent_soft"], name="95% interval",
                             hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=cum["base_rate"] * 100, mode="lines", name="Reference",
                             legendgroup="ref", line=reference_line,
                             hovertemplate="%{y:.1f}%<extra>Base rate</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=cum["hit_rate"] * 100, mode="lines", name="Forecast",
                             legendgroup="model", line=model_line, customdata=when,
                             hovertemplate="%{y:.1f}% · to %{customdata}<extra>Hit rate</extra>"),
                  row=1, col=1)

    if has_range:
        fig.add_hline(y=RANGE_TARGET * 100, line=reference_line, row=2, col=1,
                      exclude_empty_subplots=False)
        fig.add_trace(go.Scatter(x=x, y=cum["coverage"] * 100, mode="lines", name="Forecast",
                                 legendgroup="model", showlegend=False, line=model_line,
                                 hovertemplate="%{y:.1f}%<extra>Inside the range</extra>"),
                      row=2, col=1)
    else:
        fig.add_trace(go.Scatter(x=x, y=cum["naive_mae"], mode="lines", name="Reference",
                                 legendgroup="ref", showlegend=False, line=reference_line,
                                 hovertemplate="$%{y:,.0f}<extra>No-change</extra>"), row=2, col=1)
        fig.add_trace(go.Scatter(x=x, y=cum["mae"], mode="lines", name="Forecast",
                                 legendgroup="model", showlegend=False, line=model_line,
                                 hovertemplate="$%{y:,.0f}<extra>Forecast</extra>"), row=2, col=1)

    styles.style_axes(fig)
    fig.update_yaxes(range=[0, 100], tickvals=[0, 25, 50, 75, 100], ticksuffix="%", row=1, col=1)
    if has_range:
        fig.update_yaxes(range=[0, 100], tickvals=[0, 40, 80, 100], ticksuffix="%", row=2, col=1)
    else:
        fig.update_yaxes(tickprefix="$", rangemode="tozero", row=2, col=1)
    fig.update_xaxes(title_text="Verified forecasts", row=2, col=1)
    fig.update_layout(**styles.chart_layout(480, show_legend=True, legend=dict(
        orientation="h", y=1.07, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)",
        font=dict(family=PLOTLY_MONO, size=10, color=TOKENS["text_muted"]))))
    return fig


# ---------- Table ----------

def _call_cell(p: tr.Prediction) -> str:
    """Arrow for the called side, then the chance given to it (or the point forecast)."""
    icon, colour = (ICONS["arrow_up"], "up") if p.predicted_up else (ICONS["arrow_down"], "down")
    if p.p_up is not None:
        value = f"{max(p.p_up, 1 - p.p_up):.0%}"
    else:
        value = _usd(p.predicted_close, 2)
    return (f'<span style="color:var(--qq-{colour}); display:inline-flex; margin-right:6px;">'
            f'{icon}</span>{value}')


def _range_cell(p: tr.Prediction) -> str:
    if p.range_low is None:
        return "—"
    return f"{_usd(p.range_low)} – {_usd(p.range_high)}"


def _actual_cell(p: tr.Prediction) -> str:
    if p.in_range is False:
        return (f'{_usd(p.actual_close, 2)}<div style="font-size:10.5px; '
                f'color:var(--qq-text-faint);">outside range</div>')
    return _usd(p.actual_close, 2)


def _result_cell(p: tr.Prediction) -> str:
    if not p.is_verified:
        return styles.pill("Pending")
    return styles.pill("Hit", "up") if p.direction_correct else styles.pill("Miss", "down")


def _recent_table(record: list[tr.Prediction], rows: int) -> str:
    shown = record[:rows]
    if any(p.p_up is not None for p in shown):
        columns = ["Target close (UTC)", "From", "Call", "80% range", "Actual", "Result"]
        body = [[f"{p.target_time:%d %b · %H:%M}", _usd(p.base_price, 2), _call_cell(p),
                 _range_cell(p), _actual_cell(p), _result_cell(p)] for p in shown]
    else:
        columns = ["Target close (UTC)", "From", "Forecast", "Actual", "Miss", "Result"]
        body = [[f"{p.target_time:%d %b · %H:%M}", _usd(p.base_price, 2), _call_cell(p),
                 _usd(p.actual_close, 2), _signed_usd(p.error), _result_cell(p)] for p in shown]
    return styles.table(columns, body, numeric=(1, 2, 3, 4))


# ---------- Section ----------

METHOD_NOTE = (
    "Each forecast is made from finished candles only and targets the close of the "
    "candle forming at the time, so every visitor sees the same forecast. It is logged "
    "automatically, scored against Binance's close for that candle once it finishes, and can't be "
    "edited or deleted afterwards. A call is a hit when the close lands on the side the model "
    "gave more than 50%. The base rate is what always calling the more frequent side would have "
    "scored on the same closes: when the market trends, beating a coin flip is easy, beating the "
    "base rate isn't. Past accuracy says nothing certain about the next call. Not financial advice."
)


def _cards(stats: tr.TrackStats, lean_threshold: float | None) -> list[str]:
    cards = [_hit_rate_card(stats)]
    if lean_threshold is not None:
        cards.append(_lean_card(stats, lean_threshold))
    cards.append(_coverage_card(stats) if stats.range_n else _error_card(stats))
    cards.append(_skill_card(stats))
    if len(cards) < 4:
        cards.append(_bias_card(stats))
    return cards


def verdict_pill(verdict: tr.Verdict) -> str:
    label, variant = _VERDICT_PILL[verdict]
    return styles.pill(label, variant)


def _pct_vs(rate: float, base: float) -> str:
    return (f'{rate:.1%} <span style="color:var(--qq-text-faint);">vs {base:.1%}</span>')


def _scoreboard_cells(row: "ScoreRow") -> list[str]:
    tested, lean, live = row.tested, row.lean, row.live
    return [
        row.timeframe.name,
        _pct_vs(tested["hit_rate"], tested["majority_rate"]) if tested else "—",
        (f"{lean['hit_rate']:.1%} <span style=\"color:var(--qq-text-faint);\">"
         f"({lean['hit_ci'][0]:.1%} – {lean['hit_ci'][1]:.1%})</span>") if lean else "—",
        (f"{row.calibration_gap * 100:.1f} pts <span style=\"color:var(--qq-text-faint);\">"
         f"vs {row.chance_gap * 100:.1f} by chance</span>") if row.calibration_gap is not None else "—",
        f"{live.n:,}" if live else "0",
        _pct_vs(live.hit_rate, live.majority_rate) if live else "—",
        verdict_pill(live.verdict) if live else styles.pill("No closes yet"),
    ]


def render_scoreboard(rows: Sequence["ScoreRow"], selected: str) -> None:
    """Every timeframe in one table: walk-forward testing next to the live record."""
    _md(styles.section_header("Every timeframe, side by side", "TESTING · LIVE"))
    _md(styles.table(
        ["Timeframe", "Tested hit rate vs base", "High-conviction (95%)", "Calibration gap",
         "Live closes", "Live hit rate vs base", "Live verdict"],
        [_scoreboard_cells(r) for r in rows], numeric=(1, 2, 3, 4, 5),
        row_classes=["qq-row-hl" if r.timeframe.key == selected else "" for r in rows]))
    _md(styles.note(
        "<em>Tested</em> is the walk-forward windows each model never trained on. <em>Live</em> counts "
        "forecasts logged before their close and scored after it, since each model went live. With few "
        "closes the uncertainty is wide, so the verdict stays <em>not proven</em> until the 95% interval "
        f"clears the base rate, and no verdict is given before {tr.MIN_CLOSES_FOR_VERDICT} closes. "
        "The highlighted row is the timeframe shown above."))


def _archive_cells(entry: tr.ArchivedModel | None, version: str, err: str | None) -> list[str]:
    if entry is None:
        return [f"<code>{version}</code>", "—", "—", "—", "—", styles.pill(f"Unavailable: {err}")]
    s = entry.stats
    if s is None:
        return [f"<code>{version}</code>", "—", "0", "—", "—", styles.pill("No closes scored")]
    period = f"{entry.first:%d %b %Y} → {entry.last:%d %b %Y}"
    coverage = f"{s.coverage:.1%}" if s.coverage is not None else "—"
    return [f"<code>{version}</code>", period, f"{s.n:,}", _pct_vs(s.hit_rate, s.majority_rate), coverage,
            verdict_pill(s.verdict)]


def render_archive(entries: Sequence[tuple[str, tr.ArchivedModel | None, str | None]]) -> None:
    """Records of the models this timeframe ran before a retrain replaced them, newest first."""
    if not entries:
        return
    _md('<div class="qq-eyebrow" style="margin:28px 0 12px 0;">Earlier models · records kept as they ended</div>')
    _md(styles.table(["Version", "Scored closes", "Closes", "Hit rate vs base", "80% range coverage", "Verdict"],
                     [_archive_cells(entry, version, err) for version, entry, err in entries],
                     numeric=(2, 3, 4)))
    _md(styles.note(
        "Each monthly retrain goes live under a new version with a fresh record, so a new model never "
        "inherits an old one's results. The old records stay here, unchanged, scored the same way."))


def render(record: list[tr.Prediction], error: str | None, table_rows: int,
           lean_threshold: float | None = None) -> None:
    """Track record section. ``record`` is newest first, as the stores return it.

    ``lean_threshold`` is the model's high-conviction cut-off (|p_up − 0.5|), for
    probabilistic models; leave it out for point forecasts.
    """
    stats = tr.summarize(record, lean_threshold)
    pending = sum(not p.is_verified for p in record)
    meta = f"{stats.n if stats else 0} VERIFIED · {pending} PENDING"
    _md(styles.section_header("Track record", meta))

    if error and not record:
        _md(styles.empty_state(
            "Track record unavailable",
            f"The prediction database is {error}. New forecasts aren't being logged until it's "
            f"back. It is retried automatically on the next refresh."))
        return
    if not record:
        _md(styles.empty_state(
            "No forecasts yet",
            "The forecast above is logged automatically against its target close and "
            "scored here once that candle closes, so every number in this section comes from "
            "forecasts made in advance."))
        return

    if stats is None:
        first = min(p.target_time for p in record)
        _md(styles.empty_state(
            "Waiting for the first close",
            f"{pending} forecast{'s' if pending != 1 else ''} logged. "
            f"The first is scored after the {_clock(first)} close."))
    else:
        _md(styles.kpi_grid(_cards(stats, lean_threshold)))
        if stats.n >= MIN_POINTS_FOR_CHART:
            st.plotly_chart(_fig_cumulative(tr.cumulative(record)), width="stretch",
                            config=styles.CHART_CONFIG)

    _md(f'<div class="qq-eyebrow" style="margin:28px 0 12px 0;">'
        f'Recent forecasts · last {min(table_rows, len(record))}</div>')
    _md(_recent_table(record, table_rows))
    _md(styles.note(METHOD_NOTE))
