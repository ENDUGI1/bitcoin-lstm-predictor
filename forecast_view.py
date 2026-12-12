# ==============================================================================
# FORECAST VIEW: rendering only.
# The model and its evaluation live in forecaster.py; tokens and HTML helpers in
# styles.py. Every block is built without blank lines, because Streamlit's
# markdown ends a raw-HTML block at the first blank line.
# ==============================================================================

from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import forecaster as fc
import styles
from styles import TOKENS

_LEAN_PILL = {
    "up":   lambda: styles.pill("Leans higher", "up", icon="arrow_up"),
    "down": lambda: styles.pill("Leans lower", "down", icon="arrow_down"),
    None:   lambda: styles.pill("No lean · coin-flip zone"),
}

DISCLAIMER = (
    "<strong style=\"color:var(--qq-text-primary);\">Not financial advice.</strong> "
    "An edge of a few points over a coin flip on short-term moves is small, can vanish when the "
    "market changes, and is smaller than typical trading costs. The model only sees price, "
    "volatility and Binance order flow, so it is blind to news and macro events. Treat it as "
    "one input, not as a signal to trade on."
)


def _md(html: str) -> None:
    st.markdown(html, unsafe_allow_html=True)


def _clock(ts: datetime) -> str:
    return f"{ts:%H:%M} UTC"


def _strong(text: str) -> str:
    return f'<strong style="color:var(--qq-text-primary);">{text}</strong>'


# ---------- The forecast ----------

def _probability_card(f: fc.Forecast, log_html: str) -> str:
    base_close = f.base_time + f.candle
    return (
        '<div class="qq-card-primary" style="height:100%;">'
        f'<div class="qq-eyebrow">CHANCE OF A HIGHER CLOSE · {_clock(f.target_time)}</div>'
        f'<div class="qq-metric-hero">{f.p_up:.1%}</div>'
        f'<div class="qq-arrow-row"><span>vs the {_clock(base_close)} close of '
        f'<span class="qq-value-to">${f.base_price:,.2f}</span></span></div>'
        f'<div style="margin-top:16px;">{_LEAN_PILL[f.lean]()}</div>'
        f'{styles.probability_gauge(f.p_up, f.lean_threshold)}'
        f'{log_html}'
        '</div>'
    )


def _scenario(mark: str, label: str, value: float) -> str:
    return (f'<div class="qq-scenario"><span class="qq-label">'
            f'<span class="qq-swatch {mark}"></span>{label}</span>'
            f'<span class="qq-value">${value:,.2f}</span></div>')


def _range_card(f: fc.Forecast, live_price: float) -> str:
    rows = "".join([
        _scenario("qq-mark-band", "90th percentile", f.high),
        _scenario("qq-mark-median", "Median", f.median),
        _scenario("qq-mark-band", "10th percentile", f.low),
        _scenario("qq-mark-base", f"From · {_clock(f.base_time + f.candle)}", f.base_price),
        _scenario("qq-mark-live", "Live now", live_price),
    ])
    return (
        '<div class="qq-card" style="height:100%;">'
        f'<div class="qq-eyebrow">WHERE THE {_clock(f.target_time)} CLOSE MAY LAND · 80% RANGE</div>'
        f'{styles.range_strip(f.low, f.high, f.median, f.base_price, live_price)}'
        f'{rows}'
        '</div>'
    )


def _reading(f: fc.Forecast, lean_stats: dict | None) -> str:
    side = "higher" if f.predicted_up else "lower"
    chance = max(f.p_up, 1 - f.p_up)
    opening = (f"The model gives the {_clock(f.target_time)} close a {_strong(f'{chance:.1%}')} "
               f"chance of finishing {side} than ${f.base_price:,.2f}, the "
               f"{_clock(f.base_time + f.candle)} close. ")
    if f.lean is None:
        view = (f"That is inside the coin-flip zone (50% ± {f.lean_threshold:.1%}): in testing, "
                f"calls this close to 50% carried no usable edge, so read it as "
                f"{_strong('no view on direction')}. ")
    elif lean_stats:
        lo, hi = lean_stats["hit_ci"]
        view = (f"That is a {_strong('high-conviction call')} by the model's own standard. "
                f"Out of sample, calls like this were right {lean_stats['hit_rate']:.1%} of the "
                f"time (95% interval {lo:.1%} – {hi:.1%}), against "
                f"{lean_stats['majority_rate']:.1%} for always calling the more frequent side. ")
    else:
        view = f"That is a {_strong('high-conviction call')} by the model's own standard. "
    spread = (f"It expects the close between ${f.low:,.0f} and ${f.high:,.0f} with 80% "
              f"probability, most likely near ${f.median:,.0f}.")
    return (
        '<div class="qq-card" style="margin-top:24px;">'
        '<div class="qq-eyebrow" style="margin-bottom:10px;">Reading</div>'
        '<div style="font-family:var(--qq-font-sans); font-size:14.5px; '
        f'color:var(--qq-text-secondary); line-height:1.65;">{opening}{view}{spread}</div>'
        '</div>'
    )


def render_forecast(forecast: fc.Forecast, live_price: float, log_html: str,
                    lean_stats: dict | None) -> None:
    """Probability card, range card, plain-language reading and the disclaimer."""
    left, right = st.columns([3, 2], gap="large")
    with left:
        _md(_probability_card(forecast, log_html))
    with right:
        _md(_range_card(forecast, live_price))
    _md(_reading(forecast, lean_stats))
    _md(styles.callout(DISCLAIMER, "warning"))


def render_unavailable(reason: str) -> None:
    _md(styles.empty_state("Forecast unavailable", reason))


# ---------- The model card ----------

def _edge_cell(points: float) -> str:
    """Hit rate minus base rate, in percentage points; the sign carries the meaning."""
    colour = "up" if points > 0 else "down"
    return f'<span style="color:var(--qq-{colour});">{points:+.1f} pts</span>'


def _fold_rows(folds: list[dict]) -> list[list[str]]:
    return [[f"{f['start']} → {f['end']}", f"{f['n']:,}", f"{f['hit_rate']:.1%}",
             f"{f['majority_rate']:.1%}", _edge_cell((f["hit_rate"] - f["majority_rate"]) * 100),
             f"{f['top_hit_rate']:.1%}", f"{f['interval_coverage']:.1%}"]
            for f in folds]


def _fig_reliability(table: list[dict]) -> go.Figure:
    """Predicted chance of a higher close against how often it happened, with 95% intervals."""
    x = [b["p_mean"] for b in table]
    y = [b["up_rate"] for b in table]
    lo = [b["ci"][0] for b in table]
    hi = [b["ci"][1] for b in table]
    span = max(abs(v - 0.5) for v in x + lo + hi) + 0.01
    lim = [0.5 - span, 0.5 + span]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="Perfectly calibrated", hoverinfo="skip",
                             line=dict(color=TOKENS["border_strong"], width=1.2, dash="dot")))
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="markers", name="Test calls, by tenth",
        error_y=dict(type="data", symmetric=False, array=[h - v for h, v in zip(hi, y)],
                     arrayminus=[v - l for v, l in zip(y, lo)], color=TOKENS["text_faint"],
                     thickness=1.2, width=0),
        marker=dict(size=10, color=TOKENS["accent"], line=dict(color=TOKENS["surface_base"], width=2)),
        customdata=[[b["n"], b["ci"][0], b["ci"][1]] for b in table],
        hovertemplate="Model said %{x:.1%}<br>Closed higher %{y:.1%} "
                      "(95%: %{customdata[1]:.1%} – %{customdata[2]:.1%})<br>"
                      "%{customdata[0]:,} calls<extra></extra>"))
    styles.style_axes(fig)
    fig.update_xaxes(range=lim, tickformat=".0%", title_text="Chance of a higher close the model gave")
    fig.update_yaxes(range=lim, tickformat=".0%", title_text="Share that closed higher")
    fig.update_layout(**styles.chart_layout(360, show_legend=True, hovermode="closest"))
    return fig


_OVERCONFIDENT = {("up", "down"): "strongest up and down calls", ("up",): "strongest up calls",
                  ("down",): "strongest down calls"}


def _recalibration_text(test: dict | None) -> str:
    """What the isotonic recalibration test found, for the calibration note."""
    if not test:
        return ""
    raw, iso = test["raw"], test["isotonic"]
    measured = (f"the gap went from {raw['gap'] * 100:.1f} to {iso['gap'] * 100:.1f} pts and the log loss "
                f"from {raw['log_loss']:.4f} to {iso['log_loss']:.4f} (lower is better) over "
                f"{test['n']:,} later test calls")
    if test["applied"]:
        return (f" These chances are recalibrated: an isotonic map fitted on earlier test windows was "
                f"applied to later ones it never saw, and {measured}. The first window was spent fitting "
                f"the map, so the scores here cover the windows after it.")
    return (f" Recalibrating with an isotonic map fitted on earlier test windows was tried on later ones "
            f"it never saw: {measured}. It did not improve both, so the model's own chances stand.")


def _calibration(table: list[dict], recalibration: dict | None = None) -> None:
    gap, chance = fc.calibration_error(table), fc.chance_gap(table)
    n = sum(b["n"] for b in table)
    _md('<div class="qq-eyebrow" style="margin:28px 0 12px 0;">Calibration · does 55% mean 55%?</div>')
    chart, text = st.columns([1.15, 1], gap="large")
    with chart:
        st.plotly_chart(_fig_reliability(table), width="stretch", config=styles.CHART_CONFIG)
    with text:
        _md(styles.kpi_grid([styles.kpi_card(
            "AVERAGE CALIBRATION GAP", f"{gap * 100:.1f} pts",
            styles.pill(f"{n:,} test calls"),
            f"A perfectly calibrated model would still<br/>show about {chance * 100:.1f} pts by chance "
            f"with this many calls")], columns=1))
        low, high = table[0], table[-1]
        reading = (f"At its most confident tenth the model said {high['p_mean']:.1%} and the close finished "
                   f"higher {high['up_rate']:.1%} of the time; at the other end it said {low['p_mean']:.1%} "
                   f"and {low['up_rate']:.1%} happened.")
        ends = fc.overconfident_ends(table)
        if ends:
            reading += (f" Its {_OVERCONFIDENT[ends]} are further off than chance explains: read them as "
                        f"closer to even than stated.")
        else:
            reading += (" Both ends sit inside their 95% intervals, so the gap is about what chance alone "
                        "produces with this many calls.")
        reading += _recalibration_text(recalibration)
        _md(styles.note(
            f"Each dot is a tenth of the test calls, grouped by the chance of a higher close the model "
            f"gave, against how often the close really finished higher, with its 95% interval. Dots on "
            f"the dotted diagonal would mean a stated chance can be taken at face value. {reading}"))


def render_model_card(model: fc.Forecaster, now: datetime, stale_after_days: int) -> None:
    """How the model was tested: walk-forward scores from training time, and its age."""
    trained = pd.Timestamp(model.trained_until).to_pydatetime()
    _md(styles.section_header("How the model is tested",
                              f"{model.version.upper()} · TRAINED TO {trained:%d %b %Y %H:%M} UTC"))
    folds = model.meta.get("walk_forward", [])
    lean = model.meta.get("lean")
    if not folds:
        _md(styles.empty_state("No evaluation on file",
                               "Retrain with scripts/train_forecaster.py to record one."))
        return

    s = fc.summarize_folds(folds)
    cards = [styles.kpi_card(
        "OUT-OF-SAMPLE HIT RATE", f"{s['hit_rate']:.1%}",
        styles.pill(f"{s['n']:,} calls"),
        f"Base rate {s['majority_rate']:.1%} · beat it in {s['folds_beating_base']} of "
        f"{s['folds']} test windows", primary=True)]
    if lean:
        lo, hi = lean["hit_ci"]
        cards.append(styles.kpi_card(
            "HIGH-CONVICTION CALLS", f"{lean['hit_rate']:.1%}",
            styles.pill(f"{lean['n']:,} calls · top {lean['share']:.0%}"),
            f"95% interval {lo:.1%} – {hi:.1%} · base rate {lean['majority_rate']:.1%}"))
    cards.append(styles.kpi_card(
        "80% RANGE COVERAGE", f"{s['interval_coverage']:.1%}", styles.pill("Target 80%"),
        f"Typical range width {s['interval_width_pct']:.2f}% of the price"))
    cards.append(styles.kpi_card(
        "MEDIAN VS NO-CHANGE", f"{s['mae_skill']:+.2%}", styles.pill("Error removed"),
        f"Near zero is expected: a {fc.interval_key(model.candle)} close is close to a random walk, so the value "
        "is in the probability and the range, not a point price"))
    _md(styles.kpi_grid(cards, columns=len(cards)))

    _md('<div class="qq-eyebrow" style="margin:28px 0 12px 0;">Walk-forward test windows</div>')
    _md(styles.table(["Test window", "Calls", "Hit rate", "Base rate", "Edge", "Top fifth",
                      "In 80% range"], _fold_rows(folds), numeric=(1, 2, 3, 4, 5, 6)))
    if model.meta.get("reliability"):
        _calibration(model.meta["reliability"], model.meta.get("recalibration"))

    age_days = (now - trained).days
    if age_days > stale_after_days:
        _md(styles.callout(
            f"<strong>Trained {age_days} days ago.</strong> Patterns in short-horizon returns fade, "
            f"so the scores above may no longer hold. Retrain with "
            f"<code>python scripts/train_forecaster.py --timeframe {fc.interval_key(model.candle)}</code>.",
            "warning"))
    _md(styles.note(
        f"Gradient-boosted trees read {len(model.features)} features from finished candles: "
        f"returns over 1 to 96 candles ({fc.interval_key(model.candle)} each), volatility, candle range and body, RSI, MACD, distance from EMAs, time of day, "
        "and Binance order flow (the share of volume bought by takers, trade counts). One model "
        "gives the chance of a higher close, three more give the 10th, 50th and 90th percentile "
        "of the return. Each test window is scored by a model trained only on data before it, "
        "the way the forecast is used live; settings were chosen on the older windows. The live "
        "track record above is the number to trust."))
