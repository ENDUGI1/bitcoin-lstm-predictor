# ==============================================================================
# INTEL VIEWS — Market pulse · Liquidity · Toolkit
# Rendering only. Data + maths live in market_intel.py; tokens in styles.py.
# Each view fetches only what it shows, in parallel, and degrades card-by-card
# when a source is down.
# ==============================================================================

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import market_intel as mi
import styles
from styles import ICONS, PLOTLY_AXIS, PLOTLY_MONO, PLOTLY_THEME, TOKENS

CHART_CONFIG = {"displayModeBar": False}

# Single-hue terracotta ramp, monotone in lightness (validated: hue spread 5°).
# Zero is transparent so empty price space reads as "nothing here". Stops are
# pushed toward the top (a gamma curve in colour space, data untouched) so only
# genuinely large clusters glow and the background stays quiet.
HEAT_SCALE = [
    [0.00, "rgba(15,16,17,0)"],
    [0.10, "#1E1715"],
    [0.40, "#4A2A20"],
    [0.70, "#9A4C34"],
    [0.88, "#E07856"],
    [1.00, "#F6D2C2"],
]


# ==============================================================================
# Formatting + small helpers
# ==============================================================================

def _md(html: str):
    st.markdown(html, unsafe_allow_html=True)


def _usd(x, d=0):
    if x is None or not np.isfinite(x):
        return "—"
    return f"${x:,.{d}f}"


def _big(x):
    if x is None or not np.isfinite(x):
        return "—"
    a = abs(x)
    if a >= 1e9:
        return f"${x / 1e9:,.2f}B"
    if a >= 1e6:
        return f"${x / 1e6:,.1f}M"
    if a >= 1e3:
        return f"${x / 1e3:,.1f}K"
    return f"${x:,.0f}"


def _frac(x, d=1, signed=True):
    """0.093 → '+9.3%'"""
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x * 100:+.{d}f}%" if signed else f"{x * 100:.{d}f}%"


def _pct(x, d=2, signed=True):
    """9.3 → '+9.30%'"""
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:+.{d}f}%" if signed else f"{x:.{d}f}%"


def _ordinal(n: int) -> str:
    if 11 <= n % 100 <= 13:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def _eyebrow_row(text: str, top: int = 28):
    _md(f'<div class="qq-eyebrow" style="margin:{top}px 0 12px 0;">{text}</div>')


def _layout(height, show_legend=False, **extra):
    lay = {**PLOTLY_THEME, "height": height, "showlegend": show_legend}
    lay.update(extra)
    return lay


def _style_axes(fig):
    """Apply the shared axis style to every axis (works for plain and subplot figures)."""
    fig.update_xaxes(**PLOTLY_AXIS)
    fig.update_yaxes(**PLOTLY_AXIS)


def _style_titles(fig):
    """Subplot titles as left-aligned mono eyebrows. Call right after make_subplots."""
    fig.update_annotations(font=dict(family=PLOTLY_MONO, size=10, color=TOKENS["text_muted"]),
                           xanchor="left", x=0)


def _band_label(fig, text, y, row, col=1):
    fig.add_annotation(text=text, xref="x domain", yref="y",
                       x=0.005, y=y, xanchor="left", yanchor="middle", showarrow=False,
                       font=dict(family=PLOTLY_MONO, size=9, color=TOKENS["text_faint"]),
                       row=row, col=col)


def _segmented(label, options, default, key):
    """Segmented control that never ends up with nothing selected."""
    value = st.segmented_control(label, options, default=default, key=key,
                                 label_visibility="collapsed")
    return value if value is not None else default


def _naive_utc(idx):
    return idx.tz_convert(None) if getattr(idx, "tz", None) is not None else idx


def _unavailable(source: str, reason: str):
    _md(styles.empty_state("Source unavailable",
                           f"{source} — {reason}. It will be retried automatically on the next refresh."))


# ==============================================================================
# VIEW · MARKET PULSE
# ==============================================================================

def render_market_pulse():
    with st.spinner("Loading sentiment, on-chain and derivatives data…"):
        res = mi.run_parallel({
            "fng": mi.fetch_fear_greed,
            "onchain": mi.fetch_onchain_history,
            "deriv": mi.fetch_derivatives,
            "oi": mi.fetch_oi_history,
            "ls": mi.fetch_long_short,
            "k1h": lambda: mi.fetch_klines("1h", 720),
        })
    fng, fng_err = res["fng"]
    oc, oc_err = res["onchain"]
    dv, dv_err = res["deriv"]
    oi_pack, oi_err = res["oi"]
    ls_pack, ls_err = res["ls"]
    k1h, _ = res["k1h"]

    now = datetime.now(timezone.utc)
    live = sum(err is None for _, err in res.values())
    _md(styles.page_header(
        eyebrow_text="Bitcoin · market regime",
        title="Market regime, at a glance.",
        subtitle="Sentiment, on-chain valuation and derivatives positioning: the slow-moving "
                 "context a 15-minute model cannot see.",
        meta_html=f"<div>{now:%H:%M} UTC</div><div>{live}/{len(res)} sources live</div>",
    ))

    fng_now = int(fng["value"].iloc[-1]) if fng is not None else None
    fng_label = fng["label"].iloc[-1] if fng is not None else None
    mvrv_now = float(oc["mvrv"].iloc[-1]) if oc is not None else None
    mvrv_pct = float((oc["mvrv"] <= mvrv_now).mean()) if oc is not None else None
    mayer_s = oc["mayer"].dropna() if oc is not None else pd.Series(dtype=float)
    mayer_now = float(mayer_s.iloc[-1]) if len(mayer_s) else None
    funding_ann = dv["funding_ann"] if dv is not None else None

    _temperature_card(fng_now, fng_label, mvrv_now, mvrv_pct, mayer_now, funding_ann)
    _section_sentiment(fng, fng_err, oc)
    _section_valuation(oc, oc_err, mvrv_now, mvrv_pct, mayer_now)
    _section_derivatives(dv, dv_err, oi_pack, oi_err, ls_pack, ls_err, k1h)

    _md(styles.callout(
        "<strong>Context, not advice.</strong> Every figure on this page describes the market or "
        "summarises what followed similar readings in the past. Past cycles are a small sample "
        "and do not guarantee the next one.", "warning"))


# ---------- Temperature ----------

_TEMP_READING = {
    "Cold": "Most lenses point the same way: a fearful crowd, price near or under holders' cost "
            "basis, little leverage. Conditions like these have clustered around past cycle lows. "
            "They have also lasted for months.",
    "Cool": "Leaning cold. Risk appetite is subdued and no lens shows excess.",
    "Neutral": "Mixed. No lens sits at an extreme, so this is context rather than conviction.",
    "Warm": "Leaning hot. Risk appetite and leverage are building; watch funding and sentiment "
            "for signs of stretch.",
    "Hot": "Most lenses run hot: euphoric sentiment, rich valuation, expensive leverage. Past "
           "cycle tops formed in conditions like these, and so did months of further upside.",
}


def _tone(score):
    if score <= -0.33:
        return "up", "Cold"
    if score >= 0.33:
        return "accent", "Hot"
    return "neutral", "Neutral"


def _temperature_card(fng_now, fng_label, mvrv_now, mvrv_pct, mayer_now, funding_ann):
    _md(styles.section_header("Market temperature", "COMPOSITE · 4 LENSES"))
    t = mi.market_temperature(fng_now, mvrv_pct, funding_ann, mayer_now)
    if t["score"] is None:
        _md(styles.empty_state("Not enough data", "None of the four inputs could be loaded right now."))
        return

    detail = {
        "Sentiment": f"Fear &amp; Greed {fng_now} · {fng_label}" if fng_now is not None else "",
        "Valuation": f"MVRV {mvrv_now:.2f} · {_ordinal(round(mvrv_pct * 100))} pct" if mvrv_now else "",
        "Leverage": f"Funding {funding_ann * 100:+.1f}% / yr" if funding_ann is not None else "",
        "Trend": f"Price {mayer_now:.2f}× its 200-day avg" if mayer_now else "",
    }
    rows = ""
    for name, score in t["parts"]:
        variant, tag = _tone(score)
        rows += (
            '<div class="qq-scenario">'
            f'  <span class="qq-label">{name}</span>'
            '  <span style="display:flex; align-items:center; gap:10px;">'
            f'    <span style="color:var(--qq-text-secondary);">{detail[name]}</span>'
            f'    {styles.pill(tag, variant)}'
            '  </span>'
            '</div>'
        )
    label = t["label"]
    variant = "up" if label in ("Cold", "Cool") else "accent" if label in ("Warm", "Hot") else "neutral"
    _md(f"""
        <div class="qq-card-primary">
          <div class="qq-split">
            <div>
              <div class="qq-eyebrow">Temperature · 0 cold → 100 hot</div>
              <div style="display:flex; align-items:baseline; gap:12px; margin-top:6px;">
                <div class="qq-metric-hero" style="margin:0;">{t['score']:.0f}</div>
                {styles.pill(label, variant)}
              </div>
              {styles.scale_bar(t['score'], ("Cold", "Cool", "Neutral", "Warm", "Hot"))}
              <div class="qq-note">{_TEMP_READING[label]}
                A descriptive blend of {len(t['parts'])} lenses, each scaled to −1…+1 and averaged.
                It is not a trade signal.</div>
            </div>
            <div>
              <div class="qq-eyebrow" style="margin-bottom:6px;">Lenses</div>
              {rows}
            </div>
          </div>
        </div>
    """)


# ---------- Sentiment ----------

def _fig_fng(fng: pd.DataFrame, price: pd.Series | None, days):
    f = fng if days is None else fng.iloc[-days:]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.4, 0.6],
                        subplot_titles=("BTC PRICE  ·  USD", "FEAR & GREED INDEX"))
    _style_titles(fig)
    x = _naive_utc(f.index)
    if price is not None:
        p = price.reindex(f.index)
        fig.add_trace(go.Scatter(x=x, y=p.values, mode="lines", name="BTC",
                                 line=dict(color=TOKENS["text_secondary"], width=1.4),
                                 hovertemplate="$%{y:,.0f}<extra>BTC</extra>"), row=1, col=1)
    fig.add_hrect(y0=0, y1=25, fillcolor=TOKENS["up_soft"], line_width=0, layer="below",
                  row=2, col=1, exclude_empty_subplots=False)
    fig.add_hrect(y0=75, y1=100, fillcolor=TOKENS["accent_soft"], line_width=0, layer="below",
                  row=2, col=1, exclude_empty_subplots=False)
    fig.add_trace(go.Scatter(x=x, y=f["value"], mode="lines", name="Fear & Greed",
                             customdata=f["label"],
                             line=dict(color=TOKENS["text_primary"], width=1.4),
                             hovertemplate="%{y} · %{customdata}<extra>F&G</extra>"), row=2, col=1)
    fig.add_trace(go.Scatter(x=[x[-1]], y=[f["value"].iloc[-1]], mode="markers", hoverinfo="skip",
                             marker=dict(size=9, color=TOKENS["accent"],
                                         line=dict(color=TOKENS["surface_base"], width=2))),
                  row=2, col=1)
    _band_label(fig, "EXTREME GREED", 87, row=2)
    _band_label(fig, "EXTREME FEAR", 12, row=2)
    _style_axes(fig)
    fig.update_yaxes(tickprefix="$", row=1, col=1)
    if days is None or days > 400:
        fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(range=[0, 100], tickvals=[0, 25, 50, 75, 100], row=2, col=1)
    fig.update_layout(**_layout(440))
    return fig


def _section_sentiment(fng, err, oc):
    _md(styles.section_header("Sentiment", "CRYPTO FEAR &amp; GREED · DAILY"))
    if fng is None:
        _unavailable("alternative.me", err)
        return

    now_v, now_l = int(fng["value"].iloc[-1]), fng["label"].iloc[-1]

    def ago(days):
        s = fng.loc[: fng.index[-1] - pd.Timedelta(days=days)]
        return f"{int(s['value'].iloc[-1])} · {s['label'].iloc[-1]}" if len(s) else "—"

    left, right = st.columns([1, 2.3], gap="large")
    with left:
        variant = "up" if now_v < 45 else "accent" if now_v > 55 else "neutral"
        sub = styles.pill(now_l, variant) + styles.scale_bar(now_v, ("Fear", "", "Neutral", "", "Greed"))
        foot = (f"Yesterday&nbsp;&nbsp;{ago(1)}<br/>Last week&nbsp;&nbsp;{ago(7)}<br/>"
                f"Last month&nbsp;&nbsp;{ago(30)}")
        _md(styles.kpi_card(f"TODAY · {fng.index[-1]:%d %b %Y}", f"{now_v}", sub, foot, primary=True))
        _md(styles.note("0 = extreme fear, 100 = extreme greed. Blends volatility, momentum, "
                        "social activity, dominance and search trends."))
    with right:
        win = _segmented("Fear & Greed window", ["90D", "1Y", "All"], "1Y", "fng_window")
        days = {"90D": 90, "1Y": 365, "All": None}[win]
        st.plotly_chart(_fig_fng(fng, oc["price"] if oc is not None else None, days),
                        use_container_width=True, config=CHART_CONFIG)

    if oc is None:
        return
    stats = mi.fng_bucket_stats(fng, oc["price"])
    rows, classes = [], []
    for _, r in stats.iterrows():
        rows.append([r["Regime"], f"{int(r['Days']):,}",
                     _frac(r["Median 30D"]), _frac(r["Positive 30D"], 0, False),
                     _frac(r["Median 90D"]), _frac(r["Positive 90D"], 0, False)])
        classes.append("qq-row-hl" if r["Regime"] == now_l else "")
    _eyebrow_row("What followed, historically · BTC forward return by regime")
    _md(styles.table(["Regime", "Days", "Median 30D", "Higher after 30D", "Median 90D",
                      "Higher after 90D"], rows, numeric=(1, 2, 3, 4, 5), row_classes=classes))

    s = stats.set_index("Regime")
    ef, eg = s.loc["Extreme Fear"], s.loc["Extreme Greed"]
    edge = max(abs(ef["Positive 30D"] - 0.5), abs(eg["Positive 30D"] - 0.5))
    verdict = ("On its own, sentiment has been a weak timing tool: read it as context, not a trigger."
               if edge < 0.12 else
               "Sentiment has carried some signal, but the sample is short and regimes cluster.")
    _md(styles.note(
        f"Since {fng.index[0]:%b %Y}, an <strong>Extreme Fear</strong> day was followed by a higher "
        f"price 30 days later <strong>{ef['Positive 30D']:.0%}</strong> of the time (median "
        f"{_frac(ef['Median 30D'])}); for <strong>Extreme Greed</strong> it was "
        f"<strong>{eg['Positive 30D']:.0%}</strong> (median {_frac(eg['Median 30D'])}). {verdict} "
        f"Consecutive days overlap, so they are not independent samples. Your current regime is highlighted."))
    _md(styles.source_line("SOURCE · ALTERNATIVE.ME FEAR &amp; GREED · PRICES COINMETRICS"))


# ---------- Valuation ----------

def _fig_mvrv(oc: pd.DataFrame, years):
    d = oc if years is None else oc.loc[oc.index[-1] - pd.DateOffset(years=years):]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        row_heights=[0.5, 0.5],
                        subplot_titles=("BTC PRICE  ·  LOG SCALE", "MVRV RATIO"))
    _style_titles(fig)
    x = _naive_utc(d.index)
    fig.add_trace(go.Scatter(x=x, y=d["price"], mode="lines", name="BTC price",
                             line=dict(color=TOKENS["text_secondary"], width=1.3),
                             hovertemplate="$%{y:,.0f}<extra>BTC</extra>"), row=1, col=1)
    under = d["price"].where(d["mvrv"] < 1)
    fig.add_trace(go.Scatter(x=x, y=under, mode="lines", name="Days with MVRV below 1",
                             line=dict(color=TOKENS["up"], width=2.2), connectgaps=False,
                             hoverinfo="skip"), row=1, col=1)
    top = max(4.0, float(d["mvrv"].max()) * 1.05)
    fig.add_hrect(y0=0, y1=1, fillcolor=TOKENS["up_soft"], line_width=0, layer="below",
                  row=2, col=1, exclude_empty_subplots=False)
    fig.add_hrect(y0=3, y1=top, fillcolor=TOKENS["accent_soft"], line_width=0, layer="below",
                  row=2, col=1, exclude_empty_subplots=False)
    fig.add_hline(y=1, line_width=1, line_color=TOKENS["border_strong"], row=2, col=1,
                  exclude_empty_subplots=False)
    fig.add_trace(go.Scatter(x=x, y=d["mvrv"], mode="lines", name="MVRV",
                             line=dict(color=TOKENS["text_primary"], width=1.3),
                             hovertemplate="%{y:.2f}<extra>MVRV</extra>", showlegend=False),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=[x[-1]], y=[d["mvrv"].iloc[-1]], mode="markers", hoverinfo="skip",
                             showlegend=False,
                             marker=dict(size=9, color=TOKENS["accent"],
                                         line=dict(color=TOKENS["surface_base"], width=2))),
                  row=2, col=1)
    lo = max(0.0, min(0.4, float(d["mvrv"].min()) * 0.9))
    _band_label(fig, "BELOW 1 · PRICE UNDER COST BASIS", (lo + 1) / 2, row=2)
    _band_label(fig, "ABOVE 3 · HISTORICALLY OVERHEATED", min(top, 3.6), row=2)
    _style_axes(fig)
    fig.update_yaxes(type="log", tickprefix="$", row=1, col=1)
    fig.update_yaxes(range=[lo, top], row=2, col=1)
    fig.update_layout(**_layout(500, show_legend=True, legend=dict(
        orientation="h", y=1.07, x=1, xanchor="right", bgcolor="rgba(0,0,0,0)",
        font=dict(family=PLOTLY_MONO, size=10, color=TOKENS["text_muted"]))))
    # Only the price-panel traces belong in the legend.
    fig.data[0].showlegend = False
    return fig


def _section_valuation(oc, err, mvrv_now, mvrv_pct, mayer_now):
    _md(styles.section_header("Valuation · MVRV", "COINMETRICS · DAILY CLOSE"))
    if oc is None:
        _unavailable("CoinMetrics community API", err)
        return

    last = oc.iloc[-1]
    realized = last["price"] / last["mvrv"]
    zone = mi.mvrv_zone_label(mvrv_now)
    zone_variant = "up" if mvrv_now < 1 else "accent" if mvrv_now >= 3 else "neutral"
    pct_int = round(mvrv_pct * 100)

    gap = (last["price"] / realized - 1) * 100
    if pct_int <= 10:
        decile = ("Bottom decile", "up")
    elif pct_int >= 90:
        decile = ("Top decile", "accent")
    else:
        decile = ("Mid-range", "neutral")
    cards = [
        styles.kpi_card("MVRV RATIO", f"{mvrv_now:.2f}", styles.pill(zone, zone_variant),
                        f"NUPL {last['nupl']:+.2f}<br/>as of {oc.index[-1]:%d %b %Y}", primary=True),
        styles.kpi_card("REALIZED PRICE", _usd(realized),
                        styles.pill(f"Spot {_pct(gap, 1)}", "up" if gap < 0 else "neutral"),
                        "The average price at which<br/>every coin last moved on-chain"),
        styles.kpi_card("HISTORICAL PERCENTILE", _ordinal(pct_int), styles.pill(*decile),
                        f"vs {len(oc):,} daily readings<br/>since {oc.index[0]:%Y}"),
    ]
    if mayer_now:
        cards.append(styles.kpi_card(
            "MAYER MULTIPLE", f"{mayer_now:.2f}×",
            styles.pill("Below 200D avg" if mayer_now < 1 else "Above 200D avg",
                        "up" if mayer_now < 1 else "neutral"),
            "Price ÷ 200-day simple<br/>moving average"))
    _md(styles.kpi_grid(cards))

    _md('<div style="height:20px"></div>')
    _md(styles.callout(
        "<strong>What MVRV measures.</strong> Market value divided by realized value, where "
        "realized value prices every coin at the moment it last moved on-chain, a proxy for what "
        "holders paid. Above 1, the average holder sits on a profit; below 1, the average holder is "
        f"underwater because price trades under the network's aggregate cost basis (about "
        f"<strong>{_usd(realized)}</strong> today)."))

    win = _segmented("MVRV window", ["1Y", "4Y", "All"], "All", "mvrv_window")
    st.plotly_chart(_fig_mvrv(oc, {"1Y": 1, "4Y": 4, "All": None}[win]),
                    use_container_width=True, config=CHART_CONFIG)

    _eyebrow_row("What followed, historically · BTC forward return by MVRV zone")
    sample = _segmented("MVRV sample", ["Since 2014", "Full history"], "Since 2014", "mvrv_sample")
    since = None if sample == "Full history" else "2014-01-01"
    zs = mi.mvrv_zone_stats(oc, since=since)
    rows, classes = [], []
    for _, r in zs.iterrows():
        rows.append([r["Zone"], f"{int(r['Days']):,}", f"{int(r['Episodes'])}",
                     _frac(r["Median 180D"], 0), _frac(r["Median 365D"], 0),
                     _frac(r["Positive 365D"], 0, False), _frac(r["Median worst 365D"], 0)])
        classes.append("qq-row-hl" if r["Zone"] == zone else "")
    _md(styles.table(["Zone", "Days", "Episodes", "Median 180D", "Median 365D",
                      "Higher after 365D", "Median worst dip"],
                     rows, numeric=(1, 2, 3, 4, 5, 6), row_classes=classes))

    start = "January 2014" if since else f"{oc.index[0]:%B %Y}"
    b = zs.set_index("Zone").loc["Below 1.0"]
    days, episodes = int(b["Days"]), int(b["Episodes"])
    if days > 0:
        answer = (
            f"<strong>Is buying below MVRV 1 a good idea?</strong> Historically it has been one of the "
            f"better starting points. Since {start}, BTC closed below MVRV 1 on <strong>{days:,} days</strong> "
            f"across <strong>{episodes} separate episodes</strong>, and 365 days later price was higher "
            f"<strong>{b['Positive 365D']:.0%}</strong> of the time (median {_frac(b['Median 365D'], 0)}). "
            f"Two caveats matter more than the headline. Entries were rarely the exact bottom: the "
            f"median worst dip inside those twelve months was <strong>{_frac(b['Median worst 365D'], 0)}</strong>, "
            f"and some episodes lasted many months. And {episodes} episodes is a tiny sample. It "
            f"describes past cycles; it does not promise the next one. Educational context, not financial advice."
        )
    else:
        answer = "MVRV has not closed below 1 in the selected sample."
    _md('<div style="height:16px"></div>')
    _md(styles.callout(answer, "accent"))
    _md(styles.note("Days are counted when their full forward window exists; episodes are runs of "
                    "zone days separated by more than 30 days. The highlighted row is today's zone."))
    _md(styles.source_line("SOURCE · COINMETRICS COMMUNITY API · CapMVRVCur, PriceUSD"))


# ---------- Derivatives ----------

def _fig_oi(oi: pd.DataFrame, src: str, k1h: pd.DataFrame | None):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        row_heights=[0.5, 0.5],
                        subplot_titles=("BTC PRICE  ·  1H CLOSE",
                                        f"OPEN INTEREST  ·  {src.upper()} BTC CONTRACTS  ·  USD"))
    _style_titles(fig)
    if k1h is not None:
        p = k1h["Close"].loc[oi.index[0]:]
        fig.add_trace(go.Scatter(x=_naive_utc(p.index), y=p.values, mode="lines",
                                 line=dict(color=TOKENS["text_secondary"], width=1.3),
                                 hovertemplate="$%{y:,.0f}<extra>BTC</extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=_naive_utc(oi.index), y=oi["oi_usd"] / 1e9, mode="lines",
                             line=dict(color=TOKENS["text_primary"], width=1.4),
                             hovertemplate="$%{y:.2f}B<extra>Open interest</extra>"), row=2, col=1)
    _style_axes(fig)
    fig.update_yaxes(tickprefix="$", row=1, col=1)
    fig.update_yaxes(tickprefix="$", ticksuffix="B", row=2, col=1)
    fig.update_layout(**_layout(420))
    return fig


def _funding_read(ann):
    if ann < 0:
        return "Shorts paying", "neutral", "Shorts are paying longs to hold their positions: positioning leans bearish."
    if ann < 0.10:
        return "Neutral carry", "neutral", "Funding sits at or below its long-run neutral of about 10% a year: leverage is not stretched."
    if ann < 0.30:
        return "Longs paying up", "warning", "Longs are paying a premium to stay in: leverage is building."
    return "Crowded longs", "warning", "Longs pay a steep premium. Crowded long leverage has historically made price fragile to flushes."


def _funding_card(dv, err):
    if dv is None:
        return styles.unavailable_card("FUNDING", err), None
    tag, variant, text = _funding_read(dv["funding_ann"])
    card = styles.kpi_card("FUNDING · OI-WEIGHTED", f"{dv['funding_8h'] * 100:+.4f}%",
                           styles.pill(tag, variant, "alert" if variant == "warning" else None),
                           f"per 8h · {dv['funding_ann'] * 100:+.1f}% annualized<br/>"
                           "positive: longs pay shorts", primary=True)
    return card, text


def _open_interest_card(dv, err):
    if dv is None:
        return styles.unavailable_card("OPEN INTEREST", err), None
    n = len(dv["venues"])
    card = styles.kpi_card("OPEN INTEREST", _big(dv["total_oi"]),
                           styles.pill(f"{n} venue{'s' if n != 1 else ''}", "neutral"),
                           "Sum across the venues<br/>reachable right now")
    return card, None


def _oi_change_card(oi_pack, err):
    if oi_pack is None:
        return styles.unavailable_card("OI CHANGE · 24H", err), None
    oi, src = oi_pack
    s = oi["oi_usd"]
    chg = (s.iloc[-1] / s.iloc[-25] - 1) * 100 if len(s) > 25 else float("nan")
    rising = chg >= 0
    card = styles.kpi_card("OI CHANGE · 24H", _pct(chg, 1),
                           styles.pill("Leverage added" if rising else "Leverage removed",
                                       "neutral", "arrow_up" if rising else "arrow_down"),
                           f"{src} · 30-day range<br/>{_big(s.min())} – {_big(s.max())}")
    return card, None


LONG_CROWDED_PCT, SHORT_CROWDED_PCT = 65.0, 40.0


def _long_short_card(ls_pack, err):
    if ls_pack is None:
        return styles.unavailable_card("LONG / SHORT", err), None
    ls, src = ls_pack
    ratio, long_pct = float(ls["ratio"].iloc[-1]), float(ls["long_pct"].iloc[-1])
    card = styles.kpi_card("LONG / SHORT · ACCOUNTS", f"{ratio:.2f}",
                           styles.pill(f"{long_pct:.0f}% of accounts long", "neutral"),
                           f"{src} · counts accounts,<br/>not position size")
    text = None
    if long_pct >= LONG_CROWDED_PCT:
        text = (f"About {long_pct:.0f}% of trader accounts are long: the crowd leans long, so "
                "long liquidations below price carry more fuel.")
    elif long_pct <= SHORT_CROWDED_PCT:
        text = (f"Only {long_pct:.0f}% of trader accounts are long: the crowd leans short, so a "
                "squeeze through short liquidations above price is the larger risk.")
    return card, text


def _venue_table(dv) -> str:
    rows, classes = [], []
    for venue, r in dv["venues"].sort_values("oi_usd", ascending=False).iterrows():
        rows.append([venue, f"{r['funding_8h'] * 100:+.4f}%", f"{r['funding_ann'] * 100:+.1f}%",
                     _big(r["oi_usd"]), f"{r['premium_pct']:+.3f}%",
                     f"Live · funds every {r['interval']}"])
        classes.append("")
    for venue, why in dv["failed"].items():
        rows.append([venue, "—", "—", "—", "—", why])
        classes.append("qq-row-muted")
    return styles.table(["Venue", "Funding / 8h", "Annualized", "Open interest",
                         "Mark vs index", "Status"],
                        rows, numeric=(1, 2, 3, 4), row_classes=classes)


def _section_derivatives(dv, dv_err, oi_pack, oi_err, ls_pack, ls_err, k1h):
    _md(styles.section_header("Derivatives · positioning", "PERPETUAL FUTURES · LIVE"))
    built = [_funding_card(dv, dv_err), _open_interest_card(dv, dv_err),
             _oi_change_card(oi_pack, oi_err), _long_short_card(ls_pack, ls_err)]
    _md(styles.kpi_grid([card for card, _ in built]))

    if dv is not None:
        _eyebrow_row("Funding and open interest by venue")
        _md(_venue_table(dv))
    reading = [text for _, text in built if text]
    if reading:
        _md(styles.note(" ".join(reading)))

    if oi_pack is not None:
        _eyebrow_row("Open interest · last 30 days")
        st.plotly_chart(_fig_oi(oi_pack[0], oi_pack[1], k1h), use_container_width=True,
                        config=CHART_CONFIG)
        _md(styles.note("Rising open interest with rising price means new longs are driving the "
                        "move; rising open interest into falling price means new shorts. Falling "
                        "open interest is positions closing, often through liquidations."))
    _md(styles.source_line("SOURCES · BINANCE · OKX · BYBIT · HYPERLIQUID PUBLIC APIS · "
                           "HYPERLIQUID FUNDS HOURLY, SHOWN AS AN 8H EQUIVALENT"))


# ==============================================================================
# VIEW · LIQUIDITY
# ==============================================================================

def _fig_liquidation(h: dict):
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.8, 0.2],
                        horizontal_spacing=0.012)
    times = _naive_utc(h["times"])
    fig.add_trace(go.Heatmap(
        x=times, y=h["centers"], z=np.round(h["heat"].T, 3).astype(np.float32),
        colorscale=HEAT_SCALE, zmin=0, zmax=1,
        zsmooth="best",
        colorbar=dict(thickness=8, len=0.5, x=1.015, y=0.5, outlinewidth=0,
                      tickvals=[0, 0.5, 1], ticktext=["Low", "", "High"],
                      tickfont=dict(family=PLOTLY_MONO, size=10, color=TOKENS["text_muted"])),
        hovertemplate="%{x|%d %b %H:%M} UTC<br>$%{y:,.0f}<br>Intensity %{z:.0%}<extra></extra>",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(x=times, y=h["close"], mode="lines", name="BTC close",
                             line=dict(color=TOKENS["text_primary"], width=1.3),
                             hovertemplate="Close $%{y:,.0f}<extra></extra>"), row=1, col=1)

    c, ref = h["centers"], h["ref"]
    below = c < ref
    fig.add_trace(go.Bar(y=c[below], x=h["long_now"][below], orientation="h",
                         name="Long liquidations", marker=dict(color=TOKENS["up"], line_width=0),
                         hovertemplate="$%{y:,.0f} · %{x:.0%}<extra>Longs</extra>"), row=1, col=2)
    fig.add_trace(go.Bar(y=c[~below], x=h["short_now"][~below], orientation="h",
                         name="Short liquidations", marker=dict(color=TOKENS["down"], line_width=0),
                         hovertemplate="$%{y:,.0f} · %{x:.0%}<extra>Shorts</extra>"), row=1, col=2)
    fig.add_hline(y=ref, line_width=1, line_dash="dot", line_color=TOKENS["border_strong"],
                  annotation_text=f"${ref:,.0f}", annotation_position="top right",
                  annotation_font=dict(family=PLOTLY_MONO, size=10, color=TOKENS["text_secondary"]),
                  row=1, col=2)

    _style_axes(fig)
    span = max(ref - h["low"].min(), h["high"].max() - ref, ref * 0.06) * 1.25
    y_lo, y_hi = max(c[0], ref - span), min(c[-1], ref + span)
    fig.update_yaxes(range=[y_lo, y_hi], tickprefix="$", tickformat=",.0f", row=1, col=1)
    fig.update_xaxes(tickformat=".0%", showgrid=False, row=1, col=2)
    fig.update_layout(**_layout(
        560, show_legend=True, hovermode="closest", bargap=0.1,
        legend=dict(orientation="h", y=1.03, x=0, xanchor="left", yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)",
                    font=dict(family=PLOTLY_MONO, size=10, color=TOKENS["text_muted"])),
        margin=dict(l=64, r=56, t=40, b=36)))
    return fig


def _fig_depth(dp: dict):
    c, mid = dp["centers"], dp["mid"]
    below = c < mid
    fig = go.Figure()
    fig.add_trace(go.Bar(y=c[below], x=dp["bid_usd"][below] / 1e6, orientation="h", name="Bids",
                         marker=dict(color=TOKENS["up"], line_width=0),
                         hovertemplate="$%{y:,.0f}<br>$%{x:.2f}M resting<extra>Bids</extra>"))
    fig.add_trace(go.Bar(y=c[~below], x=dp["ask_usd"][~below] / 1e6, orientation="h", name="Asks",
                         marker=dict(color=TOKENS["down"], line_width=0),
                         hovertemplate="$%{y:,.0f}<br>$%{x:.2f}M resting<extra>Asks</extra>"))
    fig.add_hline(y=mid, line_width=1, line_dash="dot", line_color=TOKENS["border_strong"],
                  annotation_text=f"MID ${mid:,.0f}", annotation_position="top right",
                  annotation_font=dict(family=PLOTLY_MONO, size=10, color=TOKENS["text_secondary"]))
    _style_axes(fig)
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(tickprefix="$", ticksuffix="M", title=dict(text="Resting notional per bucket"))
    fig.update_layout(**_layout(
        460, show_legend=True, hovermode="closest", bargap=0.12,
        legend=dict(orientation="h", y=1.02, x=0, xanchor="left", yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)",
                    font=dict(family=PLOTLY_MONO, size=10, color=TOKENS["text_muted"])),
        margin=dict(l=64, r=24, t=36, b=48)))
    return fig


@dataclass(frozen=True)
class LiquidityData:
    window: str
    heat: dict | None
    heat_err: str | None
    depth_range: str
    depth: dict | None
    depth_err: str | None


HEAT_WINDOWS = {"3D": 72, "7D": 168, "14D": 336}
# Wider bins on longer windows keep the heatmap payload light (Plotly 5 ships JSON).
HEAT_BIN_PCT = {"3D": 0.0012, "7D": 0.0015, "14D": 0.0025}
DEPTH_RANGES = {"±0.5%": 0.5, "±1%": 1.0, "±2%": 2.0}
IMBALANCE_TILT_PCT = 10.0


def _load_liquidity() -> LiquidityData:
    with st.spinner("Loading order book and positioning data…"):
        res = mi.run_parallel({
            "k1h": lambda: mi.fetch_klines("1h", 720),
            "oi": mi.fetch_oi_history,
            "book": mi.fetch_order_book,
        })
    k1h, k_err = res["k1h"]
    oi_pack, _ = res["oi"]
    book, b_err = res["book"]

    # The window/range controls render further down the page; Streamlit has already
    # written their latest value into session state before this rerun started.
    window = st.session_state.get("liq_window") or "7D"
    depth_range = st.session_state.get("depth_range") or "±1%"

    heat = None
    if k1h is not None:
        heat = mi.liquidation_heatmap(k1h.iloc[-HEAT_WINDOWS[window]:],
                                      oi_pack[0] if oi_pack else None,
                                      bin_pct=HEAT_BIN_PCT[window])
    depth = mi.depth_profile(book, DEPTH_RANGES[depth_range]) if book is not None else None
    return LiquidityData(window, heat, k_err, depth_range, depth, b_err)


def render_liquidity():
    data = _load_liquidity()
    _liquidity_header(data)
    _liquidity_kpis(data)
    _section_liquidation_heatmap(data)
    _section_order_book(data)


def _liquidity_header(data: LiquidityData):
    now = datetime.now(timezone.utc)
    method = "—"
    if data.heat:
        method = "open-interest Δ" if data.heat["method"] == "oi" else "volume"
    _md(styles.page_header(
        eyebrow_text="Bitcoin · liquidity",
        title="Where the liquidity sits.",
        subtitle="Estimated liquidation clusters from leveraged positions, and the resting bids "
                 "and asks on the order book: the levels price tends to get pulled toward, or stall at.",
        meta_html=f"<div>{now:%H:%M:%S} UTC</div><div>Heatmap weighting · {method}</div>",
    ))


def _cluster_card(data: LiquidityData, side: str, primary: bool) -> str:
    is_long = side == "long"
    title = "LARGEST LONG CLUSTER" if is_long else "LARGEST SHORT CLUSTER"
    clusters = (data.heat or {}).get("top_long" if is_long else "top_short") or []
    if not clusters:
        return styles.unavailable_card(title, data.heat_err or "no open levels on this side")
    top = clusters[0]
    where = "Below" if is_long else "Above"
    return styles.kpi_card(
        title, _usd(top["price"]),
        styles.pill(_pct(top["dist_pct"], 1), "up" if is_long else "down",
                    "arrow_down" if is_long else "arrow_up"),
        f"{where} price · where estimated<br/>{side} liquidations stack up", primary=primary)


def _imbalance_card(data: LiquidityData) -> str:
    band = (data.depth or {}).get("bands", {}).get(1.0)
    if band is None:
        return styles.unavailable_card("BOOK IMBALANCE", data.depth_err or "book too thin")
    imb = band["imbalance"] * 100
    if imb > IMBALANCE_TILT_PCT:
        tag, variant = "Bid-heavy", "up"
    elif imb < -IMBALANCE_TILT_PCT:
        tag, variant = "Ask-heavy", "down"
    else:
        tag, variant = "Balanced", "neutral"
    return styles.kpi_card("BOOK IMBALANCE · ±1%", _pct(imb, 1), styles.pill(tag, variant),
                           f"Bids {_big(band['bid_usd'])} · Asks {_big(band['ask_usd'])}<br/>"
                           "(bids − asks) ÷ total")


def _spread_card(data: LiquidityData) -> str:
    dp = data.depth
    if dp is None:
        return styles.unavailable_card("SPREAD", data.depth_err)
    return styles.kpi_card("SPREAD", f"${dp['spread']:,.2f}",
                           styles.pill(f"{dp['spread'] / dp['mid'] * 1e4:.2f} bps", "neutral"),
                           f"Mid {_usd(dp['mid'], 2)}<br/>Binance spot BTCUSDT")


def _liquidity_kpis(data: LiquidityData):
    _md(styles.kpi_grid([
        _cluster_card(data, "long", primary=True), _cluster_card(data, "short", primary=False),
        _imbalance_card(data), _spread_card(data),
    ]))


def _section_liquidation_heatmap(data: LiquidityData):
    _md(styles.section_header("Liquidation heatmap", f"ESTIMATED · {data.window} · 1H CANDLES"))
    _segmented("Heatmap window", list(HEAT_WINDOWS), "7D", "liq_window")
    heat = data.heat
    if heat is None:
        _unavailable("Binance spot klines", data.heat_err)
        return
    st.plotly_chart(_fig_liquidation(heat), use_container_width=True, config=CHART_CONFIG)

    tiers = " · ".join(f"{lev}× {share:.0%}" for lev, share in heat["tiers"])
    weighting = ("the rise in open interest each hour (OKX history), so only freshly opened "
                 "positions add liquidity, and falling open interest shrinks every open level"
                 if heat["method"] == "oi" else
                 "traded volume each hour (open-interest history was unavailable), with a "
                 f"{mi.VOLUME_HALFLIFE_H:g}-hour half-life for positions closing over time")
    _md(styles.callout(
        "<strong>How to read it.</strong> Bright bands are prices where many leveraged positions "
        "would be force-closed. Long liquidations sit below price, short liquidations above. "
        "When price reaches a band, forced selling or buying can accelerate the move, which is "
        "why price is often drawn toward the brightest nearby band. Bands disappear once traded "
        "through.<br/><br/><strong>Model, not ledger.</strong> Exchanges do not publish where "
        "positions sit. Positions are assumed to open at each candle's typical price, sized by "
        f"{weighting}, split long/short by taker-buy share, across leverage tiers {tiers}."))


def _section_order_book(data: LiquidityData):
    _md(styles.section_header("Order book depth", "BINANCE SPOT · TOP 5,000 LEVELS · LIVE"))
    _segmented("Depth range", list(DEPTH_RANGES), "±1%", "depth_range")
    dp = data.depth
    if dp is None:
        _unavailable("Binance spot order book", data.depth_err)
        return

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.plotly_chart(_fig_depth(dp), use_container_width=True, config=CHART_CONFIG)
    with right:
        _eyebrow_row("Imbalance by distance from mid", top=8)
        _md(styles.table(
            ["Band", "Bids", "Asks", "Imbalance"],
            [[f"±{p:g}%", _big(b["bid_usd"]), _big(b["ask_usd"]), _pct(b["imbalance"] * 100, 1)]
             for p, b in dp["bands"].items()],
            numeric=(1, 2, 3)))
        _eyebrow_row("Largest walls · 0.05% buckets")
        walls = sorted(dp["walls"], key=lambda w: w["price"], reverse=True)
        _md(styles.table(
            ["Side", "Price", "Size", "Distance"],
            [["Ask" if w["side"] == "ask" else "Bid", _usd(w["price"]), _big(w["usd"]),
              _pct(w["dist_pct"], 2)] for w in walls],
            numeric=(1, 2, 3)))

    if dp["range_pct"] < DEPTH_RANGES[data.depth_range]:
        _md(styles.note(f"The top 5,000 levels only reach ±{dp['range_pct']:.2f}%; the view is "
                        "trimmed to what the book actually covers."))
    _md(styles.note("Spot book only: futures books, hidden and iceberg orders are not visible, and "
                    "walls can be pulled in milliseconds. Treat large walls as intentions, not "
                    "guarantees."))


# ==============================================================================
# VIEW · TOOLKIT
# ==============================================================================

STOP_ATR_MULTIPLE = 1.5
FALLBACK_ATR_1H_PCT = 0.006     # ≈ a typical BTC hourly range, used only if 1h candles fail
RSI_OVERBOUGHT, RSI_OVERSOLD = 70, 30


def _trend_pill(trend):
    if trend == "Up":
        return styles.pill("Uptrend", "up", "arrow_up")
    if trend == "Down":
        return styles.pill("Downtrend", "down", "arrow_down")
    return styles.pill("Mixed", "neutral")


def _macd_pill(hist):
    if hist >= 0:
        return styles.pill("Bullish", "up", "arrow_up")
    return styles.pill("Bearish", "down", "arrow_down")


def _default_stop(entry, atr1h, side):
    offset = STOP_ATR_MULTIPLE * atr1h
    return round(entry - offset if side == "Long" else entry + offset, 1)


def _ps_defaults(price, atr1h):
    ss = st.session_state
    ss.setdefault("ps_account", 1000.0)
    ss.setdefault("ps_risk", 1.0)
    ss.setdefault("ps_side", "Long")
    ss.setdefault("ps_lev", 5)
    ss.setdefault("ps_entry", round(price, 1))
    ss.setdefault("ps_stop", _default_stop(price, atr1h, "Long"))


def _ps_reset(price, atr1h):
    side = st.session_state.get("ps_side") or "Long"
    st.session_state["ps_entry"] = round(price, 1)
    st.session_state["ps_stop"] = _default_stop(price, atr1h, side)


def _ps_side_changed():
    """Keep a side selected and mirror the stop to the correct side of entry."""
    ss = st.session_state
    if ss.get("ps_side") is None:
        ss["ps_side"] = ss.get("ps_side_last", "Long")
        return
    side = ss["ps_side"]
    ss["ps_side_last"] = side
    entry, stop = float(ss["ps_entry"]), float(ss["ps_stop"])
    dist = abs(entry - stop) or entry * 0.01
    ss["ps_stop"] = round(entry - dist if side == "Long" else entry + dist, 1)


def _load_frames():
    with st.spinner("Loading five timeframes…"):
        res = mi.run_parallel({
            tf: (lambda tf=tf: mi.fetch_klines(tf, 720 if tf == "1h" else 500))
            for tf, _ in mi.MTF_FRAMES
        })
    frames = {tf: v for tf, (v, _) in res.items() if v is not None}
    errors = {tf: e for tf, (_, e) in res.items() if e is not None}
    return frames, errors


def render_toolkit(live_price: float):
    frames, errors = _load_frames()
    price = float(frames["15m"]["Close"].iloc[-1]) if "15m" in frames else float(live_price)
    atr1h = (float(mi.atr(frames["1h"]).iloc[-1]) if "1h" in frames
             else price * FALLBACK_ATR_1H_PCT)

    now = datetime.now(timezone.utc)
    _md(styles.page_header(
        eyebrow_text="Bitcoin · risk toolkit",
        title="Size the trade before you take it.",
        subtitle="Trend across five timeframes, volatility, the levels the market watches, and a "
                 "position-size calculator that starts from risk, not conviction.",
        meta_html=f"<div>{now:%H:%M} UTC</div><div>Last {_usd(price, 2)}</div>",
    ))
    _section_trend(frames)
    _section_volatility(frames, price, atr1h, errors)
    _section_key_levels(frames, price)
    _section_position_size(price, atr1h)


def _section_trend(frames):
    _md(styles.section_header("Trend across timeframes", "EMA 50 / 200 · RSI 14 · MACD 12·26·9"))
    mtf = mi.mtf_snapshot(frames)
    rows = []
    for r in mtf:
        if not r["ok"]:
            rows.append([r["tf"]] + ["—"] * 6)
            continue
        rsi_tag = (" · OB" if r["rsi"] >= RSI_OVERBOUGHT else
                   " · OS" if r["rsi"] <= RSI_OVERSOLD else "")
        rows.append([r["tf"], _trend_pill(r["trend"]), f"{r['rsi']:.1f}{rsi_tag}",
                     _macd_pill(r["macd_hist"]), _pct(r["dist_ema50"], 2),
                     _pct(r["dist_ema200"], 2), _pct(r["roc"], 2)])
    _md(styles.table(["Timeframe", "Trend", "RSI 14", "MACD", "vs EMA 50", "vs EMA 200",
                      "Last 10 bars"], rows, numeric=(2, 4, 5, 6)))

    ok = [r for r in mtf if r["ok"]]
    if ok:
        n_up = sum(r["trend"] == "Up" for r in ok)
        n_dn = sum(r["trend"] == "Down" for r in ok)
        _md(styles.note(
            f"<strong>{n_dn} of {len(ok)}</strong> timeframes in a downtrend, <strong>{n_up}</strong> "
            f"in an uptrend, the rest mixed. Uptrend means close &gt; EMA 50 &gt; EMA 200. Higher "
            "timeframes set the tide; lower ones only time the entry. OB/OS mark RSI at or beyond "
            f"{RSI_OVERBOUGHT}/{RSI_OVERSOLD}."))


def _section_volatility(frames, price, atr1h, errors):
    _md(styles.section_header("Volatility", "ATR 14 · REALIZED · ANNUALIZED"))
    cards = [styles.kpi_card("ATR 14 · 1H", _usd(atr1h),
                             styles.pill(f"{atr1h / price * 100:.2f}% of price", "neutral"),
                             "Typical hourly range", primary=True)]
    d1 = frames.get("1d")
    if d1 is not None:
        atr1d = float(mi.atr(d1).iloc[-1])
        rv30 = mi.realized_vol(d1["Close"], 365, 30)
        rv7 = mi.realized_vol(d1["Close"], 365, 7)
        sigma_d = rv30 / np.sqrt(365)
        vol_rising = rv7 > rv30 * 1.25
        cards += [
            styles.kpi_card("ATR 14 · 1D", _usd(atr1d),
                            styles.pill(f"{atr1d / price * 100:.2f}% of price", "neutral"),
                            "Typical daily range"),
            styles.kpi_card("REALIZED VOL · 30D", f"{rv30 * 100:.0f}%",
                            styles.pill(f"7D {rv7 * 100:.0f}%", "warning" if vol_rising else "neutral",
                                        "alert" if vol_rising else None),
                            "Annualized from daily closes"),
            styles.kpi_card("1σ DAILY MOVE", f"±{_usd(price * sigma_d)}",
                            styles.pill(f"±{sigma_d * 100:.2f}%", "neutral"),
                            "About 2 in 3 days stay inside,<br/>if volatility holds"),
        ]
    else:
        cards.append(styles.unavailable_card("DAILY VOLATILITY", errors.get("1d", "no daily candles")))
    _md(styles.kpi_grid(cards))


def _section_key_levels(frames, price):
    _md(styles.section_header("Key levels", "DAILY · WEEKLY · MONTHLY · SESSION"))
    levels = mi.key_levels(frames.get("1d"), frames.get("1w"), frames.get("1h"), price)
    if not levels:
        _md(styles.empty_state("No levels", "Daily and weekly candles could not be loaded."))
        return
    last_row = (["Last price", _usd(price, 2), "—"], "qq-row-hl")
    entries = [([lv["name"], _usd(lv["price"], 2), _pct(lv["dist_pct"], 2)], "") for lv in levels]
    insert_at = next((i for i, lv in enumerate(levels) if lv["price"] < price), len(levels))
    entries.insert(insert_at, last_row)
    _md(styles.table(["Level", "Price", "Distance"], [e[0] for e in entries], numeric=(1, 2),
                     row_classes=[e[1] for e in entries]))
    _md(styles.note("Levels many traders reference: they often act as magnets or turning points "
                    "simply because so many orders cluster around them."))


def _position_inputs(price, atr1h):
    st.segmented_control("Side", ["Long", "Short"], key="ps_side", on_change=_ps_side_changed)
    a, b = st.columns(2)
    with a:
        st.number_input("Account · USD", min_value=10.0, step=100.0, format="%.2f", key="ps_account")
    with b:
        st.number_input("Risk per trade · %", min_value=0.1, max_value=10.0, step=0.25,
                        format="%.2f", key="ps_risk")
    c, d = st.columns(2)
    with c:
        st.number_input("Entry · USD", min_value=1.0, step=10.0, format="%.1f", key="ps_entry")
    with d:
        st.number_input("Stop · USD", min_value=1.0, step=10.0, format="%.1f", key="ps_stop")
    st.slider("Leverage", 1, 100, key="ps_lev")
    st.button(f"Reset to live price · stop {STOP_ATR_MULTIPLE:g}× ATR", on_click=_ps_reset,
              args=(price, atr1h), use_container_width=True)


def _position_result_html(r: dict, side: str, ss) -> str:
    entry, stop = float(ss["ps_entry"]), float(ss["ps_stop"])
    rows = [
        ("Risk at stop", f"{_usd(r['risk_usd'], 2)} · {float(ss['ps_risk']):.2f}%"),
        ("Stop distance", f"{_usd(abs(entry - stop), 1)} · {r['stop_pct']:.2f}%"),
        (f"Margin at {int(ss['ps_lev'])}×", _usd(r["margin"], 2)),
        ("Exposure vs account", f"{r['effective_leverage']:.2f}×"),
        ("Est. liquidation", _usd(r["liq_price"], 1)),
        ("Targets", " · ".join(f"{k}R {_usd(v)}" for k, v in r["targets"])),
    ]
    row_html = "".join(
        f'<div class="qq-scenario"><span class="qq-label">{k}</span>'
        f'<span class="qq-value">{v}</span></div>' for k, v in rows)
    return f"""
        <div class="qq-card-primary">
          <div class="qq-eyebrow">POSITION SIZE · {side.upper()}</div>
          <div class="qq-metric-hero">{r['qty']:.4f} BTC</div>
          <div class="qq-arrow-row"><span>≈ <span class="qq-value-to">{_usd(r['notional'])}</span> notional</span></div>
          <div style="margin-top:16px;">{row_html}</div>
        </div>
    """


def _position_warnings(r: dict) -> list:
    warnings = []
    if not r["stop_before_liq"]:
        warnings.append("<strong>The stop sits beyond the liquidation price.</strong> The position "
                        "would be liquidated before the stop triggers. Lower the leverage or "
                        "tighten the stop.")
    if r["margin_exceeds_account"]:
        warnings.append("<strong>Margin exceeds the account.</strong> Raise the leverage, widen "
                        "the stop, or reduce the risk per trade.")
    return warnings


def _section_position_size(price, atr1h):
    _md(styles.section_header("Position size", "FIXED-FRACTIONAL RISK"))
    _ps_defaults(price, atr1h)
    left, right = st.columns([2, 3], gap="large")
    with left:
        _position_inputs(price, atr1h)

    ss = st.session_state
    side = ss.get("ps_side") or "Long"
    r = mi.position_size(float(ss["ps_account"]), float(ss["ps_risk"]), float(ss["ps_entry"]),
                         float(ss["ps_stop"]), float(ss["ps_lev"]), side.lower())
    with right:
        if not r["ok"]:
            _md(styles.callout(r["error"], "warning"))
        else:
            _md(_position_result_html(r, side, ss))
            for text in _position_warnings(r):
                _md('<div style="height:12px"></div>')
                _md(styles.callout(f"{ICONS['alert']}&nbsp; {text}", "warning"))
        _md(styles.note("Arithmetic, not advice. Size is chosen so that hitting the stop loses "
                        "exactly the risk you set. The liquidation price is approximate: isolated "
                        f"margin, {mi.MAINT_MARGIN:.1%} maintenance, before fees and funding."))
