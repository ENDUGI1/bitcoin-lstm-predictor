"""Market temperature, MVRV zones and forward-return statistics."""
import numpy as np
import pandas as pd
import pytest

import market_intel as mi


# ---------- market temperature ----------

def test_temperature_is_neutral_when_every_lens_is_neutral():
    t = mi.market_temperature(fng_value=50, mvrv_pct=0.5, funding_ann=0.10, mayer=1.0)

    assert t["score"] == pytest.approx(50)
    assert t["label"] == "Neutral"
    assert [name for name, _ in t["parts"]] == ["Sentiment", "Valuation", "Leverage", "Trend"]


@pytest.mark.parametrize("inputs, score, label", [
    (dict(fng_value=0, mvrv_pct=0.0, funding_ann=-0.20, mayer=1 / 2.2), 0, "Cold"),
    (dict(fng_value=100, mvrv_pct=1.0, funding_ann=0.40, mayer=2.2), 100, "Hot"),
])
def test_temperature_extremes(inputs, score, label):
    t = mi.market_temperature(**inputs)

    assert t["score"] == pytest.approx(score)
    assert t["label"] == label


def test_temperature_components_are_clipped():
    # Absurd inputs must not push the score outside 0–100.
    t = mi.market_temperature(fng_value=500, funding_ann=50.0, mayer=1000.0)

    assert t["score"] == pytest.approx(100)


def test_temperature_skips_missing_and_non_finite_sources():
    t = mi.market_temperature(fng_value=0, mvrv_pct=None, funding_ann=float("nan"), mayer=0)

    assert [name for name, _ in t["parts"]] == ["Sentiment"]
    assert t["score"] == pytest.approx(0)


def test_temperature_without_any_source_has_no_score():
    assert mi.market_temperature()["score"] is None


# ---------- MVRV zones ----------

@pytest.mark.parametrize("mvrv, zone", [
    (0.5, "Below 1.0"), (0.999, "Below 1.0"), (1.0, "1.0 – 2.0"), (2.5, "2.0 – 3.0"),
    (3.0, "Above 3.0"), (12.0, "Above 3.0"), (-1.0, "—"),
])
def test_mvrv_zone_boundaries_include_the_lower_edge(mvrv, zone):
    assert mi.mvrv_zone_label(mvrv) == zone


def _onchain(mvrv_values, price_values, start="2020-01-01"):
    idx = pd.date_range(start, periods=len(mvrv_values), freq="D", tz="UTC")
    return pd.DataFrame({"mvrv": mvrv_values, "price": price_values}, index=idx)


def test_mvrv_zone_stats_counts_days_and_episodes():
    # Two separate stints below 1 (separated by > 30 days), all on a rising price.
    mvrv = [0.8] * 40 + [1.5] * 60 + [0.9] * 20 + [2.5] * 700
    price = np.linspace(100, 1000, len(mvrv))
    stats = mi.mvrv_zone_stats(_onchain(mvrv, price), since=None).set_index("Zone")

    assert stats.loc["Below 1.0", "Days"] == 60
    assert stats.loc["Below 1.0", "Episodes"] == 2
    assert stats.loc["1.0 – 2.0", "Episodes"] == 1
    assert stats["Days"].sum() == len(mvrv)
    assert stats.loc["Below 1.0", "Positive 365D"] == pytest.approx(1.0)
    assert np.isnan(stats.loc["Above 3.0", "Median 365D"])   # zone never visited


def test_mvrv_zone_stats_respects_the_sample_start():
    mvrv = [0.8] * 400 + [1.5] * 400
    stats = mi.mvrv_zone_stats(_onchain(mvrv, np.linspace(1, 2, 800)), since="2021-03-01")

    assert stats.set_index("Zone").loc["Below 1.0", "Days"] == 0


# ---------- forward-return helpers ----------

def test_forward_return_and_worst_dip():
    price = pd.Series([100.0, 110.0, 90.0, 120.0, 130.0])

    fwd = mi._forward_return(price, 2)
    dip = mi._forward_max_drawdown(price, 2)

    assert fwd.iloc[0] == pytest.approx(90 / 100 - 1)
    assert dip.iloc[0] == pytest.approx(min(110, 90) / 100 - 1)
    assert dip.iloc[1] == pytest.approx(min(90, 120) / 110 - 1)
    assert fwd.iloc[-2:].isna().all()          # the future isn't known yet
    assert dip.iloc[-2:].isna().all()


@pytest.mark.parametrize("days, expected", [
    ([], 0),
    (["2024-01-01", "2024-01-02", "2024-01-03"], 1),
    (["2024-01-01", "2024-01-31", "2024-03-15"], 2),   # 30-day gap is still one stint
])
def test_episode_count(days, expected):
    assert mi._episodes(pd.DatetimeIndex(days)) == expected


def test_fear_greed_buckets_follow_the_canonical_order():
    idx = pd.date_range("2024-01-01", periods=200, freq="D", tz="UTC")
    labels = (["Extreme Fear", "Greed"] * 100)
    fng = pd.DataFrame({"value": 0, "label": labels}, index=idx)
    price = pd.Series(np.linspace(100, 300, 200), index=idx)

    stats = mi.fng_bucket_stats(fng, price, horizons=(30,))

    assert list(stats["Regime"]) == mi.FNG_ORDER
    assert stats.set_index("Regime").loc["Extreme Fear", "Days"] == 100
    assert stats.set_index("Regime").loc["Greed", "Positive 30D"] == pytest.approx(1.0)
    assert stats.set_index("Regime").loc["Neutral", "Days"] == 0
