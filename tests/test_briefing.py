"""Telegram message text: what each message says, and escaping of outside text."""
from datetime import datetime, timedelta, timezone

import pytest

import briefing
from forecaster import Forecast
from macro import EconEvent, FomcMeeting
from track_record import TrackStats

NOW = datetime(2026, 12, 12, 0, 3, tzinfo=timezone.utc)
BASE = datetime(2026, 12, 11, 23, 45, tzinfo=timezone.utc)        # last finished candle opened here


def forecast(p_up=0.42, threshold=0.05):
    return Forecast(base_time=BASE, target_time=BASE + timedelta(minutes=30), base_price=47_424.93,
                    p_up=p_up, low=47_300.0, median=47_420.0, high=47_560.0, lean_threshold=threshold)


def stats(n=58, hits=31, majority=0.517, range_n=58, range_hits=47, lean_n=12, lean_hits=7):
    return TrackStats(n=n, hits=hits, hit_rate=hits / n, hit_rate_ci=(0.40, 0.66),
                      majority_rate=majority, mae=40.0, rmse=55.0, naive_mae=41.0, bias=0.0,
                      range_n=range_n, range_hits=range_hits, lean_n=lean_n, lean_hits=lean_hits)


def brief(**overrides):
    fields = dict(now=NOW, forecast=forecast(), change_24h=-0.0123, last_day=stats(),
                  overall=stats(n=412, hits=218), events=[], next_fomc=None,
                  app_url="https://example.streamlit.app/")
    return briefing.DailyBrief(**{**fields, **overrides})


# ---------- forecast alert ----------

def test_alert_states_the_called_side_and_its_chance():
    text = briefing.forecast_alert(forecast(p_up=0.42), "https://example.streamlit.app/")

    assert "<b>BTC 15M · 00:15 UTC close</b>" in text
    assert "<b>Leans lower</b> · 58.0% chance of a lower close" in text
    assert "From $47,424.93 (00:00 UTC close)" in text
    assert "80% range $47,300 – $47,560 · median $47,420" in text
    assert '<a href="https://example.streamlit.app/">Open the dashboard</a>' in text
    assert text.endswith(briefing.DISCLAIMER)


def test_alert_without_a_lean_quotes_the_chance_of_a_higher_close():
    text = briefing.forecast_alert(forecast(p_up=0.49))

    assert "No lean · coin-flip zone</b> · 49.0% chance of a higher close" in text
    assert "href" not in text and text.endswith(briefing.DISCLAIMER)


# ---------- daily brief ----------

def test_brief_reports_price_forecast_and_record():
    text = briefing.daily_brief(brief())

    assert text.startswith("<b>BTC daily brief · Sat 12 Dec 2026</b>")
    assert "<b>Price</b> $47,425 · -1.23% in 24h" in text
    assert "58.0% chance lower · leans lower" in text
    assert "31 of 58 calls right (53.4%) · base rate 51.7%" in text
    assert "High-conviction: 7 of 12 right" in text
    assert "80% range held 47 of 58 (81%)" in text
    assert "<b>Overall</b> 52.9% over 412 calls, not yet distinguishable from the base rate" in text


def test_brief_flags_a_day_without_scored_forecasts():
    text = briefing.daily_brief(brief(last_day=None, overall=None, change_24h=None))

    assert "No forecasts were scored in the last 24 hours" in text
    assert "<b>Overall</b>" not in text
    assert "<b>Price</b> $47,425\n" in text


def test_brief_escapes_event_titles():
    event = EconEvent(NOW + timedelta(hours=13, minutes=27), "CPI <m/m> & core", "USD", "High",
                      "0.3%", "0.2%")

    text = briefing.daily_brief(brief(events=[event]))

    assert "13:30  CPI &lt;m/m&gt; &amp; core · fcst 0.3% · prev 0.2%" in text


def test_brief_without_calendar_says_so():
    assert "Economic calendar unavailable." in briefing.daily_brief(brief(events=None))
    assert "No high-impact US releases." in briefing.daily_brief(brief(events=[]))


@pytest.mark.parametrize("days, when", [(0, "today"), (1, "tomorrow"), (4, "in 4 days")])
def test_brief_counts_down_to_the_next_fomc_decision(days, when):
    decision = datetime(2026, 12, 12 + days, 19, 0, tzinfo=timezone.utc)

    text = briefing.daily_brief(brief(next_fomc=FomcMeeting(decision, has_projections=True)))

    assert f"<b>Next FOMC decision</b> {decision:%a %d %b}, 19:00 UTC ({when})" in text
