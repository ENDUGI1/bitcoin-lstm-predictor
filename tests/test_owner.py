"""Owner console logic: access, scheduled-job health and indicator triggers."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import briefing
import owner
from owner import JobState, Trigger
from track_record import Prediction

NOW = datetime(2026, 12, 12, 6, 20, tzinfo=timezone.utc)
QUARTER, HOUR, FOUR_HOURS = timedelta(minutes=15), timedelta(hours=1), timedelta(hours=4)


def prediction(target: datetime, actual: float | None = None, p_up: float = 0.6) -> Prediction:
    return Prediction(model_version="gbm-q-v1", target_time=target, base_price=100.0,
                      predicted_close=100.0, p_up=p_up, actual_close=actual,
                      verified_at=target if actual is not None else None)


# ---------- access ----------

def test_secrets_come_from_their_own_sections():
    s = owner.OwnerSecrets.from_sections({"password": "pw"}, {"bot_token": "1:a", "chat_id": "42"})

    assert (s.password, s.bot_token, s.chat_id) == ("pw", "1:a", "42")
    assert not s.locked and s.telegram_ready


def test_without_a_password_the_page_stays_locked():
    s = owner.OwnerSecrets.from_sections({}, {"bot_token": "1:a"})

    assert s.locked and not s.telegram_ready
    assert not owner.password_matches("", "")             # an unset password never matches


def test_password_must_match_exactly():
    assert owner.password_matches("correct horse", "correct horse")
    assert not owner.password_matches("correct hors", "correct horse")
    assert not owner.password_matches("Correct horse", "correct horse")


# ---------- scheduled job health ----------

def test_newest_target_still_ahead_means_on_schedule():
    record = [prediction(NOW + timedelta(minutes=10)),
              prediction(NOW - timedelta(minutes=5), actual=101.0),       # right: closed higher
              prediction(NOW - timedelta(minutes=20), actual=99.0)]       # wrong

    h = owner.lane_health("15m", "gbm-q-v1", record, NOW, QUARTER)

    assert h.state is JobState.ON_SCHEDULE
    assert h.latest_target == NOW + timedelta(minutes=10)
    assert (h.pending, h.scored_day, h.hits_day, h.hit_rate_day) == (1, 2, 1, 0.5)


@pytest.mark.parametrize("behind, state", [
    (timedelta(minutes=30), JobState.ON_SCHEDULE),
    (timedelta(minutes=31), JobState.LATE),
    (timedelta(hours=2), JobState.LATE),
    (timedelta(hours=2, minutes=1), JobState.STOPPED),
])
def test_falling_behind_turns_late_then_stopped(behind, state):
    assert owner.lane_health("1h", "v", [prediction(NOW - behind)], NOW, HOUR).state is state


def test_only_the_last_day_counts_as_recently_scored():
    record = [prediction(NOW - timedelta(hours=23), actual=101.0),
              prediction(NOW - timedelta(hours=25), actual=101.0)]

    assert owner.lane_health("4h", "v", record, NOW, FOUR_HOURS).scored_day == 1


def test_no_forecasts_yet():
    h = owner.lane_health("4h", "v", [], NOW, FOUR_HOURS)

    assert h.state is JobState.NO_DATA and h.latest_target is None and h.hit_rate_day is None
    assert (h.logged_day, h.closes_day, h.coverage_day) == (0, 6, 0.0)


def test_coverage_counts_the_last_days_closes_that_got_a_forecast():
    last_close = datetime(2026, 12, 12, 6, 15, tzinfo=timezone.utc)
    every_other = [prediction(last_close - i * QUARTER, actual=101.0) for i in range(0, 96, 2)]
    too_old = [prediction(last_close - timedelta(days=1), actual=101.0)]
    still_forming = [prediction(last_close + QUARTER)]

    h = owner.lane_health("15m", "v", every_other + too_old + still_forming, NOW, QUARTER)

    assert (h.logged_day, h.closes_day, h.coverage_day) == (48, 96, 0.5)


@pytest.mark.parametrize("candle, closes", [(QUARTER, 96), (HOUR, 24), (FOUR_HOURS, 6)])
def test_a_job_that_never_misses_covers_every_close(candle, closes):
    newest = datetime(2026, 12, 12, 4, 0, tzinfo=timezone.utc)    # a close on every grid
    record = [prediction(newest - i * candle, actual=101.0) for i in range(closes)]

    h = owner.lane_health("x", "v", record, newest + timedelta(minutes=5), candle)

    assert (h.logged_day, h.closes_day, h.coverage_day) == (closes, closes, 1.0)


# ---------- indicator triggers ----------

def reading(rsi=50.0, macd=1.0, signal=0.0, previous_hist=0.5):
    return owner.IndicatorReading(candle_time=NOW, price=47_000.0, rsi=rsi, macd=macd, signal=signal,
                                  previous_hist=previous_hist)


def test_rsi_triggers_fire_only_past_their_thresholds_and_when_enabled():
    every = set(Trigger)

    assert owner.fired(reading(rsi=71), every) == [Trigger.RSI_OVERBOUGHT]
    assert owner.fired(reading(rsi=29), every) == [Trigger.RSI_OVERSOLD]
    assert owner.fired(reading(rsi=70), every) == []
    assert owner.fired(reading(rsi=71), {Trigger.RSI_OVERSOLD}) == []


def test_macd_cross_is_a_change_of_side_not_a_small_gap():
    every = {Trigger.MACD_CROSS}

    assert owner.fired(reading(macd=1, signal=0, previous_hist=-0.5), every) == [Trigger.MACD_CROSS]
    assert owner.fired(reading(macd=-1, signal=0, previous_hist=0.5), every) == [Trigger.MACD_CROSS]
    assert owner.fired(reading(macd=0.1, signal=0, previous_hist=0.2), every) == []   # close, no cross


def test_reading_takes_the_last_candle_and_the_one_before():
    idx = pd.date_range("2026-12-12 05:45", periods=3, freq="15min")              # naive = UTC
    df = pd.DataFrame({"RSI_14": [40, 45, 55], "MACD_12_26_9": [1.0, 2.0, 3.0],
                       "MACDs_12_26_9": [1.5, 2.5, 2.0]}, index=idx)

    r = owner.reading_from_indicators(df, 47_100)

    assert r.candle_time == datetime(2026, 12, 12, 6, 15, tzinfo=timezone.utc)
    assert (r.price, r.rsi, r.macd, r.signal) == (47_100, 55, 3.0, 2.0)
    assert r.previous_hist == pytest.approx(-0.5) and r.hist == pytest.approx(1.0)
    assert owner.fired(r, {Trigger.MACD_CROSS}) == [Trigger.MACD_CROSS]


# ---------- message text ----------

def test_indicator_alert_names_the_timeframe_and_escapes_text():
    text = briefing.indicator_alert("RSI <above> 70", reading(rsi=72.4), "1h", "https://example.app/")

    assert text.startswith("<b>BTC 1H · RSI &lt;above&gt; 70</b>")
    assert "Price $47,000.00 · candle 06:20 UTC" in text and "RSI 72.4" in text
    assert "Not financial advice." in text


def test_connection_test_message():
    assert briefing.connection_test(NOW).splitlines() == [
        "<b>Connection test</b>", "The dashboard can reach this chat.", "2026-12-12 06:20 UTC"]
