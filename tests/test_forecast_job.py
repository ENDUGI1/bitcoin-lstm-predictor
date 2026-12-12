"""The scheduled job: idempotent logging and alerts per timeframe, scoring, the brief, the runner."""
import importlib.util
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import requests

import forecast_job as job
import forecaster as fc
import track_record as tr
from conftest import make_klines
from macro import EconEvent, FomcMeeting

VERSION = "test-v1"
CANDLE = timedelta(minutes=15)
CANDLES = make_klines(np.linspace(40_000, 41_000, 200), freq="15min", start="2026-12-10")
AS_OF = CANDLES.index[-1].to_pydatetime() + timedelta(minutes=7)   # mid-way through the last candle
HOURLY = make_klines(np.linspace(39_000, 41_000, 60), freq="1h", start="2026-12-09T14:00")  # to 01:00
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeModel:
    """Forecasts the forming candle's close like the real model, with a fixed p_up."""

    def __init__(self, p_up=0.6, threshold=0.05, candle=CANDLE):
        self.p_up, self.threshold, self.candle = p_up, threshold, candle

    def predict(self, candles, now):
        base_time = candles.index[candles.index + self.candle <= now][-1].to_pydatetime()
        base = float(candles.loc[base_time, "Close"])
        return fc.Forecast(base_time=base_time, target_time=base_time + 2 * self.candle,
                           base_price=base, p_up=self.p_up, low=base - 100, median=base + 5,
                           high=base + 100, lean_threshold=self.threshold, candle=self.candle)


def lane(p_up=0.6, key="15m", version=VERSION, candles=CANDLES, candle=CANDLE, error=None):
    def klines():
        if error:
            raise error
        return candles, AS_OF
    return job.Lane(key, FakeModel(p_up, candle=candle), version, klines)


def run(store, *lanes, notify=None, sources_=None, brief=False):
    return job.run(lanes or [lane()], store, sources_ or sources(), notify, AS_OF, brief=brief)


class Outbox:
    def __init__(self, ok=True, status="Message sent!"):
        self.ok, self.status, self.messages = ok, status, []

    def __call__(self, text):
        self.messages.append(text)
        return self.ok, self.status


def sources(closes=None, calendar=(), fomc=(), closes_error=None, calendar_error=None):
    def fetch_closes(targets):
        if closes_error:
            raise closes_error
        return {t: closes[t] for t in targets if closes and t in closes}

    def fetch_calendar():
        if calendar_error:
            raise calendar_error
        return list(calendar)

    return job.Sources(closes=fetch_closes, calendar=fetch_calendar, fomc=lambda: list(fomc))


def scored(target, base=100.0, actual=101.0, p_up=0.7):
    return tr.Prediction(model_version=VERSION, target_time=target, base_price=base,
                         predicted_close=base + 1, p_up=p_up, range_low=base - 5, range_high=base + 5,
                         actual_close=actual, verified_at=target)


@pytest.fixture
def store(tmp_path):
    return tr.JsonFileStore(str(tmp_path / "log.json"))


# ---------- logging and alerts ----------

def test_first_run_logs_the_forecast_and_alerts_a_lean(store):
    outbox = Outbox()

    report = run(store, lane(p_up=0.6), notify=outbox)

    [result] = report.lanes
    assert result.logged is tr.LogResult.LOGGED and result.alert == "sent"
    assert "Leans higher" in outbox.messages[0]
    [logged] = store.recent(VERSION, 10)
    assert logged.target_time == result.forecast.target_time and logged.p_up == 0.6
    assert logged.range_low < logged.predicted_close < logged.range_high


def test_a_second_run_in_the_same_candle_never_alerts_again(store):
    outbox = Outbox()

    run(store, notify=outbox)
    again = run(store, notify=outbox)

    assert again.lanes[0].logged is tr.LogResult.DUPLICATE and again.lanes[0].alert is None
    assert len(outbox.messages) == 1


def test_no_alert_without_a_lean(store):
    outbox = Outbox()

    report = run(store, lane(p_up=0.52), notify=outbox)

    assert report.lanes[0].alert is None and outbox.messages == [] and report.problems == []


def test_lean_without_telegram_is_reported_as_skipped(store):
    report = run(store, lane(p_up=0.3))

    assert report.lanes[0].alert == "skipped (Telegram not configured)"
    assert report.problems == ["15m alert skipped (Telegram not configured)"]


def test_failed_telegram_does_not_fail_the_run(store):
    report = run(store, lane(p_up=0.3), notify=Outbox(False, "API Error: 401"))

    assert report.lanes[0].logged is tr.LogResult.LOGGED
    assert report.lanes[0].alert == "failed (API Error: 401)"


# ---------- several timeframes ----------

def test_each_timeframe_logs_to_its_own_record(store):
    outbox = Outbox()

    report = run(store, lane(p_up=0.6), lane(p_up=0.3, key="1h", version="test-1h", candles=HOURLY,
                                              candle=timedelta(hours=1)), notify=outbox)

    _, hour = report.lanes
    assert [r.key for r in report.lanes] == ["15m", "1h"]
    assert hour.forecast.target_time - hour.forecast.base_time == timedelta(hours=2)
    assert len(store.recent(VERSION, 10)) == 1 and len(store.recent("test-1h", 10)) == 1
    assert len(outbox.messages) == 2 and outbox.messages[1].startswith("<b>BTC 1H")


def test_a_failing_timeframe_does_not_stop_the_others(store):
    report = run(store, lane(), lane(key="4h", version="test-4h", error=requests.Timeout("slow")))

    assert [r.key for r in report.lanes] == ["15m"]
    assert report.failed == ("4h: Timeout: slow",)
    assert report.problems[0] == "lane 4h: Timeout: slow"
    assert len(store.recent(VERSION, 10)) == 1


def test_the_run_fails_only_when_no_timeframe_could_forecast(store):
    with pytest.raises(RuntimeError, match="no timeframe could be forecast"):
        run(store, lane(error=requests.ConnectionError("down")))


# ---------- scoring ----------

def test_scores_forecasts_that_have_come_due(store):
    due = AS_OF.replace(second=0, microsecond=0) - timedelta(minutes=22)
    store.add(tr.Prediction(model_version=VERSION, target_time=due, base_price=100.0,
                            predicted_close=101.0, p_up=0.6))

    report = run(store, lane(p_up=0.5), sources_=sources(closes={tr.to_utc(due): 102.0}))

    assert report.verified == 1
    assert next(p for p in store.recent(VERSION, 10) if p.target_time == due).actual_close == 102.0


def test_a_scoring_outage_is_reported_not_raised(store):
    store.add(tr.Prediction(model_version=VERSION, target_time=AS_OF - timedelta(minutes=30),
                            base_price=100.0, predicted_close=101.0, p_up=0.6))

    report = run(store, notify=Outbox(), sources_=sources(closes_error=requests.ConnectionError("down")))

    assert report.lanes[0].logged is tr.LogResult.LOGGED and report.verified is None
    assert report.problems == ["scoring pass failed"]
    assert "scoring failed" in report.summary()


# ---------- daily brief ----------

def test_brief_covers_the_last_day_and_the_whole_window(store):
    store.add(scored(AS_OF - timedelta(hours=2), actual=101.0))      # inside the last 24 hours
    store.add(scored(AS_OF - timedelta(hours=30), actual=99.0))      # older
    usd_high = EconEvent(AS_OF + timedelta(hours=5), "CPI m/m", "USD", "High", "0.3%", "0.2%")
    calendar = [usd_high,
                EconEvent(AS_OF + timedelta(hours=6), "Retail sales", "USD", "Medium", "", ""),
                EconEvent(AS_OF + timedelta(hours=7), "ECB rate", "EUR", "High", "", ""),
                EconEvent(AS_OF + timedelta(hours=30), "NFP", "USD", "High", "", "")]
    fomc = [FomcMeeting(AS_OF - timedelta(days=40), False), FomcMeeting(AS_OF + timedelta(days=4), True)]
    result = job.forecast_lane(lane(), tr.JsonFileStore(str(store.path) + ".other"))

    brief = job.build_brief(store, sources(calendar=calendar, fomc=fomc), [result], 500, AS_OF)

    [row] = brief.timeframes
    assert (row.last_day.n, row.last_day.hits) == (1, 1)
    assert row.overall.n == 2
    assert brief.events == [usd_high]
    assert brief.next_fomc == fomc[1]
    assert brief.price == result.forecast.base_price
    assert brief.change_24h == pytest.approx(job.change_over_day(CANDLES, result.forecast.base_time))


def test_brief_is_sent_even_when_the_calendar_fails(store):
    outbox = Outbox()

    report = run(store, lane(p_up=0.5), notify=outbox, brief=True,
                 sources_=sources(calendar_error=requests.Timeout("slow")))

    assert report.brief == "sent"
    assert "Economic calendar unavailable." in outbox.messages[-1]


def test_brief_without_telegram_is_reported_as_skipped(store):
    report = run(store, lane(p_up=0.5), brief=True)

    assert report.brief == "skipped (Telegram not configured)"


def test_change_over_day_needs_a_full_day_of_history():
    candles = make_klines(np.arange(1.0, 101.0), freq="15min")
    last = candles.index[-1].to_pydatetime()

    assert job.change_over_day(candles, last) == pytest.approx(100 / 4 - 1)    # 100 vs 4, 96 back
    assert job.change_over_day(candles.iloc[4:], last) is None                # less than a day


# ---------- data and runner ----------

def test_recent_klines_reports_when_they_were_requested():
    open_ms = int(datetime(2026, 12, 12, tzinfo=timezone.utc).timestamp() * 1000)
    row = [open_ms, "1", "2", "0.5", "1.5", "10", open_ms + 899_999, "15", "7", "4", "6", "0"]

    class Session:
        def get(self, url, timeout, params):
            self.params = params
            return type("R", (), {"raise_for_status": lambda s: None, "json": lambda s: [row]})()

    session = Session()
    before = datetime.now(timezone.utc)
    frame, requested_at = fc.recent_klines("https://api.example", limit=1000, interval="4h",
                                           session=session)

    assert before <= requested_at <= datetime.now(timezone.utc)
    assert session.params == {"symbol": "BTCUSDT", "interval": "4h", "limit": 1000}
    assert list(frame.columns) == list(fc.REQUIRED_COLUMNS) and frame["Close"].iloc[0] == 1.5


def _runner():
    spec = importlib.util.spec_from_file_location(
        "run_forecast_job", os.path.join(ROOT, "scripts", "run_forecast_job.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_refuses_to_run_without_the_database(monkeypatch):
    for name in ("SUPABASE_URL", "SUPABASE_KEY"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(SystemExit, match="SUPABASE_URL and SUPABASE_KEY"):
        _runner().main([])


def test_runner_sends_telegram_only_when_both_secrets_are_set(monkeypatch):
    runner = _runner()
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)

    assert runner.make_notifier(False, runner.http_session()) is None
