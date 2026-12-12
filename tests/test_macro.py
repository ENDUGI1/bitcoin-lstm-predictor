"""Macro context: Fed calendar, policy odds, economic calendar, FOMC reactions, headlines."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
import requests

import macro as mc

UTC = timezone.utc


# ---------- FOMC calendar ----------

def _row(month, date):
    return (f'<div class="row fomc-meeting"> <div class="fomc-meeting__month col-xs-5">'
            f'<strong>{month}</strong></div> <div class="fomc-meeting__date col-xs-4">{date}</div> </div>')


FOMC_PAGE = (
    '<h4><a id="a">2026 FOMC Meetings</a></h4>'
    + _row("Apr/May", "30-1") + _row("June", "16-17*")
    + _row("October", "22 (notation vote)") + _row("December", "8-9*")
    + '<h4><a id="b">2025 FOMC Meetings</a></h4>' + _row("September", "16-17*")
    + '<h4><a id="c">2027 FOMC Meetings</a></h4>'
    + _row("Jan/Feb", "31-1") + _row("January", "26-27")
)


def test_fomc_calendar_parses_years_cross_month_rows_and_daylight_saving():
    meetings = mc.parse_fomc_calendar(FOMC_PAGE)

    assert [(m.decision_time, m.has_projections) for m in meetings] == [
        (datetime(2025, 9, 17, 18, tzinfo=UTC), True),
        (datetime(2026, 5, 1, 18, tzinfo=UTC), False),    # "Apr/May 30-1" ends on 1 May, EDT
        (datetime(2026, 6, 17, 18, tzinfo=UTC), True),
        (datetime(2026, 12, 9, 19, tzinfo=UTC), True),    # 2 p.m. EST is 19:00 UTC
        (datetime(2027, 1, 27, 19, tzinfo=UTC), False),
        (datetime(2027, 2, 1, 19, tzinfo=UTC), False),    # "Jan/Feb 31-1"
    ]


def test_fomc_calendar_rejects_a_page_without_meetings():
    with pytest.raises(ValueError):
        mc.parse_fomc_calendar("<html>maintenance</html>")


def test_next_meeting():
    meetings = mc.parse_fomc_calendar(FOMC_PAGE)

    assert mc.next_meeting(meetings, datetime(2026, 12, 11, tzinfo=UTC)).month == pd.Period("2027-01")
    assert mc.next_meeting(meetings, datetime(2028, 1, 1, tzinfo=UTC)) is None


# ---------- policy rate: NY Fed, FRED fallback ----------

def _nyfed(*rows):
    return {"refRates": [{"effectiveDate": d, "type": "EFFR", "percentRate": effr,
                          "targetRateFrom": lo, "targetRateTo": hi} for d, effr, lo, hi in rows]}


def test_nyfed_rates_read_the_newest_record_and_keep_the_history_in_order():
    payload = _nyfed(("2026-12-10", 4.14, 4.00, 4.25),            # the API lists newest first
                     ("2026-10-30", 4.35, 4.25, 4.50),
                     ("2026-10-29", 4.36, 4.25, 4.50))

    rate = mc.parse_nyfed_rates(payload)

    assert (rate.lower, rate.upper, rate.effr, rate.source) == (4.00, 4.25, 4.14, "NY Fed")
    assert rate.as_of.date().isoformat() == "2026-12-10"
    assert list(rate.upper_history) == [4.50, 4.50, 4.25]
    assert str(rate.upper_history.index.tz) == "UTC"


def test_nyfed_payload_without_records_is_rejected():
    with pytest.raises(ValueError, match="no EFFR records"):
        mc.parse_nyfed_rates({"refRates": []})


def test_policy_rate_falls_back_to_fred_when_the_nyfed_fails(monkeypatch):
    fred = mc.PolicyRate(4.0, 4.25, 4.1, datetime(2026, 12, 10, tzinfo=UTC), pd.Series(dtype=float), "FRED")

    def unreachable(now):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(mc, "fetch_policy_rate_nyfed", unreachable)
    monkeypatch.setattr(mc, "fetch_policy_rate_fred", lambda: fred)

    assert mc.fetch_policy_rate(datetime(2026, 12, 12, tzinfo=UTC)) is fred


def test_nyfed_business_days_still_size_a_decision():
    # No weekend rows: the first record after the statement already carries the new range.
    rate = mc.parse_nyfed_rates(_nyfed(("2026-10-28", 4.36, 4.25, 4.50), ("2026-10-30", 4.11, 4.00, 4.25)))
    meeting = mc.FomcMeeting(decision_time=datetime(2026, 10, 28, 18, tzinfo=UTC), has_projections=False)

    assert mc.decision_bp(rate.upper_history, meeting) == -25


# ---------- FRED ----------

def test_fred_csv_drops_missing_values():
    s = mc.parse_fred_csv("observation_date,DFEDTARU\n2026-01-01,4.00\n2026-01-02,.\n"
                          "2026-01-03,\n2026-01-04,4.25\n")

    assert list(s) == [4.00, 4.25]
    assert str(s.index.tz) == "UTC"


def _upper(values):
    return pd.Series(list(values.values()), index=pd.to_datetime(list(values), utc=True))


def test_decision_size_reads_the_range_the_day_after_the_statement():
    upper = _upper({"2026-09-15": 3.75, "2026-09-16": 3.75, "2026-09-17": 4.00})
    hike = mc.FomcMeeting(datetime(2026, 9, 16, 18, tzinfo=UTC), True)
    unpublished = mc.FomcMeeting(datetime(2026, 9, 17, 18, tzinfo=UTC), False)

    assert mc.decision_bp(upper, hike) == 25
    assert mc.decision_bp(upper, unpublished) is None


# ---------- market-implied odds ----------

JAN_27 = mc.FomcMeeting(datetime(2027, 1, 27, 19, tzinfo=UTC), False)
MONTH = pd.Period


def test_futures_ticker():
    assert mc.futures_ticker(MONTH("2027-01")) == "ZQF27.CBT"
    assert mc.futures_ticker(MONTH("2026-12")) == "ZQZ26.CBT"


def test_odds_hand_checked_when_the_month_after_is_meeting_free():
    implied = {MONTH("2026-12"): 4.065, MONTH("2027-01"): 4.165, MONTH("2027-02"): 4.32}
    meeting_months = {MONTH("2026-12"), MONTH("2027-01"), MONTH("2027-03")}

    odds = mc.meeting_odds(JAN_27, implied, meeting_months, effr=3.89,
                           now=datetime(2026, 12, 11, tzinfo=UTC))

    assert odds.end_rate == pytest.approx(4.32)                       # February's contract
    assert odds.start_rate == pytest.approx((31 * 4.165 - 4 * 4.32) / 27)   # ≈ 4.1420
    assert odds.expected_bp == pytest.approx(17.80, abs=0.01)
    [(top_bp, top_p), (other_bp, other_p)] = odds.outcomes
    assert (top_bp, other_bp) == (25, 0)
    assert top_p == pytest.approx(0.712, abs=0.001) and other_p == pytest.approx(0.288, abs=0.001)


def test_odds_for_a_meeting_later_this_month_start_from_effr():
    dec_16 = mc.FomcMeeting(datetime(2026, 12, 16, 19, tzinfo=UTC), True)
    implied = {MONTH("2026-12"): 4.00, MONTH("2027-01"): 4.20}
    meeting_months = {MONTH("2026-12"), MONTH("2027-01")}           # January isn't meeting-free

    odds = mc.meeting_odds(dec_16, implied, meeting_months, effr=3.89,
                           now=datetime(2026, 12, 1, tzinfo=UTC))

    assert odds.start_rate == pytest.approx(3.89)
    assert odds.end_rate == pytest.approx((31 * 4.00 - 16 * 3.89) / 15)


def test_odds_need_the_meeting_month_contract():
    with pytest.raises(KeyError):
        mc.meeting_odds(JAN_27, {}, set(), effr=3.89, now=datetime(2026, 12, 11, tzinfo=UTC))


def test_outcomes_split_a_move_bigger_than_one_step():
    odds = mc.MeetingOdds(JAN_27, start_rate=4.0, end_rate=3.625)    # −37.5 bp

    assert dict(odds.outcomes) == pytest.approx({-25: 0.5, -50: 0.5})


def test_outcome_labels():
    assert [mc.outcome_label(b) for b in (0, 25, -50)] == ["Hold", "Hike 25bp", "Cut 50bp"]


# ---------- economic calendar ----------

def test_calendar_converts_eastern_offsets_to_utc_and_skips_bad_rows():
    rows = [
        {"title": "CPI m/m", "country": "USD", "date": "2026-12-10T08:30:00-05:00",
         "impact": "High", "forecast": "0.2%", "previous": "0.3%"},
        {"title": "Retail Sales", "country": "USD", "date": "not a date", "impact": "High"},
        {"title": "S&amp;P Global PMI", "country": "USD", "date": "2026-12-09T09:45:00-05:00",
         "impact": "Medium", "forecast": None, "previous": "52.1"},
    ]
    events = mc.parse_ff_calendar(rows)

    assert [(e.time, e.title, e.forecast) for e in events] == [
        (datetime(2026, 12, 9, 14, 45, tzinfo=UTC), "S&P Global PMI", ""),
        (datetime(2026, 12, 10, 13, 30, tzinfo=UTC), "CPI m/m", "0.2%"),
    ]


def test_events_near_keeps_only_high_impact_us_releases_in_the_window():
    now = datetime(2026, 12, 10, 13, 0, tzinfo=UTC)

    def ev(minutes, country="USD", impact="High"):
        return mc.EconEvent(now + timedelta(minutes=minutes), f"e{minutes}{country}{impact}",
                            country, impact, "", "")

    events = [ev(-40), ev(-20), ev(20), ev(120), ev(10, "EUR"), ev(15, impact="Medium")]

    assert [e.title for e in mc.events_near(events, now)] == ["e-20USDHigh", "e20USDHigh"]


# ---------- BTC around FOMC decisions ----------

T = datetime(2026, 9, 16, 18, tzinfo=UTC)


def _hourly(start, n, first_open=100.0, step=1.0):
    idx = pd.date_range(pd.Timestamp(start), periods=n, freq="1h")
    opens = [first_open + i * step for i in range(n)]
    return pd.DataFrame({"Open": opens, "Close": [o + step for o in opens]}, index=idx)


def test_move_after_runs_from_the_decision_hour_open_to_the_close_24h_later():
    hourly = _hourly(T - timedelta(hours=2), 30)        # opens 100, 101, ...; T opens at 102

    assert mc.move_after(hourly, T) == pytest.approx((102 + 23 + 1) / 102 - 1)
    assert mc.move_after(_hourly(T, 10), T) is None                         # window incomplete
    assert mc.move_after(_hourly(T + timedelta(hours=1), 30), T) is None    # decision hour missing


def test_fomc_reactions_skip_meetings_without_candles_and_future_ones():
    meetings = [mc.FomcMeeting(T, True), mc.FomcMeeting(T + timedelta(days=40), False),
                mc.FomcMeeting(T + timedelta(days=400), False)]
    upper = _upper({"2026-09-16": 3.75, "2026-09-17": 4.00})

    def hourly_from(start):
        if start != T:
            raise requests.ConnectionError("no candles")
        return _hourly(start, 25)

    [r] = mc.fomc_reactions(meetings, upper, hourly_from, now=T + timedelta(days=100))

    assert r.meeting.decision_time == T and r.decision_bp == 25 and r.move > 0


def test_fomc_reactions_raise_when_no_meeting_has_candles():
    def offline(_):
        raise requests.ConnectionError("down")

    with pytest.raises(ConnectionError):
        mc.fomc_reactions([mc.FomcMeeting(T, True)], None, offline, now=T + timedelta(days=2))


def test_summarize_reactions_hand_checked():
    def r(move, bp):
        return mc.Reaction(mc.FomcMeeting(T, False), bp, move)

    s = mc.summarize_reactions([r(0.03, -25), r(-0.01, 0), r(0.02, 0), r(-0.05, 25)], typical_abs=0.02)

    assert (s.n, s.ups) == (4, 2)
    assert s.median_abs == pytest.approx(0.025)
    assert s.ratio == pytest.approx(1.25)
    assert s.by_decision == {"Cut": (1, pytest.approx(0.03)), "Hold": (2, pytest.approx(0.005)),
                             "Hike": (1, pytest.approx(-0.05))}
    assert mc.summarize_reactions([], 0.02) is None


def test_typical_daily_move():
    assert mc.typical_daily_move(pd.Series([100.0, 110.0, 99.0, 99.0])) == pytest.approx(0.1)


# ---------- headlines ----------

RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
  <item><title><![CDATA[Bitcoin &amp; gold rally after <b>Fed</b> cut]]></title>
        <link>https://example.com/a</link><pubDate>Fri, 11 Dec 2026 12:41:31 +0000</pubDate></item>
  <item><title>Bitcoin miners sell</title><link>javascript:alert(1)</link>
        <pubDate>Fri, 11 Dec 2026 12:00:00 +0000</pubDate></item>
  <item><title>Bitcoin ETF flows</title><link>https://example.com/b</link><pubDate>yesterday</pubDate></item>
  <item><title>Zcash testnet upgrade</title><link>https://example.com/c</link>
        <pubDate>Fri, 11 Dec 2026 11:00:00 GMT</pubDate></item>
</channel></rss>"""


def test_parse_rss_cleans_titles_and_drops_unsafe_or_undated_items():
    items = mc.parse_rss(RSS, "Outlet")

    assert [(h.title, h.link, h.tags) for h in items] == [
        ("Bitcoin & gold rally after Fed cut", "https://example.com/a", ("Fed", "Bitcoin")),
        ("Zcash testnet upgrade", "https://example.com/c", ()),
    ]
    assert items[0].published == datetime(2026, 12, 11, 12, 41, 31, tzinfo=UTC)


def test_parse_rss_always_tag():
    [first, second] = mc.parse_rss(RSS, "Federal Reserve", always_tag="Fed")

    assert first.tags == ("Fed", "Bitcoin") and second.tags == ("Fed",)


def test_tag_headline():
    assert mc.tag_headline("Powell signals rate cuts as Bitcoin ETF demand grows") == ("Fed", "ETF", "Bitcoin")
    assert mc.tag_headline("SEC delays decision; CPI hotter than expected") == ("Macro", "Regulation")
    assert mc.tag_headline("Solana NFT volume jumps") == ()


@pytest.mark.parametrize("title, is_macro", [
    ("Treasury yields climb after hot jobs report", True),
    ("US Treasury Secretary Bessent speaks on tariffs", True),
    ("Dollar index slides as traders price in cuts", True),
    ("SBI's stake in XRP treasury firm Evernorth plunges 57%", False),
    ("Ethereum staking yields fall to a two-year low", False),
    ("Exchange signs billion-dollar custody deal", False),
])
def test_macro_tag_ignores_crypto_senses_of_macro_words(title, is_macro):
    assert ("Macro" in mc.tag_headline(title)) is is_macro


def test_merge_headlines_filters_dedupes_and_sorts():
    now = datetime(2026, 12, 11, 13, 0, tzinfo=UTC)

    def h(title, hours_ago, source, tags=("Bitcoin",)):
        return mc.Headline(now - timedelta(hours=hours_ago), title, "https://x.test", source, tags)

    merged = mc.merge_headlines([
        [h("Bitcoin tops $50K", 1, "A"), h("Old Bitcoin news", 60, "A"), h("NFT drop", 2, "A", ())],
        [h("Bitcoin tops $50k!", 0.5, "B"), h("Fed holds rates", 3, "B", ("Fed",))],
    ], now, max_age=timedelta(hours=48), limit=10)

    assert [(m.title, m.source) for m in merged] == [("Bitcoin tops $50k!", "B"), ("Fed holds rates", "B")]


# ---------- cached sources ----------

class Clock:
    def __init__(self):
        self.now = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)

    def __call__(self):
        return self.now

    def advance(self, **kw):
        self.now += timedelta(**kw)


class Flaky:
    """Returns 1, 2, 3, ... or raises while ``down`` is set."""

    def __init__(self):
        self.calls, self.down = 0, False

    def __call__(self):
        self.calls += 1
        if self.down:
            raise requests.HTTPError("429 Too Many Requests")
        return self.calls


def _source(clock, fetch):
    return mc.CachedSource(fetch, fresh_for=timedelta(minutes=30), backoff=timedelta(minutes=10), clock=clock)


def test_cached_source_serves_from_memory_until_stale():
    clock, fetch = Clock(), Flaky()
    src = _source(clock, fetch)

    assert src.get() == 1
    clock.advance(minutes=29)
    assert src.get() == 1 and fetch.calls == 1
    clock.advance(minutes=2)
    assert src.get() == 2


def test_cached_source_keeps_last_value_and_backs_off_after_a_failure():
    clock, fetch = Clock(), Flaky()
    src = _source(clock, fetch)
    src.get()
    clock.advance(minutes=31)
    fetch.down = True

    assert src.get() == 1                      # refresh failed: last good value
    clock.advance(minutes=5)
    assert src.get() == 1 and fetch.calls == 2   # still backing off, no new request
    clock.advance(minutes=6)
    fetch.down = False
    assert src.get() == 3                      # back-off over, refreshed


def test_cached_source_without_a_value_raises_but_does_not_hammer():
    clock, fetch = Clock(), Flaky()
    fetch.down = True
    src = _source(clock, fetch)

    for _ in range(3):
        with pytest.raises(requests.HTTPError):
            src.get()
    assert fetch.calls == 1
    clock.advance(minutes=11)
    fetch.down = False
    assert src.get() == 2
