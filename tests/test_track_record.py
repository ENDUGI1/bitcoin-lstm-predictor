"""Track record: storage contracts, verification against real closes, statistics."""
from datetime import datetime, timedelta, timezone

import pytest

import track_record as tr

T0 = datetime(2026, 12, 11, 8, 15, tzinfo=timezone.utc)


def forecast(target=T0, base=100.0, predicted=101.0, actual=None, version="v1"):
    return tr.Prediction(model_version=version, target_time=target, base_price=base,
                         predicted_close=predicted, confidence=60.0,
                         actual_close=actual, verified_at=None if actual is None else target)


# ---------- the Prediction model ----------

@pytest.mark.parametrize("base, predicted, actual, correct", [
    (100, 101, 102, True),     # called up, went up
    (100, 99, 98, True),       # called down, went down
    (100, 101, 99, False),
    (100, 99, 101, False),
    (100, 101, 100, False),    # flat close counts as "not up"
])
def test_direction_is_judged_against_the_base_price(base, predicted, actual, correct):
    assert forecast(base=base, predicted=predicted, actual=actual).direction_correct is correct


def test_errors_compare_model_and_no_change_baseline():
    p = forecast(base=100, predicted=103, actual=101)

    assert p.error == pytest.approx(2)          # forecast too high by 2
    assert p.naive_error == pytest.approx(-1)   # "no change" too low by 1


def test_unverified_forecast_has_no_outcome():
    p = forecast()

    assert not p.is_verified
    assert p.direction_correct is None and p.error is None and p.naive_error is None


def test_record_round_trip_keeps_utc_times():
    p = forecast(actual=101.5)
    back = tr.Prediction.from_record(p.to_record())

    assert back == p
    assert back.target_time.utcoffset() == timedelta(0)


def test_naive_timestamps_are_treated_as_utc():
    assert tr.to_utc(datetime(2026, 1, 1, 12, 0)) == datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


# ---------- statistics ----------

def test_wilson_interval_matches_reference_values():
    lo, hi = tr.wilson_interval(50, 100)

    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-4)
    assert tr.wilson_interval(0, 0) == (0.0, 1.0)
    assert tr.wilson_interval(10, 10)[1] == pytest.approx(1.0)


def test_summarize_hand_checked_example():
    record = [
        forecast(T0, base=100, predicted=102, actual=101),                         # hit, err +1, naive −1
        forecast(T0 + tr.CANDLE, base=100, predicted=98, actual=103),              # miss, err −5, naive −3
        forecast(T0 + 2 * tr.CANDLE, base=100, predicted=99, actual=97),           # hit, err +2, naive +3
        forecast(T0 + 3 * tr.CANDLE),                                              # pending: ignored
    ]
    s = tr.summarize(record)

    assert (s.n, s.hits) == (3, 2)
    assert s.hit_rate == pytest.approx(2 / 3)
    assert s.mae == pytest.approx((1 + 5 + 2) / 3)
    assert s.naive_mae == pytest.approx((1 + 3 + 3) / 3)
    assert s.rmse == pytest.approx(((1 + 25 + 4) / 3) ** 0.5)
    assert s.bias == pytest.approx((1 - 5 + 2) / 3)
    assert s.skill == pytest.approx(1 - 8 / 7)          # worse than "no change"


@pytest.mark.parametrize("hits, n, verdict", [
    (700, 1000, tr.Verdict.EDGE),
    (300, 1000, tr.Verdict.BELOW_BASE),
    (6, 10, tr.Verdict.UNPROVEN),            # 60% looks good, but 10 calls prove nothing
    (0, 1, tr.Verdict.UNPROVEN),             # one miss against a 100% "base rate" of one close
    (0, 20, tr.Verdict.UNPROVEN),            # too few closes for any verdict, even a damning one
])
def test_verdict_uses_the_interval_not_the_point_estimate(hits, n, verdict):
    record = []
    for i in range(n):                       # half the closes go up, half down
        went_up, right = i % 2 == 0, i < hits
        called_up = went_up if right else not went_up
        record.append(forecast(T0 + i * tr.CANDLE, predicted=101 if called_up else 99,
                               actual=102 if went_up else 98))

    assert tr.summarize(record).verdict is verdict


def test_always_calling_the_majority_side_is_not_an_edge():
    # 70% of closes rose and the model always said "up": right 70% of the time, zero skill
    record = [forecast(T0 + i * tr.CANDLE, predicted=101, actual=102 if i < 700 else 98)
              for i in range(1000)]
    s = tr.summarize(record)

    assert s.hit_rate == pytest.approx(0.7) and s.majority_rate == pytest.approx(0.7)
    assert s.verdict is tr.Verdict.UNPROVEN


def probabilistic(target=T0, p_up=0.6, low=99.0, high=101.0, actual=None, base=100.0):
    return tr.Prediction(model_version="v1", target_time=target, base_price=base,
                         predicted_close=100.0, p_up=p_up, range_low=low, range_high=high,
                         actual_close=actual, verified_at=None if actual is None else target)


def test_probability_decides_the_call_when_present():
    # the median sits exactly on the base price, the probability still says "up"
    assert probabilistic(p_up=0.55).predicted_up is True
    assert probabilistic(p_up=0.45, actual=101).direction_correct is False


def test_range_coverage_and_leans_are_scored():
    record = [
        probabilistic(T0, p_up=0.60, actual=100.5),                    # lean, hit, inside
        probabilistic(T0 + tr.CANDLE, p_up=0.58, actual=102.0),        # lean, hit, outside
        probabilistic(T0 + 2 * tr.CANDLE, p_up=0.52, actual=99.5),     # no lean, miss, inside
        forecast(T0 + 3 * tr.CANDLE, actual=101),                      # point forecast: no range
    ]
    s = tr.summarize(record, lean_threshold=0.05)

    assert (s.range_n, s.range_hits) == (3, 2) and s.coverage == pytest.approx(2 / 3)
    assert (s.lean_n, s.lean_hits) == (2, 2) and s.lean_hit_rate == 1.0
    assert tr.summarize(record).lean_n == 0                            # no threshold, no leans
    assert list(tr.cumulative(record)["coverage"]) == pytest.approx([1.0, 0.5, 2 / 3, 2 / 3])


def test_cumulative_base_rate_tracks_the_more_frequent_side():
    closes = [101, 99, 99, 99]                               # up, down, down, down from 100
    record = [forecast(T0 + i * tr.CANDLE, actual=c) for i, c in enumerate(closes)]

    assert list(tr.cumulative(record)["base_rate"]) == pytest.approx([1.0, 0.5, 2 / 3, 0.75])


def test_probabilistic_fields_survive_a_round_trip():
    p = probabilistic(actual=100.2)

    assert tr.Prediction.from_record(p.to_record()) == p


def test_summarize_without_verified_forecasts():
    assert tr.summarize([forecast()]) is None
    assert tr.summarize([]) is None


def test_cumulative_runs_in_target_order():
    record = [forecast(T0 + tr.CANDLE, predicted=98, actual=103),   # miss
              forecast(T0, predicted=102, actual=101)]               # hit, earlier
    cum = tr.cumulative(record)

    assert list(cum["n"]) == [1, 2]
    assert list(cum["hit_rate"]) == pytest.approx([1.0, 0.5])
    assert list(cum["mae"]) == pytest.approx([1.0, 3.0])
    assert (cum["ci_low"] <= cum["hit_rate"]).all() and (cum["hit_rate"] <= cum["ci_high"]).all()


# ---------- logging ----------

def test_log_forecast_accepts_only_future_targets(tmp_path):
    store = tr.JsonFileStore(str(tmp_path / "log.json"))
    before_close = T0 - timedelta(minutes=4)

    assert tr.log_forecast(store, forecast(T0), now=before_close) is tr.LogResult.LOGGED
    assert tr.log_forecast(store, forecast(T0, predicted=90), now=before_close) is tr.LogResult.DUPLICATE
    assert tr.log_forecast(store, forecast(T0 - tr.CANDLE), now=before_close) is tr.LogResult.TOO_LATE
    assert tr.log_forecast(store, forecast(T0 + tr.CANDLE), now=T0) is tr.LogResult.LOGGED
    assert tr.log_forecast(store, forecast(T0, version="v2"), now=T0) is tr.LogResult.TOO_LATE
    assert [p.target_time for p in store.recent("v1", 10)] == [T0 + tr.CANDLE, T0]


# ---------- verification ----------

class FakeStore:
    label = "memory"

    def __init__(self, predictions):
        self.rows = list(predictions)

    def pending(self, now):
        return [p for p in self.rows if not p.is_verified and p.target_time <= now]

    def record_outcome(self, prediction, actual_close, verified_at):
        self.rows = [p if p.target_time != prediction.target_time
                     else tr.Prediction(**{**p.__dict__, "actual_close": actual_close,
                                           "verified_at": verified_at})
                     for p in self.rows]


def test_verify_pending_only_fills_targets_that_have_a_close():
    store = FakeStore([forecast(T0), forecast(T0 + tr.CANDLE), forecast(T0 + 10 * tr.CANDLE)])
    now = T0 + 2 * tr.CANDLE                     # third target is still in the future
    asked = []

    def closes(targets):
        asked.extend(targets)
        return {T0: 105.0}                       # second candle not published yet

    assert tr.verify_pending(store, closes, now=now) == 1
    assert len(asked) == 2
    assert store.rows[0].actual_close == 105.0
    assert not store.rows[1].is_verified and not store.rows[2].is_verified


def test_verify_pending_skips_the_fetch_when_nothing_is_due():
    def explode(_):
        raise AssertionError("should not fetch")

    assert tr.verify_pending(FakeStore([forecast(T0 + tr.CANDLE)]), explode, now=T0) == 0


def test_load_record_reads_once_when_nothing_is_due(tmp_path):
    store = tr.JsonFileStore(str(tmp_path / "log.json"))
    store.add(forecast(T0 + tr.CANDLE))

    def explode(_):
        raise AssertionError("nothing is due, so nothing should be fetched")

    assert [p.target_time for p in tr.load_record(store, "v1", 10, explode, now=T0)] == [T0 + tr.CANDLE]


def test_load_record_scores_due_forecasts_before_returning(tmp_path):
    store = tr.JsonFileStore(str(tmp_path / "log.json"))
    store.add(forecast(T0))

    [p] = tr.load_record(store, "v1", 10, lambda targets: {T0: 102.0}, now=T0 + tr.CANDLE)

    assert p.actual_close == 102.0 and p.direction_correct is True   # called up from 100


def test_load_record_keeps_the_record_when_closes_cannot_be_fetched(tmp_path):
    store = tr.JsonFileStore(str(tmp_path / "log.json"))
    store.add(forecast(T0))

    def offline(_):
        raise tr.requests.ConnectionError("binance down")

    [p] = tr.load_record(store, "v1", 10, offline, now=T0 + tr.CANDLE)

    assert not p.is_verified


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload
        self.content = b"x"

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


class FakeBinance:
    """Serves 15m klines from a dict of open_ms -> close, at most `limit` per call."""

    def __init__(self, closes_by_open_ms):
        self.data = sorted(closes_by_open_ms.items())
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append(params)
        start, limit = params["startTime"], params["limit"]
        rows = [[o, "0", "0", "0", str(c), "0", o + 15 * 60_000 - 1] for o, c in self.data if o >= start]
        return FakeResponse(rows[:limit])


def _ms(dt):
    return int(dt.timestamp() * 1000)


def test_binance_closes_maps_each_target_to_the_candle_ending_there():
    opens = [T0 - tr.CANDLE, T0, T0 + tr.CANDLE]
    api = FakeBinance({_ms(o): 100.0 + i for i, o in enumerate(opens)})

    got = tr.binance_closes([T0, T0 + tr.CANDLE], "https://x", now=T0 + 3 * tr.CANDLE, session=api)

    assert got == {T0: 100.0, T0 + tr.CANDLE: 101.0}


def test_binance_closes_ignores_a_candle_that_is_still_forming():
    api = FakeBinance({_ms(T0 - tr.CANDLE): 100.0})

    got = tr.binance_closes([T0], "https://x", now=T0 - timedelta(minutes=5), session=api)

    assert got == {}


def test_binance_closes_pages_through_long_gaps(monkeypatch):
    monkeypatch.setattr(tr, "BINANCE_KLINE_LIMIT", 3)
    opens = [T0 + i * tr.CANDLE for i in range(10)]
    api = FakeBinance({_ms(o): float(i) for i, o in enumerate(opens)})
    targets = [opens[0] + tr.CANDLE, opens[9] + tr.CANDLE]

    got = tr.binance_closes(targets, "https://x", now=opens[9] + 2 * tr.CANDLE, session=api)

    assert got == {targets[0]: 0.0, targets[1]: 9.0}
    assert len(api.calls) == 2


# ---------- stores ----------

def test_json_store_round_trip_and_first_forecast_wins(tmp_path):
    store = tr.JsonFileStore(str(tmp_path / "log.json"))

    assert store.add(forecast(T0, predicted=101))
    assert not store.add(forecast(T0, predicted=150))            # same target: ignored
    assert store.add(forecast(T0, predicted=99, version="v2"))   # other model: separate record

    [kept] = store.recent("v1", limit=10)
    assert kept.predicted_close == 101
    assert kept.created_at is not None


def test_json_store_verification_lifecycle(tmp_path):
    store = tr.JsonFileStore(str(tmp_path / "log.json"))
    store.add(forecast(T0))
    store.add(forecast(T0 + tr.CANDLE))

    due = store.pending(now=T0)
    assert [p.target_time for p in due] == [T0]

    store.record_outcome(due[0], 104.0, T0 + timedelta(minutes=1))
    store.record_outcome(due[0], 1.0, T0 + timedelta(minutes=2))  # second write: no-op

    newest, oldest = store.recent("v1", limit=10)
    assert newest.target_time == T0 + tr.CANDLE and not newest.is_verified
    assert oldest.actual_close == 104.0
    assert store.pending(now=T0 + tr.CANDLE) == [newest]


def test_json_store_starts_empty_without_a_file(tmp_path):
    store = tr.JsonFileStore(str(tmp_path / "missing.json"))

    assert store.recent("v1", 5) == [] and store.pending(T0) == []


class RecordingSession:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def request(self, method, url, params, json, headers, timeout):
        self.calls.append(dict(method=method, url=url, params=params, json=json, headers=headers))
        return FakeResponse(self.payload)


def test_supabase_store_insert_ignores_duplicates_and_omits_server_fields():
    session = RecordingSession(payload=[])        # PostgREST returns [] for an ignored duplicate
    store = tr.SupabaseStore("https://proj.supabase.co/", "sb_publishable_x", session=session)

    assert store.add(forecast()) is False
    call = session.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "https://proj.supabase.co/rest/v1/predictions"
    assert call["params"] == {"on_conflict": "model_version,target_time"}
    assert "resolution=ignore-duplicates" in call["headers"]["Prefer"]
    assert call["headers"]["apikey"] == "sb_publishable_x"
    assert "Authorization" not in call["headers"]
    assert not {"created_at", "actual_close", "verified_at"} & set(call["json"])


def test_supabase_store_outcome_update_targets_only_unverified_rows():
    session = RecordingSession(payload=None)
    store = tr.SupabaseStore("https://proj.supabase.co", "eyJlegacy", session=session)

    store.record_outcome(forecast(), 101.0, T0)

    call = session.calls[0]
    assert call["method"] == "PATCH"
    assert call["params"]["actual_close"] == "is.null"
    assert call["params"]["target_time"] == "eq.2026-12-11T08:15:00+00:00"
    assert call["headers"]["Authorization"] == "Bearer eyJlegacy"


def test_supabase_reads_fetch_only_the_columns_a_forecast_needs():
    full = {**forecast(actual=101.0).to_record(), "id": 7, "created_at": "2026-12-11T08:00:30+00:00"}
    needed = {k: full[k] for k in tr.SupabaseStore.COLUMNS.split(",")}
    session = RecordingSession(payload=[needed])
    store = tr.SupabaseStore("https://proj.supabase.co", "k", session=session)

    got = store.recent("v1", 5) + store.pending(T0 + 2 * tr.CANDLE)

    assert all(c["params"]["select"] == tr.SupabaseStore.COLUMNS for c in session.calls)
    assert set(needed) < set(full)                                   # id, created_at ... stay behind
    assert all(p.is_verified and p.direction_correct is not None for p in got)


def test_make_store_prefers_supabase_when_configured(tmp_path):
    fallback = str(tmp_path / "log.json")

    assert isinstance(tr.make_store({"supabase": {"url": "https://p.supabase.co", "key": "k"}}, fallback),
                      tr.SupabaseStore)
    assert isinstance(tr.make_store({}, fallback), tr.JsonFileStore)
    assert isinstance(tr.make_store({"supabase": {"url": ""}}, fallback), tr.JsonFileStore)


class PagedSession:
    """PostgREST with a row cap: serves ``rows`` by offset and limit, at most ``cap`` at a time."""
    def __init__(self, rows, cap):
        self.rows, self.cap, self.calls = rows, cap, []

    def request(self, method, url, params, json, headers, timeout):
        self.calls.append(params)
        start, size = int(params["offset"]), min(int(params["limit"]), self.cap)
        return FakeResponse(self.rows[start:start + size])


def test_supabase_recent_pages_past_the_servers_row_cap():
    rows = [forecast(T0 - i * tr.CANDLE).to_record() for i in range(2500)]     # newest first
    session = PagedSession(rows, cap=tr.SupabaseStore.PAGE)
    store = tr.SupabaseStore("https://proj.supabase.co", "k", session=session)

    got = store.recent("v1", 2200)

    assert len(got) == 2200 and got[0].target_time == T0 and got[-1].target_time == T0 - 2199 * tr.CANDLE
    assert [(c["offset"], c["limit"]) for c in session.calls] == [("0", "1000"), ("1000", "1000"), ("2000", "200")]


def test_supabase_recent_stops_at_the_last_page_and_keeps_small_limits_to_one_request():
    session = PagedSession([forecast(T0 - i * tr.CANDLE).to_record() for i in range(30)], cap=1000)
    store = tr.SupabaseStore("https://proj.supabase.co", "k", session=session)

    assert len(store.recent("v1", 5000)) == 30 and len(session.calls) == 1
    assert len(store.recent("v1", 10)) == 10 and session.calls[-1]["limit"] == "10"


# ---------- archive ----------

def test_an_archived_model_reports_its_scored_period_and_record():
    record = [forecast(T0 + 2 * tr.CANDLE),                                   # still pending
              forecast(T0 + tr.CANDLE, predicted=99, actual=98),               # right
              forecast(T0, predicted=101, actual=99)]                          # wrong

    entry = tr.archived("gbm-q-v1", record)

    assert (entry.version, entry.first, entry.last) == ("gbm-q-v1", T0, T0 + tr.CANDLE)
    assert (entry.stats.n, entry.stats.hits) == (2, 1)


def test_an_archived_model_without_scored_closes_has_no_stats():
    entry = tr.archived("gbm-q-v1", [forecast(T0)])

    assert entry.stats is None and entry.first is None and entry.last is None
