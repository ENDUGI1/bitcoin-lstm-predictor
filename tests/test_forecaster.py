"""Forecaster: no look-ahead, determinism per candle, scoring maths, the shipped artifact."""
import json
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

import config
import forecaster as fc
import timeframes

# Small trees so a test model trains in a fraction of a second.
SMALL = dict(max_iter=30, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=20,
             l2_regularization=0.0, random_state=0)


def synthetic_klines(n: int = 3000, seed: int = 0, start: str = "2026-01-01",
                     freq: str = "15min") -> pd.DataFrame:
    """Candles with order flow; each return leans with the previous candle's flow."""
    rng = np.random.default_rng(seed)
    taker = np.clip(0.5 + rng.normal(0, 0.05, n), 0.05, 0.95)
    ret = rng.normal(0, 0.002, n)
    ret[1:] += (taker[:-1] - 0.5) * 0.01
    close = 50_000 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]]
    volume = rng.uniform(50, 150, n)
    return pd.DataFrame({
        "Open": open_, "Close": close,
        "High": np.maximum(open_, close) * (1 + rng.uniform(0, 0.001, n)),
        "Low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.001, n)),
        "Volume": volume, "Trades": rng.integers(500, 1500, n).astype(float),
        "TakerBuyBase": volume * taker,
    }, index=pd.date_range(start, periods=n, freq=freq, tz="UTC"))


@pytest.fixture(scope="module")
def candles():
    return synthetic_klines()


@pytest.fixture(scope="module")
def model(candles):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fc, "HYPERPARAMS", SMALL)
        return fc.train(candles, version="test", meta={"lean": {"threshold": 0.05}})


# ---------- features ----------

def test_features_use_only_past_candles(candles):
    full = fc.build_features(candles)
    prefix = fc.build_features(candles.iloc[:1500])

    pd.testing.assert_frame_equal(prefix, full.iloc[:1500])


def test_the_apps_candle_window_reproduces_training_features(candles):
    # The app sees only the last BINANCE_LIMIT candles; training saw all history.
    live = fc.build_features(candles.iloc[-config.BINANCE_LIMIT:]).iloc[-1]
    trained = fc.build_features(candles).iloc[-1]

    assert np.all(np.abs(live - trained) <= 0.05 * np.abs(trained) + 1e-4)


def test_naive_and_utc_timestamps_give_the_same_features(candles):
    naive = candles.tz_localize(None)

    pd.testing.assert_frame_equal(fc.build_features(naive).reset_index(drop=True),
                                  fc.build_features(candles).reset_index(drop=True))


def test_order_flow_columns_are_required(candles):
    with pytest.raises(ValueError, match="Trades"):
        fc.build_features(candles.drop(columns="Trades"))


def test_finished_candles_drops_the_one_still_forming(candles):
    last_open = candles.index[-1]

    assert len(fc.finished_candles(candles, last_open + timedelta(minutes=7))) == len(candles) - 1
    assert len(fc.finished_candles(candles, last_open + fc.CANDLE)) == len(candles)
    naive = candles.tz_localize(None)
    assert len(fc.finished_candles(naive, last_open + timedelta(minutes=7))) == len(candles) - 1


# ---------- forecasts ----------

def test_forecast_targets_the_forming_candles_close(model, candles):
    f = model.predict(candles, now=candles.index[-1] + timedelta(minutes=5))

    assert f.base_time == candles.index[-2]                    # last finished candle
    assert f.base_price == candles["Close"].iloc[-2]
    assert f.target_time == candles.index[-1] + fc.CANDLE      # close of the forming one
    assert 0 <= f.p_up <= 1 and f.low <= f.median <= f.high
    assert f.lean_threshold == 0.05


def test_forecast_is_the_same_whenever_it_is_asked_during_a_candle(model, candles):
    early = model.predict(candles, now=candles.index[-1] + timedelta(minutes=1))
    moved = candles.copy()
    moved.iloc[-1, moved.columns.get_loc("Close")] *= 1.05     # the forming candle keeps moving
    late = model.predict(moved, now=candles.index[-1] + timedelta(minutes=14))

    assert early == late


def test_short_history_is_refused(model, candles):
    with pytest.raises(ValueError, match="finished candles"):
        model.predict(candles.iloc[:200], now=candles.index[199] + fc.CANDLE)


def test_quantiles_never_cross(model, candles):
    out = model.predict_frame(fc.build_features(candles).iloc[fc.WARMUP_ROWS:])

    assert (out["q10"] <= out["q50"]).all() and (out["q50"] <= out["q90"]).all()


@pytest.mark.parametrize("p_up, lean", [(0.56, "up"), (0.44, "down"), (0.53, None), (0.47, None)])
def test_only_calls_past_the_threshold_lean(p_up, lean):
    f = fc.Forecast(base_time=None, target_time=None, base_price=100.0, p_up=p_up,
                    low=99.0, median=100.0, high=101.0, lean_threshold=0.05)

    assert f.lean == lean


def test_save_and_load_round_trip(model, candles, tmp_path):
    path = tmp_path / "model.joblib"
    model.save(str(path))
    loaded = fc.Forecaster.load(str(path))
    feats = fc.build_features(candles).iloc[-50:]

    assert (loaded.version, loaded.features, loaded.meta) == (model.version, model.features, model.meta)
    pd.testing.assert_frame_equal(loaded.predict_frame(feats), model.predict_frame(feats))


def test_unknown_artifact_format_is_rejected(tmp_path):
    import joblib
    path = tmp_path / "old.joblib"
    joblib.dump({"format": 999}, path)

    with pytest.raises(ValueError, match="format"):
        fc.Forecaster.load(str(path))


# ---------- evaluation ----------

def test_score_matches_a_hand_calculation():
    y = pd.Series([0.01, -0.01, 0.02, 0.0, -0.03])             # the flat close is ignored
    pred = pd.DataFrame({"p_up": [0.7, 0.4, 0.45, 0.9, 0.2],
                         "q10": -0.015, "q50": 0.0, "q90": 0.015}, index=y.index)
    s = fc.score(pred, y, top_share=0.25)

    assert s["n"] == 4
    assert s["hit_rate"] == pytest.approx(0.75)                # wrong only on the 0.45 call
    assert s["majority_rate"] == pytest.approx(0.5)
    assert (s["top_n"], s["top_hit_rate"]) == (1, 1.0)         # the 0.2 call, right
    assert s["brier_skill"] == pytest.approx(1 - 0.148125 / 0.25)
    assert s["interval_coverage"] == pytest.approx(0.5)        # 0.02 and -0.03 fall outside
    assert s["interval_width_pct"] == pytest.approx(3.0)
    assert s["mae_skill"] == pytest.approx(0.0)                # a zero median is the no-change forecast


def test_lean_calibration_matches_a_hand_calculation():
    oos = pd.DataFrame({"p_up": [0.6, 0.45, 0.52, 0.3, 0.5],
                        "y": [0.01, 0.01, -0.01, -0.02, 0.0]})
    lean = fc.lean_calibration(oos, share=0.5)

    assert lean["threshold"] == pytest.approx(0.075)           # median of 0.10 / 0.05 / 0.02 / 0.20
    assert (lean["n"], lean["hit_rate"], lean["majority_rate"]) == (2, 1.0, 0.5)


def test_folds_pool_by_number_of_calls():
    folds = [dict(n=100, hit_rate=0.60, majority_rate=0.50, interval_coverage=0.8,
                  interval_width_pct=0.4, mae_skill=0.004),
             dict(n=300, hit_rate=0.50, majority_rate=0.55, interval_coverage=0.7,
                  interval_width_pct=0.6, mae_skill=0.0)]
    s = fc.summarize_folds(folds)

    assert s["hit_rate"] == pytest.approx(0.525) and s["majority_rate"] == pytest.approx(0.5375)
    assert s["interval_coverage"] == pytest.approx(0.725) and s["mae_skill"] == pytest.approx(0.001)
    assert (s["n"], s["folds"], s["folds_beating_base"]) == (400, 2, 1)
    assert fc.summarize_folds([])["n"] == 0


def test_walk_forward_trains_each_window_only_on_the_past(candles, monkeypatch):
    monkeypatch.setattr(fc, "HYPERPARAMS", SMALL)
    trained_until, real_train = [], fc.train

    def spy(df, version, **kwargs):
        trained_until.append(df.index[-1])
        return real_train(df, version, **kwargs)

    monkeypatch.setattr(fc, "train", spy)
    folds, oos = fc.walk_forward(candles, folds=2, fold_days=5)

    end = candles.index[-2]                                    # the last candle has no next close
    starts = [end - timedelta(days=10), end - timedelta(days=5)]
    assert trained_until == [s - 2 * fc.CANDLE for s in starts]
    assert oos.index.min() == starts[0] + fc.CANDLE and oos.index.max() == end
    assert sum(f["n"] for f in folds) == int((oos["y"] != 0).sum())
    assert oos.groupby("fold").size().index.tolist() == [0, 1]


# ---------- recalibration ----------

def _windows(p_up: np.ndarray, up_rate, folds: int = 3, seed: int = 3) -> tuple[list[dict], pd.DataFrame]:
    """Out-of-sample calls whose real frequency of a higher close is ``up_rate(p_up)``."""
    rng = np.random.default_rng(seed)
    n = len(p_up)
    up = rng.random(n) < up_rate(p_up)
    oos = pd.DataFrame({"p_up": p_up, "q10": -0.01, "q50": 0.0, "q90": 0.01,
                        "y": np.where(up, 0.001, -0.001), "fold": np.repeat(np.arange(folds), n // folds)},
                       index=pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC"))
    folds_meta = [{"start": f"w{k}", "end": f"w{k + 1}"} for k in range(folds)]
    return folds_meta, oos


def test_an_isotonic_map_that_fixes_overconfidence_is_kept_and_rescored():
    p = np.random.default_rng(1).uniform(0.2, 0.8, 9000)
    folds, oos = _windows(p, lambda q: 0.5 + (q - 0.5) / 3)           # every call three times too bold

    r = fc.recalibrate(folds, oos)

    assert r.applied and r.test["applied"]
    assert r.test["isotonic"]["gap"] < r.test["raw"]["gap"] / 2
    assert r.test["isotonic"]["log_loss"] < r.test["raw"]["log_loss"]
    assert [f["start"] for f in r.folds] == ["w1", "w2"]                 # the first window fitted the map
    assert len(r.oos) == 6000 and r.oos["p_up"].quantile([0.05, 0.95]).between(0.35, 0.65).all()
    assert r.calibrator.predict([0.8])[0] == pytest.approx(0.6, abs=0.05)


def test_a_map_that_does_not_help_later_windows_is_not_kept():
    p = np.random.default_rng(2).uniform(0.45, 0.55, 3000)
    folds, oos = _windows(p, lambda q: q)                                 # already calibrated

    r = fc.recalibrate(folds, oos)

    assert not r.applied and r.test["applied"] is False and r.calibrator is None
    assert r.folds is folds and r.oos is oos
    assert r.test["n"] == 2000


def test_one_window_leaves_nothing_to_test_a_map_on():
    folds, oos = _windows(np.full(300, 0.6), lambda q: q, folds=1)

    r = fc.recalibrate(folds, oos)

    assert r.test is None and not r.applied and r.oos is oos


def test_a_kept_map_is_applied_to_every_forecast_and_saved(model, tmp_path):
    from sklearn.isotonic import IsotonicRegression
    feats = fc.build_features(synthetic_klines(n=400)).iloc[-5:]
    halve = IsotonicRegression(out_of_bounds="clip").fit([0.0, 1.0], [0.25, 0.75])  # p -> 0.25 + p / 2
    calibrated = fc.replace(model, calibrator=halve)

    raw, mapped = model.predict_frame(feats), calibrated.predict_frame(feats)

    assert np.allclose(mapped["p_up"], 0.25 + raw["p_up"] / 2)
    assert mapped[["q10", "q50", "q90"]].equals(raw[["q10", "q50", "q90"]])
    calibrated.save(str(tmp_path / "m.joblib"))
    assert np.allclose(fc.Forecaster.load(str(tmp_path / "m.joblib")).predict_frame(feats)["p_up"], mapped["p_up"])


# ---------- Binance rows ----------

def test_klines_frame_drops_the_forming_candle_and_duplicates():
    t0 = int(pd.Timestamp("2026-12-01", tz="UTC").timestamp() * 1000)
    step = 15 * 60_000

    def row(k):
        return [t0 + k * step, "1", "2", "0.5", "1.5", "10", t0 + (k + 1) * step - 1,
                "15", 120, "6", "9", "0"]

    df = fc.klines_frame([row(0), row(1), row(1), row(2)], now_ms=t0 + 2 * step + 60_000)

    assert list(df.index) == [pd.Timestamp(t0, unit="ms", tz="UTC"),
                              pd.Timestamp(t0 + step, unit="ms", tz="UTC")]
    assert list(df.columns) == ["Open", "High", "Low", "Close", "Volume", "Trades", "TakerBuyBase"]
    assert df["Trades"].iloc[0] == 120.0


# ---------- other candle sizes ----------

@pytest.mark.parametrize("interval, minutes", [("15m", 15), ("1h", 60), ("4h", 240), ("1d", 1440)])
def test_interval_strings_round_trip(interval, minutes):
    assert fc.interval_delta(interval) == timedelta(minutes=minutes)
    assert fc.interval_key(timedelta(minutes=minutes)) == interval


def test_unknown_interval_is_rejected():
    with pytest.raises(ValueError, match="unsupported interval"):
        fc.interval_delta("3x")


def test_hourly_model_forecasts_the_forming_hour(tmp_path):
    hourly = synthetic_klines(n=1200, freq="1h")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fc, "HYPERPARAMS", SMALL)
        model = fc.train(hourly, version="test-1h", candle=timedelta(hours=1))
    model.save(str(tmp_path / "m.joblib"))
    loaded = fc.Forecaster.load(str(tmp_path / "m.joblib"))
    last_open = hourly.index[-1]

    f = loaded.predict(hourly, now=last_open + timedelta(minutes=20))   # last candle still forming

    assert loaded.candle == timedelta(hours=1) and f.candle == timedelta(hours=1)
    assert f.base_time == hourly.index[-2] and f.target_time == last_open + timedelta(hours=1)


def test_artifacts_without_a_candle_size_load_as_15_minutes(model, tmp_path):
    import joblib
    path = str(tmp_path / "old.joblib")
    model.save(path)
    blob = joblib.load(path)
    del blob["candle_minutes"]
    joblib.dump(blob, path)

    assert fc.Forecaster.load(path).candle == timedelta(minutes=15)


# ---------- the shipped models ----------

FREQ = {"15m": "15min", "1h": "1h", "4h": "4h"}


@pytest.fixture(scope="module", params=[tf.key for tf in timeframes.TIMEFRAMES])
def shipped(request):
    if int(np.__version__.split(".")[0]) < 2:
        pytest.fail("the models were pickled under NumPy 2: "
                    "install requirements.txt before running the tests")
    tf = timeframes.get(request.param)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                         # e.g. sklearn InconsistentVersionWarning
        return tf, fc.Forecaster.load(tf.artifact)


def test_shipped_model_matches_its_timeframe_and_features(shipped, candles):
    tf, model = shipped
    assert model.version == tf.version
    assert model.candle == tf.candle
    assert model.features == tuple(fc.build_features(candles).columns)
    assert 0 < model.lean_threshold < 0.5
    assert len(model.meta["walk_forward"]) >= 1


def test_shipped_model_forecasts(shipped):
    tf, model = shipped
    bars = synthetic_klines(n=1000, freq=FREQ[tf.key])

    f = model.predict(bars, now=bars.index[-1] + tf.candle / 3)

    assert 0 < f.p_up < 1 and f.low < f.median < f.high
    assert f.target_time == bars.index[-1] + tf.candle


def test_model_card_describes_the_shipped_model(shipped):
    tf, model = shipped
    with open(tf.artifact.replace(".joblib", ".json"), encoding="utf-8") as fh:
        card = json.load(fh)

    assert (card["version"], card["trained_until"]) == (model.version, model.trained_until)
    assert card["features"] == list(model.features)


# ---------- calibration ----------

def test_reliability_bins_hold_equal_calls_and_skip_unchanged_closes():
    oos = pd.DataFrame({"p_up": [0.40, 0.42, 0.45, 0.55, 0.58, 0.60, 0.50],
                        "y":    [-1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 0.0]})   # the last close is unchanged

    table = fc.reliability(oos, bins=2)

    assert [b["n"] for b in table] == [3, 3]
    assert table[0]["p_mean"] == pytest.approx((0.40 + 0.42 + 0.45) / 3)
    assert table[0]["up_rate"] == pytest.approx(1 / 3) and table[1]["up_rate"] == pytest.approx(2 / 3)
    assert table[0]["ci"][0] < table[0]["up_rate"] < table[0]["ci"][1]


def test_calibration_error_is_the_call_weighted_gap():
    table = [{"p_mean": 0.45, "up_rate": 0.40, "n": 100}, {"p_mean": 0.55, "up_rate": 0.58, "n": 300}]

    assert fc.calibration_error(table) == pytest.approx((100 * 0.05 + 300 * 0.03) / 400)
    assert fc.calibration_error([]) is None and fc.reliability(pd.DataFrame({"p_up": [], "y": []})) == []


def _bin(p_mean, up_rate, ci):
    return {"p_mean": p_mean, "up_rate": up_rate, "n": 500, "ci": list(ci)}


def test_an_end_is_overconfident_only_when_its_interval_excludes_the_stated_chance():
    both = [_bin(0.43, 0.47, (0.44, 0.51)), _bin(0.50, 0.50, (0.46, 0.54)), _bin(0.59, 0.52, (0.48, 0.56))]
    noise = [_bin(0.44, 0.47, (0.42, 0.53)), _bin(0.61, 0.56, (0.50, 0.61 + 0.002))]   # nearer 50%, inside the CI

    assert fc.overconfident_ends(both) == ("up", "down")
    assert fc.overconfident_ends(noise) == ()
    assert fc.overconfident_ends([_bin(0.47, 0.47, (0.43, 0.51)), both[2]]) == ("up",)
    assert fc.overconfident_ends(both[:1]) == ()


def test_chance_gap_is_what_a_calibrated_model_shows_from_sampling_alone():
    small = [{"p_mean": 0.5, "up_rate": 0.5, "n": 100}]
    large = [{"p_mean": 0.5, "up_rate": 0.5, "n": 10_000}]

    # E|k/n - 1/2| for n = 100 at p = 1/2 is about 0.0396; it shrinks like 1/sqrt(n)
    assert fc.chance_gap(small) == pytest.approx(0.0396, abs=0.001)
    assert fc.chance_gap(large) == pytest.approx(fc.chance_gap(small) / 10, rel=0.05)
    assert fc.chance_gap([]) is None
