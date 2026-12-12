"""Probabilistic BTC forecaster for one candle size (15m, 1h, 4h; see ``timeframes``).

Gradient-boosted trees (scikit-learn) over price, volatility and Binance
order-flow features. Instead of a point price, the forecaster predicts the
next candle's *return*:

* the probability that the next close finishes above the last close, and
* the 10th, 50th and 90th percentiles of where that close lands.

A forecast is made from finished candles only. Every visitor during a candle
therefore gets the same forecast for its close, which keeps the track record
deterministic and impossible to cherry-pick.

Training and serving share ``build_features``, so they can't drift apart.
No Streamlit here.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

CANDLE = timedelta(minutes=15)       # default candle; each Forecaster carries its own
REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume", "Trades", "TakerBuyBase")
WARMUP_ROWS = 300                    # EMA-200 and 96-candle windows need this much history
QUANTILES = (0.1, 0.5, 0.9)
# Heavily regularised: the signal in short-horizon returns is faint, so small,
# well-populated leaves generalise better. Chosen on the two older 15-minute
# walk-forward folds; the newest fold was only used as a final check. Longer
# timeframes have fewer candles and override min_samples_leaf (see timeframes).
HYPERPARAMS = dict(max_iter=250, learning_rate=0.03, max_leaf_nodes=15,
                   min_samples_leaf=1500, l2_regularization=5.0, random_state=7)
LEAN_SHARE = 0.2                     # only the most confident fifth of calls counts as a lean
RELIABILITY_BINS = 10                # equal-count bins for the calibration chart
ARTIFACT_FORMAT = 1


# ==============================================================================
# FEATURES
# ==============================================================================

def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + gain / loss)).fillna(50)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """One row of features per candle, using only that candle and earlier ones."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"forecaster needs columns {missing}")
    c = df["Close"]
    log_ret = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for k in (1, 2, 4, 8, 16, 32, 96):
        f[f"ret_{k}"] = np.log(c / c.shift(k))
    for n in (8, 32, 96):
        f[f"vol_{n}"] = log_ret.rolling(n).std()
    f["vol_ratio"] = f["vol_8"] / f["vol_96"]
    f["range"] = (df["High"] - df["Low"]) / c
    f["range_8"] = f["range"].rolling(8).mean()
    f["body"] = (c - df["Open"]) / df["Open"]
    taker = (df["TakerBuyBase"] / df["Volume"]).replace([np.inf, -np.inf], np.nan)
    f["taker"] = taker
    f["taker_4"] = taker.rolling(4).mean()
    f["taker_16"] = taker.rolling(16).mean()
    log_vol = np.log(df["Volume"].replace(0, np.nan))
    f["volume_z"] = (log_vol - log_vol.rolling(96).mean()) / log_vol.rolling(96).std()
    log_trades = np.log(df["Trades"] + 1)
    f["trades_z"] = log_trades - log_trades.rolling(96).mean()
    f["rsi"] = _rsi(c) / 100
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    f["macd"] = macd / c
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    for n in (21, 55, 200):
        f[f"dist_ema{n}"] = c / c.ewm(span=n, adjust=False).mean() - 1
    hour = df.index.hour + df.index.minute / 60
    f["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    f["dow"] = df.index.dayofweek
    return f


def next_log_return(df: pd.DataFrame) -> pd.Series:
    """Training target: log return from each candle's close to the next one's."""
    return np.log(df["Close"].shift(-1) / df["Close"])


def interval_delta(interval: str) -> timedelta:
    """Binance interval string ("15m", "1h", "4h", "1d") as a duration."""
    units = {"m": 1, "h": 60, "d": 1440}
    try:
        return timedelta(minutes=int(interval[:-1]) * units[interval[-1]])
    except (KeyError, ValueError):
        raise ValueError(f"unsupported interval {interval!r}") from None


def interval_key(candle: timedelta) -> str:
    """Inverse of ``interval_delta``: timedelta(hours=4) → "4h"."""
    minutes = int(candle.total_seconds() // 60)
    for unit, size in (("d", 1440), ("h", 60)):
        if minutes % size == 0:
            return f"{minutes // size}{unit}"
    return f"{minutes}m"


def finished_candles(df: pd.DataFrame, now: datetime, candle: timedelta = CANDLE) -> pd.DataFrame:
    """Drop a still-forming last candle (open time + candle length still in the future)."""
    now_ts = pd.Timestamp(now).tz_convert("UTC") if pd.Timestamp(now).tzinfo else pd.Timestamp(now, tz="UTC")
    idx = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return df[(idx + candle) <= now_ts]


# ==============================================================================
# MODEL
# ==============================================================================

@dataclass(frozen=True)
class Forecast:
    """Where the next close is likely to land, relative to the last finished close."""

    base_time: datetime              # open time of the last finished candle (UTC)
    target_time: datetime            # the close being forecast
    base_price: float                # the last finished close
    p_up: float                      # probability the target close ends above base_price
    low: float                       # 10th percentile close
    median: float
    high: float                      # 90th percentile close
    lean_threshold: float            # |p_up − 0.5| needed for a call to count as a lean
    candle: timedelta = CANDLE       # candle size of the model that made it

    @property
    def predicted_up(self) -> bool:
        return self.p_up > 0.5

    @property
    def lean(self) -> str | None:
        """"up" / "down" when the signal is in the historically useful top fifth, else None."""
        if abs(self.p_up - 0.5) < self.lean_threshold:
            return None
        return "up" if self.predicted_up else "down"


@dataclass
class Forecaster:
    version: str
    features: tuple[str, ...]
    classifier: object
    quantile_models: dict[float, object]
    trained_until: str
    meta: dict = field(default_factory=dict)
    candle: timedelta = CANDLE
    calibrator: object | None = None     # isotonic map of P(up), kept only when it passed `recalibrate`

    @property
    def lean_threshold(self) -> float:
        return float(self.meta.get("lean", {}).get("threshold", 0.0))

    # ----- inference -----

    def predict_frame(self, feats: pd.DataFrame) -> pd.DataFrame:
        """Vectorised p_up and return quantiles for every row of a feature frame."""
        X = feats[list(self.features)]
        out = pd.DataFrame(index=feats.index)
        p_up = self.classifier.predict_proba(X)[:, 1]
        out["p_up"] = self.calibrator.predict(p_up) if self.calibrator is not None else p_up
        qs = np.column_stack([self.quantile_models[q].predict(X) for q in QUANTILES])
        qs.sort(axis=1)                       # independently fitted quantiles may cross
        for i, q in enumerate(QUANTILES):
            out[f"q{int(q * 100)}"] = qs[:, i]
        return out

    def predict(self, df: pd.DataFrame, now: datetime | None = None) -> Forecast:
        """Forecast the close of the candle after the last finished one."""
        now = now or datetime.now(timezone.utc)
        done = finished_candles(df, now, self.candle)
        if len(done) < WARMUP_ROWS:
            raise ValueError(f"need {WARMUP_ROWS} finished candles, got {len(done)}")
        row = self.predict_frame(build_features(done).iloc[[-1]]).iloc[0]
        base_time = pd.Timestamp(done.index[-1])
        base_time = (base_time.tz_localize("UTC") if base_time.tzinfo is None
                     else base_time.tz_convert("UTC")).to_pydatetime()
        base = float(done["Close"].iloc[-1])
        return Forecast(base_time=base_time, target_time=base_time + 2 * self.candle, base_price=base,
                        p_up=float(row["p_up"]), low=base * math.exp(row["q10"]),
                        median=base * math.exp(row["q50"]), high=base * math.exp(row["q90"]),
                        lean_threshold=self.lean_threshold, candle=self.candle)

    # ----- persistence -----

    def save(self, path: str) -> None:
        import joblib
        import sklearn
        joblib.dump({
            "format": ARTIFACT_FORMAT, "version": self.version, "features": list(self.features),
            "classifier": self.classifier, "quantile_models": self.quantile_models,
            "trained_until": self.trained_until, "meta": self.meta,
            "candle_minutes": int(self.candle.total_seconds() // 60), "calibrator": self.calibrator,
            "sklearn_version": sklearn.__version__,
        }, path, compress=3)

    @classmethod
    def load(cls, path: str) -> "Forecaster":
        import joblib
        blob = joblib.load(path)
        if blob.get("format") != ARTIFACT_FORMAT:
            raise ValueError(f"unsupported forecaster artifact format {blob.get('format')}")
        return cls(version=blob["version"], features=tuple(blob["features"]),
                   classifier=blob["classifier"], quantile_models=blob["quantile_models"],
                   trained_until=blob["trained_until"], meta=blob.get("meta", {}),
                   candle=timedelta(minutes=blob.get("candle_minutes", 15)),
                   calibrator=blob.get("calibrator"))


def _training_frame(df: pd.DataFrame) -> pd.DataFrame:
    feats = build_features(df)
    return feats.assign(y=next_log_return(df)).iloc[WARMUP_ROWS:].dropna(subset=["y"])


def train(df: pd.DataFrame, version: str, meta: dict | None = None, candle: timedelta = CANDLE,
          hyperparams: dict | None = None) -> Forecaster:
    """Fit the direction classifier and the three return quantiles on finished candles."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    params = hyperparams or HYPERPARAMS
    data = _training_frame(df)
    cols = [c for c in data.columns if c != "y"]
    X, y = data[cols], data["y"]
    classifier = HistGradientBoostingClassifier(**params).fit(X, y > 0)
    quantile_models = {q: HistGradientBoostingRegressor(loss="quantile", quantile=q, **params).fit(X, y)
                       for q in QUANTILES}
    return Forecaster(version=version, features=tuple(cols), classifier=classifier,
                      quantile_models=quantile_models,
                      trained_until=pd.Timestamp(data.index[-1]).isoformat(), meta=meta or {},
                      candle=candle)


# ==============================================================================
# EVALUATION
# ==============================================================================

def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = hits / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return centre - half, centre + half


def score(pred: pd.DataFrame, y: pd.Series, top_share: float = LEAN_SHARE) -> dict:
    """Out-of-sample scores for ``predict_frame`` output against realised log returns."""
    keep = y != 0                                       # exactly flat closes carry no direction
    pred, y = pred[keep], y[keep]
    up = (y > 0).values
    called = (pred["p_up"] > 0.5).values
    hits = called == up
    conviction = np.abs(pred["p_up"].values - 0.5)
    top = conviction >= np.quantile(conviction, 1 - top_share)
    base_rate = up.mean()
    brier = np.mean((pred["p_up"].values - up) ** 2)
    brier_ref = np.mean((base_rate - up) ** 2)
    lo, hi = wilson(int(hits.sum()), len(hits))
    inside = (y.values >= pred["q10"].values) & (y.values <= pred["q90"].values)
    model_mae = np.mean(np.abs(np.exp(pred["q50"].values) - np.exp(y.values)))
    naive_mae = np.mean(np.abs(1 - np.exp(y.values)))
    return {
        "n": int(len(y)),
        "hit_rate": float(hits.mean()), "hit_ci": [round(lo, 4), round(hi, 4)],
        "majority_rate": float(max(base_rate, 1 - base_rate)),
        "top_hit_rate": float(hits[top].mean()), "top_n": int(top.sum()),
        "brier_skill": float(1 - brier / brier_ref) if brier_ref else 0.0,
        "interval_coverage": float(inside.mean()),
        "interval_width_pct": float(np.median(pred["q90"] - pred["q10"]) * 100),
        "mae_skill": float(1 - model_mae / naive_mae) if naive_mae else 0.0,
    }


def walk_forward(df: pd.DataFrame, folds: int = 3, fold_days: int = 30, candle: timedelta = CANDLE,
                 hyperparams: dict | None = None) -> tuple[list[dict], pd.DataFrame]:
    """Train on everything before each fold and score the fold, oldest first.

    Returns the per-fold scores and every out-of-sample prediction (with the
    realised return in column ``y`` and the window's position in ``fold``), for
    calibrating what counts as a lean.
    """
    data = _training_frame(df)
    end = data.index[-1]
    results, oos = [], []
    for k in range(folds, 0, -1):
        start = end - timedelta(days=fold_days * k)
        stop = end - timedelta(days=fold_days * (k - 1))
        model = train(df.loc[: start - 2 * candle], version="walk-forward", candle=candle,
                      hyperparams=hyperparams)
        test = data[(data.index > start) & (data.index <= stop)]
        pred = model.predict_frame(test).assign(y=test["y"], fold=len(results))
        res = score(pred, test["y"])
        res.update(start=f"{start:%Y-%m-%d}", end=f"{stop:%Y-%m-%d}")
        results.append(res)
        oos.append(pred)
    return results, pd.concat(oos)


def summarize_folds(folds: list[dict]) -> dict:
    """Pool per-fold scores into one call-weighted summary (for the model card)."""
    n = sum(f["n"] for f in folds)
    if not n:
        return {"n": 0, "folds": 0, "folds_beating_base": 0}

    def pooled(key: str) -> float:
        return sum(f[key] * f["n"] for f in folds) / n

    return {
        "n": n, "folds": len(folds),
        "folds_beating_base": sum(f["hit_rate"] > f["majority_rate"] for f in folds),
        "hit_rate": pooled("hit_rate"), "majority_rate": pooled("majority_rate"),
        "interval_coverage": pooled("interval_coverage"),
        "interval_width_pct": pooled("interval_width_pct"),
        "mae_skill": pooled("mae_skill"),
    }


def lean_calibration(oos: pd.DataFrame, share: float = LEAN_SHARE) -> dict:
    """Conviction threshold for the top ``share`` of out-of-sample calls, and how those calls did."""
    oos = oos[oos["y"] != 0]
    conviction = (oos["p_up"] - 0.5).abs()
    threshold = float(conviction.quantile(1 - share))
    leans = oos[conviction >= threshold]
    up = leans["y"] > 0
    hits = int(((leans["p_up"] > 0.5) == up).sum())
    all_up = (oos["y"] > 0).mean()
    lo, hi = wilson(hits, len(leans))
    return {"threshold": threshold, "share": share, "n": int(len(leans)),
            "hit_rate": hits / len(leans), "hit_ci": [round(lo, 4), round(hi, 4)],
            "majority_rate": float(max(all_up, 1 - all_up))}


def reliability(oos: pd.DataFrame, bins: int = RELIABILITY_BINS) -> list[dict]:
    """How often the close was higher, per bin of the out-of-sample chance of a higher close.

    Bins hold equal numbers of calls, so each point rests on the same amount of
    evidence. A calibrated model sits on the diagonal: the closes it gave 55%
    finished higher about 55% of the time. Unchanged closes are left out, as in scoring.
    """
    oos = oos[oos["y"] != 0]
    if oos.empty:
        return []
    groups = pd.qcut(oos["p_up"].rank(method="first"), q=min(bins, len(oos)), labels=False)
    table = []
    for _, g in oos.groupby(groups):
        hits = int((g["y"] > 0).sum())
        lo, hi = wilson(hits, len(g))
        table.append({"p_mean": float(g["p_up"].mean()), "up_rate": hits / len(g), "n": int(len(g)),
                      "ci": [round(lo, 4), round(hi, 4)]})
    return table


def overconfident_ends(table: list[dict]) -> tuple[str, ...]:
    """The ends ("up", "down") whose strongest calls fell short of their stated chance beyond chance.

    An end counts only when its bin's 95% interval excludes the chance it was
    given: a point estimate a little nearer 50% is what noise alone produces.
    """
    if len(table) < 2:
        return ()
    low, high = table[0], table[-1]
    ends = []
    if high["p_mean"] > 0.5 and high["ci"][1] < high["p_mean"]:
        ends.append("up")
    if low["p_mean"] < 0.5 and low["ci"][0] > low["p_mean"]:
        ends.append("down")
    return tuple(ends)


def calibration_error(table: list[dict]) -> float | None:
    """Call-weighted mean gap between the predicted chance and the observed frequency."""
    n = sum(b["n"] for b in table)
    return sum(b["n"] * abs(b["p_mean"] - b["up_rate"]) for b in table) / n if n else None


def chance_gap(table: list[dict]) -> float | None:
    """The gap a perfectly calibrated model would still show, on average, with the same bins.

    Each bin of n calls stated p and lands at k/n with k ~ Binomial(n, p), so
    even a perfect model shows E|k/n − p| > 0. Measured gaps near this are noise.
    """
    n_total = sum(b["n"] for b in table)
    if not n_total:
        return None
    expected = 0.0
    for b in table:
        n, p = b["n"], b["p_mean"]
        k = np.arange(n + 1)
        expected += n * float(np.sum(_binomial_pmf(n, p) * np.abs(k / n - p)))
    return expected / n_total


def _binomial_pmf(n: int, p: float) -> np.ndarray:
    """P(k successes in n trials) for k = 0..n, in log space so large n doesn't overflow."""
    p = min(max(p, 1e-12), 1 - 1e-12)
    k = np.arange(n + 1)
    log_choose = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k])
    return np.exp(log_choose + k * math.log(p) + (n - k) * math.log1p(-p))


# ==============================================================================
# RECALIBRATION
# ==============================================================================

@dataclass(frozen=True)
class Recalibration:
    """The outcome of testing an isotonic map of P(up) on walk-forward windows it was not fitted to.

    When the map is kept, ``folds`` and ``oos`` describe the model as it will
    run (with the map) on the windows after the first, which was spent fitting
    it. Otherwise they are the walk-forward results, unchanged.
    """
    test: dict | None                 # held-out log loss and calibration gap, raw vs isotonic
    calibrator: object | None         # fitted on every test window; None when not kept
    folds: list[dict]
    oos: pd.DataFrame

    @property
    def applied(self) -> bool:
        return self.calibrator is not None


def log_loss(p: np.ndarray, up: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(up * np.log(p) + (1 - up) * np.log(1 - p)))


def _fit_isotonic(scored: pd.DataFrame):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
        scored["p_up"].values, (scored["y"] > 0).values)


def _calibration_scores(scored: pd.DataFrame) -> dict:
    return {"log_loss": round(log_loss(scored["p_up"].values, (scored["y"] > 0).values), 5),
            "gap": round(calibration_error(reliability(scored)), 5)}


def recalibrate(folds: list[dict], oos: pd.DataFrame) -> Recalibration:
    """Fit an isotonic map of P(up) on earlier test windows; keep it only if it helps the later ones.

    Each window from the second on is recalibrated with a map fitted only on
    the windows before it, so nothing is judged on data it was fitted to. The
    map is kept when it lowers both the log loss and the calibration gap of
    those windows; it is then refitted on every window for the live model.
    """
    unchanged = Recalibration(None, None, folds, oos)
    windows = sorted(oos["fold"].unique())
    if len(windows) < 2:
        return unchanged
    scored = oos[oos["y"] != 0]
    parts = []
    for w in windows[1:]:
        part = oos[oos["fold"] == w]
        earlier = _fit_isotonic(scored[scored["fold"] < w])
        parts.append(part.assign(p_up=earlier.predict(part["p_up"].values)))
    held_out = pd.concat(parts)
    raw = scored[scored["fold"] > windows[0]]
    test = {"n": len(raw), "raw": _calibration_scores(raw),
            "isotonic": _calibration_scores(held_out[held_out["y"] != 0])}
    test["applied"] = (test["isotonic"]["log_loss"] < test["raw"]["log_loss"]
                       and test["isotonic"]["gap"] < test["raw"]["gap"])
    if not test["applied"]:
        return replace(unchanged, test=test)
    rescored = [{**score(part, part["y"]), "start": folds[w]["start"], "end": folds[w]["end"]}
                for w, part in held_out.groupby("fold")]
    return Recalibration(test, _fit_isotonic(scored), rescored, held_out)


# ==============================================================================
# DATA (training only; the app fetches its own live candles)
# ==============================================================================

def download_klines(base_url: str, start: datetime, symbol: str = "BTCUSDT", interval: str = "15m",
                    session=None, pause: float = 0.05) -> pd.DataFrame:
    """Finished candles of one interval from ``start`` until now, with order-flow columns."""
    http = session or requests
    step_ms = int(interval_delta(interval).total_seconds() * 1000)
    rows, cursor = [], int(start.timestamp() * 1000)
    now_ms = int(time.time() * 1000)
    while cursor < now_ms:
        r = http.get(f"{base_url}/api/v3/klines", timeout=15, params={
            "symbol": symbol, "interval": interval, "startTime": cursor, "limit": 1000})
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows += batch
        cursor = batch[-1][0] + step_ms
        time.sleep(pause)
    return klines_frame(rows, now_ms)


def recent_klines(base_url: str, symbol: str = "BTCUSDT", limit: int = 1000, interval: str = "15m",
                  session=None) -> tuple[pd.DataFrame, datetime]:
    """The latest ``limit`` candles (the forming one included) and when they were requested.

    Pass the request time to ``Forecaster.predict``: judging which candles are
    finished by the clock *after* a slow response could treat the forming
    candle as closed.
    """
    http = session or requests
    requested_at = datetime.now(timezone.utc)
    r = http.get(f"{base_url}/api/v3/klines", timeout=15, params={
        "symbol": symbol, "interval": interval, "limit": limit})
    r.raise_for_status()
    return klines_frame(r.json()), requested_at


def klines_frame(rows: list, now_ms: int | None = None) -> pd.DataFrame:
    """Binance kline rows → frame indexed by UTC open time; forming candle dropped if now given."""
    cols = ["open_time", "Open", "High", "Low", "Close", "Volume", "close_time",
            "QuoteVolume", "Trades", "TakerBuyBase", "TakerBuyQuote", "_ignore"]
    df = pd.DataFrame(rows, columns=cols)
    if now_ms is not None:
        df = df[df["close_time"].astype("int64") < now_ms]
    num = ["Open", "High", "Low", "Close", "Volume", "Trades", "TakerBuyBase"]
    df[num] = df[num].astype(float)
    df.index = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    return df[num][~df.index.duplicated()].sort_index()


def write_model_card(path: str, forecaster: Forecaster) -> None:
    """Human-readable sidecar with the training window and out-of-sample scores."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"version": forecaster.version, "trained_until": forecaster.trained_until,
                   "candle_minutes": int(forecaster.candle.total_seconds() // 60),
                   "features": list(forecaster.features), **forecaster.meta}, f, indent=2)
