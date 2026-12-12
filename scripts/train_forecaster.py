"""Train a probabilistic forecaster and write its artifact plus model card.

    python scripts/train_forecaster.py                   # the 15-minute model
    python scripts/train_forecaster.py --timeframe 4h    # one timeframe (15m, 1h, 4h)
    python scripts/train_forecaster.py --timeframe all   # every timeframe

Steps per timeframe: download finished BTCUSDT candles from Binance, score a
walk-forward evaluation (each fold trained only on data before it), then fit
the final model on everything and save it. Re-run it to refresh the models;
the edge on short-horizon returns is small and fades, so stale models should
be retrained. Data window, fold length and leaf size come from ``timeframes``.
"""
import argparse
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
import forecaster as fc  # noqa: E402
import timeframes  # noqa: E402


def train_timeframe(tf: timeframes.Timeframe, folds: int, start: str | None) -> None:
    first = datetime.fromisoformat(start or tf.train_start).replace(tzinfo=timezone.utc)
    params = {**fc.HYPERPARAMS, "min_samples_leaf": tf.min_samples_leaf}
    print(f"\n=== {tf.name} ({tf.version}) ===")
    print(f"Downloading BTCUSDT {tf.key} candles since {first:%Y-%m-%d} ...")
    df = fc.download_klines(config.BINANCE_BASE_URL, first, interval=tf.key)
    print(f"  {len(df):,} finished candles, {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d %H:%M} UTC")

    print(f"Walk-forward: {folds} folds x {tf.fold_days} days ...")
    results, oos = fc.walk_forward(df, folds=folds, fold_days=tf.fold_days, candle=tf.candle,
                                   hyperparams=params)
    lean = fc.lean_calibration(oos)
    print(f"  {'test window':23} {'n':>5} {'hit':>6} {'majority':>8} {'top 20%':>7} "
          f"{'brier skill':>11} {'80% cover':>9} {'width':>6}")
    for r in results:
        print(f"  {r['start']} -> {r['end']} {r['n']:>5} {r['hit_rate']:>6.3f} {r['majority_rate']:>8.3f} "
              f"{r['top_hit_rate']:>7.3f} {r['brier_skill']:>+11.4f} {r['interval_coverage']:>9.3f} "
              f"{r['interval_width_pct']:>5.2f}%")
    print(f"  leans (top {lean['share']:.0%} conviction, |p-0.5| >= {lean['threshold']:.4f}): "
          f"{lean['hit_rate']:.3f} right over {lean['n']:,} calls (95% CI {lean['hit_ci'][0]:.3f}-"
          f"{lean['hit_ci'][1]:.3f}) vs {lean['majority_rate']:.3f} always-majority")

    print("Training the final model on all candles ...")
    model = fc.train(df, version=tf.version, candle=tf.candle, hyperparams=params, meta={
        "timeframe": tf.key,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_start": df.index[0].isoformat(), "rows": len(df),
        "walk_forward": results, "lean": lean, "hyperparameters": params,
    })
    out = os.path.join(ROOT, tf.artifact)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    model.save(out)
    card = os.path.splitext(out)[0] + ".json"
    fc.write_model_card(card, model)
    print(f"Saved {tf.artifact} ({os.path.getsize(out) / 1e6:.1f} MB) and "
          f"{os.path.relpath(card, ROOT)}; trained until {model.trained_until}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeframe", default=timeframes.DEFAULT.key,
                    choices=[tf.key for tf in timeframes.TIMEFRAMES] + ["all"])
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--start", help="first candle (UTC date); defaults to the timeframe's")
    args = ap.parse_args()
    chosen = timeframes.TIMEFRAMES if args.timeframe == "all" else (timeframes.get(args.timeframe),)
    for tf in chosen:
        train_timeframe(tf, args.folds, args.start)


if __name__ == "__main__":
    main()
