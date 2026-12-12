"""Train the probabilistic forecaster and write its artifact plus model card.

    python scripts/train_forecaster.py                 # since 2024-06-01, writes models/
    python scripts/train_forecaster.py --start 2025-01-01 --folds 4

Steps: download finished BTCUSDT 15m candles from Binance, score a walk-forward
evaluation (each fold trained only on data before it), then fit the final
model on everything and save it. Re-run it to refresh the model; the edge on
15-minute returns is small and fades, so stale models should be retrained.
"""
import argparse
import os
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
import forecaster as fc  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="2024-06-01", help="first candle (UTC date)")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--fold-days", type=int, default=30)
    ap.add_argument("--version", default=config.FORECASTER_VERSION)
    ap.add_argument("--out", default=os.path.join(ROOT, config.FORECASTER_PATH))
    args = ap.parse_args()

    start = datetime.fromisoformat(args.start).replace(tzinfo=timezone.utc)
    print(f"Downloading BTCUSDT 15m candles since {start:%Y-%m-%d} ...")
    df = fc.download_klines(config.BINANCE_BASE_URL, start)
    print(f"  {len(df):,} finished candles, {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d %H:%M} UTC")

    print(f"Walk-forward: {args.folds} folds x {args.fold_days} days ...")
    folds, oos = fc.walk_forward(df, folds=args.folds, fold_days=args.fold_days)
    lean = fc.lean_calibration(oos)
    print(f"  {'test window':23} {'n':>5} {'hit':>6} {'majority':>8} {'top 20%':>7} "
          f"{'brier skill':>11} {'80% cover':>9} {'width':>6}")
    for r in folds:
        print(f"  {r['start']} -> {r['end']} {r['n']:>5} {r['hit_rate']:>6.3f} {r['majority_rate']:>8.3f} "
              f"{r['top_hit_rate']:>7.3f} {r['brier_skill']:>+11.4f} {r['interval_coverage']:>9.3f} "
              f"{r['interval_width_pct']:>5.2f}%")

    print(f"  leans (top {lean['share']:.0%} conviction, |p-0.5| >= {lean['threshold']:.4f}): "
          f"{lean['hit_rate']:.3f} right over {lean['n']:,} calls (95% CI {lean['hit_ci'][0]:.3f}-"
          f"{lean['hit_ci'][1]:.3f}) vs {lean['majority_rate']:.3f} always-majority")

    print("Training the final model on all candles ...")
    model = fc.train(df, version=args.version, meta={
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_start": df.index[0].isoformat(), "rows": len(df),
        "walk_forward": folds, "lean": lean, "hyperparameters": fc.HYPERPARAMS,
    })
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    model.save(args.out)
    card = os.path.splitext(args.out)[0] + ".json"
    fc.write_model_card(card, model)
    print(f"Saved {os.path.relpath(args.out, ROOT)} ({os.path.getsize(args.out) / 1e6:.1f} MB) "
          f"and {os.path.relpath(card, ROOT)}; trained until {model.trained_until}")


if __name__ == "__main__":
    main()
