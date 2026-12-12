"""Train a probabilistic forecaster and write its artifact plus model card.

    python scripts/train_forecaster.py                   # the 15-minute model
    python scripts/train_forecaster.py --timeframe 4h    # one timeframe (15m, 1h, 4h)
    python scripts/train_forecaster.py --timeframe all   # every timeframe
    python scripts/train_forecaster.py --timeframe all --release --summary out.md

Steps per timeframe: download finished BTCUSDT candles from Binance, score a
walk-forward evaluation (each fold trained only on data before it), then fit
the final model on everything and save it. Re-run it to refresh the models;
the edge on short-horizon returns is small and fades, so stale models should
be retrained. Data window, fold length and leaf size come from ``timeframes``.

Without ``--release`` the current model file is overwritten in place (for
experiments). With it, each candidate gets the next version and file name, has
to pass the quality gate in ``release``, and only then replaces the live model
in ``models/registry.json``; the monthly ``retrain`` workflow runs it this way.
"""
import argparse
import os
import sys
from dataclasses import replace
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config  # noqa: E402
import forecaster as fc  # noqa: E402
import release  # noqa: E402
import timeframes  # noqa: E402

RELEASE_NOTE = (
    "Each candidate was walk-forward tested on data it never trained on and had to pass the "
    "quality gate in `release.py`. Merging makes the proposed versions live; each starts a fresh "
    "track record, the previous one stays listed under Earlier models, and the previous model files "
    "are removed (they stay in the git history).")


def fit_timeframe(tf: timeframes.Timeframe, folds: int, start: str | None, version: str) -> fc.Forecaster:
    """Download, score a walk-forward evaluation, then fit on everything. Nothing is saved."""
    first = datetime.fromisoformat(start or tf.train_start).replace(tzinfo=timezone.utc)
    params = {**fc.HYPERPARAMS, "min_samples_leaf": tf.min_samples_leaf}
    print(f"\n=== {tf.name} ({version}) ===")
    print(f"Downloading BTCUSDT {tf.key} candles since {first:%Y-%m-%d} ...")
    df = fc.download_klines(config.BINANCE_BASE_URL, first, interval=tf.key)
    print(f"  {len(df):,} finished candles, {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d %H:%M} UTC")

    print(f"Walk-forward: {folds} folds x {tf.fold_days} days ...")
    results, oos = fc.walk_forward(df, folds=folds, fold_days=tf.fold_days, candle=tf.candle,
                                   hyperparams=params)
    recal = fc.recalibrate(results, oos)
    results, oos = recal.folds, recal.oos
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
    if recal.test:
        raw, iso = recal.test["raw"], recal.test["isotonic"]
        print(f"  isotonic recalibration on later windows: gap {raw['gap']:.4f} -> {iso['gap']:.4f}, "
              f"log loss {raw['log_loss']:.5f} -> {iso['log_loss']:.5f}: "
              f"{'applied (scores above are recalibrated)' if recal.applied else 'not applied'}")

    print("Training the final model on all candles ...")
    model = fc.train(df, version=version, candle=tf.candle, hyperparams=params, meta={
        "timeframe": tf.key,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_start": df.index[0].isoformat(), "rows": len(df),
        "walk_forward": results, "lean": lean, "reliability": fc.reliability(oos),
        "recalibration": recal.test, "hyperparameters": params,
    })
    return replace(model, calibrator=recal.calibrator)


def _card(artifact: str) -> str:
    return os.path.splitext(artifact)[0] + ".json"


def save_model(model: fc.Forecaster, artifact: str) -> None:
    out = os.path.join(ROOT, artifact)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    model.save(out)
    fc.write_model_card(_card(out), model)
    print(f"Saved {artifact} ({os.path.getsize(out) / 1e6:.1f} MB) and its model card; "
          f"trained until {model.trained_until}")


def release_timeframe(tf: timeframes.Timeframe, folds: int, start: str | None, registry: dict) -> str:
    """Train the next version; if it passes the gate, save it and point the registry at it."""
    version, artifact = timeframes.next_release(tf)
    model = fit_timeframe(tf, folds, start, version)
    gate = release.check(model.meta)
    if gate.passed:
        save_model(model, artifact)
        for old in (tf.artifact, _card(tf.artifact)):
            path = os.path.join(ROOT, old)
            if os.path.exists(path):
                os.remove(path)
        registry[tf.key] = timeframes.release_entry(tf, version, artifact)
    print("Gate:", "passed" if gate.passed else "failed: " + "; ".join(gate.failures))
    return release.summary_line(tf.key, version, gate)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeframe", default=timeframes.DEFAULT.key,
                    choices=[tf.key for tf in timeframes.TIMEFRAMES] + ["all"])
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--start", help="first candle (UTC date); defaults to the timeframe's")
    ap.add_argument("--release", action="store_true",
                    help="train the next version behind the quality gate and update the registry")
    ap.add_argument("--summary", help="with --release: write a Markdown summary to this file")
    args = ap.parse_args()
    chosen = timeframes.TIMEFRAMES if args.timeframe == "all" else (timeframes.get(args.timeframe),)
    if not args.release:
        for tf in chosen:
            save_model(fit_timeframe(tf, args.folds, args.start, tf.version), tf.artifact)
        return
    registry = timeframes.load_registry()
    lines = [release_timeframe(tf, args.folds, args.start, registry) for tf in chosen]
    timeframes.save_registry(registry)
    summary = "\n".join(["## Retrained forecasters", "", RELEASE_NOTE, "", release.SUMMARY_HEADER, *lines,
                         "", "Not financial advice."])
    print("\n" + summary)
    if args.summary:
        with open(args.summary, "w", encoding="utf-8") as f:
            f.write(summary + "\n")


if __name__ == "__main__":
    main()
