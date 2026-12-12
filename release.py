"""The quality gate a retrained model has to pass before it is proposed for release.

Pure checks over the model's own walk-forward scores (its ``meta``); no
network, no files. ``scripts/train_forecaster.py --release`` applies it, and
the monthly ``retrain`` workflow opens a pull request only for models that pass,
so a person still decides what goes live.
"""
from __future__ import annotations

from dataclasses import dataclass

import forecaster as fc

MIN_FOLDS_BEATING_BASE = 2               # of the walk-forward test windows
COVERAGE_BAND = (0.75, 0.85)             # the 80% range has to hold roughly 80% of closes


@dataclass(frozen=True)
class GateResult:
    passed: bool
    failures: tuple[str, ...]            # plain-language reasons, empty when it passed
    scores: dict                         # pooled walk-forward scores the decision used


def check(meta: dict) -> GateResult:
    folds = meta.get("walk_forward") or []
    if not folds:
        return GateResult(False, ("no walk-forward evaluation on file",), {})
    s = fc.summarize_folds(folds)
    failures = []
    if s["hit_rate"] <= s["majority_rate"]:
        failures.append(f"hit rate {s['hit_rate']:.1%} does not beat the base rate {s['majority_rate']:.1%}")
    if s["folds_beating_base"] < MIN_FOLDS_BEATING_BASE:
        failures.append(f"beat the base rate in only {s['folds_beating_base']} of {s['folds']} test windows "
                        f"(needs {MIN_FOLDS_BEATING_BASE})")
    lo, hi = COVERAGE_BAND
    if not lo <= s["interval_coverage"] <= hi:
        failures.append(f"80% range held {s['interval_coverage']:.1%} of closes (needs {lo:.0%}–{hi:.0%})")
    return GateResult(not failures, tuple(failures), s)


def summary_line(key: str, version: str, gate: GateResult) -> str:
    """One Markdown table row for the pull request and the job summary."""
    s = gate.scores
    scores = (f"{s['hit_rate']:.1%} vs {s['majority_rate']:.1%} | {s['folds_beating_base']}/{s['folds']} | "
              f"{s['interval_coverage']:.1%}") if s else "— | — | —"
    verdict = "**Proposed**" if gate.passed else "Kept the current model: " + "; ".join(gate.failures)
    return f"| {key} | `{version}` | {scores} | {verdict} |"


SUMMARY_HEADER = ("| Timeframe | Candidate | Hit rate vs base | Windows beating base | 80% range coverage | Result |\n"
                  "|---|---|---|---|---|---|")
