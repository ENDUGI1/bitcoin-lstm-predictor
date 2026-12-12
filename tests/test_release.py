"""The release gate and the version registry behind the monthly retrain."""
import json

import pytest

import release
import timeframes


def fold(hit=0.53, base=0.51, coverage=0.80, n=100):
    return {"n": n, "hit_rate": hit, "majority_rate": base, "interval_coverage": coverage,
            "interval_width_pct": 0.5, "mae_skill": 0.001}


# ---------- quality gate ----------

def test_a_model_that_beats_the_base_rate_with_honest_ranges_passes():
    gate = release.check({"walk_forward": [fold(), fold(), fold(hit=0.50)]})

    assert gate.passed and gate.failures == ()
    assert gate.scores["folds_beating_base"] == 2


def test_each_failed_check_is_explained():
    gate = release.check({"walk_forward": [fold(hit=0.50, coverage=0.70), fold(hit=0.51, coverage=0.70),
                                           fold(hit=0.52, coverage=0.70)]})

    assert not gate.passed
    assert len(gate.failures) == 3
    assert "does not beat the base rate" in gate.failures[0]
    assert "only 1 of 3 test windows" in gate.failures[1]
    assert "80% range held 70.0%" in gate.failures[2]


def test_no_evaluation_never_passes():
    gate = release.check({})

    assert not gate.passed and gate.failures == ("no walk-forward evaluation on file",)


def test_summary_line_reads_as_a_table_row():
    passed = release.summary_line("1h", "gbm-q-v2-1h", release.check({"walk_forward": [fold(), fold()]}))
    failed = release.summary_line("4h", "gbm-q-v2-4h", release.check({}))

    assert passed.startswith("| 1h | `gbm-q-v2-1h` | 53.0% vs 51.0% | 2/2 | 80.0% | **Proposed**")
    assert failed == "| 4h | `gbm-q-v2-4h` | — | — | — | Kept the current model: no walk-forward evaluation on file |"


# ---------- registry ----------

def test_the_live_registry_covers_every_timeframe():
    registry = timeframes.load_registry()

    assert set(registry) == {tf.key for tf in timeframes.TIMEFRAMES}
    assert {tf.key: tf.version for tf in timeframes.TIMEFRAMES} == {k: v["version"] for k, v in registry.items()}


def test_build_rejects_a_registry_with_a_timeframe_missing():
    with pytest.raises(ValueError, match="no entry"):
        timeframes.build({"15m": {"version": "v", "artifact": "a_v1.joblib"}})


def test_registry_round_trips(tmp_path):
    path = tmp_path / "registry.json"
    registry = {"15m": {"version": "gbm-q-v3", "artifact": "models/forecaster_v3.joblib"}}

    timeframes.save_registry(registry, str(path))

    assert timeframes.load_registry(str(path)) == registry
    assert json.loads(path.read_text(encoding="utf-8")) == registry


@pytest.mark.parametrize("version, artifact, expected", [
    ("gbm-q-v1", "models/forecaster_v1.joblib", ("gbm-q-v2", "models/forecaster_v2.joblib")),
    ("gbm-q-v1-1h", "models/forecaster_1h_v1.joblib", ("gbm-q-v2-1h", "models/forecaster_1h_v2.joblib")),
    ("gbm-q-v9-4h", "models/forecaster_4h_v9.joblib", ("gbm-q-v10-4h", "models/forecaster_4h_v10.joblib")),
])
def test_next_release_bumps_version_and_file_together(version, artifact, expected):
    tf = timeframes.build({k: {"version": version, "artifact": artifact} for k in ("15m", "1h", "4h")})[1]

    assert timeframes.next_release(tf) == expected


def test_a_version_without_a_number_cannot_be_bumped():
    tf = timeframes.build({k: {"version": "custom", "artifact": "m.joblib"} for k in ("15m", "1h", "4h")})[0]

    with pytest.raises(ValueError, match="no version number"):
        timeframes.next_release(tf)


# ---------- retired versions ----------

def test_a_release_keeps_every_earlier_version_listed_newest_first():
    v1 = {k: {"version": f"gbm-q-v1-{k}", "artifact": f"models/forecaster_{k}_v1.joblib"} for k in ("15m", "1h", "4h")}
    tf = timeframes.build(v1)[1]
    assert tf.retired == ()

    v2 = {**v1, "1h": timeframes.release_entry(tf, *timeframes.next_release(tf))}
    tf2 = timeframes.build(v2)[1]
    v3 = {**v2, "1h": timeframes.release_entry(tf2, *timeframes.next_release(tf2))}
    tf3 = timeframes.build(v3)[1]

    assert tf3.version == "gbm-q-v3-1h" and tf3.artifact == "models/forecaster_1h_v3.joblib"
    assert tf3.retired == ("gbm-q-v2-1h", "gbm-q-v1-1h")


def test_registry_with_retired_versions_round_trips(tmp_path):
    path = tmp_path / "registry.json"
    registry = {"1h": {"version": "gbm-q-v2-1h", "artifact": "a_v2.joblib", "retired": ["gbm-q-v1-1h"]}}

    timeframes.save_registry(registry, str(path))

    assert timeframes.load_registry(str(path)) == registry
