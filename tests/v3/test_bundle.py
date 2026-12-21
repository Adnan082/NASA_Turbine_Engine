"""Bundles (A6), scoring, and agreement between live streams and batch replays."""
import json
import shutil

import numpy as np
import pytest

from turbine import bundle, data, freeze
from turbine.scoring import EngineStream, decide_all, evidence

PRIORITY = ["fleet", "unit", "cycle"]


@pytest.fixture(scope="module")
def active():
    return bundle.Bundle()


@pytest.fixture
def copy(tmp_path):
    """The committed bundles in a folder that tests may damage."""
    shutil.copytree(bundle.BUNDLES, tmp_path / "v3")
    return tmp_path / "v3"


@pytest.fixture(scope="module")
def engine():
    df = data.load_readings("validation_policy")
    unit = data.split_units("validation_policy")["FD002"][0]
    return df[(df["fleet"] == "FD002") & (df["unit"] == unit)].reset_index(drop=True)


def edit(path, change):
    content = json.loads(path.read_text(encoding="utf-8"))
    change(content)
    path.write_text(json.dumps(content), encoding="utf-8")


def test_changing_one_threshold_stops_the_bundle(copy):
    name = bundle.read_index(copy)["active"]
    bundle.Bundle(root=copy)
    edit(copy / name / "bundle.json", lambda m: m["calibration"]["anomaly_thresholds"].update(FD001_r0=1.0))
    with pytest.raises(bundle.BundleError, match="recorded hash"):
        bundle.Bundle(root=copy)


@pytest.mark.parametrize("name", ["rul_0.safetensors", "anomaly.safetensors", "evaluation.json"])
def test_changed_or_missing_files_are_refused(copy, name):
    path = copy / bundle.read_index(copy)["active"] / name
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(bundle.BundleError, match="missing or changed"):
        bundle.Bundle(root=copy)
    path.unlink()
    with pytest.raises(bundle.BundleError, match="missing or changed"):
        bundle.Bundle(root=copy)


@pytest.mark.parametrize("damage", [
    lambda m: m.pop("policy"),
    lambda m: m["calibration"]["anomaly_thresholds"].pop("FD003_r0"),
    lambda m: m.update(policy_version="9.9.9"),
    lambda m: m["policy"].update(urgent_rul=5),
])
def test_partial_or_unsafe_bundles_are_refused_even_with_a_valid_hash(copy, damage):
    name = bundle.read_index(copy)["active"]
    edit(copy / name / "bundle.json", damage)
    bundle.register(name, copy)
    with pytest.raises((bundle.BundleError, ValueError)):
        bundle.Bundle(root=copy)


def replay_saved(active_bundle):
    saved = json.loads((active_bundle.folder / "saved_decisions.json").read_text(encoding="utf-8"))
    wanted = {(d["fleet"], d["unit"]) for d in saved}
    readings = data.load_readings("validation_policy")
    readings = readings[[k in wanted for k in zip(readings["fleet"], readings["unit"])]]
    rows = evidence(active_bundle, readings)
    decisions = decide_all(rows, active_bundle.policy)
    return saved, [{**{k: (v if k == "fleet" else int(v)) for k, v in row.items()},
                    "priority": d["priority"], "rule_id": d["rule_id"]}
                   for row, d in zip(rows[PRIORITY].to_dict("records"), decisions)]


def test_rollback_reproduces_the_earlier_decisions(copy):
    """Install a different bundle, roll back, and replay the first one's saved decisions."""
    first = bundle.read_index(copy)["active"]
    shutil.copytree(copy / first, copy / "other")

    def differ(m):
        m["bundle_id"] = "other"
        m["policy"]["urgent_rul"] = 40
    edit(copy / "other" / "bundle.json", differ)
    bundle.register("other", copy)
    saved, now = replay_saved(bundle.Bundle(root=copy))
    assert now != saved

    bundle.rollback(copy)
    restored = bundle.Bundle(root=copy)
    saved, now = replay_saved(restored)
    assert restored.id == first and now == saved


def test_live_stream_matches_batch_replay(active, engine):
    batch = evidence(active, engine)
    expected = decide_all(batch, active.policy)
    stream = EngineStream(active, "FD002", engine["unit"][0])
    for t in range(len(engine)):
        live = stream.update(engine.iloc[[t]])
        assert live["rul"] == batch["rul"][t] and live["severity"] == batch["severity"][t]
        assert (live["priority"], live["rule_id"]) == (expected[t]["priority"], expected[t]["rule_id"])
        assert live["reasons"][:len(expected[t]["reasons"])] == expected[t]["reasons"]


def test_future_rows_change_no_prediction(active, engine):
    changed = engine.copy()
    changed.loc[changed["cycle"] > 100, "T50"] *= 2
    a, b = evidence(active, engine).iloc[:100], evidence(active, changed).iloc[:100]
    assert a[["rul", "severity"]].equals(b[["rul", "severity"]])


@pytest.mark.parametrize("sensor", ["T50", "T30"])
def test_one_missing_reading_never_reads_as_healthy(active, engine, sensor):
    broken = engine.copy()
    broken.loc[80, sensor] = np.nan
    rows = evidence(active, broken)
    decisions = decide_all(rows, active.policy)
    affected = range(80, 80 + 50)
    assert all(rows["data_quality"][t] == "INVALID" and rows["reasons"][t] == ["MISSING_SENSOR"] for t in affected)
    assert all(decisions[t]["priority"] != "NONE" for t in affected)


def test_unknown_operating_point_and_frozen_sensor_are_flagged(active, engine):
    odd = engine.copy()
    odd.loc[60, "op1"] = 30.0
    assert evidence(active, odd)["reasons"][60] == ["UNKNOWN_REGIME"]
    frozen = engine.copy()
    frozen.loc[100:, "Ps30"] = frozen.loc[100, "Ps30"]
    rows = evidence(active, frozen)
    assert rows["data_quality"][106] == "OK" and rows["data_quality"][107] == "SUSPECT"
    assert rows["reasons"][107] == ["FROZEN_SENSOR", "LOW_CONFIDENCE"]


def test_stream_refuses_wrong_engine_order_and_fleet(active, engine):
    with pytest.raises(ValueError, match="unknown fleet"):
        EngineStream(active, "FD009", 1)
    stream = EngineStream(active, "FD002", engine["unit"][0])
    stream.update(engine.iloc[[5]])
    with pytest.raises(ValueError, match="order"):
        stream.update(engine.iloc[[4]])
    with pytest.raises(ValueError, match="another engine"):
        stream.update(engine.iloc[[6]].assign(unit=-1))


def test_index_and_reports_agree(active):
    assert freeze.file_sha256(data.ROOT / "reports" / "v3" / "validation.json") == \
        active.manifest["evaluation_report_sha256"]
    assert active.manifest["split_manifest_sha256"] == freeze.file_sha256(data.SPLIT_FILE)
