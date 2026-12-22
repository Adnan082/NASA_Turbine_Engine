"""The split, the locked data (A5) and the C-MAPSS leakage controls (A7, section 6.3)."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from make_split import DEMONSTRATION, ENGINES, HOLDOUT, SIZES, make_split
from turbine import data, freeze
from turbine.features import HISTORY, WINDOW, FeatureTransform, WindowSet, trailing_mean


@pytest.fixture(scope="module")
def fit():
    return data.load_readings("fit")


@pytest.fixture(scope="module")
def transform(fit):
    return FeatureTransform.fit(fit)


@pytest.fixture(scope="module")
def engines():
    df = data.load_readings("validation_select")
    return pd.concat([d for _, d in list(df.groupby(["fleet", "unit"]))[::12]], ignore_index=True)


# ── Split ──────────────────────────────────────────────────────
def test_split_is_reproducible_and_complete():
    committed = json.loads(data.SPLIT_FILE.read_text(encoding="utf-8"))
    assert committed == make_split()
    for fleet, parts in committed["fleets"].items():
        units = [u for part in parts.values() for u in part]
        assert sorted(units) == list(range(1, ENGINES[fleet] + 1))  # nobody missing, nobody twice
        validation = len(parts["validation_select"]) + len(parts["validation_policy"])
        assert (len(parts["fit"]), validation, len(parts["calibration"])) == SIZES[fleet]


def test_reserved_lists_match_the_specification():
    spec = (ROOT / "docs" / "V3_SPEC.md").read_text(encoding="utf-8")
    table = spec[spec.index("Holdout units"):]
    for fleet in ENGINES:
        row = re.search(rf"\| {fleet} \| ([\d, ]+) \| ([\d, ]+) \|", table)
        assert [int(u) for u in row[1].split(",")] == HOLDOUT[fleet]
        assert [int(u) for u in row[2].split(",")] == DEMONSTRATION[fleet]


# ── A5: locked data ────────────────────────────────────────────
@pytest.mark.parametrize("split", ["holdout", "test"])
@pytest.mark.parametrize("load", [data.load_readings, data.load_failure_cycles])
def test_locked_splits_need_a_freeze_record(monkeypatch, tmp_path, split, load):
    monkeypatch.setattr(freeze, "FREEZE_FILE", tmp_path / "freeze.json")
    with pytest.raises(data.ProtectedDataError, match="does not exist"):
        load(split)


@pytest.mark.parametrize("field", ["bundle_sha256", "policy_version", "code_sha256"])
def test_a_change_after_the_freeze_locks_the_holdout_again(monkeypatch, tmp_path, field):
    running = {"bundle_id": "b", "bundle_sha256": "1", "policy_version": "2", "code_sha256": "3"}
    monkeypatch.setattr(freeze, "FREEZE_FILE", tmp_path / "freeze.json")
    monkeypatch.setattr(freeze, "running_version", lambda: running)
    freeze.FREEZE_FILE.write_text(json.dumps({**running, field: "changed"}))
    with pytest.raises(data.ProtectedDataError, match=field):
        data.load_readings("holdout")


def test_demonstration_engines_must_be_asked_for():
    with pytest.raises(data.ProtectedDataError):
        data.load_readings("demonstration")
    assert data.load_readings("demonstration", for_demonstration=True).groupby(["fleet", "unit"]).ngroups == 24


def test_only_the_loader_reads_engine_files():
    """A direct read would bypass the lock."""
    # The two scripts reuse v2's original scaling and test arrays, only after the freeze check
    allowed = {"data.py", "evaluate_holdout.py", "posthoc_paired.py"}
    for folder in ("backend", "training"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if path.name not in allowed:
                assert "read_parquet" not in text and "model_ready" not in text and "prepare_data" not in text, path
    for script in ("evaluate_holdout.py", "posthoc_paired.py"):
        assert "freeze.verify()" in (ROOT / "training" / script).read_text(encoding="utf-8")


# ── A7: leakage ────────────────────────────────────────────────
def test_readings_carry_no_label(fit):
    assert list(fit.columns) == ["fleet", "unit", "cycle", "op1", "op2"] + data.FEATURES


def test_future_rows_change_no_feature(transform, engines):
    changed = engines.copy()
    t = 100
    later = changed["cycle"] > t
    changed.loc[later, data.FEATURES] = 1e6
    changed.loc[later, ["op1", "op2"]] = 0.0
    a, b = WindowSet(transform, engines), WindowSet(transform, changed)
    now = np.flatnonzero(a.rows["cycle"] <= t)
    assert np.array_equal(a.get(now), b.get(now))


def test_as_of_drops_later_cycles():
    assert data.load_readings("validation_select", as_of=60)["cycle"].max() == 60


def test_scaling_uses_fit_engines_only(fit, transform):
    """Fitting reads one frame, and that frame holds only fit engines."""
    fleets = data.split_units("fit")
    assert all(set(d["unit"]) == set(fleets[f]) for f, d in fit.groupby("fleet"))
    again = FeatureTransform.fit(data.load_readings("fit"))
    assert again.regimes == transform.regimes


def test_streaming_features_match_batch_features(transform, engines):
    batch = WindowSet(transform, engines)
    for (fleet, unit), df in engines.groupby(["fleet", "unit"]):
        rows = np.flatnonzero((batch.rows["fleet"] == fleet) & (batch.rows["unit"] == unit))
        for t in (0, 5, 48, 49, 50, 58, 59, 60, len(df) - 1):
            recent = df.iloc[max(0, t + 1 - HISTORY):t + 1]
            stream = WindowSet(transform, recent)
            assert np.array_equal(stream.get(np.array([len(recent) - 1])), batch.get(rows[[t]])), (fleet, unit, t)


# ── Features ───────────────────────────────────────────────────
def test_smoothing_never_hides_a_missing_value():
    x = np.arange(30, dtype=float)
    assert np.allclose(trailing_mean(x), pd.Series(x).rolling(10, min_periods=1).mean())
    x[12] = np.nan
    assert np.flatnonzero(np.isnan(trailing_mean(x))).tolist() == list(range(12, 22))


def test_regimes(transform):
    assert {f: len(n) for f, n in transform.names.items()} == {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
    ops = [[42.0, 0.84], [30.0, 0.7], [np.nan, 0.84]]
    assert transform.assign_regimes("FD002", ops).tolist() == ["FD002_r5", None, None]
    with pytest.raises(ValueError):
        transform.assign_regimes("FD009", ops)
    assert WINDOW == 50
