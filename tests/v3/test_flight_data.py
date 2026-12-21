"""N-CMAPSS controls: permitted columns, split and locked test engines (sections 6.3 and 6.7, A9)."""
import json

import numpy as np
import pytest

from turbine import flight_data as fd
from turbine.freeze import file_sha256

h5py = pytest.importorskip("h5py")
FORBIDDEN = ["T40", "P30", "phi", "W31", "W32", "NRf", "NRc", "HPT_eff_mod", "unit", "cycle", "Fc", "hs", "RUL"]


@pytest.fixture
def small_file(tmp_path, monkeypatch):
    """A made-up file with DS02's layout: two flights of five seconds for every engine."""
    path = tmp_path / "small.h5"
    names = {"W": fd.CONDITIONS, "X_s": fd.SENSORS, "X_v": ["T40", "P30"], "T": ["HPT_eff_mod"], "A": ["unit", "cycle", "Fc", "hs"]}
    with h5py.File(path, "w") as f:
        for part, units in (("dev", (2, 5, 10, 16, 18, 20)), ("test", (11, 14, 15))):
            unit = np.repeat(units, 10)
            flight = np.tile(np.repeat([1, 2], 5), len(units))
            for group, columns in names.items():
                f[f"{group}_{part}"] = np.arange(len(unit) * len(columns), dtype=float).reshape(len(unit), -1)
            f[f"A_{part}"][:] = np.c_[unit, flight, np.full(len(unit), 3), flight == 1]
            f[f"Y_{part}"] = (2 - flight)[:, None]
        for group, columns in names.items():
            f[f"{group}_var"] = np.array(columns, dtype="S12")
    monkeypatch.setenv("NCMAPSS_FILE", str(path))
    monkeypatch.setattr(fd, "FREEZE_FILE", tmp_path / "flight_freeze.json")
    return path


@pytest.mark.parametrize("column", FORBIDDEN)
def test_any_other_column_is_refused(small_file, column):
    with pytest.raises(fd.ProtectedFlightData, match="not a permitted"):
        fd.load_readings("fit", ["T24", column])


def test_columns_keep_the_requested_order(small_file):
    both = fd.load_readings("fit", ["Wf", "alt"])
    everything = fd.load_readings("fit")
    assert (both[:, 0] == everything[:, fd.COLUMNS.index("Wf")]).all()
    assert (both[:, 1] == everything[:, fd.COLUMNS.index("alt")]).all()


def test_no_engine_is_in_two_splits(small_file):
    units = [u for part in fd.SPLITS.values() for u in part]
    assert sorted(units) == [2, 5, 10, 11, 14, 15, 16, 18, 20]
    for split in ("fit", "validation"):
        assert set(fd.load_labels(split)["unit"]) == set(fd.SPLITS[split])


@pytest.mark.parametrize("load", [fd.load_readings, fd.load_labels])
def test_test_engines_are_locked_until_a_matching_freeze(small_file, load, monkeypatch, tmp_path):
    with pytest.raises(fd.ProtectedFlightData, match="does not exist"):
        load("test")
    monkeypatch.setattr(fd, "ROOT", tmp_path)
    (tmp_path / "model.json").write_text("{}")
    record = {"files": {"model.json": file_sha256(tmp_path / "model.json")}}
    fd.FREEZE_FILE.write_text(json.dumps(record))
    load("test")
    (tmp_path / "model.json").write_text('{"changed": 1}')
    with pytest.raises(fd.ProtectedFlightData, match="changed after"):
        load("test")
    fd.FREEZE_FILE.write_text(json.dumps({"files": {}}))
    with pytest.raises(fd.ProtectedFlightData, match="lists no files"):
        load("test")


def test_flights_are_separated(small_file):
    assert fd.flight_starts(fd.load_labels("validation")).tolist() == [0, 5, 10, 15, 20]


def test_a_hidden_sensor_cannot_influence_any_estimate():
    torch = pytest.importorskip("torch")
    from turbine.flight_model import SensorEstimator

    torch.manual_seed(0)
    net = SensorEstimator(width=32, layers=1).eval()
    conditions, sensors, known = torch.randn(8, 4), torch.randn(8, 14), torch.ones(8, 14)
    known[:, 3] = 0
    changed = sensors.clone()
    changed[:, 3] += 100
    assert torch.equal(net(conditions, sensors, known), net(conditions, changed, known))
