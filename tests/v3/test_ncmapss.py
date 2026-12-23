"""The development-only N-CMAPSS loader and the cross-validation folds (docs/paper_protocol.md, section 2)."""
import json
from pathlib import Path

import numpy as np
import pytest

from turbine import ncmapss as nc

h5py = pytest.importorskip("h5py")


@pytest.fixture
def fake_file(tmp_path, monkeypatch):
    """A tiny file in the N-CMAPSS layout, registered in a fake audit."""
    name = "N-CMAPSS_DS01-005"
    path = tmp_path / f"{name}.h5"
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        for part, n in (("dev", 50), ("test", 20)):
            f[f"W_{part}"] = rng.random((n, 4))
            f[f"X_s_{part}"] = rng.random((n, 14))
            f[f"T_{part}"] = rng.random((n, 10))
            f[f"A_{part}"] = np.c_[np.repeat([1, 2], n // 2), np.tile(np.arange(n // 2), 2), np.ones(n), np.r_[np.ones(n - 10), np.zeros(10)]]
        f["W_var"] = np.array([s.encode() for s in nc.CONDITIONS])
        f["X_s_var"] = np.array([s.encode() for s in nc.SENSORS])
        f["T_var"] = np.array([f"h{i}".encode() for i in range(10)])
        f["A_var"] = np.array([b"unit", b"cycle", b"Fc", b"hs"])
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"files": {name: {"bytes": path.stat().st_size}}}))
    monkeypatch.setenv("NCMAPSS_DIR", str(tmp_path))
    monkeypatch.setattr(nc, "AUDIT", audit)
    return name, path


def test_reads_development_rows_and_labels(fake_file):
    name, path = fake_file
    readings, labels = nc.load_development(name)
    with h5py.File(path, "r") as f:
        assert np.allclose(readings[:, :4], f["W_dev"][:]) and np.allclose(readings[:, 4:], f["X_s_dev"][:])
    assert readings.shape == (50, 18) and readings.dtype == np.float32
    assert set(labels["unit"]) == {1, 2} and labels["healthy"].sum() == 40


@pytest.mark.parametrize("column", ["HPT_eff_mod", "RUL", "unit", "hs", "Fc", "T30_virtual"])
def test_refuses_anything_that_is_not_a_model_input(fake_file, column):
    with pytest.raises(nc.ProtectedData):
        nc.load_development(fake_file[0], ["alt", column])


@pytest.mark.parametrize("name", [*nc.SEALED_FILES, *nc.LEFT_OUT, "N-CMAPSS_DS99"])
def test_refuses_sealed_left_out_and_unknown_files(name):
    with pytest.raises(nc.ProtectedData):
        nc.load_development(name)


def test_refuses_a_file_that_is_not_the_audited_one(fake_file):
    name, path = fake_file
    with open(path, "ab") as f:
        f.write(b"x")
    with pytest.raises(nc.ProtectedData, match="audited"):
        nc.load_development(name)


def test_the_loader_never_names_a_test_array():
    source = Path(nc.__file__).read_text(encoding="utf-8")
    assert '_test"' not in source and "_test'" not in source and "_test}" not in source


def test_development_and_sealed_files_do_not_overlap():
    assert not set(nc.DEVELOPMENT_FILES) & set(nc.SEALED_FILES + nc.LEFT_OUT)


def test_folds_are_by_engine_stratified_and_balanced():
    engines = [(f, u) for f, n in zip(nc.DEVELOPMENT_FILES, (6, 6, 9, 6, 6)) for u in range(1, n + 1)]
    folds = nc.make_folds(engines)
    assert folds == nc.make_folds(engines) and set(folds) == set(engines)
    sizes = np.bincount(list(folds.values()), minlength=nc.FOLDS)
    assert sizes.max() - sizes.min() <= 1 and sizes.sum() == 33
    for name in nc.DEVELOPMENT_FILES:
        assert len({folds[e] for e in engines if e[0] == name}) == nc.FOLDS
