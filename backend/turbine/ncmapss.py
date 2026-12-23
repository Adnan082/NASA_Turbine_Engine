"""
The only reader of N-CMAPSS for the paper protocol (docs/paper_protocol.md, section 2).

Development rows of the five development files only. Sealed files (DS04, DS07, DS08a, DS08c), the
left-out DS08d and every *_test array are refused: this module has no way to read them. Step D adds
sealed access behind a freeze record.

Models may see the four flight conditions and the 14 measured sensors, nothing else. Unit, cycle, flight
class and health state come back separately, for grouping, selecting healthy flights and scoring only.
"""
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "reports" / "v3" / "noise_audit.json"
DEVELOPMENT_FILES = ("N-CMAPSS_DS01-005", "N-CMAPSS_DS02-006", "N-CMAPSS_DS03-012", "N-CMAPSS_DS05", "N-CMAPSS_DS06")
SEALED_FILES = ("N-CMAPSS_DS04", "N-CMAPSS_DS07", "N-CMAPSS_DS08a-009", "N-CMAPSS_DS08c-008")
LEFT_OUT = ("N-CMAPSS_DS08d-010",)
SPENT_UNITS = {"N-CMAPSS_DS02-006": (11, 14, 15)}  # test units, in the *_test arrays, which are never read here
CONDITIONS = ["alt", "Mach", "TRA", "T2"]
SENSORS = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
COLUMNS = CONDITIONS + SENSORS
FOLDS, FOLD_SEED = 5, 20261223


class ProtectedData(RuntimeError):
    pass


def folder():
    return Path(os.environ.get("NCMAPSS_DIR", "C:/Data/N-CMAPSS"))


def _path(name):
    if name in SEALED_FILES:
        raise ProtectedData(f"{name} is sealed until the Step D freeze")
    if name in LEFT_OUT:
        raise ProtectedData(f"{name} is left out (the available copy is truncated)")
    if name not in DEVELOPMENT_FILES:
        raise ProtectedData(f"{name} is not a development file")
    path = folder() / f"{name}.h5"
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))["files"][name]
    if path.stat().st_size != audit["bytes"]:  # cheap check; the audit holds the SHA-256 for the final test
        raise ProtectedData(f"{path.name} is not the audited file")
    return path


def load_development(name, columns=None):
    """
    One development file's development rows: readings (float32, one row a second, in the order of
    `columns`) and labels (unit, cycle, flight class, healthy). Refuses anything that is not a model input.
    """
    import h5py

    columns = COLUMNS if columns is None else list(columns)
    refused = [c for c in columns if c not in COLUMNS]
    if refused:
        raise ProtectedData(f"not a permitted model input: {refused}")
    with h5py.File(_path(name), "r") as f:
        out = np.empty((f["A_dev"].shape[0], len(columns)), dtype=np.float32)
        for group in ("W", "X_s"):
            names = [n.decode() for n in np.ravel(f[f"{group}_var"][:])]
            wanted = [c for c in columns if c in names]
            if wanted:
                values = f[f"{group}_dev"][:]
                for c in wanted:
                    out[:, columns.index(c)] = values[:, names.index(c)]
        a = f["A_dev"][:]
    labels = {"unit": a[:, 0].astype(np.int16), "cycle": a[:, 1].astype(np.int16),
              "flight_class": a[:, 2].astype(np.int8), "healthy": a[:, 3] == 1}
    return out, labels


def make_folds(engines, k=FOLDS, seed=FOLD_SEED):
    """
    Engine -> fold, grouped by engine and stratified by file: each file's engines are shuffled and dealt
    round the folds, starting where the previous file stopped, so fold sizes differ by at most one.
    `engines` is a list of (file, unit).
    """
    rng = np.random.default_rng(seed)
    folds, start = {}, 0
    for name in sorted({f for f, _ in engines}):
        units = sorted(u for f, u in engines if f == name)
        for i, u in enumerate(rng.permutation(units)):
            folds[(name, int(u))] = (start + i) % k
        start = (start + len(units)) % k
    return folds
