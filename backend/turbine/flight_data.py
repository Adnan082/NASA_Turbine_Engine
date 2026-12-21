"""
The only reader of N-CMAPSS DS02 (docs/V3_SPEC.md, sections 6.3 and 6.7).

Models may see the four flight descriptors and the 14 measured sensors, nothing else. Unit, cycle
and RUL come from a separate function, for grouping and scoring only. The published test engines
stay locked until reports/v3/flight_freeze.json exists and every file it lists is unchanged.
"""
import json
import os
from pathlib import Path

import numpy as np

from .freeze import file_sha256

ROOT = Path(__file__).resolve().parents[2]
FREEZE_FILE = ROOT / "reports" / "v3" / "flight_freeze.json"
FILE_SHA256 = "47971a68b239ecb756833218a95d68ded6eb7e63ee84e86671c8b188de1ca765"
SPLITS = {"fit": (2, 5, 16, 18), "validation": (10, 20), "test": (11, 14, 15)}
CONDITIONS = ["alt", "Mach", "TRA", "T2"]
SENSORS = ["T24", "T30", "T48", "T50", "P15", "P2", "P21", "P24", "Ps30", "P40", "P50", "Nf", "Nc", "Wf"]
COLUMNS = CONDITIONS + SENSORS


class ProtectedFlightData(RuntimeError):
    pass


def source_file():
    """DS02 is 2.45 GB, so it lives outside the repository. NCMAPSS_FILE says where."""
    return Path(os.environ.get("NCMAPSS_FILE", ROOT / "DATA" / "raw" / "N-CMAPSS_DS02-006.h5"))


def verify_freeze():
    if not FREEZE_FILE.exists():
        raise ProtectedFlightData(f"{FREEZE_FILE.name} does not exist")
    record = json.loads(FREEZE_FILE.read_text(encoding="utf-8"))
    if not record.get("files"):
        raise ProtectedFlightData("the freeze record lists no files")
    for name, expected in record["files"].items():
        if not (ROOT / name).exists() or file_sha256(ROOT / name) != expected:
            raise ProtectedFlightData(f"{name} changed after the freeze")
    return record


def _open(split):
    import h5py  # only needed where the raw file is read

    if split not in SPLITS:
        raise ValueError(f"unknown split: {split}")
    if split == "test":
        verify_freeze()
    return h5py.File(source_file(), "r"), "test" if split == "test" else "dev"


def _rows(f, part, split):
    owner = f[f"A_{part}"][:, :2].astype(np.int64)
    return owner, np.isin(owner[:, 0], SPLITS[split])


def load_readings(split, columns=None):
    """One row per second, float32, in the order of `columns`. Refuses anything that is not a model input."""
    columns = COLUMNS if columns is None else list(columns)
    refused = [c for c in columns if c not in COLUMNS]
    if refused:
        raise ProtectedFlightData(f"not a permitted model input: {refused}")
    f, part = _open(split)
    with f:
        _, keep = _rows(f, part, split)
        found, out = {}, np.empty((int(keep.sum()), len(columns)), dtype=np.float32)
        for group in ("W", "X_s"):
            names = [n.decode() for n in np.ravel(f[f"{group}_var"][:])]
            wanted = [c for c in columns if c in names]
            if wanted:
                values = f[f"{group}_{part}"][:]
                for c in wanted:
                    out[:, columns.index(c)] = values[keep, names.index(c)]
                    found[c] = True
    if len(found) != len(set(columns)):
        raise ValueError(f"columns missing from the file: {sorted(set(columns) - set(found))}")
    return out


def load_labels(split):
    """Unit, flight number, flights left and healthy flag for each row. Never model inputs."""
    f, part = _open(split)
    with f:
        owner, keep = _rows(f, part, split)
        return {"unit": owner[keep, 0], "flight": owner[keep, 1], "flights_left": f[f"Y_{part}"][:][keep, 0],
                "healthy": f[f"A_{part}"][:, 3][keep] == 1}


def flight_starts(labels):
    """Row where each flight begins, plus the end of the last one."""
    key = labels["unit"] * 1000 + labels["flight"]
    return np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)]
