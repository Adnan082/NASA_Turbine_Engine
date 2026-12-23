import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from turbine import data  # noqa: E402
from turbine.features import WINDOW, FeatureTransform, WindowSet  # noqa: E402

RUNS = ROOT / "training" / "runs"  # gitignored working files
REPORTS = ROOT / "reports" / "v3"
MAX_RUL = 125


def windows_and_target(transform, split, fraction=1.0, seed=0):
    """All windows of a split, with capped RUL added to `rows` as a label."""
    readings = data.load_readings(split)
    if fraction < 1:
        rng = np.random.RandomState(seed)
        keep = set()
        for fleet, units in data.split_units(split).items():
            keep |= {(fleet, u) for u in rng.permutation(units)[:max(1, round(len(units) * fraction))]}
        readings = readings[[key in keep for key in zip(readings["fleet"], readings["unit"])]]
    windows = WindowSet(transform, readings)
    add_target(windows.rows, split)
    return windows


def add_target(rows, split):
    failure = data.load_failure_cycles(split).rename("failure")
    rows["left"] = rows.join(failure, on=["fleet", "unit"])["failure"] - rows["cycle"]
    rows["rul"] = rows["left"].clip(upper=MAX_RUL)


def fit_transform():
    return FeatureTransform.fit(data.load_readings("fit"))
