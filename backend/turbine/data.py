"""
The only door to C-MAPSS engines for v3 code.

Readings and failure cycles come from separate functions, so nothing that builds
features can see a label by accident. The holdout and the 707 test engines stay
locked until a freeze record exists and matches the running version.
"""
import json
from pathlib import Path

import pandas as pd

from . import freeze

ROOT = Path(__file__).resolve().parents[2]
PARQUET_DIR = ROOT / "DATA" / "pre_processed_data"
SPLIT_FILE = ROOT / "training" / "v3_split.json"

FLEETS = ["FD001", "FD002", "FD003", "FD004"]
SENSORS = {
    "s2": "T24", "s3": "T30", "s4": "T50", "s6": "P15", "s7": "P30", "s8": "Nf", "s9": "Nc", "s11": "Ps30",
    "s12": "phi", "s13": "NRf", "s14": "NRc", "s15": "BPR", "s17": "htBleed", "s18": "Nf_dmd",
    "s20": "W31", "s21": "W32",
}
FEATURES = list(SENSORS.values())
OPEN_SPLITS = ["fit", "validation_select", "validation_policy", "calibration"]
LOCKED_SPLITS = ["holdout", "test"]


class ProtectedDataError(RuntimeError):
    pass


def _check_access(split, for_demonstration):
    if split in OPEN_SPLITS:
        return
    if split in LOCKED_SPLITS:
        try:
            freeze.verify()
        except freeze.FreezeError as e:
            raise ProtectedDataError(f"'{split}' engines are locked: {e}") from e
        return
    if split == "demonstration":
        if not for_demonstration:
            raise ProtectedDataError("demonstration engines are never used for fitting, tuning or scoring")
        return
    raise ValueError(f"unknown split: {split}")


def split_units(split):
    fleets = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))["fleets"]
    return {fleet: fleets[fleet][split] for fleet in FLEETS}


def _read(split, for_demonstration, columns=None):
    _check_access(split, for_demonstration)
    frames = []
    for fleet in FLEETS:
        if split == "test":
            df = pd.read_parquet(PARQUET_DIR / f"test_{fleet}.parquet", columns=columns)
        else:
            units = split_units(split)[fleet]
            df = pd.read_parquet(PARQUET_DIR / f"train_{fleet}.parquet", columns=columns,
                                 filters=[("unit", "in", units)])
        df.insert(0, "fleet", fleet)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_readings(split, as_of=None, for_demonstration=False):
    """Sensor readings, ordered by engine and cycle. `as_of` drops every later cycle."""
    df = _read(split, for_demonstration).rename(columns=SENSORS)
    df[FEATURES] = df[FEATURES].astype(float)
    if as_of is not None:
        df = df[df["cycle"] <= as_of]
    return df.sort_values(["fleet", "unit", "cycle"], ignore_index=True)


def load_failure_cycles(split, for_demonstration=False):
    """Label: the cycle at which each engine fails, indexed by (fleet, unit)."""
    last = _read(split, for_demonstration, ["unit", "cycle"]).groupby(["fleet", "unit"])["cycle"].max()
    if split == "test":
        for fleet in FLEETS:
            rul = pd.read_parquet(PARQUET_DIR / f"RUL_{fleet}.parquet")["RUL"].to_numpy()
            last.loc[fleet] = last.loc[fleet].to_numpy() + rul
    return last
