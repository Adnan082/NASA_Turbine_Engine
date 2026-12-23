"""
Feature code shared by training and serving. Everything looks backward only.

A window is the last 50 cycles of 16 scaled sensors. Shorter histories repeat their
first row at the front. A missing value stays missing, so it can never be averaged away.
"""
import numpy as np

from .data import FEATURES, FLEETS

WINDOW = 50
SMOOTHED = "T30"
SMOOTHING = 10
HISTORY = WINDOW + SMOOTHING - 1  # rows a stream must keep to match the batch result
MAX_DISTANCE = 0.1  # fitted points sit within 0.01 of their centre


def trailing_mean(x, n=SMOOTHING):
    total = np.array(x, dtype=float)
    for lag in range(1, n):
        total[lag:] += x[:-lag] if lag < len(x) else 0
    return total / np.minimum(np.arange(1, len(x) + 1), n)


class FeatureTransform:
    """Operating regimes and per-regime scaling, fitted on fit engines only."""

    def __init__(self, regimes):
        self.regimes = regimes
        self.names = {f: [r for r in regimes if r.startswith(f)] for f in FLEETS}
        self.centres = {f: np.array([regimes[r]["centre"] for r in names]).reshape(-1, 2)
                        for f, names in self.names.items()}

    @classmethod
    def fit(cls, readings):
        regimes = {}
        for fleet, df in readings.groupby("fleet"):
            smooth = cls._smooth(df)
            groups = df["op1"].round().abs().to_numpy()
            for n, centre in enumerate(np.unique(groups)):
                rows = groups == centre
                values = smooth[rows]
                regimes[f"{fleet}_r{n}"] = {
                    "centre": df.loc[rows, ["op1", "op2"]].mean().round(6).tolist(),
                    "max_distance": MAX_DISTANCE,
                    "sensor_min": values.min(axis=0).tolist(),
                    "sensor_max": values.max(axis=0).tolist(),
                }
        return cls(regimes)

    @staticmethod
    def _smooth(df):
        values = df[FEATURES].to_numpy(dtype=float).copy()
        column = FEATURES.index(SMOOTHED)
        units = df["unit"].to_numpy()
        for unit in np.unique(units):
            rows = np.flatnonzero(units == unit)
            values[rows, column] = trailing_mean(values[rows, column])
        return values

    def assign_regimes(self, fleet, ops):
        """Nearest fitted centre, or None when it is too far away or missing."""
        if fleet not in self.centres:
            raise ValueError(f"unknown fleet: {fleet}")
        distance = np.linalg.norm(np.asarray(ops, float)[:, None] - self.centres[fleet][None], axis=2)
        nearest = np.where(np.isnan(distance), np.inf, distance).argmin(axis=1)
        out = np.array([self.names[fleet][i] for i in nearest], dtype=object)
        limit = np.array([self.regimes[r]["max_distance"] for r in out])
        out[~(distance[np.arange(len(out)), nearest] <= limit)] = None
        return out

    def transform_engine(self, fleet, df):
        """Scaled sensors and regime for each cycle of one engine, in cycle order."""
        values = df[FEATURES].to_numpy(dtype=float).copy()
        column = FEATURES.index(SMOOTHED)
        values[:, column] = trailing_mean(values[:, column])
        regimes = self.assign_regimes(fleet, df[["op1", "op2"]].to_numpy())
        for name in set(regimes):
            rows = regimes == name
            if name is None:
                values[rows] = np.nan
                continue
            low, high = (np.array(self.regimes[name][k]) for k in ("sensor_min", "sensor_max"))
            span = np.where(high > low, high - low, 1.0)
            values[rows] = (values[rows] - low) / span
        return values.astype(np.float32), regimes


class WindowSet:
    """Every window of many engines, stored once per row and cut out on demand."""

    def __init__(self, transform, readings):
        rows, parts, ends = [], [], []
        offset = 0
        for (fleet, unit), df in readings.groupby(["fleet", "unit"], sort=True):
            scaled, regimes = transform.transform_engine(fleet, df)
            parts += [np.repeat(scaled[:1], WINDOW - 1, axis=0), scaled]
            ends.append(offset + WINDOW - 1 + np.arange(len(df)))
            offset += WINDOW - 1 + len(df)
            rows.append(df[["fleet", "unit", "cycle"]].assign(regime=regimes))
        import pandas as pd
        self.rows = pd.concat(rows, ignore_index=True)
        self.values = np.concatenate(parts)
        self.ends = np.concatenate(ends)

    def __len__(self):
        return len(self.ends)

    def get(self, index):
        return self.values[self.ends[index][:, None] + np.arange(1 - WINDOW, 1)]
