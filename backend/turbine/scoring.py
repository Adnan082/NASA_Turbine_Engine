"""Turns readings into evidence and decisions, for whole histories and for live streams."""
import numpy as np

from .data import FEATURES
from .features import HISTORY, WINDOW, WindowSet
from .intervals import interval
from .models import predict_rul, reconstruction_error
from .policy import EnginePolicy

# These repeat naturally, sometimes for a whole engine life (section 6.7).
REPEATING = ["P15", "Nf_dmd", "htBleed"]
WATCHED = [i for i, name in enumerate(FEATURES) if name not in REPEATING]
SUSPICIOUS, CRITICAL = 1.0, 1.5  # multiples of the regime's threshold, as in v1


def repeat_run(values):
    """Longest current run of identical consecutive readings, over the watched sensors."""
    watched = np.asarray(values, float)[:, WATCHED]
    run = np.ones(watched.shape)
    for t in range(1, len(watched)):
        run[t] = np.where(watched[t] == watched[t - 1], run[t - 1] + 1, 1)
    return run.max(axis=1)


def data_checks(windows, readings, limits):
    """Data quality and reason codes for each window."""
    quality, reasons = [], []
    for (fleet, unit), df in readings.groupby(["fleet", "unit"], sort=True):
        run = repeat_run(df[FEATURES].to_numpy(float))
        for t in range(len(df)):
            why = []
            if run[max(0, t - WINDOW + 1):t + 1].max() >= limits["max_repeats"]:
                why.append("FROZEN_SENSOR")
            quality.append("SUSPECT" if why else "OK")
            if why or t + 1 < limits["min_history"]:
                why.append("LOW_CONFIDENCE")
            reasons.append(why)
    for i in np.flatnonzero(~np.isfinite(windows.values).all(axis=1)[
            windows.ends[:, None] + np.arange(1 - WINDOW, 1)].all(axis=1)):
        rows = windows.rows
        same = (rows["fleet"] == rows["fleet"][i]) & (rows["unit"] == rows["unit"][i])
        recent = rows["regime"][same & (rows.index <= i)].tail(WINDOW)
        quality[i] = "INVALID"
        reasons[i] = ["UNKNOWN_REGIME" if recent.isna().any() else "MISSING_SENSOR"]
    return quality, reasons


def severity_of(error, threshold):
    if threshold is None or not np.isfinite(error):
        return "UNKNOWN"
    return "NORMAL" if error < threshold * SUSPICIOUS else "SUSPICIOUS" if error < threshold * CRITICAL else "CRITICAL"


def evidence(bundle, readings):
    """One row per cycle: RUL, interval, anomaly status and data quality. No decisions."""
    readings = readings.sort_values(["fleet", "unit", "cycle"], ignore_index=True)
    windows = WindowSet(bundle.transform, readings)
    rows = windows.rows
    rows["data_quality"], rows["reasons"] = data_checks(windows, readings, bundle.limits)

    usable = np.flatnonzero(rows["data_quality"] != "INVALID")
    rul, error = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    if len(usable):
        rul[usable] = np.round(predict_rul(bundle.rul_models, windows, usable).astype(float), 1)
        error[usable] = reconstruction_error(bundle.anomaly_net, windows, usable)
    rows["rul"] = rul
    rows["rul_lower"], rows["rul_upper"] = interval(rul, bundle.interval)
    rows["severity"] = [severity_of(e, bundle.thresholds.get(r)) for e, r in zip(error, rows["regime"])]
    return rows


def decide_all(rows, settings, **columns):
    """Apply the policy to each engine's cycles in order. Returns one decision per row."""
    decisions = []
    for _, engine in rows.groupby(["fleet", "unit"], sort=False):
        policy = EnginePolicy(settings)
        decisions += [policy.decide(*args) for args in zip(
            engine["rul"].tolist(), engine["severity"], engine["data_quality"], engine["reasons"])]
    return decisions


class EngineStream:
    """Live scoring for one engine. Gives the same answers as the batch path."""

    def __init__(self, bundle, fleet, unit):
        if fleet not in bundle.transform.centres:
            raise ValueError(f"unknown fleet: {fleet}")
        self.bundle, self.fleet, self.unit = bundle, fleet, unit
        self._history = None
        self._policy = EnginePolicy(bundle.policy)

    def update(self, reading):
        """Score one new cycle, given as a one-row frame from the loader's columns."""
        import pandas as pd

        if (reading["fleet"] != self.fleet).any() or (reading["unit"] != self.unit).any():
            raise ValueError("reading belongs to another engine")
        if self._history is not None and reading["cycle"].iloc[0] <= self._history["cycle"].iloc[-1]:
            raise ValueError("reading is out of order")
        self._history = reading if self._history is None else pd.concat(
            [self._history, reading], ignore_index=True)
        # Keep enough rows that the oldest one used is never padded or under-smoothed.
        self._history = self._history.tail(max(HISTORY, self.bundle.limits["max_repeats"] + WINDOW))
        row = evidence(self.bundle, self._history).iloc[-1]
        decision = self._policy.decide(row["rul"], row["severity"], row["data_quality"], row["reasons"])
        return {**row.to_dict(), **decision, "bundle_id": self.bundle.id}
