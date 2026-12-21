"""
Work out reference values for scripts/prepare_data.py straight from NASA's text files.

This shares no code with prepare_data.py: operating points come from rounding the first
setting instead of KMeans, and windows are built engine by engine. The test in
tests/test_data.py compares the two (D13).

Usage: python scripts/make_data_reference.py    Needs DATA/raw (not in the repository).
Writes tests/data_reference.json.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KEPT = [2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 18, 20, 21]
EVERY = {"train": 1000, "test": 20}


def smooth(engine):
    engine = engine.copy()
    s3 = 4 + 3
    engine[:, s3] = [engine[max(0, t - 9):t + 1, s3].mean() for t in range(len(engine))]
    return engine


def engines(table):
    return [smooth(table[table[:, 0] == unit]) for unit in np.unique(table[:, 0])]


def main():
    X, y = {"train": [], "test": []}, {"train": [], "test": []}
    for fleet in ("FD001", "FD002", "FD003", "FD004"):
        raw = {k: np.loadtxt(ROOT / "DATA" / "raw" / f"{k}_{fleet}.txt") for k in ("train", "test")}
        parts = {k: engines(v) for k, v in raw.items()}
        sensors = [4 + s for s in KEPT]
        everything = np.concatenate(parts["train"])
        point = np.abs(np.round(everything[:, 2]))
        low = {p: everything[point == p][:, sensors].min(axis=0) for p in np.unique(point)}
        high = {p: everything[point == p][:, sensors].max(axis=0) for p in np.unique(point)}

        def scaled(engine):
            rows = []
            for row in engine:
                p = abs(round(row[2]))
                span = np.where(high[p] > low[p], high[p] - low[p], 1.0)
                rows.append((row[sensors] - low[p]) / span)
            return np.array(rows)

        for engine in parts["train"]:
            values = scaled(engine)
            for end in range(50, len(values) + 1):
                X["train"].append(values[end - 50:end])
                y["train"].append(min(125, len(values) - end))
        remaining = np.loadtxt(ROOT / "DATA" / "raw" / f"RUL_{fleet}.txt")
        for engine, rul in zip(parts["test"], remaining):
            values = scaled(engine)[-50:]
            X["test"].append(np.concatenate([np.repeat(values[:1], 50 - len(values), axis=0), values]))
            y["test"].append(min(125, rul))

    reference = {}
    for kind, every in EVERY.items():
        picked = np.array(X[kind][::every])
        reference[kind] = {
            "shape": [len(X[kind]), 50, len(KEPT)], "every": every,
            "window_means": picked.mean(axis=1).round(9).tolist(),
            "last_rows": picked[:, -1].round(9).tolist(),
            "rul": [float(v) for v in y[kind][::every]],
        }
    (ROOT / "tests" / "data_reference.json").write_text(json.dumps(reference) + "\n", newline="\n")
    print({k: v["shape"] for k, v in reference.items()})


if __name__ == "__main__":
    main()
