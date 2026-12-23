"""
Replay v1's models over the full lives of the 567 training engines outside v2's
calibration set, and compare v1's rules with the interim policy (docs/V3_SPEC.md,
sections 3.2 and 15.2).

These figures check the implementation. v1 was trained on these engines, so they
are optimistic and say nothing about how v3 performs. No holdout or demonstration
engine is read: all of those come from v2's 142 calibration engines.

Usage:
    python scripts/replay_interim_policy.py

Requires DATA/model_ready (scripts/prepare_data.py).
Writes reports/v3/phase1_interim_policy.json.
"""
import json
import os
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "agents"))
sys.path.append(str(ROOT / "scripts"))

from agent1_anomaly import AnomalyAgent  # noqa: E402
from agent2_rul import FEATURE_NAMES, RULAgent  # noqa: E402
from agent4_decision import POLICY_VERSION, DecisionAgent  # noqa: E402
from input_checks import check_window  # noqa: E402
from prepare_calibration_split import SEED, split_engines  # noqa: E402
from prepare_data import DATASETS, MODEL_READY_DIR, PRE_PROCESSED_DIR  # noqa: E402

REPORT_FILE = ROOT / "reports" / "v3" / "phase1_interim_policy.json"
URGENT = ["CRITICAL", "HIGH"]
WARNING_CYCLES = 10
DROPOUT_CYCLES_BEFORE_FAILURE = 5
WORKERS = max(1, (os.cpu_count() or 2) // 2)

# v1's rules as they stood at the baseline commit, kept only for this comparison.
V1_RULES = [
    (10, "CRITICAL", "CRITICAL"), (10, "SUSPICIOUS", "HIGH"),
    (20, "CRITICAL", "HIGH"), (20, "SUSPICIOUS", "MEDIUM"),
    (50, "CRITICAL", "MEDIUM"), (50, "SUSPICIOUS", "LOW"),
    (100, "CRITICAL", "LOW"), (100, "SUSPICIOUS", "LOW"),
    (125, "CRITICAL", "LOW"), (125, "SUSPICIOUS", "LOW"), (125, "NORMAL", "NONE"),
]


def v1_priority(rul, severity):
    return next((p for limit, s, p in V1_RULES if rul <= limit and severity == s), "NONE")


def load_windows():
    """Every sliding window of the 567 engines, ordered by engine and cycle."""
    train = {ds: pd.read_parquet(PRE_PROCESSED_DIR / f"train_{ds}.parquet", columns=["unit", "cycle"])
             for ds in DATASETS}
    fit, val, _calibration = split_engines(train, SEED)

    subset = np.load(MODEL_READY_DIR / "subset_train.npy")
    unit = np.load(MODEL_READY_DIR / "unit_train.npy")
    keep = np.zeros(len(unit), dtype=bool)
    for ds in DATASETS:
        keep |= (subset == ds) & np.isin(unit, sorted(fit[ds] | val[ds]))

    rows = pd.DataFrame({
        "subset": subset[keep], "unit": unit[keep],
        "cycle": np.load(MODEL_READY_DIR / "cycle_train.npy")[keep],
        "condition": np.load(MODEL_READY_DIR / "cond_train.npy")[keep],
    })
    rows["left"] = rows.groupby(["subset", "unit"])["cycle"].transform("max") - rows["cycle"]
    X = np.load(MODEL_READY_DIR / "X_train.npy", mmap_mode="r")[keep].astype("float32")
    return rows, X


def score(X, conditions, agent1, agent2):
    """Score in parallel chunks. The LSTMs gain more from this than from more threads each."""
    chunks = np.array_split(np.arange(len(X)), WORKERS * 4)
    with ThreadPoolExecutor(WORKERS) as pool:
        status = pool.map(lambda i: agent1.predict(X[i], conditions[i]), chunks)
        rul = pool.map(lambda i: agent2.predict(X[i]), chunks)
        return ([r["predicted_RUL"] for part in rul for r in part],
                [r["status"] for part in status for r in part])


def summarise(rows, column):
    engine = [rows["subset"], rows["unit"]]
    urgent = rows[column].isin(URGENT)
    warned = (urgent & (rows["left"] >= WARNING_CYCLES)).groupby(engine).any()
    ever = urgent.groupby(engine).any()
    previous = rows.groupby(["subset", "unit"])[column].shift()
    changes = int((previous.notna() & (previous != rows[column])).sum())
    near_failure = rows["left"] <= 20
    return {
        "engines_urgent_with_at_least_10_cycles_left": int(warned.sum()),
        "engines_never_urgent_at_any_cycle": int((~ever).sum()),
        "priority_changes_per_1000_cycles": round(1000 * changes / len(rows), 1),
        "rows_marked_none_with_20_or_fewer_cycles_left": int((near_failure & (rows[column] == "NONE")).sum()),
        "rows_with_20_or_fewer_cycles_left": int(near_failure.sum()),
    }


def main():
    torch.set_num_threads(1)  # each worker uses one core, leaving half the machine free

    print("Loading windows...")
    rows, X = load_windows()
    engines = rows.groupby(["subset", "unit"]).ngroups
    print(f"  {engines} engines, {len(rows)} windows")

    agent1 = AnomalyAgent(model_path=ROOT / "models" / "agent1_autoencoder.pt")
    agent2 = RULAgent(model_path=ROOT / "models" / "agent2_rul_predictor.pt")
    policy = DecisionAgent()

    print("Scoring...")
    rul, status = score(X, rows["condition"].to_numpy(), agent1, agent2)
    rows["v1"] = [v1_priority(r, s) for r, s in zip(rul, status)]
    rows["interim"] = [policy.decide(r, s)["priority"] for r, s in zip(rul, status)]

    print("Removing one T50 reading five cycles before failure...")
    at_dropout = (rows["left"] == DROPOUT_CYCLES_BEFORE_FAILURE).to_numpy()
    X_missing = X[at_dropout].copy()
    X_missing[:, -1, FEATURE_NAMES.index("T50")] = np.nan
    conditions = rows.loc[at_dropout, "condition"].to_numpy()
    rul_m, status_m = score(X_missing, conditions, agent1, agent2)
    before = [v1_priority(r, s) for r, s in zip(rul_m, status_m)]
    after = []
    for window, condition in zip(X_missing, conditions):
        reasons = check_window(window, condition, agent1.thresholds)
        after.append(policy.decide(None, "UNKNOWN", "INVALID" if reasons else "OK", reasons)["priority"])

    report = {
        "purpose": "Implementation check only. v1 was trained on these engines, so results are optimistic.",
        "script": "scripts/replay_interim_policy.py",
        "engines": engines,
        "windows": len(rows),
        "policy_version": POLICY_VERSION,
        "v1_rules": summarise(rows, "v1"),
        "interim_policy": summarise(rows, "interim"),
        "missing_t50_five_cycles_before_failure": {
            "engines": int(at_dropout.sum()),
            "shown_healthy_v1": before.count("NONE"),
            "shown_healthy_interim": after.count("NONE"),
            "shown_unknown_interim": after.count("UNKNOWN"),
        },
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "platform": platform.platform(),
        },
    }
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))
    print(f"Wrote {REPORT_FILE}")


if __name__ == "__main__":
    main()
