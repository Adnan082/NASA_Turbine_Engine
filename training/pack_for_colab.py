"""
Pack training/runs/colab_pack.zip for training/colab_train.ipynb and training/colab_search.ipynb.

Holds only scaled fit and validation_select windows. No holdout, demonstration,
calibration or test engine is included.
"""
import zipfile

import numpy as np

from common import ROOT, RUNS, data, fit_transform, windows_and_target
from train_anomaly import early_life


def main():
    transform = fit_transform()
    fit, val = windows_and_target(transform, "fit"), windows_and_target(transform, "validation_select")
    half = windows_and_target(transform, "fit", 0.5, 0).rows
    kept = set(zip(half["fleet"], half["unit"]))
    arrays = {
        "fit_values": fit.values, "fit_ends": fit.ends, "fit_cycle": fit.rows["cycle"].to_numpy("int64"),
        "fit_rul": fit.rows["rul"].to_numpy("float32"),
        "fit_half": np.array([k in kept for k in zip(fit.rows["fleet"], fit.rows["unit"])]),
        "fit_fleet": fit.rows["fleet"].map(data.FLEETS.index).to_numpy("int64"),
        "fit_early": early_life(fit.rows),
        "val_values": val.values, "val_ends": val.ends, "val_rul": val.rows["rul"].to_numpy("float32"),
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUNS / "train_data.npz", **arrays)
    target = RUNS / "colab_pack.zip"
    with zipfile.ZipFile(target, "w") as z:
        z.write(RUNS / "train_data.npz", "train_data.npz")
        z.write(ROOT / "backend" / "turbine" / "models.py", "models.py")
        for script in ("train_rul_gpu.py", "search_rul_gpu.py", "train_anomaly_gpu.py"):
            z.write(ROOT / "training" / script, script)
    print(f"{target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
