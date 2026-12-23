"""
Gradient-boosted baseline for RUL, with a learning curve over the number of fit engines.

Usage: python training/baseline_gbm.py      Writes training/runs/gbm.json and gbm_seed*.safetensors.
"""
import json

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.ensemble import HistGradientBoostingRegressor

from common import RUNS, WINDOW, fit_transform, windows_and_target
from turbine.models import TreeModel, window_summary

SEEDS = [0, 1, 2]
FRACTIONS = [0.25, 0.5, 0.75, 1.0]


def metrics(predicted, actual):
    error = predicted - actual
    return {"rmse": float(np.sqrt((error ** 2).mean())), "mae": float(np.abs(error).mean())}


def main():
    transform = fit_transform()
    val = windows_and_target(transform, "validation_select")
    X_val, y_val = window_summary(val, np.arange(len(val))), val.rows["rul"].to_numpy()
    results = []
    for fraction in FRACTIONS:
        for seed in SEEDS:
            fit = windows_and_target(transform, "fit", fraction, seed)
            cycle = fit.rows["cycle"].to_numpy()
            index = np.flatnonzero((cycle >= WINDOW) | (cycle % 5 == 1))
            model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, l2_regularization=1.0,
                                                  early_stopping=False, random_state=seed, max_features=0.5)
            model.fit(window_summary(fit, index), fit.rows["rul"].to_numpy()[index])
            predicted = np.clip(model.predict(X_val), 0, 125)
            results.append({"fraction": fraction, "seed": seed, **metrics(predicted, y_val)})
            print(results[-1], flush=True)
            if fraction == 1.0:
                trees = TreeModel.from_sklearn(model)
                assert np.allclose(trees.predict(X_val), model.predict(X_val), atol=1e-9)
                RUNS.mkdir(parents=True, exist_ok=True)
                save_file({k: torch.from_numpy(v) for k, v in trees.arrays.items()},
                          RUNS / f"gbm_seed{seed}.safetensors")
    (RUNS / "gbm.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
