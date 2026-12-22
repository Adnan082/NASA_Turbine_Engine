"""
Paired comparisons on the spent C-MAPSS engines (external review of Steps A and B, 22 December 2026).

  python training/posthoc_paired.py --rehearse   validation_policy engines, written to training/runs
  python training/posthoc_paired.py              the spent holdout and 707 test engines

Frozen models only; nothing is chosen from the results (R17). Every model is scored on the same engines, and
each bootstrap resample uses the same engines for every model, so the intervals are for the differences:
  - holdout RMSE, v3 minus v2 and v3 minus the v1 recipe
  - missed warnings at equal mean wasted life, from the RUL-only rule swept over triggers 5 to 40
  - last-cycle RMSE on the 707 test engines, v3 minus v2 and v3 minus v1 (both original weights)
Writes reports/v3/posthoc_paired.json.
"""
import json
import sys

import numpy as np

import evaluate_holdout as eh
import posthoc_baselines as pb
from common import REPORTS, ROOT, RUNS, data
from turbine import backtest, freeze
from turbine.scoring import evidence

OUTPUT = (RUNS / "rehearsal_posthoc" if eh.REHEARSE else REPORTS) / "posthoc_paired.json"
WASTED = [14, 15, 16, 17, 18, 20]
RESAMPLES = 2000
SEED = 20261223
OTHERS = ("v2_original_weights", "v1_recipe_retrained")


def band(samples, point):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"value": round(float(point), 3), "low_95": round(float(lo), 3), "high_95": round(float(hi), 3)}


def per_engine(rows):
    """Engines in a fixed order, with each engine's predictions and cycles left."""
    rows = rows.sort_values(["fleet", "unit", "cycle"])
    groups = list(rows.groupby(["fleet", "unit"], sort=True))
    return [k for k, _ in groups], [(g["rul"].to_numpy(float), g["left"].to_numpy(float), g["actual"].to_numpy(float))
                                    for _, g in groups]


def lead_matrix(engines):
    """lead[e, t]: cycles left at the first warning under trigger t, NaN if never warned."""
    out = np.full((len(engines), len(pb.TRIGGERS)), np.nan)
    for e, (rul, left, _) in enumerate(engines):
        for j, t in enumerate(pb.TRIGGERS):
            hit = rul <= t
            if hit.any():
                out[e, j] = left[hit].max()
    return out


def curves(lead, weights):
    """Missed warnings and mean wasted life per trigger, for every resample (rows of weights)."""
    missed = ~(lead >= backtest.WARNING_CYCLES)
    acted = ~np.isnan(lead)
    wasted = (weights @ np.where(acted, lead, 0)) / np.maximum(weights @ acted, 1e-12)
    return weights @ missed, wasted


def missed_at(wasted_curve, missed_curve, target):
    """Missed warnings at a given mean wasted life, interpolated along the trigger sweep."""
    order = np.argsort(wasted_curve)
    return float(np.interp(target, wasted_curve[order], missed_curve[order]))


def holdout(models, rng):
    keys, sets = {}, {}
    for name, rows in models.items():
        keys[name], sets[name] = per_engine(rows)
    if any(keys[n] != keys["v3"] for n in OTHERS):
        raise SystemExit("models do not cover the same engines")
    n = len(keys["v3"])
    weights = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES).astype(float)
    ones = np.ones((1, n))
    sse = {m: np.array([((r - a) ** 2).sum() for r, _, a in s]) for m, s in sets.items()}
    cnt = np.array([len(a) for _, _, a in sets["v3"]], float)
    rmse = lambda m, w: np.sqrt((w @ sse[m]) / (w @ cnt))
    leads = {m: lead_matrix(s) for m, s in sets.items()}
    out = {"engines": n, "rmse_difference": {}, "missed_at_equal_wasted_life": {}}
    for other in OTHERS:
        out["rmse_difference"][f"v3_minus_{other}"] = band(rmse("v3", weights) - rmse(other, weights),
                                                           (rmse("v3", ones) - rmse(other, ones))[0])
    point = {m: curves(leads[m], ones) for m in leads}
    boot = {m: curves(leads[m], weights) for m in leads}
    for target in WASTED:
        entry = {m: round(missed_at(point[m][1][0], point[m][0][0], target), 2) for m in leads}
        for other in OTHERS:
            diffs = [missed_at(boot["v3"][1][b], boot["v3"][0][b], target)
                     - missed_at(boot[other][1][b], boot[other][0][b], target) for b in range(RESAMPLES)]
            entry[f"v3_minus_{other}"] = band(diffs, entry["v3"] - entry[other])
        out["missed_at_equal_wasted_life"][str(target)] = entry
    return out


def test_engines(rng):
    """Last cycle of the 707 test engines: v3 against v2's and v1's original weights, paired by engine."""
    from turbine import bundle

    sys.path.insert(0, str(ROOT / "agents"))
    from agent2_rul import RULAgent

    rows = evidence(bundle.Bundle(), data.load_readings("test")).groupby(["fleet", "unit"]).tail(1)
    failure = data.load_failure_cycles("test").rename("failure")
    actual = (rows.join(failure, on=["fleet", "unit"])["failure"] - rows["cycle"]).clip(upper=125)
    v3 = dict(zip(zip(rows["fleet"], rows["unit"].astype(int)), zip(rows["rul"].astype(float), actual.astype(float))))

    ready = ROOT / "DATA" / "model_ready"
    X = np.load(ready / "X_test.npy").astype("float32")
    y = np.load(ready / "y_test.npy").astype(float)
    keys = list(zip(np.load(ready / "subset_test.npy").astype(str), np.load(ready / "unit_test.npy").astype(int)))
    if sorted(keys) != sorted(v3):
        raise SystemExit("v2's test arrays and v3 cover different engines")
    if not np.allclose([v3[k][1] for k in keys], y):
        raise SystemExit("v2's test labels differ from v3's")
    preds = {"v3": np.array([v3[k][0] for k in keys])}
    for name, path in {"v2_original_weights": "v2/agent2_rul_predictor.pt", "v1_original_weights": "agent2_rul_predictor.pt"}.items():
        preds[name] = np.array([r["predicted_RUL"] for r in RULAgent(model_path=ROOT / "models" / path).predict(X)], float)
    n = len(y)
    picks = rng.integers(0, n, size=(RESAMPLES, n))
    rmse = lambda p, idx: np.sqrt(((p[idx] - y[idx]) ** 2).mean(axis=-1))
    out = {"engines": n, "rmse": {m: round(float(rmse(p, np.arange(n))), 3) for m, p in preds.items()}}
    published = {"v2_original_weights": "v2", "v1_original_weights": "v1"}
    for other, version in published.items():
        out[f"rmse_v3_minus_{other}"] = band(rmse(preds["v3"], picks) - rmse(preds[other], picks),
                                             out["rmse"]["v3"] - out["rmse"][other])
        reported = json.loads((ROOT / "reports" / version / "metrics.json").read_text())
        out[f"published_{version}_rmse"] = round(float(reported.get("pooled", reported.get("overall", {}))["rmse"]), 3)
    return out


def main():
    if eh.REHEARSE:
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.unlink(missing_ok=True)
    else:
        freeze.verify()
        if OUTPUT.exists():
            raise SystemExit(f"already written: {OUTPUT.name}. Log a new run before repeating")
    rng = np.random.default_rng(SEED)
    _, models = pb.load_predictions()
    report = {"note": "REHEARSAL, not a result" if eh.REHEARSE else pb.NOTE, "split": eh.SPLIT,
              "resamples": RESAMPLES, "seed": SEED, "method": "paired engine bootstrap: one resample of engines, every model",
              "holdout": holdout(models, rng)}
    if not eh.REHEARSE:
        report["test_engines_last_cycle"] = test_engines(rng)
    OUTPUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in report.items() if k in ("holdout", "test_engines_last_cycle")}, indent=1)[:4000])
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    sys.exit(main())
