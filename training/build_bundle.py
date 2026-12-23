"""
Select the RUL model, calibrate intervals and anomaly thresholds, tune the policy,
and write the model bundle. Reads validation and calibration engines only.

The selection rules below were written before any validation result was seen, except the
policy rule. That one first demanded at least 15 cycles of warning for every engine. A rehearsal
on validation_policy showed that no setting met it, nor did the RUL-only rule itself, so on
21 December 2026 the project owner approved using the test in section 7.3 instead.
  RUL model   lowest RMSE on validation_select
  Anomaly     highest flag rate in the last 30 cycles, averaged over the four sub-datasets, on
              validation_select. Both detectors have their thresholds set at the same 5% false-alarm
              level on calibration engines. Rule fixed before the distance detector was trained.
  Interval    lowest mean Winkler score on validation_policy
  Policy      settings that beat the RUL-only rule on validation_policy, with and without the
              same persistence (section 7.3), then the least useful life wasted, then the
              fewest priority changes. If none beats it, the RUL-only rule ships.

Usage: python training/build_bundle.py fleet-v3.0.0
"""
import itertools
import json
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import REPORTS, ROOT, RUNS, add_target, data, fit_transform, windows_and_target
from train_anomaly import early_life
from turbine import backtest, bundle, freeze, policy
from turbine.features import WINDOW, WindowSet
from turbine.intervals import calibrate, fit_scale, interval
from turbine.models import predict_rul, reconstruction_error
from turbine.scoring import decide_all, evidence, severity_of

SEEDS = [0, 1, 2]
ALPHA, FALSE_ALARM = 0.10, 0.05
CUTOFF_SEED = 20261220
TUNING_WORKERS = 4
LIMITS = {"max_repeats": 8, "min_history": 20}
RUL_CANDIDATES = (("cnn", "cnn_bilstm", "rul_v3_seed{}"), ("gbm", "trees", "gbm_seed{}"),
                  ("cnn_searched", "cnn_bilstm", "search_cnn_bilstm_seed{}"),
                  ("transformer", "transformer", "search_transformer_seed{}"))
ANOMALY_CANDIDATES = {"autoencoder": "anomaly_v3.safetensors", "distance": "anomaly_distance.safetensors"}
BANDS = [0, 30, 60, 100, 125]
BAND_NAMES = ["0-30", "30-60", "60-100", "100-125"]
GRID = {
    "urgent_rul": [10, 12, 14, 16, 18, 20, 22, 24],
    "rul_persistence": [[1, 1], [2, 2], [2, 3], [3, 3], [3, 5]],
    "anomaly_persistence": [[1, 1], [2, 3], [3, 3], [3, 5], [5, 5]],
    "hold_margin": [0, 5, 10, 20],
}


def errors(predicted, actual):
    e = np.asarray(predicted) - np.asarray(actual)
    return {"n": len(e), "rmse": round(float(np.sqrt((e ** 2).mean())), 3),
            "mae": round(float(np.abs(e).mean()), 3), "bias": round(float(e.mean()), 3)}


def band(values):
    """Continuous edges: every value from 0 to 125 falls in exactly one band."""
    return pd.cut(values, BANDS, labels=BAND_NAMES, include_lowest=True)


def by_group(predicted, rows, groups):
    return {str(g): errors(predicted[groups == g], rows["rul"][groups == g]) for g in pd.unique(groups)}


def interval_report(rows, low, high):
    actual = rows["rul"].to_numpy(float)
    inside = (actual >= low) & (actual <= high)
    winkler = (high - low) + 2 / ALPHA * (np.maximum(low - actual, 0) + np.maximum(actual - high, 0))
    table = pd.DataFrame({"inside": inside, "width": high - low, "winkler": winkler,
                          "engine": rows["fleet"] + "_" + rows["unit"].astype(str),
                          "fleet": rows["fleet"], "band": band(actual).astype(str)})

    def stats(t):
        # each engine counts once, however long it lived
        m = t.groupby("engine")[["inside", "width", "winkler"]].mean().mean()
        return {"coverage": round(m["inside"], 4), "mean_width": round(m["width"], 2),
                "winkler": round(m["winkler"], 2), "engines": int(t["engine"].nunique())}
    return {"overall": stats(table), "by_fleet": {k: stats(t) for k, t in table.groupby("fleet")},
            "by_rul_band": {k: stats(table[table["band"] == k]) for k in BAND_NAMES}}


def run_record(name):
    return json.loads((RUNS / f"{name}.json").read_text())


def select_rul(transform):
    val = windows_and_target(transform, "validation_select")
    index, actual = np.arange(len(val)), val.rows["rul"].to_numpy()
    models, candidates = {}, {}
    for family, kind, pattern in RUL_CANDIDATES:
        # inherited settings are the defaults in models.py, searched ones are stored with the run
        entries = [(kind, RUNS / f"{pattern.format(s)}.safetensors",
                    run_record(pattern.format(s)).get("params") if pattern.startswith("search") else None)
                   for s in SEEDS]
        single = [predict_rul([bundle.load_rul_model(*e)], val, index) for e in entries]
        for seed, entry, predicted in zip(SEEDS, entries, single):
            models[f"{family}_seed{seed}"], candidates[f"{family}_seed{seed}"] = [entry], predicted
        models[f"{family}_mean_of_3"] = entries
        candidates[f"{family}_mean_of_3"] = np.mean(single, axis=0)
    scores = {k: errors(p, actual) for k, p in candidates.items()}
    chosen = min(scores, key=lambda k: scores[k]["rmse"])
    kept, predicted = models[chosen], candidates[chosen]
    history = pd.cut(val.rows["cycle"], [0, 10, 20, 30, 49, 1000],
                     labels=["1-10", "11-20", "21-30", "31-49", "50+"]).astype(str)
    half, search = run_record("rul_v3_seed0_frac0.5")["history"], run_record("search_trials")
    report = {
        "candidates": scores, "chosen": chosen,
        "chosen_by_fleet": by_group(predicted, val.rows, val.rows["fleet"]),
        "chosen_by_rul_band": by_group(predicted, val.rows, band(val.rows["rul"]).astype(str)),
        "chosen_by_history_length": by_group(predicted, val.rows, history),
        "learning_curve": {
            "gbm": run_record("gbm"),
            "cnn_seed0_half_the_engines_rmse": round(min(h["val_rmse"] for h in half), 3),
            "cnn_seed0_all_engines_rmse": scores["cnn_seed0"]["rmse"]},
        "training": [{k: v for k, v in run_record(pattern.format(s)).items() if k != "history"}
                     for _, kind, pattern in RUL_CANDIDATES if kind != "trees" for s in SEEDS],
        "search": search,
        "note": "The networks were stopped early on validation_select, and the searched ones also had their "
                "settings chosen on it, so their scores here are optimistic. The trees used it only for this "
                "comparison. Candidates named cnn use settings inherited from v1's search over all 709 engines.",
    }
    return kept, report, (predicted, actual)


def calibrate_all(transform, nets, scale):
    cal = windows_and_target(transform, "calibration")
    rng = np.random.RandomState(CUTOFF_SEED)
    # one random cut per engine keeps the scores exchangeable
    cut = np.array([rng.choice(g) for g in cal.rows.groupby(["fleet", "unit"]).indices.values()])
    predicted, actual = predict_rul(nets, cal, cut), cal.rows["rul"].to_numpy()[cut]
    fixed, scaled = calibrate(predicted, actual, ALPHA), calibrate(predicted, actual, ALPHA, scale)

    early = np.flatnonzero(early_life(cal.rows))
    regime = cal.rows["regime"].to_numpy()[early]
    counts = {r: int((regime == r).sum()) for r in transform.regimes}
    detectors = {}
    for kind, file in ANOMALY_CANDIDATES.items():
        net = bundle.load_anomaly_model(kind, RUNS / file)
        error = reconstruction_error(net, cal, early)
        detectors[kind] = net, {r: float(np.quantile(error[regime == r], 1 - FALSE_ALARM, method="higher"))
                                for r in transform.regimes}
    return fixed, scaled, detectors, counts


def select_anomaly(transform, detectors):
    val = windows_and_target(transform, "validation_select")
    rows, index, scores = val.rows, np.arange(len(val)), {}
    late, early = rows["left"] <= 30, early_life(rows)
    for kind, (net, thresholds) in detectors.items():
        flagged = pd.Series([severity_of(e, thresholds[r]) != "NORMAL" for e, r in
                             zip(reconstruction_error(net, val, index), rows["regime"])], index=rows.index)
        by_fleet = flagged[late].groupby(rows["fleet"][late]).mean()
        scores[kind] = {"flag_rate_last_30_cycles": round(float(by_fleet.mean()), 4),
                        "by_fleet": by_fleet.round(4).to_dict(),
                        "flag_rate_early_life": round(float(flagged[early].mean()), 4)}
    return max(scores, key=lambda k: scores[k]["flag_rate_last_30_cycles"]), scores


def replay(rows, settings):
    return backtest.engine_table(rows, [d["priority"] for d in decide_all(rows, settings)])


def _keep(rows):
    global _rows
    _rows = rows


def _try(settings):
    return backtest.summarise(replay(_rows, settings))


def tune_policy(rows):
    grid = [{"kind": "v3", **dict(zip(GRID, values))} for values in itertools.product(*GRID.values())]
    rul_only = [{**policy.RUL_ONLY, "rul_persistence": p} for p in GRID["rul_persistence"]]
    with ProcessPoolExecutor(TUNING_WORKERS, initializer=_keep, initargs=(rows,)) as pool:
        results = list(pool.map(_try, rul_only + grid, chunksize=20))
    baselines = {tuple(s["rul_persistence"]): m for s, m in zip(rul_only, results)}
    tried = list(zip(grid, results[len(rul_only):]))
    plain = baselines[(1, 1)]
    winners = [(s, m) for s, m in tried if backtest.beats(m, plain)
               and backtest.beats(m, baselines[tuple(s["rul_persistence"])])]
    report = {"tried": len(tried), "beat_the_rul_only_rule": len(winners), "rul_only": plain,
              "rul_only_by_persistence": {f"{k} of {n}": m for (k, n), m in baselines.items()}}
    if not winners:
        return policy.RUL_ONLY, {**report, "outcome": "the RUL-only rule ships"}
    settings, best = min(winners, key=lambda t: (t[1]["useful_life_wasted_mean"],
                                                 t[1]["priority_changes_per_1000_cycles"]))
    return settings, {**report, "best_v3": best, "best_v3_settings": settings, "outcome": "v3 policy ships"}


def main():
    bundle_id = sys.argv[1]
    folder = bundle.BUNDLES / bundle_id
    if folder.exists():
        raise SystemExit(f"{folder} already exists. Bundles are never overwritten")
    transform = fit_transform()
    print("Selecting the RUL model...")
    kept, rul_report, (predicted, actual) = select_rul(transform)
    nets = [bundle.load_rul_model(*entry) for entry in kept]
    print(json.dumps(rul_report["candidates"], indent=1), rul_report["chosen"])
    print("Calibrating...")
    fixed, scaled, detectors, counts = calibrate_all(transform, nets, fit_scale(predicted, actual))
    detector, detector_scores = select_anomaly(transform, detectors)
    anomaly, thresholds = detectors[detector]
    print(json.dumps(detector_scores, indent=1), detector)

    class Draft:  # what evidence() needs, before a bundle exists on disk
        pass
    draft = Draft()
    draft.transform, draft.rul_models, draft.anomaly_net = transform, nets, anomaly
    draft.thresholds, draft.limits, draft.interval = thresholds, LIMITS, fixed
    rows = evidence(draft, data.load_readings("validation_policy")).rename(columns={"rul": "predicted"})
    add_target(rows, "validation_policy")
    intervals = {name: interval_report(rows, *interval(rows["predicted"].to_numpy(), spec))
                 for name, spec in (("split_conformal", fixed), ("scaled_conformal", scaled))}
    name = min(intervals, key=lambda k: intervals[k]["overall"]["winkler"])
    print(json.dumps(intervals, indent=1), name)

    print("Tuning the policy...")
    scored = rows.drop(columns="rul").rename(columns={"predicted": "rul"})
    settings, policy_report = tune_policy(scored)
    print(json.dumps(policy_report, indent=1))
    flagged = rows["severity"] != "NORMAL"
    report = {
        "purpose": "Selection and tuning on validation engines. Optimistic: these engines chose the settings.",
        "rul_model": rul_report,
        "rul_on_validation_policy": {"overall": errors(rows["predicted"], rows["rul"]),
                                     "by_fleet": by_group(rows["predicted"], rows, rows["fleet"])},
        "intervals": {"chosen": name, **intervals},
        "anomaly": {
            "chosen": detector, "candidates_on_validation_select": detector_scores,
            "calibration_windows_per_regime": counts,
            "flag_rate_by_rul_band": {b: round(float(flagged[band(rows["rul"]).astype(str) == b].mean()), 4)
                                      for b in BAND_NAMES},
            "flag_rate_early_life": round(float(flagged[early_life(rows)].mean()), 4),
            "flag_rate_last_30_cycles_by_fleet": {f: round(float(flagged[(rows["fleet"] == f) & (rows["left"] <= 30)].mean()), 4)
                                                  for f in data.FLEETS}},
        "data_checks": {"suspect_rows": int((rows["data_quality"] == "SUSPECT").sum()),
                        "invalid_rows": int((rows["data_quality"] == "INVALID").sum()), "rows": len(rows)},
        "policy": policy_report,
    }

    folder.mkdir(parents=True)
    models = []
    for i, (kind, file, params) in enumerate(kept):
        shutil.copyfile(file, folder / f"rul_{i}.safetensors")
        models.append({"role": "rul", "kind": kind, "file": f"rul_{i}.safetensors",
                       **({"params": params} if params else {})})
    shutil.copyfile(RUNS / ANOMALY_CANDIDATES[detector], folder / "anomaly.safetensors")
    models.append({"role": "anomaly", "kind": detector, "file": "anomaly.safetensors"})
    for entry in models:
        entry["sha256"] = freeze.file_sha256(folder / entry["file"])
    REPORTS.mkdir(parents=True, exist_ok=True)
    for path in (folder / "evaluation.json", REPORTS / "validation.json"):
        path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")

    # decisions for the first validation_policy engine of each fleet, to prove a rollback is exact
    first = {f: units[0] for f, units in data.split_units("validation_policy").items()}
    saved = scored[[first[f] == u for f, u in zip(scored["fleet"], scored["unit"])]].reset_index(drop=True)
    decisions = [{"fleet": r.fleet, "unit": int(r.unit), "cycle": int(r.cycle), "priority": d["priority"],
                  "rule_id": d["rule_id"]} for r, d in zip(saved.itertuples(), decide_all(saved, settings))]
    (folder / "saved_decisions.json").write_text(json.dumps(decisions) + "\n", encoding="utf-8", newline="\n")

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    manifest = {
        "bundle_id": bundle_id, "git_commit": commit,
        "split_manifest_sha256": freeze.file_sha256(data.SPLIT_FILE),
        "features": {"order": data.FEATURES, "window": WINDOW,
                     "smoothing": {"T30": "trailing mean, 10 cycles"}, "rul_cap": 125},
        "regimes": transform.regimes, "models": models, "limits": LIMITS,
        "calibration": {"engines": 99, "interval": fixed if name == "split_conformal" else scaled,
                        "anomaly_thresholds": thresholds},
        "policy_version": policy.POLICY_VERSION, "policy": settings,
        "evaluation_report_sha256": freeze.file_sha256(folder / "evaluation.json"),
        "saved_decisions_sha256": freeze.file_sha256(folder / "saved_decisions.json"),
    }
    bundle._write(folder / "bundle.json", manifest)
    bundle.register(bundle_id)
    bundle.Bundle()  # refuse to finish with a bundle that would not load
    print(f"Wrote {folder}")


if __name__ == "__main__":
    main()
