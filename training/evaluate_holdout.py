"""
The one-time final evaluation (docs/V3_SPEC.md, sections 6.6 and 7.5).

  python training/evaluate_holdout.py --rehearse   validation_policy engines, to find bugs first
  python training/evaluate_holdout.py              holdout and 707 test engines; needs a freeze record

The real run refuses to happen twice. Writes reports/v3/holdout.json.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from build_bundle import BANDS, band, by_group, errors, interval_report, replay
from common import REPORTS, ROOT, RUNS, WINDOW, add_target, data, fit_transform
from turbine import backtest, bundle, freeze, policy
from turbine.features import WindowSet
from turbine.models import ANOMALY_PARAMS, Autoencoder, predict_rul, reconstruction_error
from turbine.scoring import decide_all, evidence, severity_of

REHEARSE = "--rehearse" in sys.argv
SPLIT = "validation_policy" if REHEARSE else "holdout"
OUTPUT = RUNS / "rehearsal.json" if REHEARSE else REPORTS / "holdout.json"
# Assumptions for the cost comparison, in arbitrary units. Not data.
COSTS = {"missed_warning": 100.0, "planned_visit": 10.0, "wasted_cycle": 0.1, "alert": 0.5}


def nasa_score(predicted, actual):
    d = np.asarray(predicted) - np.asarray(actual)
    return round(float(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1).sum()), 1)


def describe(table):
    """Overall, by sub-dataset and by engine life. Single subsets are descriptive only."""
    life = pd.cut(table["life"], [0, 200, 250, 10_000], labels=["up to 200", "201-250", "over 250"])
    return {**backtest.summarise(table), "cost_per_engine": backtest.cost(table, COSTS),
            "by_fleet": {f: backtest.summarise(t) for f, t in table.groupby("fleet")},
            "by_engine_life": {str(k): backtest.summarise(t) for k, t in table.groupby(life, observed=True)}}


def v1_recipe_evidence(readings):
    """v1's recipe retrained on v3's fit engines, with its regime labels shared across sub-datasets."""
    transform = fit_transform()
    fit_readings = data.load_readings("fit")
    label = {"FD001_r0": 0, "FD003_r0": 0}
    for fleet in ("FD002", "FD004"):
        ops = fit_readings.loc[fit_readings["fleet"] == fleet, ["op1", "op2"]].to_numpy()
        scaler = StandardScaler().fit(ops)
        clusters = KMeans(n_clusters=6, random_state=42, n_init=10).fit(scaler.transform(ops))
        names = transform.names[fleet]
        found = clusters.predict(scaler.transform(transform.centres[fleet]))
        assert len(set(found)) == 6
        label |= dict(zip(names, found.tolist()))

    anomaly = bundle.load_net(Autoencoder(**ANOMALY_PARAMS), RUNS / "anomaly_v1.safetensors")
    rul = bundle.load_rul_model("cnn_bilstm", RUNS / "rul_v1_seed0.safetensors")
    fit = WindowSet(transform, fit_readings)
    full = np.flatnonzero(fit.rows["cycle"] >= WINDOW)
    fit_error = reconstruction_error(anomaly, fit, full)
    fit_label = fit.rows["regime"].map(label).to_numpy()[full]
    threshold = {c: float(np.percentile(fit_error[fit_label == c], 75)) for c in range(6)}

    windows = WindowSet(transform, readings)
    index = np.arange(len(windows))
    rows = windows.rows
    rows["rul"] = np.round(predict_rul([rul], windows, index).astype(float), 1)
    rows["severity"] = [severity_of(e, threshold[label[r]])
                        for e, r in zip(reconstruction_error(anomaly, windows, index), rows["regime"])]
    return rows


def v2_evidence():
    """v2's original weights with its own scaling. That scaling and its thresholds did use holdout engines."""
    if not REHEARSE:
        freeze.verify()
    sys.path[:0] = [str(ROOT / "agents"), str(ROOT / "scripts")]
    from agent1_anomaly import AnomalyAgent
    from agent2_rul import RULAgent
    from evaluate_anomaly_v2 import calibrate_thresholds
    from prepare_anomaly_v2_data import build_early_life_windows
    from prepare_calibration_split import SEED, split_engines
    from prepare_data import build_processed_frames

    train, _, _, sensors = build_processed_frames(verbose=False)
    anomaly = AnomalyAgent(ROOT / "models" / "v2" / "agent1_autoencoder.pt")
    rul = RULAgent(ROOT / "models" / "v2" / "agent2_rul_predictor.pt")
    early, regimes = build_early_life_windows(train, sensors, split_engines(train, SEED)[2])
    anomaly.thresholds = calibrate_thresholds(anomaly, early.astype("float32"), regimes, 0.05)
    parts = []
    for fleet, units in data.split_units(SPLIT).items():
        for unit in sorted(units):
            engine = train[fleet][train[fleet]["unit"] == unit].sort_values("cycle")
            values = engine[sensors].to_numpy("float32")
            padded = np.concatenate([np.repeat(values[:1], WINDOW - 1, axis=0), values])
            X = np.lib.stride_tricks.sliding_window_view(padded, WINDOW, axis=0).transpose(0, 2, 1)
            regime = [f"{fleet}_r{int(c)}" for c in engine["condition"]]
            parts.append(pd.DataFrame({
                "fleet": fleet, "unit": unit, "cycle": engine["cycle"].to_numpy(),
                "rul": [r["predicted_RUL"] for r in rul.predict(X)],
                "severity": [r["status"] for r in anomaly.predict(X, regime)]}))
    return pd.concat(parts, ignore_index=True)


def with_label(rows):
    """Keep the prediction in `rul` and add the capped label as `actual`."""
    labelled = rows.rename(columns={"rul": "predicted"})
    add_target(labelled, SPLIT)
    return labelled.rename(columns={"rul": "actual", "predicted": "rul"})


def accuracy(rows):
    frame = rows[["fleet"]].assign(rul=rows["actual"])
    predicted = rows["rul"].to_numpy(float)
    return {"overall": errors(predicted, frame["rul"]), "by_fleet": by_group(predicted, frame, rows["fleet"]),
            "by_rul_band": by_group(predicted, frame, band(rows["actual"]).astype(str))}


def test_engines(active):
    """The 707 test engines, once: v3 against the published v1 and v2 figures."""
    readings = data.load_readings("test")
    rows = evidence(active, readings).groupby(["fleet", "unit"]).tail(1).reset_index(drop=True)
    failure = data.load_failure_cycles("test").rename("failure")
    actual = (rows.join(failure, on=["fleet", "unit"])["failure"] - rows["cycle"]).clip(upper=125).to_numpy(float)
    predicted = rows["rul"].to_numpy(float)
    published = {v: json.loads((ROOT / "reports" / v / "metrics.json").read_text()) for v in ("v1", "v2")}
    frame = rows.assign(rul=actual)
    return {
        "v3": {"overall": errors(predicted, actual),
               "by_fleet": {f: {**m, "nasa_score": nasa_score(predicted[rows["fleet"] == f], actual[rows["fleet"] == f])}
                            for f, m in by_group(predicted, frame, rows["fleet"]).items()},
               "intervals": interval_report(frame, rows["rul_lower"].to_numpy(), rows["rul_upper"].to_numpy())},
        "published_v1": published["v1"], "published_v2": published["v2"],
        "note": "D1 was found on these engines, so fixing it here is expected and is not independent evidence.",
    }


def main():
    if not REHEARSE:
        record = freeze.verify()
        if OUTPUT.exists():
            raise SystemExit("The holdout was already opened. It may be scored only once.")
    active = bundle.Bundle()
    readings = data.load_readings(SPLIT)
    rows = with_label(evidence(active, readings))
    persistence = json.loads((active.folder / "evaluation.json").read_text())["policy"].get(
        "best_v3_settings", policy.RUL_ONLY)["rul_persistence"]
    lives = data.load_failure_cycles("fit").groupby("fleet").min()
    service = {f: int(life) - backtest.WARNING_CYCLES for f, life in lives.items()}

    print("Same v3 predictions, different rules...")
    rules = {
        "v3_shipped_policy": replay(rows, active.policy),
        "rul_only": replay(rows, policy.RUL_ONLY),
        "rul_only_with_v3_persistence": replay(rows, {**policy.RUL_ONLY, "rul_persistence": persistence}),
        "v1_rules": backtest.engine_table(rows, backtest.v1_priorities(rows["rul"], rows["severity"])),
        "fixed_interval": backtest.engine_table(rows, backtest.fixed_interval_priorities(rows, service)),
    }
    print("Whole systems...")
    v1, v2 = with_label(v1_recipe_evidence(readings)), with_label(v2_evidence())
    systems = {
        "v3": {"accuracy": accuracy(rows), "backtest": describe(rules["v3_shipped_policy"])},
        "v1_recipe_retrained": {"accuracy": accuracy(v1), "backtest": describe(
            backtest.engine_table(v1, backtest.v1_priorities(v1["rul"], v1["severity"])))},
        "v2_original_weights": {"accuracy": accuracy(v2), "backtest": describe(
            backtest.engine_table(v2, backtest.v1_priorities(v2["rul"], v2["severity"]))),
            "note": "v2 had no rules of its own, so v1's are used. Its scaling and thresholds used these engines, "
                    "so its interval coverage is not reported."},
    }
    decisions = decide_all(rows, active.policy)
    report = {
        "split": SPLIT, "bundle_id": active.id, "policy": active.policy,
        "same_predictions_different_rules": {k: describe(t) for k, t in rules.items()},
        "beats_rul_only": backtest.beats(backtest.summarise(rules["v3_shipped_policy"]),
                                         backtest.summarise(rules["rul_only"])),
        "beats_rul_only_with_persistence": backtest.beats(
            backtest.summarise(rules["v3_shipped_policy"]),
            backtest.summarise(rules["rul_only_with_v3_persistence"])),
        "whole_systems": systems,
        "v3_intervals": interval_report(rows.assign(rul=rows["actual"]), rows["rul_lower"].to_numpy(),
                                        rows["rul_upper"].to_numpy()),
        "review_rate": round(float(np.mean([d["review_status"] == "NEEDS_REVIEW" for d in decisions])), 4),
        "fixed_interval_service_cycles": service,
        "cost_assumptions": {**COSTS, "note": "Assumed values in arbitrary units, not data."},
        "rul_band_edges": BANDS,
    }
    if not REHEARSE:
        print("Test engines...")
        report = {"freeze": record, **report, "test_engines": test_engines(active)}
    OUTPUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    keys = ["missed_warnings", "missed_rate_upper_95", "useful_life_wasted_mean", "lead_min",
            "priority_changes_per_1000_cycles", "early_interventions", "cost_per_engine"]
    shown = {**report["same_predictions_different_rules"],
             **{"system " + k: v["backtest"] for k, v in systems.items()}}
    print(pd.DataFrame({k: {m: v[m] for m in keys} for k, v in shown.items()}).T.to_string())
    print({k: v["accuracy"]["overall"] for k, v in systems.items()})
    print("intervals", report["v3_intervals"]["overall"])
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
