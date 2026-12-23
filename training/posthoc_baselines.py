"""
Post-freeze baseline run on the spent C-MAPSS holdout and 707 test engines (Amendment 2, Step A, tasks 2-5).

  python training/posthoc_baselines.py --rehearse   validation_policy engines, written to training/runs
  python training/posthoc_baselines.py              the spent holdout and 707 test engines

Frozen models only: fleet-v3.1.0, the retrained v1 recipe and v2's original weights. Nothing is chosen
from these results (R17). Writes, as new files:
  reports/v3/posthoc_baselines.json   every model under the same rules (R12), and accuracy split by the cap
  reports/v3/decision_curves.json     the RUL trigger swept from 5 to 40 cycles (R13), and a plot
  reports/v3/holdout_intervals.json   engine-level bootstrap intervals (R14)
"""
import json
import sys

import numpy as np
import pandas as pd

import evaluate_holdout as eh
from build_bundle import BAND_NAMES, band, replay
from common import REPORTS, RUNS, data
from turbine import backtest, bundle, freeze, policy
from turbine.scoring import evidence

OUT = RUNS / "rehearsal_posthoc" if eh.REHEARSE else REPORTS
OUTPUTS = {name: OUT / f"{name}.json" for name in ("posthoc_baselines", "decision_curves", "holdout_intervals")}
PLOT = OUT / "decision_curves.png"
TRIGGERS = list(range(5, 41))
ENGINES = 0
RESAMPLES = 2000
SEED = 20261222
NOTE = "Post-freeze baseline run on spent engines; nothing was chosen from it (Amendment 2, R17)."


def threshold_table(rows, trigger):
    """The plain RUL-only rule at any trigger: HIGH when predicted RUL <= trigger."""
    return backtest.engine_table(rows, np.where(rows["rul"].to_numpy(float) <= trigger, "HIGH", "NONE"))


def load_predictions():
    """Frozen predictions for the holdout from each model, on the same engines and cycles."""
    active = bundle.Bundle()
    v3 = eh.with_label(evidence(active, data.load_readings(eh.SPLIT)))
    others = {"v1_recipe_retrained": eh.with_label(eh.v1_recipe_evidence(data.load_readings(eh.SPLIT))),
              "v2_original_weights": eh.with_label(eh.v2_evidence())}
    key = ["fleet", "unit", "cycle"]
    models = {"v3": v3}
    for name, rows in others.items():
        rows = rows.sort_values(key, ignore_index=True)
        merged = rows.merge(v3[key + ["data_quality", "reasons"]], on=key, how="left", validate="one_to_one")
        if merged["data_quality"].isna().any() or len(merged) != len(v3):
            raise SystemExit(f"{name} does not cover the same engines and cycles as v3")
        models[name] = merged
    return active, models


def accuracy_by_cap(rows):
    """Window RMSE split by whether the label was capped at 125 (Amendment 2, F3)."""
    e = rows["rul"].to_numpy(float) - rows["actual"].to_numpy(float)
    left = rows["left"].to_numpy(float)
    parts = {"all_windows": np.ones(len(e), bool), "true_rul_up_to_100": left <= 100,
             "true_rul_up_to_125_uncapped": left <= 125, "capped_label_true_rul_over_125": left > 125,
             "band_100_125_as_reported": band(rows["actual"]).astype(str).to_numpy() == "100-125"}
    return {k: {"windows": int(m.sum()), "engines": int(rows.loc[m, ["fleet", "unit"]].drop_duplicates().shape[0]),
                "rmse": round(float(np.sqrt((e[m] ** 2).mean())), 3), "bias": round(float(e[m].mean()), 3)}
            for k, m in parts.items()}


def same_rules(models, active):
    """Every model under every rule (R12). v3's shipped policy is the RUL-only rule."""
    if active.policy != policy.RUL_ONLY:
        raise SystemExit("the shipped policy is no longer the RUL-only rule; recheck this script")
    out = {}
    for name, rows in models.items():
        rul_only = replay(rows, policy.RUL_ONLY)
        plain = threshold_table(rows, policy.RUL_ONLY["urgent_rul"])
        if backtest.summarise(rul_only) != backtest.summarise(plain):
            raise SystemExit(f"{name}: the policy and the plain threshold rule disagree at 20 cycles")
        out[name] = {
            "rul_only_rule": eh.describe(rul_only),
            "v1_rules": eh.describe(backtest.engine_table(rows, backtest.v1_priorities(rows["rul"], rows["severity"]))),
            "accuracy": eh.accuracy(rows), "accuracy_by_cap": accuracy_by_cap(rows)}
    return out


def curves(models):
    keys = ["missed_warnings", "useful_life_wasted_mean", "useful_life_wasted_median",
            "early_interventions", "alerts_per_1000_cycles"]
    return {name: [{"trigger": t, **{k: backtest.summarise(threshold_table(rows, t))[k] for k in keys}}
                   for t in TRIGGERS] for name, rows in models.items()}


def plot(curve):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"v3": "v3 (fleet-v3.1.0)", "v1_recipe_retrained": "v1 recipe, retrained", "v2_original_weights": "v2 weights"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, points in curve.items():
        x = [p["useful_life_wasted_mean"] for p in points]
        y = [p["missed_warnings"] for p in points]
        line, = ax.plot(x, y, marker=".", label=labels[name])
        at20 = next(p for p in points if p["trigger"] == 20)
        ax.annotate("20", (at20["useful_life_wasted_mean"], at20["missed_warnings"]), color=line.get_color(),
                    textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("Mean useful life wasted at the warning (cycles)")
    ax.set_ylabel(f"Missed warnings (of {ENGINES} engines)")
    ax.set_title(f"Same RUL-only rule, trigger swept 5 to 40 cycles ({eh.SPLIT})", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT, dpi=150)


def engine_arrays(rows):
    """Per-engine sums, so each bootstrap resample is a weighted sum."""
    rows = rows.assign(engine=rows["fleet"] + "_" + rows["unit"].astype(str),
                       err2=(rows["rul"] - rows["actual"]) ** 2, band=band(rows["actual"]).astype(str))
    engines = sorted(rows["engine"].unique())
    g = rows.groupby("engine")
    out = {"engines": engines, "sse": g["err2"].sum().reindex(engines).to_numpy(), "n": g.size().reindex(engines).to_numpy()}
    for name in BAND_NAMES:
        sub = rows[rows["band"] == name].groupby("engine")
        out[f"sse_{name}"] = sub["err2"].sum().reindex(engines, fill_value=0).to_numpy()
        out[f"n_{name}"] = sub.size().reindex(engines, fill_value=0).to_numpy()
    if "rul_lower" in rows:
        inside = (rows["actual"] >= rows["rul_lower"]) & (rows["actual"] <= rows["rul_upper"])
        rows = rows.assign(inside=inside)
        out["cover"] = rows.groupby("engine")["inside"].mean().reindex(engines).to_numpy()
        for name in BAND_NAMES:
            c = rows[rows["band"] == name].groupby("engine")["inside"].mean().reindex(engines)
            out[f"cover_{name}"], out[f"has_{name}"] = c.fillna(0).to_numpy(), c.notna().to_numpy()
    return out


def interval(samples, point):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return {"value": round(float(point), 4), "low_95": round(float(lo), 4), "high_95": round(float(hi), 4)}


def bootstrap(models, weights):
    """Engine-level bootstrap: whole engines are resampled with replacement."""
    out, wasted_by_model = {}, {}
    for name, rows in models.items():
        a = engine_arrays(rows)
        table = threshold_table(rows, policy.RUL_ONLY["urgent_rul"])
        table.index = [f"{f}_{u}" for f, u in table.index]
        table = table.reindex(a["engines"])
        missed = (~(table["lead"] >= backtest.WARNING_CYCLES)).to_numpy(float)
        acted = table["lead"].notna().to_numpy()
        lead = table["lead"].fillna(0).to_numpy(float)
        ones = np.ones(len(a["engines"]))
        rmse = lambda sse, n, w: np.sqrt((w @ sse) / (w @ n))
        r = {"engines": len(a["engines"]),
             "rmse_all_windows": interval(rmse(a["sse"], a["n"], weights), rmse(a["sse"], a["n"], ones)),
             "rmse_by_band": {b: interval(rmse(a[f"sse_{b}"], a[f"n_{b}"], weights), rmse(a[f"sse_{b}"], a[f"n_{b}"], ones))
                              for b in BAND_NAMES},
             "rul_only_rule": {
                 "missed_rate": interval(weights @ missed / len(missed), missed.mean()),
                 "useful_life_wasted_mean": interval((weights @ (lead * acted)) / (weights @ acted), lead[acted].mean())}}
        wasted_by_model[name] = (weights @ (lead * acted)) / (weights @ acted)
        if "cover" in a:
            r["interval_coverage"] = {"all": interval(weights @ a["cover"] / len(a["cover"]), a["cover"].mean()),
                                      **{b: interval((weights @ (a[f"cover_{b}"] * a[f"has_{b}"])) / (weights @ a[f"has_{b}"]),
                                                     a[f"cover_{b}"][a[f"has_{b}"]].mean()) for b in BAND_NAMES}}
        out[name] = r
    out["paired_difference_useful_life_wasted_v3_minus_v2"] = interval(
        wasted_by_model["v3"] - wasted_by_model["v2_original_weights"],
        out["v3"]["rul_only_rule"]["useful_life_wasted_mean"]["value"]
        - out["v2_original_weights"]["rul_only_rule"]["useful_life_wasted_mean"]["value"])
    return out


def test_engine_intervals(active, rng):
    """Last-cycle RMSE and NASA score of v3 on the 707 test engines, the figure papers report."""
    rows = evidence(active, data.load_readings("test")).groupby(["fleet", "unit"]).tail(1).reset_index(drop=True)
    failure = data.load_failure_cycles("test").rename("failure")
    actual = (rows.join(failure, on=["fleet", "unit"])["failure"] - rows["cycle"]).clip(upper=125).to_numpy(float)
    predicted = rows["rul"].to_numpy(float)
    n = len(rows)
    picks = rng.integers(0, n, size=(RESAMPLES, n))
    e = predicted - actual
    rmse = np.sqrt((e[picks] ** 2).mean(axis=1))
    out = {"engines": n, "rmse_last_cycle": interval(rmse, np.sqrt((e ** 2).mean())), "by_fleet": {}}
    for fleet in sorted(rows["fleet"].unique()):
        m = (rows["fleet"] == fleet).to_numpy()
        ef, k = e[m], int(m.sum())
        p = rng.integers(0, k, size=(RESAMPLES, k))
        out["by_fleet"][fleet] = {"engines": k, "rmse_last_cycle": interval(np.sqrt((ef[p] ** 2).mean(axis=1)), np.sqrt((ef ** 2).mean())),
                                  "nasa_score": eh.nasa_score(predicted[m], actual[m])}
    published = {v: json.loads((eh.ROOT / "reports" / v / "metrics.json").read_text()) for v in ("v1", "v2")}
    out["published_v1_v2_last_cycle_rmse"] = {v: p.get("pooled", p.get("overall")) for v, p in published.items()}
    out["note"] = ("Last cycle of each test engine, label capped at 125, as in the C-MAPSS literature. v1 and v2 "
                   "figures are their published reports, without intervals. D1 was found on these engines.")
    return out


def main():
    global ENGINES
    if eh.REHEARSE:
        OUT.mkdir(exist_ok=True)
        for path in [*OUTPUTS.values(), PLOT]:
            path.unlink(missing_ok=True)
    else:
        freeze.verify()
        if not (REPORTS / "holdout.json").exists():
            raise SystemExit("the holdout has not been scored; this script only runs after the freeze")
    done = [p.name for p in OUTPUTS.values() if p.exists()]
    if done:
        raise SystemExit(f"already written: {done}. Each post-freeze run is logged; delete them and log a new run to repeat")
    active, models = load_predictions()
    ENGINES = len(models["v3"].groupby(["fleet", "unit"]))
    print("Same rules for every model...")
    rules = same_rules(models, active)
    print("Decision curves...")
    curve = curves(models)
    plot(curve)
    print("Bootstrap...")
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(ENGINES, np.full(ENGINES, 1 / ENGINES), size=RESAMPLES).astype(float)
    intervals = {"holdout": bootstrap(models, weights)}
    if not eh.REHEARSE:
        intervals["test_engines_v3"] = test_engine_intervals(active, rng)

    meta = {"note": "REHEARSAL on validation_policy engines, not a result" if eh.REHEARSE else NOTE,
            "bundle_id": active.id, "split": f"{eh.SPLIT} ({ENGINES} engines)", "seed": SEED}
    reports = {
        "posthoc_baselines": {**meta, "models": rules,
                              "reading": "rul_only_rule compares the models under one rule; v1_rules compares them "
                                         "under v1's rules. A model comparison must use one of these columns, not both."},
        "decision_curves": {**meta, "rule": "HIGH when predicted RUL <= trigger; missed means no warning 10 or more cycles "
                                            "before failure", "plot": PLOT.name, "curves": curve},
        "holdout_intervals": {**meta, "resamples": RESAMPLES, "method": "engine-level bootstrap, percentile 95% intervals",
                              **intervals},
    }
    for name, report in reports.items():
        OUTPUTS[name].write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {OUTPUTS[name]}")
    print(pd.DataFrame({m: {"rul_only missed": r["rul_only_rule"]["missed_warnings"],
                            "rul_only wasted": r["rul_only_rule"]["useful_life_wasted_mean"],
                            "v1_rules missed": r["v1_rules"]["missed_warnings"],
                            "v1_rules wasted": r["v1_rules"]["useful_life_wasted_mean"],
                            "rmse": r["accuracy"]["overall"]["rmse"]} for m, r in rules.items()}).T.to_string())


if __name__ == "__main__":
    sys.exit(main())
