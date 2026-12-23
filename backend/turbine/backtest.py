"""Backtest measures, fixed before the holdout was opened (docs/V3_SPEC.md, 7.5)."""
import numpy as np
import pandas as pd

WARNING_CYCLES = 10
EARLY_CYCLES = 50
URGENT = ["HIGH", "CRITICAL"]
KEY = ["fleet", "unit"]


def engine_table(rows, priority):
    """Per engine: life, cycles left at the intervention (NaN if none), priority changes."""
    df = rows[KEY + ["cycle", "left"]].assign(priority=np.asarray(priority, dtype=object))
    urgent = df["priority"].isin(URGENT)
    previous = df.groupby(KEY)["priority"].shift()
    table = pd.DataFrame({
        "life": df.assign(life=df["cycle"] + df["left"]).groupby(KEY)["life"].max(),
        "cycles": df.groupby(KEY).size(),
        "changes": (previous.notna() & (previous != df["priority"])).groupby([df[k] for k in KEY]).sum(),
        "alerts": (urgent & ~previous.isin(URGENT)).groupby([df[k] for k in KEY]).sum(),
    })
    table["lead"] = df[urgent].groupby(KEY)["left"].max()  # first urgent cycle has the most left
    return table


def upper_miss_rate(misses, n, confidence=0.95):
    """One-sided exact upper limit on the true miss rate."""
    from scipy.stats import beta
    return float(beta.ppf(confidence, misses + 1, n - misses)) if misses < n else 1.0


def summarise(table):
    missed = ~(table["lead"] >= WARNING_CYCLES)
    acted = table["lead"].dropna()
    cycles = table["cycles"].sum()
    return {
        "engines": len(table),
        "missed_warnings": int(missed.sum()),
        "missed_rate": round(float(missed.mean()), 4),
        "missed_rate_upper_95": round(upper_miss_rate(int(missed.sum()), len(table)), 4),
        "early_interventions": int((acted > EARLY_CYCLES).sum()),
        "useful_life_wasted_mean": round(float(acted.mean()), 2) if len(acted) else None,
        "useful_life_wasted_median": float(acted.median()) if len(acted) else None,
        "lead_min": float(acted.min()) if len(acted) else None,
        "priority_changes_per_1000_cycles": round(1000 * float(table["changes"].sum() / cycles), 2),
        "alerts_per_1000_cycles": round(1000 * float(table["alerts"].sum() / cycles), 2),
    }


def beats(candidate, baseline):
    """Section 7.3: no more misses, and less wasted life or fewer priority changes."""
    return (candidate["missed_warnings"] <= baseline["missed_warnings"] and (
        candidate["useful_life_wasted_mean"] < baseline["useful_life_wasted_mean"]
        or candidate["priority_changes_per_1000_cycles"] < baseline["priority_changes_per_1000_cycles"]))


def cost(table, assumptions):
    """Average cost per engine. The amounts are assumptions, not data."""
    missed = ~(table["lead"] >= WARNING_CYCLES)
    wasted = table["lead"].fillna(0).clip(lower=0)
    return round(float((missed * assumptions["missed_warning"] + ~missed * assumptions["planned_visit"]
                        + wasted * assumptions["wasted_cycle"] + table["alerts"] * assumptions["alert"]).mean()), 2)


V1_RULES = [
    (10, "CRITICAL", "CRITICAL"), (10, "SUSPICIOUS", "HIGH"), (20, "CRITICAL", "HIGH"),
    (20, "SUSPICIOUS", "MEDIUM"), (50, "CRITICAL", "MEDIUM"), (50, "SUSPICIOUS", "LOW"),
    (125, "CRITICAL", "LOW"), (125, "SUSPICIOUS", "LOW"),
]


def v1_priorities(rul, severity):
    return [next((p for limit, s, p in V1_RULES if r <= limit and sev == s), "NONE")
            for r, sev in zip(rul, severity)]


def fixed_interval_priorities(rows, service_cycle):
    """Maintenance at a fixed age per fleet, whatever the sensors say."""
    return ["HIGH" if c >= service_cycle[f] else "NONE" for f, c in zip(rows["fleet"], rows["cycle"])]
