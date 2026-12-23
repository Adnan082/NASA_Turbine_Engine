"""
Decision policy 1.1.0, the interim policy in docs/V3_SPEC.md section 7.2.

The table is fixed. Do not adjust it after seeing any counts.
"""
import math
import numbers
import sys
from pathlib import Path

POLICY_VERSION = "1.1.0"
BUNDLE_ID = "v1"  # the model files these decisions are based on
MAX_RUL = 125
URGENT_RUL = 20

# Most urgent first. UNKNOWN sits directly below CRITICAL and is never healthy.
PRIORITIES = ["CRITICAL", "UNKNOWN", "HIGH", "MEDIUM", "LOW", "NONE"]
URGENT_PRIORITIES = ["CRITICAL", "UNKNOWN", "HIGH"]

_24H = "Schedule inspection within 24 hours"
_48H = "Schedule inspection within 48 hours"

# (rule_id, RUL above, RUL up to, severity, decision, priority, action)
# The first band also includes 0.
RULES = [
    ("RUL_0_10_NORMAL",        0,   10,  "NORMAL",     "URGENT MAINTENANCE", "HIGH",     _24H),
    ("RUL_0_10_SUSPICIOUS",    0,   10,  "SUSPICIOUS", "URGENT MAINTENANCE", "HIGH",     _24H),
    ("RUL_0_10_CRITICAL",      0,   10,  "CRITICAL",   "GROUND ENGINE",      "CRITICAL", "Remove from service immediately"),
    ("RUL_10_20_NORMAL",       10,  20,  "NORMAL",     "URGENT MAINTENANCE", "HIGH",     _48H),
    ("RUL_10_20_SUSPICIOUS",   10,  20,  "SUSPICIOUS", "URGENT MAINTENANCE", "HIGH",     _48H),
    ("RUL_10_20_CRITICAL",     10,  20,  "CRITICAL",   "URGENT MAINTENANCE", "HIGH",     _48H),
    ("RUL_20_50_NORMAL",       20,  50,  "NORMAL",     "MONITOR",            "LOW",      "Increase monitoring frequency"),
    ("RUL_20_50_SUSPICIOUS",   20,  50,  "SUSPICIOUS", "MONITOR",            "LOW",      "Increase monitoring frequency"),
    ("RUL_20_50_CRITICAL",     20,  50,  "CRITICAL",   "PLAN MAINTENANCE",   "MEDIUM",   "Schedule maintenance within 2 weeks"),
    ("RUL_50_100_NORMAL",      50,  100, "NORMAL",     "HEALTHY",            "NONE",     "No action required"),
    ("RUL_50_100_SUSPICIOUS",  50,  100, "SUSPICIOUS", "MONITOR",            "LOW",      "Check again in 20 cycles"),
    ("RUL_50_100_CRITICAL",    50,  100, "CRITICAL",   "MONITOR",            "LOW",      "Watch closely next 10 cycles"),
    ("RUL_100_125_NORMAL",     100, 125, "NORMAL",     "HEALTHY",            "NONE",     "No action required"),
    ("RUL_100_125_SUSPICIOUS", 100, 125, "SUSPICIOUS", "MONITOR",            "LOW",      "Routine monitoring"),
    ("RUL_100_125_CRITICAL",   100, 125, "CRITICAL",   "INVESTIGATE",        "LOW",      "Inspect sensor readings"),
]
UNUSABLE_INPUT_RULE = "UNUSABLE_INPUT"
SEVERITIES = {rule[3] for rule in RULES}


def is_valid_rul(rul):
    return (isinstance(rul, numbers.Real) and not isinstance(rul, bool)
            and math.isfinite(rul) and 0 <= rul <= MAX_RUL)


def count_priorities(records):
    """Count every priority. Anything unrecognised counts as UNKNOWN."""
    counts = {p: 0 for p in PRIORITIES}
    for r in records:
        p = r.get("priority")
        counts[p if p in counts else "UNKNOWN"] += 1
    return counts


def urgent_records(records):
    """Records needing attention now: most urgent priority first, then lowest RUL."""
    def key(r):
        rul = r.get("predicted_RUL")
        return PRIORITIES.index(r["priority"]), rul if is_valid_rul(rul) else -1

    return sorted((r for r in records if r.get("priority") in URGENT_PRIORITIES), key=key)


def format_rul(rul):
    return f"{rul:.1f} cycles" if is_valid_rul(rul) else "not available"


def template_report(engine_id, decision):
    """A report that needs no AI provider."""
    text = (f"Engine {engine_id} — {decision['decision']}. Predicted RUL: "
            f"{format_rul(decision['predicted_RUL'])}. Action: {decision['action']}.")
    if decision["review_status"] == "NEEDS_REVIEW":
        text += f" Needs review: {', '.join(decision['reasons'])}."
    return text


class DecisionAgent:
    def decide(self, rul, severity, data_quality="OK", reasons=()):
        """Map one engine's evidence to a decision. Unusable evidence gives UNKNOWN."""
        reasons = list(reasons)
        usable = data_quality in ("OK", "SUSPECT")
        if usable and not is_valid_rul(rul):
            reasons.append("INVALID_RUL")
        if usable and severity not in SEVERITIES:
            reasons.append("UNKNOWN_ANOMALY_STATUS")

        if usable and is_valid_rul(rul) and severity in SEVERITIES:
            rule_id, _, _, _, decision, priority, action = next(
                r for r in RULES if rul <= r[2] and severity == r[3])
            if severity == "NORMAL" and rul <= URGENT_RUL:
                reasons.append("MODELS_DISAGREE")
            needs_review = bool(reasons) or data_quality == "SUSPECT"
        else:
            rule_id, decision, priority = UNUSABLE_INPUT_RULE, "NEEDS REVIEW", "UNKNOWN"
            action = "Check the input data. Engine condition cannot be determined"
            data_quality = "STALE" if data_quality == "STALE" else "INVALID"
            needs_review = True

        return {
            "decision": decision,
            "priority": priority,
            "action": action,
            "data_quality": data_quality,
            "review_status": "NEEDS_REVIEW" if needs_review else "NOT_NEEDED",
            "reasons": reasons,
            "rule_id": rule_id,
            "policy_version": POLICY_VERSION,
            "bundle_id": BUNDLE_ID,
        }

    def predict(self, agent1_results, agent2_results):
        return [
            {
                "engine_index": r1["engine_index"],
                "predicted_RUL": r2["predicted_RUL"],
                "severity": r1["status"],
                "reconstruction_error": r1["reconstruction_error"],
                **self.decide(r2["predicted_RUL"], r1["status"]),
            }
            for r1, r2 in zip(agent1_results, agent2_results)
        ]


if __name__ == "__main__":
    import numpy as np

    sys.path.append(str(Path(__file__).parent))
    from agent1_anomaly import AnomalyAgent
    from agent2_rul import RULAgent

    MODEL_DIR       = Path(__file__).parent.parent / "models"
    MODEL_READY_DIR = Path(__file__).parent.parent / "DATA" / "model_ready"

    X_test    = np.load(MODEL_READY_DIR / "X_test.npy").astype("float32")
    cond_test = np.load(MODEL_READY_DIR / "cond_test.npy")

    agent1_results = AnomalyAgent(model_path=MODEL_DIR / "agent1_autoencoder.pt").predict(X_test, cond_test)
    agent2_results = RULAgent(model_path=MODEL_DIR / "agent2_rul_predictor.pt").predict(X_test)
    decisions      = DecisionAgent().predict(agent1_results, agent2_results)

    print(f"Total engines:  {len(decisions)}")
    print("\nPriority Summary:")
    for priority, count in count_priorities(decisions).items():
        print(f"  {priority:10} : {count}")

    print("\nTop urgent engines:")
    for d in urgent_records(decisions)[:5]:
        print(f"  Engine {d['engine_index']:3} | RUL: {format_rul(d['predicted_RUL'])} | "
              f"Severity: {d['severity']:10} | Decision: {d['decision']:25} | Action: {d['action']}")
