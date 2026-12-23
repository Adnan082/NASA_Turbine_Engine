"""
Apply the interim policy to the saved v1 predictions and write the current
results file, with templated reports. Runs no model and makes no API call.

Usage:
    python scripts/rebuild_results_v1_1.py

Reads dashboard/live_results.json (never written). Writes dashboard/results_v1_1.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "agents"))

from agent4_decision import DecisionAgent, count_priorities, template_report  # noqa: E402
from results_store import RESULTS_FILE, V1_SNAPSHOT, write_results  # noqa: E402

# Predictions and their explanations carry over. v1's decisions and reports do not.
KEPT_FIELDS = ["severity", "predicted_RUL", "rul_lower", "rul_upper", "rul_ci",
               "top_sensors", "sensor_importance"]


def rebuild(snapshot):
    agent = DecisionAgent()
    results = {}
    for key, old in snapshot["results"].items():
        engine_id = int(old["engine_id"])
        record = {"engine_id": engine_id, **{f: old[f] for f in KEPT_FIELDS if f in old}}
        record.update(agent.decide(old["predicted_RUL"], old["severity"]))
        record["report"] = template_report(engine_id, record)
        record["report_source"] = "template"
        results[key] = record
    return {
        "status": "complete",
        "total": len(results),
        "source": "saved v1 predictions, re-decided by scripts/rebuild_results_v1_1.py",
        "results": results,
    }


def main():
    snapshot = json.loads(V1_SNAPSHOT.read_text(encoding="utf-8"))
    data = rebuild(snapshot)
    write_results(data)

    print(f"Before: {count_priorities(snapshot['results'].values())}")
    print(f"After:  {count_priorities(data['results'].values())}")
    disagree = sum("MODELS_DISAGREE" in r["reasons"] for r in data["results"].values())
    print(f"Flagged MODELS_DISAGREE: {disagree}")
    print(f"Wrote {RESULTS_FILE}")


if __name__ == "__main__":
    main()
