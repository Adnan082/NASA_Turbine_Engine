import asyncio
import json
import numpy as np
import sys
import mlflow
from pathlib import Path

sys.path.append(str(Path(__file__).parent / "event_bus"))
sys.path.append(str(Path(__file__).parent / "pipeline"))
sys.path.append(str(Path(__file__).parent / "agents"))

from bus import bus  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from agent4_decision import count_priorities, format_rul, urgent_records  # noqa: E402
from results_store import RESULTS_FILE, write_results  # noqa: E402
from tools import wait_for_reports  # noqa: E402


def save_results(status):
    serializable = {
        str(engine_id): {k: v for k, v in record.items() if k != "sensor_window"}
        for engine_id, record in bus.get_all_results().items()
    }
    write_results({
        "status" : status,
        "total"  : len(serializable),
        "results": serializable
    })


async def simulate_stream(X_test: np.ndarray, cond_test: np.ndarray, delay: float = 0.1):
    print(f"\nStarting TurbineAgent pipeline...")
    print(f"Simulating {len(X_test)} engines at {delay}s interval\n")
    print("=" * 75)

    # reset results file
    write_results({"status": "running", "total": 0, "results": {}})

    for engine_id in range(len(X_test)):
        await bus.publish("new_data", {
            "engine_id"    : engine_id,
            "sensor_window": X_test[engine_id],
            "condition"    : float(cond_test[engine_id])
        })
        await asyncio.sleep(delay)

        # write results after every engine
        save_results("running")

    # AI reports arrive in the background; every result is already saved
    await wait_for_reports()
    save_results("complete")

    print(f"\nResults saved to {RESULTS_FILE}")


async def main():
    MODEL_READY_DIR = Path(__file__).parent / "DATA" / "model_ready"

    if not (MODEL_READY_DIR / "X_test.npy").exists():
        raise FileNotFoundError(
            f"{MODEL_READY_DIR} is missing or empty. "
            "Run `python scripts/prepare_data.py` first."
        )

    # load test data
    print("Loading test data...")
    X_test    = np.load(MODEL_READY_DIR / "X_test.npy").astype("float32")
    cond_test = np.load(MODEL_READY_DIR / "cond_test.npy")
    print(f"Loaded {len(X_test)} engines\n")

    # initialize orchestrator — subscribes all agents to event bus
    orchestrator = Orchestrator()

    # simulate streaming data
    await simulate_stream(X_test, cond_test, delay=0.05)

    # print final summary
    results = bus.get_all_results()
    print("\n" + "=" * 75)
    print("PIPELINE COMPLETE — FINAL SUMMARY")
    print("=" * 75)

    priority_counts = count_priorities(results.values())

    print(f"\nTotal engines processed: {len(results)}")
    for priority, count in priority_counts.items():
        print(f"  {priority:10} : {count}")

    # show urgent engines
    urgent = urgent_records(results.values())

    print(f"\nUrgent engines ({len(urgent)}):")
    for r in urgent[:10]:
        print(f"  Engine {r['engine_id']:3} | RUL: {format_rul(r['predicted_RUL'])} | "
              f"Severity: {r['severity']:10} | Decision: {r['decision']}")

    # ── MLflow tracking ───────────────────────────────────────
    mlflow.set_experiment("TurbineAgent Fleet Monitor")
    with mlflow.start_run():
        ruls = [r["predicted_RUL"] for r in results.values() if r["predicted_RUL"] is not None]
        mlflow.log_metric("total_engines",    len(results))
        mlflow.log_metric("critical_engines", priority_counts["CRITICAL"])
        mlflow.log_metric("high_engines",     priority_counts["HIGH"])
        mlflow.log_metric("healthy_engines",  priority_counts["NONE"])
        if ruls:
            mlflow.log_metric("avg_predicted_RUL", round(float(np.mean(ruls)), 2))
            mlflow.log_metric("min_predicted_RUL", round(float(np.min(ruls)), 2))
        # from the evaluation script's own output, never typed in
        evaluated = json.loads((Path(__file__).parent / "reports" / "v1" / "metrics.json").read_text())["pooled"]
        mlflow.log_metric("agent2_mae",  evaluated["mae"])
        mlflow.log_metric("agent2_rmse", evaluated["rmse"])
        mlflow.log_param("model", "CNN-BiLSTM")
        mlflow.log_param("dataset", "NASA C-MAPSS FD001-FD004")
        mlflow.log_param("rul_cap", 125)
        print("\nMLflow run logged.")

    # ── Post-processing: SHAP + MAPIE ─────────────────────────
    sys.path.append(str(Path(__file__).parent))
    from agents.mapie import main as run_mapie
    from agents.compute_shap import main as run_shap

    print("\n" + "=" * 75)
    print("Running MAPIE confidence intervals...")
    run_mapie()

    print("\n" + "=" * 75)
    print("Running SHAP sensor importance (this takes a few minutes)...")
    run_shap()


if __name__ == "__main__":
    asyncio.run(main())
