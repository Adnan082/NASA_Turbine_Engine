import asyncio
import logging
import sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from langchain_core.tools import Tool

sys.path.append(str(Path(__file__).parent.parent / "agents"))
sys.path.append(str(Path(__file__).parent.parent / "event_bus"))

from agent1_anomaly import AnomalyAgent
from agent2_rul import RULAgent
from agent4_decision import DecisionAgent, is_valid_rul, template_report
from agent5_orchestrator import OrchestratorAgent
from input_checks import check_window
from bus import bus
from events import AnomalyEvent, RULEvent

logger = logging.getLogger(__name__)

# From the request to the answer, including time spent queuing for a thread.
REPORT_TIMEOUT_SECONDS = 60.0
_report_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="ai-report")
_pending_reports = set()

MODEL_DIR = Path(__file__).parent.parent / "models"


# ── Load agents once ───────────────────────────────────────────
agent1 = AnomalyAgent(model_path=MODEL_DIR / "agent1_autoencoder.pt")
agent2 = RULAgent(model_path=MODEL_DIR / "agent2_rul_predictor.pt")
agent4 = DecisionAgent()
agent5 = OrchestratorAgent()


# ── Tool Functions ─────────────────────────────────────────────
async def run_anomaly_detection(data: dict) -> dict:
    engine_id     = data["engine_id"]
    sensor_window = data["sensor_window"]
    condition     = data["condition"]

    X = sensor_window[np.newaxis, ...]  # (1, 50, 16)
    C = np.array([condition])

    result = agent1.predict(X, C)[0]

    event = AnomalyEvent(
        engine_id            = engine_id,
        severity             = result["status"],
        reconstruction_error = result["reconstruction_error"],
        threshold            = result["threshold"]
    )

    await bus.publish("anomaly_detected", {
        "engine_id"            : engine_id,
        "severity"             : event.severity,
        "reconstruction_error" : event.reconstruction_error,
        "threshold"            : event.threshold,
        "sensor_window"        : sensor_window,
        "condition"            : condition
    })

    return {"severity": event.severity, "error": event.reconstruction_error}


async def run_rul_prediction(data: dict) -> dict:
    engine_id     = data["engine_id"]
    sensor_window = data["sensor_window"]

    X = sensor_window[np.newaxis, ...]  # (1, 50, 16)

    result = agent2.predict(X)[0]

    event = RULEvent(
        engine_id     = engine_id,
        predicted_RUL = result["predicted_RUL"],
        confidence    = result["confidence"]
    )

    await bus.publish("rul_predicted", {
        "engine_id"    : engine_id,
        "predicted_RUL": event.predicted_RUL,
        "confidence"   : event.confidence,
        "severity"     : data.get("severity", "NORMAL")
    })

    return {"predicted_RUL": event.predicted_RUL}


def check_input(data: dict) -> list:
    """Reason codes for input the models must not see. Empty means usable."""
    return check_window(data["sensor_window"], data["condition"], agent1.thresholds)


async def run_decision(data: dict) -> dict:
    decision = agent4.decide(
        data["predicted_RUL"], data["severity"],
        data_quality=data.get("data_quality", "OK"), reasons=data.get("reasons", ())
    )

    await bus.publish("decision_made", {
        "engine_id"    : data["engine_id"],
        "severity"     : data["severity"],
        # a value that is not a number cannot be stored or shown
        "predicted_RUL": data["predicted_RUL"] if is_valid_rul(data["predicted_RUL"]) else None,
        **decision
    })

    return {"decision": decision["decision"], "priority": decision["priority"]}


async def run_report(data: dict) -> dict:
    """Save the result with a templated report, then ask for a written one in the
    background. The stream never waits for the AI provider or fails with it."""
    engine_id = data["engine_id"]
    record = {
        **data,
        "report"       : template_report(engine_id, data),
        "report_source": "template"
    }
    bus.store_result(engine_id, record)

    # only HIGH/CRITICAL engines, to save API cost
    if data["priority"] in ["CRITICAL", "HIGH"]:
        task = asyncio.create_task(_write_ai_report(engine_id, record))
        _pending_reports.add(task)
        task.add_done_callback(_pending_reports.discard)

    return {"report": record["report"]}


async def _write_ai_report(engine_id, record):
    try:
        text = await asyncio.wait_for(
            asyncio.get_running_loop().run_in_executor(
                _report_pool, agent5.generate_engine_report, dict(record)),
            REPORT_TIMEOUT_SECONDS
        )
    except Exception as e:
        logger.warning("AI report for engine %s failed (%s). Keeping the template.",
                       engine_id, type(e).__name__)
        return
    # updates this decision's own record, so a newer decision is never overwritten
    record["report"] = text
    record["report_source"] = "ai"


async def wait_for_reports():
    """Wait for outstanding reports. Each one is bounded by its timeout."""
    while _pending_reports:
        await asyncio.gather(*_pending_reports)


# ── LangChain Tools ────────────────────────────────────────────
anomaly_tool = Tool(
    name="AnomalyDetector",
    func=lambda x: x,
    coroutine=run_anomaly_detection,
    description="Detects anomalies in engine sensor data using LSTM Autoencoder"
)

rul_tool = Tool(
    name="RULPredictor",
    func=lambda x: x,
    coroutine=run_rul_prediction,
    description="Predicts Remaining Useful Life using CNN-BiLSTM"
)

decision_tool = Tool(
    name="DecisionEngine",
    func=lambda x: x,
    coroutine=run_decision,
    description="Makes maintenance decisions based on RUL and anomaly severity"
)

report_tool = Tool(
    name="ReportGenerator",
    func=lambda x: x,
    coroutine=run_report,
    description="Generates natural language maintenance report using Claude API"
)
