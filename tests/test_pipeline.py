"""Input checks and AI outages, run through the real event pipeline with a stand-in client."""
import asyncio
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import main as app_main
import results_store
import tools
from agent1_anomaly import AnomalyAgent
from bus import bus
from orchestrator import Orchestrator


class StandInClient:
    """Replaces the Anthropic client. `reply` is called with the request."""

    def __init__(self, reply):
        self.requests = []

        def create(**request):
            self.requests.append(request)
            return SimpleNamespace(content=[SimpleNamespace(text=reply(request))])

        self.messages = SimpleNamespace(create=create)


def outage(_request):
    raise ConnectionError("provider down")


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    """The real pipeline with fixed model outputs, a private results file and no network."""
    monkeypatch.setattr(results_store, "RESULTS_FILE", tmp_path / "results.json")
    monkeypatch.setattr(bus, "_subscribers", type(bus._subscribers)(list))
    monkeypatch.setattr(bus, "_results", {})
    calls = []

    def set_up(reply, rul=5.0, status="CRITICAL"):
        client = StandInClient(reply)
        monkeypatch.setattr(tools.agent5, "client", client)
        monkeypatch.setattr(tools.agent1, "predict", lambda X, C: calls.append("agent1") or [
            {"status": status, "reconstruction_error": 1.0, "threshold": 0.1}])
        monkeypatch.setattr(tools.agent2, "predict", lambda X: calls.append("agent2") or [
            {"predicted_RUL": rul, "confidence": 12.2}])
        Orchestrator()
        return client

    return SimpleNamespace(set_up=set_up, model_calls=calls,
                           saved=lambda: json.loads((tmp_path / "results.json").read_text(encoding="utf-8")))


def windows(n):
    return np.full((n, 50, 16), 0.5, dtype="float32")


def run_stream(X, conditions):
    asyncio.run(app_main.simulate_stream(X, np.asarray(conditions, dtype=float), delay=0))


def test_ai_outage_loses_no_result(pipeline):
    client = pipeline.set_up(outage)
    run_stream(windows(2), [0, 0])

    saved = pipeline.saved()
    assert len(client.requests) == 2
    assert saved["status"] == "complete" and len(saved["results"]) == 2
    for record in saved["results"].values():
        assert record["priority"] == "CRITICAL"
        assert record["report_source"] == "template" and "GROUND ENGINE" in record["report"]


def test_hung_provider_does_not_block_the_stream(pipeline, monkeypatch):
    release = threading.Event()
    pipeline.set_up(lambda _r: release.wait(10) and "late")
    monkeypatch.setattr(tools, "REPORT_TIMEOUT_SECONDS", 0.3)

    async def scenario():
        started = time.monotonic()
        for engine_id in range(3):
            await bus.publish("new_data", {"engine_id": engine_id, "sensor_window": windows(1)[0], "condition": 0.0})
        published = time.monotonic() - started
        assert len(bus.get_all_results()) == 3  # saved before any report arrives
        await tools.wait_for_reports()
        release.set()
        return published

    assert asyncio.run(scenario()) < 0.3
    assert all(r["report_source"] == "template" for r in bus.get_all_results().values())


def test_ai_reports_do_not_share_history(pipeline):
    client = pipeline.set_up(lambda r: "report for " + r["messages"][0]["content"].split(":")[0])
    run_stream(windows(2), [0, 0])

    assert all(len(r["messages"]) == 1 for r in client.requests)
    for engine_id, record in pipeline.saved()["results"].items():
        assert record["report_source"] == "ai"
        assert record["report"] == f"report for Engine {engine_id}"


def test_healthy_engine_makes_no_ai_call(pipeline):
    client = pipeline.set_up(outage, rul=120.0, status="NORMAL")
    run_stream(windows(1), [0])
    assert client.requests == []
    assert pipeline.saved()["results"]["0"]["priority"] == "NONE"


@pytest.mark.parametrize("bad, condition, reason", [
    (np.nan, 0, "MISSING_SENSOR"), (np.inf, 0, "MISSING_SENSOR"),
    (0.5, 99, "UNKNOWN_REGIME"), (0.5, np.nan, "UNKNOWN_REGIME"),
])
def test_unusable_input_skips_models_and_is_saved_as_unknown(pipeline, bad, condition, reason):
    pipeline.set_up(outage, rul=120.0, status="NORMAL")
    X = windows(1)
    X[0, -1, 2] = bad
    run_stream(X, [condition])

    record = pipeline.saved()["results"]["0"]
    assert pipeline.model_calls == []
    assert (record["priority"], record["data_quality"], record["review_status"]) == (
        "UNKNOWN", "INVALID", "NEEDS_REVIEW")
    assert record["reasons"] == [reason]
    assert record["predicted_RUL"] is None


def test_model_that_returns_nan_is_not_healthy(pipeline):
    pipeline.set_up(outage, rul=float("nan"), status="NORMAL")
    run_stream(windows(1), [0])
    record = pipeline.saved()["results"]["0"]
    assert record["priority"] == "UNKNOWN" and record["predicted_RUL"] is None


def test_anomaly_agent_never_guesses_a_threshold():
    agent = AnomalyAgent(app_main.Path(app_main.__file__).parent / "models" / "agent1_autoencoder.pt")
    known, unknown = agent.predict(windows(2), [0.0, 99.0])
    assert known["status"] in ("NORMAL", "SUSPICIOUS", "CRITICAL")
    assert unknown["status"] == "UNKNOWN" and unknown["threshold"] is None
    assert agent.predict(np.full((1, 50, 16), np.nan), [0.0])[0]["status"] == "UNKNOWN"
