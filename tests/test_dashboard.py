"""Runs every Streamlit page headlessly, with and without an UNKNOWN engine."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

import agent5_orchestrator
import results_store
from agent4_decision import DecisionAgent

APP = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")
PAGES = ["Live Stream", "Fleet Overview", "Engine Detail", "RUL Analysis", "AI Chat"]


def record(engine_id, rul, severity, **decide):
    return {"engine_id": engine_id, "predicted_RUL": rul, "severity": severity,
            **DecisionAgent().decide(rul, severity, **decide)}


@pytest.fixture
def results(monkeypatch, tmp_path):
    monkeypatch.setattr(results_store, "RESULTS_FILE", tmp_path / "r.json")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    records = [
        record(0, None, "UNKNOWN", data_quality="INVALID", reasons=["MISSING_SENSOR"]),
        {**record(1, 5.0, "NORMAL"), "rul_ci": 33.3, "rul_lower": 0.0, "rul_upper": 38.3},
        record(2, 30.0, "CRITICAL"), record(3, 120.0, "NORMAL"),
    ]
    results_store.write_results({"status": "complete", "total": 4, "results": {str(r["engine_id"]): r for r in records}})


def open_page(page):
    at = AppTest.from_file(APP, default_timeout=60).run()
    if page != PAGES[0]:
        at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_with_an_unknown_engine(results, page):
    open_page(page)


def test_unknown_engine_is_shown_as_needing_review(results):
    at = open_page("Fleet Overview")
    metrics = {m.label: m.value for m in at.metric}
    assert (metrics["NEEDS REVIEW"], metrics["HEALTHY"], metrics["TOTAL ENGINES"]) == ("1", "1", "4")
    assert at.dataframe[0].value["priority"].tolist() == ["UNKNOWN", "HIGH", "MEDIUM"]

    at = open_page("Engine Detail")
    assert "Needs review: MISSING_SENSOR" in at.warning[0].value
    assert "not known to be healthy" in at.info[0].value


def test_missing_file_says_no_current_results(results):
    # Live Stream is left out: with no file it keeps polling and never finishes.
    pages = [open_page(page) for page in PAGES[1:]]
    results_store.RESULTS_FILE.unlink()
    for at in pages:
        assert "No current results" in at.run().warning[0].value


def test_two_visitors_do_not_share_or_clear_chats(results, monkeypatch):
    monkeypatch.setattr(agent5_orchestrator.OrchestratorAgent, "_ask",
                        lambda self, messages, max_tokens: f"saw {len(messages)} messages")
    a, b = open_page("AI Chat"), open_page("AI Chat")
    a.chat_input[0].set_value("alpha").run()
    b.chat_input[0].set_value("bravo").run()
    assert b.session_state.messages[-1]["content"] == "saw 1 messages"
    a.button[0].click().run()
    assert a.session_state.messages == []
    b.chat_input[0].set_value("again").run()
    assert b.session_state.messages[-1]["content"] == "saw 3 messages"
    assert "alpha" not in str(b.session_state.messages)
