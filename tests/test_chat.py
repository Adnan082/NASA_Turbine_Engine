"""Chat sessions, engine matching, and the API, with a stand-in AI client."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import agent5_orchestrator
import api
import results_store
from agent4_decision import DecisionAgent
from agent5_orchestrator import OrchestratorAgent, named_engines
from chat_sessions import ChatSession, SessionStore

DECISIONS = [
    {"engine_id": float(i), "predicted_RUL": rul, "severity": "NORMAL", **DecisionAgent().decide(rul, "NORMAL")}
    for i, rul in [(5, 100.0), (10, 111.0), (593, 7.0)]
]


@pytest.fixture
def agent():
    agent = OrchestratorAgent()
    agent.requests = []

    def create(**request):
        agent.requests.append(request)
        return SimpleNamespace(content=[SimpleNamespace(text=f"reply {len(agent.requests)}")])

    agent.client = SimpleNamespace(messages=SimpleNamespace(create=create))
    return agent


@pytest.fixture
def client(agent, monkeypatch, tmp_path):
    monkeypatch.setattr(results_store, "RESULTS_FILE", tmp_path / "r.json")
    monkeypatch.setattr(api, "agent5", agent)
    monkeypatch.setattr(api, "sessions", SessionStore())
    results_store.write_results({"status": "complete", "total": 3,
                                 "results": {str(int(d["engine_id"])): d for d in DECISIONS}})
    return TestClient(api.app)


# ── Engine matching ────────────────────────────────────────────
@pytest.mark.parametrize("message, expected", [
    ("Is engine 593 likely to fail within 10 cycles?", [593]),
    ("What about #593?", [593]),
    ("Engine #593.", [593]),
    ("engine number 5", [5]),
    ("compare engine 5 and engine 10", [5, 10]),
    ("compare engines 5, 10 and 593", [5, 10, 593]),
    ("engine 5, then engine 5 again", [5]),
    ("Which engines fail within 10 cycles?", []),
    ("Is the engine 10 cycles from failure?", []),
    ("Show the top 5 with RUL under 20", []),
    ("engine 10.5", []),
    ("593", []),
])
def test_named_engines(message, expected):
    assert named_engines(message) == expected


def test_question_about_593_uses_593(agent):
    agent.chat("Is engine 593 likely to fail within 10 cycles?", DECISIONS, ChatSession())
    sent = agent.requests[0]["messages"][-1]["content"]
    assert "Engine 593 full details" in sent and "Engine 10 full details" not in sent


def test_engine_id_field_selects_the_engine(agent):
    agent.chat("Will it last 10 cycles?", DECISIONS, ChatSession(), engine_id=593)
    assert "Engine 593 full details" in agent.requests[0]["messages"][-1]["content"]


def test_several_or_missing_engines_need_no_ai_call(agent):
    session = ChatSession()
    assert "Which one" in agent.chat("engine 5 or engine 10?", DECISIONS, session)
    assert "Which one" in agent.chat("engine 5?", DECISIONS, session, engine_id=10)
    assert "not in the current results" in agent.chat("engine 9999", DECISIONS, session)
    assert agent.requests == [] and session.history() == []


# ── Sessions ───────────────────────────────────────────────────
def test_sessions_do_not_share_or_clear_each_other(agent):
    a, b = ChatSession(), ChatSession()
    agent.chat("alpha secret", DECISIONS, a)
    agent.chat("bravo", DECISIONS, b)
    assert "alpha secret" not in str(agent.requests[1]["messages"])
    a.clear()
    assert a.history() == [] and len(b.history()) == 2


def test_history_is_limited_and_starts_with_a_question():
    session = ChatSession(max_messages=4)
    for i in range(10):
        session.add_exchange(f"q{i}", f"a{i}")
    assert [m["content"] for m in session.history()] == ["q8", "a8", "q9", "a9"]


def test_idle_session_is_forgotten():
    now = [0.0]
    session = ChatSession(idle_seconds=60, clock=lambda: now[0])
    session.add_exchange("q", "a")
    now[0] = 59
    assert len(session.history()) == 2
    now[0] = 59 + 61
    assert session.history() == []


def test_store_issues_ids_and_is_bounded():
    now = [0.0]
    store = SessionStore(max_sessions=2, idle_seconds=60, clock=lambda: now[0])
    chosen, _ = store.get_or_create("attacker-chosen")
    assert chosen != "attacker-chosen"
    second, _ = store.get_or_create()
    store.get_or_create(chosen)          # now the most recently used
    store.get_or_create()                # pushes out `second`
    assert store.get_or_create(chosen)[0] == chosen
    assert store.get_or_create(second)[0] != second
    now[0] = 61
    assert store.get_or_create(chosen)[0] != chosen


def test_failed_ai_call_leaves_no_history(agent):
    def fail(**_request):
        raise ConnectionError

    session = ChatSession()
    agent.client.messages.create = fail
    with pytest.raises(ConnectionError):
        agent.chat("hello", DECISIONS, session)
    assert session.history() == []


# ── API ────────────────────────────────────────────────────────
def test_api_keeps_sessions_apart(client, agent):
    a = client.post("/chat", json={"message": "alpha secret"}).json()
    b = client.post("/chat", json={"message": "bravo"}).json()
    assert a["session_id"] != b["session_id"]
    again = client.post("/chat", json={"message": "again", "session_id": a["session_id"]}).json()
    assert again["session_id"] == a["session_id"]
    assert "alpha secret" not in str(agent.requests[1]["messages"])
    assert "alpha secret" in str(agent.requests[2]["messages"])
    assert "bravo" not in str(agent.requests[2]["messages"])


def test_api_reports_an_ai_outage(client, agent):
    def fail(**_request):
        raise ConnectionError("secret detail")

    agent.client.messages.create = fail
    response = client.post("/chat", json={"message": "hello"})
    assert response.status_code == 503
    assert response.json()["detail"] == agent5_orchestrator.AI_UNAVAILABLE_MESSAGE


def test_api_handles_unknown_priority(client):
    unknown = {"engine_id": 1, "predicted_RUL": None, "severity": "UNKNOWN",
               **DecisionAgent().decide(None, "UNKNOWN", "INVALID", ["MISSING_SENSOR"])}
    results_store.write_results({"status": "complete", "total": 1, "results": {"1": unknown}})
    assert client.get("/fleet").json()["priority_counts"]["UNKNOWN"] == 1
    assert client.get("/urgent").json()["count"] == 1
    assert client.post("/chat", json={"message": "engine 1"}).status_code == 200


def test_api_without_results_says_so(client):
    results_store.RESULTS_FILE.unlink()
    for path in ("/fleet", "/urgent", "/engine/5"):
        response = client.get(path)
        assert (response.status_code, response.json()["detail"]) == (503, "No current results")


def test_cors_allows_only_configured_origins(client):
    def allowed(origin):
        return client.get("/fleet", headers={"Origin": origin}).headers.get("access-control-allow-origin")

    assert allowed(api.CORS_ORIGINS[0]) == api.CORS_ORIGINS[0]
    assert allowed("https://evil.example") is None
