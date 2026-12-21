"""
TurbineAgent REST API
Run with: uvicorn api:app --reload

Endpoints:
    GET  /fleet          - all engine results + summary
    GET  /engine/{id}    - single engine details
    GET  /urgent         - CRITICAL, UNKNOWN (needs review) and HIGH engines
    POST /chat           - Claude AI chat; send back the session_id it returns
"""
import logging
import os
import sys
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")
sys.path.append(str(Path(__file__).parent / "agents"))

from agent4_decision import count_priorities, urgent_records
from agent5_orchestrator import AI_UNAVAILABLE_MESSAGE, OrchestratorAgent
from chat_sessions import SessionStore
from results_store import NO_RESULTS_MESSAGE, load_results

logger = logging.getLogger(__name__)

# Comma-separated list, for example "https://ops.example.com,http://localhost:3000"
CORS_ORIGINS = [
    o.strip() for o in os.getenv("TURBINE_CORS_ORIGINS", "http://localhost:8501").split(",") if o.strip()
]

app = FastAPI(
    title="TurbineAgent API",
    description="Health monitoring for simulated NASA C-MAPSS turbofan engines. "
                "Research demonstration, not for operational or flight use.",
    version="1.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)

agent5   = OrchestratorAgent()
sessions = SessionStore()


def current_results():
    data = load_results()
    if not data.get("results"):
        raise HTTPException(status_code=503, detail=NO_RESULTS_MESSAGE)
    return data


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None  # from an earlier response; the server issues it
    engine_id: int | None = None


# ── GET /fleet ─────────────────────────────────────────────────
@app.get("/fleet")
def get_fleet():
    data    = current_results()
    engines = list(data["results"].values())

    return {
        "status"         : data.get("status"),
        "total_engines"  : len(engines),
        "priority_counts": count_priorities(engines),
        "engines"        : engines
    }


# ── GET /engine/{id} ───────────────────────────────────────────
@app.get("/engine/{engine_id}")
def get_engine(engine_id: int):
    record = current_results()["results"].get(str(engine_id))
    if record is None:
        raise HTTPException(status_code=404, detail=f"Engine {engine_id} not found.")

    return record


# ── GET /urgent ────────────────────────────────────────────────
@app.get("/urgent")
def get_urgent():
    urgent = urgent_records(current_results()["results"].values())
    return {
        "count"  : len(urgent),
        "engines": urgent
    }


# ── POST /chat ─────────────────────────────────────────────────
@app.post("/chat")
def chat(request: ChatRequest):
    decisions = list(current_results()["results"].values())
    session_id, session = sessions.get_or_create(request.session_id)

    try:
        reply = agent5.chat(request.message, decisions, session, engine_id=request.engine_id)
    except Exception as e:
        logger.warning("Chat request failed (%s)", type(e).__name__)
        raise HTTPException(status_code=503, detail=AI_UNAVAILABLE_MESSAGE)

    return {"response": reply, "session_id": session_id}
