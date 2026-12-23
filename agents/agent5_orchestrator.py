import os
import re
import sys
from pathlib import Path
from dotenv import load_dotenv
import anthropic

load_dotenv(Path(__file__).parent.parent / ".env")

sys.path.append(str(Path(__file__).parent))

from agent4_decision import count_priorities, format_rul, urgent_records
from chat_sessions import ChatSession

AI_UNAVAILABLE_MESSAGE = "AI unavailable. Priorities are unaffected."
AI_TIMEOUT_SECONDS = 15.0

# "engine 593", "engine #593", "engine number 593", "#593", and lists after the
# plural, "engines 5 and 10". "engine 10 cycles from failure" is a duration.
_NUMBER = r"\d+(?!\d|\.\d)(?!\s*-?\s*(?:cycles?|flights?|hours?|days?|weeks?|percent|%))"
_ENGINE_LIST = re.compile(
    rf"\bengines\s+#?{_NUMBER}(?:(?:\s*(?:,|&|\band\b|\bor\b)\s*)+#?{_NUMBER})*", re.I)
_ENGINE = re.compile(rf"(?:\bengine\s*(?:id|number|no\.?)?\s*#?\s*|(?<!\w)#)({_NUMBER})", re.I)


def named_engines(message):
    """Engine IDs the message names explicitly, in order. Other numbers are ignored."""
    found = [int(n) for group in _ENGINE_LIST.findall(message) for n in re.findall(r"\d+", group)]
    found += [int(n) for n in _ENGINE.findall(message)]
    return list(dict.fromkeys(found))


def record_id(record):
    raw = record.get("engine_id", record.get("engine_index"))
    return None if raw is None else int(raw)


class OrchestratorAgent:
    """Explains decisions. Holds no conversation: each caller passes its own session."""

    def __init__(self):
        self.client = anthropic.Anthropic(
            api_key=os.getenv("ANTHROPIC_API_KEY"), timeout=AI_TIMEOUT_SECONDS, max_retries=1)
        self.model  = "claude-haiku-4-5-20251001"  # fast + cheap for inference

        self.system_prompt = """You are TurbineAgent, an expert AI assistant for aircraft turbofan engine health monitoring.
You analyze sensor data from NASA C-MAPSS turbofan engines and provide maintenance recommendations.

You have access to outputs from 3 specialized agents:
- Agent 1 (Anomaly Detector): Detects unusual sensor behavior using LSTM Autoencoder
- Agent 2 (RUL Predictor): Predicts Remaining Useful Life using CNN-BiLSTM (MAE: 12.2 cycles)
- Agent 4 (Decision Engine): Provides maintenance decisions based on RUL and anomaly severity

SHAP sensor importance data is available for each engine in the context under "top_sensors" and "sensor_importance".
When asked which sensors are causing degradation or failure, USE the SHAP data provided in the context.
Never say SHAP data is unavailable if it appears in the context — it will be listed as "Top contributing sensors (SHAP)".

Sensor names and their physical meaning:
- T24: Total temperature at LPC outlet
- T30: Total temperature at HPC outlet
- T50: Total temperature at LPT outlet (exhaust)
- P15: Total pressure at fan inlet
- P30: Total pressure at HPC outlet
- Nf: Physical fan speed
- Nc: Physical core speed
- Ps30: Static pressure at HPC outlet
- phi: Fuel flow to Ps30 ratio
- NRf: Corrected fan speed
- NRc: Corrected core speed
- BPR: Bypass ratio
- htBleed: Enthalpy bleed
- Nf_dmd: Demanded fan speed
- W31: HPT coolant bleed
- W32: LPT coolant bleed

Key facts:
- RUL is measured in flight cycles (1 cycle = 1 takeoff + cruise + landing)
- Severity levels: NORMAL, SUSPICIOUS, CRITICAL
- Priority levels: NONE, LOW, MEDIUM, HIGH, CRITICAL, and UNKNOWN when the input was unusable
- UNKNOWN means the engine needs review. Never describe it as healthy
- MODELS_DISAGREE means RUL is low although no anomaly was detected
- Priorities are set by fixed rules. Never tell anyone to treat one as lower
- All data is simulated. It is not for operational or flight use
- RUL cap is 125 cycles

Always be concise, professional, and focus on actionable insights."""

    def _ask(self, messages, max_tokens):
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=self.system_prompt,
            messages=messages
        )
        return response.content[0].text

    def generate_engine_report(self, decision):
        """Write one engine's report. Uses no history, so engines cannot mix."""
        reasons = ", ".join(decision.get("reasons", [])) or "none"
        prompt = (f"Engine {record_id(decision)}: RUL={format_rul(decision['predicted_RUL'])}, "
                  f"Severity={decision['severity']}, Decision={decision['decision']}, "
                  f"Priority={decision['priority']}, Action={decision['action']}, "
                  f"Review reasons={reasons}. Give a 2 sentence maintenance recommendation.")
        return self._ask([{"role": "user", "content": prompt}], max_tokens=300)

    def generate_fleet_report(self, decisions):
        priority_counts = count_priorities(decisions)

        urgent_str = "\n".join([
            f"  - Engine {record_id(d)}: RUL={format_rul(d['predicted_RUL'])}, "
            f"Severity={d['severity']}, Decision={d['decision']}"
            for d in urgent_records(decisions)[:5]
        ])

        prompt = f"""Generate a concise fleet health report based on the following data:

Fleet Summary:
- Total engines monitored: {len(decisions)}
- CRITICAL priority: {priority_counts['CRITICAL']} engines
- UNKNOWN, needs review: {priority_counts['UNKNOWN']} engines
- HIGH priority:     {priority_counts['HIGH']} engines
- MEDIUM priority:   {priority_counts['MEDIUM']} engines
- LOW priority:      {priority_counts['LOW']} engines
- HEALTHY:           {priority_counts['NONE']} engines

Top urgent engines:
{urgent_str}

Write a professional 3-paragraph report covering:
1. Overall fleet health status
2. Engines requiring immediate attention
3. Recommended actions for maintenance team"""

        return self._ask([{"role": "user", "content": prompt}], max_tokens=500)

    def chat(self, user_message, decisions, session, engine_id=None):
        """Answer in the caller's own session. Raises if the AI provider fails."""
        engine_ids = named_engines(user_message)
        if engine_id is not None and engine_id not in engine_ids:
            engine_ids.insert(0, engine_id)

        if len(engine_ids) > 1:
            names = ", ".join(str(e) for e in engine_ids)
            return (f"You named more than one engine ({names}). Which one do you mean? "
                    f'Please ask again naming one, for example "engine {engine_ids[0]}".')

        matched = None
        if engine_ids:
            matched = next((d for d in decisions if record_id(d) == engine_ids[0]), None)
            if matched is None:
                return f"Engine {engine_ids[0]} is not in the current results."

        question = f"{self._context(decisions, matched)}\n\nUser question: {user_message}"
        with session.lock:
            reply = self._ask(session.history() + [{"role": "user", "content": question}], max_tokens=300)
            session.add_exchange(question, reply)
        return reply

    def _context(self, decisions, matched):
        counts = count_priorities(decisions)
        context = f"""Current fleet data ({len(decisions)} engines monitored):
- CRITICAL: {counts['CRITICAL']}
- UNKNOWN (needs review): {counts['UNKNOWN']}
- HIGH:     {counts['HIGH']}
- MEDIUM:   {counts['MEDIUM']}
- LOW:      {counts['LOW']}
- HEALTHY:  {counts['NONE']}"""

        urgent = urgent_records(decisions)[:5]
        if urgent:
            context += "\n\nTop urgent engines:\n"
            for d in urgent:
                context += (f"  Engine {record_id(d)}: RUL={format_rul(d.get('predicted_RUL'))}, "
                            f"Severity={d.get('severity', 'N/A')}, Priority={d['priority']}, "
                            f"Action={d.get('action', 'N/A')}\n")

        if matched:
            context += f"""
Engine {record_id(matched)} full details:
- Predicted RUL: {format_rul(matched.get('predicted_RUL'))}
- Anomaly severity: {matched.get('severity', 'N/A')}
- Decision: {matched.get('decision', 'N/A')}
- Priority: {matched.get('priority', 'N/A')}
- Action: {matched.get('action', 'N/A')}
- Data quality: {matched.get('data_quality', 'N/A')}
- Review reasons: {', '.join(matched.get('reasons') or []) or 'none'}"""

            top_sensors = matched.get("top_sensors")
            if top_sensors:
                context += "\n- Top contributing sensors (SHAP):\n"
                for s in top_sensors:
                    context += f"    {s['sensor']}: importance={s['importance']}\n"

            sensor_imp = matched.get("sensor_importance")
            if sensor_imp:
                context += "- All sensor importances (SHAP):\n"
                ranked = sorted(sensor_imp.items(), key=lambda x: x[1], reverse=True)
                for name, score in ranked:
                    context += f"    {name}: {score}\n"

        return context


if __name__ == "__main__":
    import numpy as np

    from agent1_anomaly import AnomalyAgent
    from agent2_rul import RULAgent
    from agent4_decision import DecisionAgent

    MODEL_DIR       = Path(__file__).parent.parent / "models"
    MODEL_READY_DIR = Path(__file__).parent.parent / "DATA" / "model_ready"

    print("Loading data and models...")
    X_test    = np.load(MODEL_READY_DIR / "X_test.npy").astype("float32")
    cond_test = np.load(MODEL_READY_DIR / "cond_test.npy")

    # run all agents
    agent1    = AnomalyAgent(model_path=MODEL_DIR / "agent1_autoencoder.pt")
    agent2    = RULAgent(model_path=MODEL_DIR / "agent2_rul_predictor.pt")
    agent4    = DecisionAgent()

    a1_results = agent1.predict(X_test, cond_test)
    a2_results = agent2.predict(X_test)
    decisions  = agent4.predict(a1_results, a2_results)

    # initialize orchestrator
    agent5 = OrchestratorAgent()
    session = ChatSession()

    # generate fleet report
    print("\n" + "="*60)
    print("FLEET HEALTH REPORT")
    print("="*60)
    report = agent5.generate_fleet_report(decisions)
    print(report)

    # chat interface
    print("\n" + "="*60)
    print("TurbineAgent Chat Interface")
    print("Type 'quit' to exit, 'reset' to clear history")
    print("="*60 + "\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "quit":
            print("Goodbye!")
            break
        elif user_input.lower() == "reset":
            session.clear()
            print("Conversation reset.\n")
            continue
        elif not user_input:
            continue

        response = agent5.chat(user_input, decisions, session)
        print(f"\nTurbineAgent: {response}\n")
