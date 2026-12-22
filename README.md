# TurbineAgent — NASA C-MAPSS Fleet Health Monitor

> **Corrections, 22 December 2026.** An external review found that some v3 claims went further than the
> evidence. The v3 and v3.1 sections below are corrected: the holdout comparison now uses the same rule for
> every model, every rate has a 95% interval, and the detector results are labelled noise-free. The earlier
> wording is in the git history. Details: [docs/V3_SPEC_AMENDMENT_2.md](docs/V3_SPEC_AMENDMENT_2.md).

> **Serving boundary:** the default application uses the v1 agents and serves precomputed results through FastAPI. The v2 metrics below describe separate evaluation experiments; v3 is a frozen, separately evaluated model. Neither v2 nor v3 is in the default serving path yet. This is a portfolio system, not evidence of production deployment.


> A multi-agent AI system for predictive maintenance of aircraft turbofan engines.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange?style=flat-square&logo=pytorch)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-red?style=flat-square&logo=streamlit)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111%2B-009688?style=flat-square&logo=fastapi)
![Anthropic](https://img.shields.io/badge/Claude-Haiku-blueviolet?style=flat-square)
![MLflow](https://img.shields.io/badge/MLflow-2.12%2B-blue?style=flat-square)
![Docker](https://img.shields.io/badge/Docker-29%2B-2496ED?style=flat-square&logo=docker)
![pytest](https://img.shields.io/badge/pytest-9.0%2B-green?style=flat-square&logo=pytest)

---

## Screenshots

| Fleet Overview | Engine Detail |
|---|---|
| ![Fleet](screenshots/Fleet_overview.png) | ![Engine](screenshots/Individual_Engine_diagnostics.png) |

| RUL Analysis | AI Chat |
|---|---|
| ![RUL](screenshots/RUL_Prediction.png) | ![Chat](screenshots/AI_Chat.png) |

---

## Overview

> **Simulated data.** Every engine here comes from NASA's C-MAPSS simulator. This is a research and
> demonstration project, not for operational or flight use.

TurbineAgent monitors a fleet of **707 turbofan engines** in real time across the 4 NASA C-MAPSS sub-datasets (FD001–FD004, spanning 6 operating conditions and 2 fault modes between them). Four specialised AI agents run in a streaming asyncio pipeline — detecting anomalies, predicting failure timelines, explaining sensor degradation with SHAP, and generating natural language maintenance reports via Claude Haiku. Results are visualised on a live Streamlit dashboard and exposed via a FastAPI REST API.

### Key Results

| Metric | Value |
|---|---|
| RUL prediction MAE | **12.2 cycles** (CNN-BiLSTM) |
| RUL prediction RMSE | **17.6 cycles** |
| Conformal prediction interval | **± 33.3 cycles** (90% target, 92.9% observed — see [Known limitations](#known-limitations)) |
| Near-failure capture rate | **39.6%** |
| Engines flagged anomalous | **26.9%** (190 / 707) |
| Fleet classified CRITICAL / HIGH | **10 / 93 engines** (interim policy 1.1.0; v1's rules gave 10 / 19) |

The numbers above are v1 (the deployed dashboard model). v3 is more accurate and is frozen but not yet
served: see [v3: frozen model and one-time holdout result](#v3-frozen-model-and-one-time-holdout-result). A corrected v2 calibration and retrain does
better on point-prediction accuracy and interval width — see
[v2: calibration on held-out training engines](#v2-calibration-on-held-out-training-engines).

### Decision policy 1.1.0

v1 called an engine healthy whenever the anomaly detector was quiet, however low its predicted RUL. The
interim policy fixes that, using the same v1 predictions:

- A predicted RUL of 20 cycles or less is always at least HIGH.
- Missing or invalid input gives `UNKNOWN`, shown as "needs review" and never as healthy. The models are
  skipped.
- 56 of the 707 engines have a low RUL but no anomaly. They are flagged `MODELS_DISAGREE` for review.

`scripts/replay_interim_policy.py` checks this on 567 training engines and writes
`reports/v3/phase1_interim_policy.json`. v1 was trained on those engines, so the figures check the code,
not real-world performance. The plan for v3 is in [docs/V3_SPEC.md](docs/V3_SPEC.md).

---

## Architecture

```
Raw Sensor Stream  (707 engines × 50 cycles × 16 sensors)
         │
         ▼
   asyncio Event Bus  (pub/sub)
         │
    ┌────┴────┐
    │         │  ← parallel asyncio.gather
    ▼         ▼
 Agent 1   Agent 2
 LSTM      CNN-BiLSTM
 Auto-     RUL Predictor
 encoder   + SHAP Explainer
    │         │
    └────┬────┘
         ▼
      Agent 4
  Rule-based Decision Engine
  5 priorities + UNKNOWN
         │
         ▼
      Agent 5
   Claude Haiku LLM
   Fleet Orchestrator + Chat
         │
    ┌────┴────┐
    ▼         ▼
Streamlit  FastAPI
Dashboard  REST API
(5 pages)  (/fleet /engine /urgent /chat)
         │
         ▼
      MLflow
 Experiment Tracker
```

![Architecture](docs/architecture.png)

---

## Feature Comparison

A lot of published C-MAPSS work reports results on FD001 only (1 operating condition, 1 fault mode) rather than
all four sub-datasets. This project evaluates on all 707 test engines across FD001–FD004. We haven't
independently reproduced the published baselines below, so this table compares *scope*, not accuracy —
see [Reproduce](#reproduce) and `reports/v1/metrics.json` for our own MAE/RMSE/NASA-score numbers instead
of a cross-paper comparison, which is easy to get wrong by comparing mismatched metrics (e.g. MAE vs RMSE).

| Feature | Typical FD001-only baseline | TurbineAgent |
|---|---|---|
| Datasets tested | FD001 only | FD001 + FD002 + FD003 + FD004 |
| Operating conditions | 1 | 1 (FD001/FD003) or 6, KMeans-clustered (FD002/FD004) |
| Fault modes | 1 | 1 (FD001/FD002) or 2 (FD003/FD004) |
| Explainability | None | SHAP GradientExplainer per engine |
| Uncertainty | None | Conformal prediction (±33 cycles, ~93% empirical coverage — see [Known limitations](#known-limitations)) |
| Deployment | Script | FastAPI + Docker + Streamlit |
| LLM integration | None | Claude Haiku — reports + interactive chat |
| Experiment tracking | None | MLflow |
| Testing | None | pytest unit tests + CI |

---

## Agents

| Agent | Model | Task | Result |
|---|---|---|---|
| **Agent 1** | LSTM Autoencoder | Anomaly detection via reconstruction error | Per-condition adaptive thresholds |
| **Agent 2** | CNN-BiLSTM | RUL prediction + SHAP sensor importance | MAE 12.2 · RMSE 17.6 cycles |
| **Agent 4** | Rule-based engine | Maintenance priority, policy 1.1.0 | CRITICAL / HIGH / MEDIUM / LOW / NONE, or UNKNOWN for unusable input |
| **Agent 5** | Claude Haiku | Natural language reports + interactive chat | Anthropic API |

---

## Tech Stack

| Layer | Technology |
|---|---|
| Deep Learning | PyTorch — LSTM, CNN, BiLSTM |
| Hyperparameter Tuning | Optuna (15 trials per model) |
| Explainability | SHAP GradientExplainer |
| Uncertainty | Split Conformal Prediction (custom, no library) |
| Agent Orchestration | asyncio event bus + LangChain Core tools |
| LLM | Anthropic Claude Haiku |
| Dashboard | Streamlit + Plotly (5 pages) |
| REST API | FastAPI + Uvicorn |
| Experiment Tracking | MLflow |
| Testing | pytest |
| Containerisation | Docker + Docker Compose |
| Dataset | NASA C-MAPSS FD001–FD004 |

---

## Project Structure

```
NASA_TURBOJET/
├── agents/
│   ├── agent1_anomaly.py        # LSTM Autoencoder — anomaly detection
│   ├── agent2_rul.py            # CNN-BiLSTM — RUL prediction
│   ├── agent4_decision.py       # Decision policy 1.1.0 (rules as data)
│   ├── agent5_orchestrator.py   # Claude Haiku LLM orchestrator + chat
│   ├── chat_sessions.py         # Per-visitor chat history, bounded
│   ├── input_checks.py          # Rejects missing data and unknown regimes
│   ├── results_store.py         # Where current results are read and written
│   ├── compute_shap.py          # Post-processing: SHAP sensor importance
│   └── mapie.py                 # Post-processing: conformal prediction intervals
├── pipeline/
│   ├── orchestrator.py          # Event handler — coordinates all agents
│   └── tools.py                 # LangChain tool wrappers
├── event_bus/
│   ├── bus.py                   # asyncio publish/subscribe event bus
│   └── events.py                # Event dataclasses
├── dashboard/
│   ├── app.py                   # Streamlit dashboard (5 pages)
│   ├── results_v1_1.json        # Current results: written by main.py, read by the API and dashboard
│   └── live_results.json        # Frozen v1 snapshot, never written or served
├── models/
│   ├── agent1_autoencoder.pt    # Trained LSTM Autoencoder (220 KB)
│   └── agent2_rul_predictor.pt  # Trained CNN-BiLSTM (2.4 MB)
├── notebooks/
│   ├── EDA_Turbojet.ipynb
│   ├── Pre-processing.ipynb
│   ├── agent_1_anomaly_detection.ipynb
│   └── Agent_2_RUL_prediction.ipynb
├── tests/
│   ├── test_agents.py           # 4 of the 12 original tests
│   ├── test_data.py             # the other 8: data checks and v1 metric regression
│   ├── test_policy.py           # Decision table and safety properties
│   ├── test_pipeline.py         # Input checks and AI outages
│   ├── test_chat.py             # Chat sessions, engine matching, API
│   ├── test_dashboard.py        # Every dashboard page, run headlessly
│   ├── test_results.py          # Results file and rebuild script
│   └── test_protected_files.py  # v1 and v2 files are unchanged
├── docs/
│   ├── V3_SPEC.md               # v3 engineering specification
│   ├── architecture.draw.io
│   └── architecture.png
├── screenshots/
├── DATA/                        # pre_processed_data/ is committed; raw/, processed/ and model_ready/ are not
├── main.py                      # Entry point — runs full pipeline
├── api.py                       # FastAPI REST API
├── Dockerfile
├── docker-compose.yml
├── render.yaml                  # One-click Render.com deployment
└── requirements.txt
```

---

## Dataset

NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) — run-to-failure turbofan engine simulations.

| Sub-dataset | Train Engines | Test Engines | Conditions | Fault Modes |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | 1 |
| FD002 | 260 | 259 | 6 | 1 |
| FD003 | 100 | 100 | 1 | 2 |
| FD004 | 249 | 248 | 6 | 2 |
| **Total** | **709** | **707** | — | — |

**Preprocessing:** Dropped 6 constant sensors · KMeans condition clustering · MinMaxScaler per condition · Rolling mean on `s3` · RUL capped at 125 · Sliding windows: 50 cycles stride 1

---

## Setup

### Local

```bash
git clone https://github.com/Adnan082/NASA_Turbine_Engine.git
cd NASA_Turbine_Engine
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac
pip install -r requirements.txt
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
```

Download NASA C-MAPSS from the [NASA Prognostics Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) and place `.txt` files in `DATA/raw/`. Then run `notebooks/Pre-processing.ipynb`.

### Docker

`docker-compose.yml` requires a `.env` file (both services load it via `env_file`). Copy the example first:

```bash
cp .env.example .env   # then fill in ANTHROPIC_API_KEY
docker compose up
```

- Dashboard → `http://localhost:8501`
- API docs → `http://localhost:8000/docs`

### Render.com (free cloud deployment)

1. Fork this repo
2. Go to [render.com](https://render.com) → New Web Service → connect repo
3. Add environment variable: `ANTHROPIC_API_KEY=sk-ant-...`
4. Deploy — `render.yaml` configures both services automatically

---

## Reproduce

The v1 model checkpoints (`models/agent1_autoencoder.pt`, `models/agent2_rul_predictor.pt`) are
committed, but `DATA/model_ready/*.npy` is gitignored — a fresh clone can't run anything until
it's rebuilt from the committed parquet files in `DATA/pre_processed_data/`.

```bash
pip install -r requirements.txt
python scripts/prepare_data.py     # rebuild DATA/model_ready/*.npy (make prepare)
python scripts/evaluate_rul.py     # reproduce MAE 12.20 / RMSE 17.58 / 92.9% coverage (make evaluate)
python -m pytest tests/ -q         # data checks + metric regression tests (make test)
```

`scripts/prepare_data.py` is a script version of `notebooks/Pre-processing.ipynb` and is checked
against the committed arrays with `np.allclose` in `tests/test_data.py`. See `FIX_REPORT.md` for
what else changed to make this reproducible and where the numbers above come from.

---

## Running

```bash
# 1. Rebuild the current results from the saved v1 predictions (no model run, no API call)
python scripts/rebuild_results_v1_1.py

#    Or run the full pipeline (agents + SHAP + MAPIE + MLflow). With an API key set, this makes a
#    paid Claude call for each CRITICAL and HIGH engine, about 103 in all.
python main.py

# 2. Launch dashboard (new terminal)
python -m streamlit run dashboard/app.py

# 3. Launch REST API (new terminal)
uvicorn api:app --reload

# 4. Run tests
python -m pytest tests/ -v

# 5. View MLflow experiment runs
mlflow ui
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/fleet` | All 707 engines + priority summary |
| GET | `/engine/{id}` | Single engine full details |
| GET | `/urgent` | Engines needing attention, most urgent first |
| POST | `/chat` | Claude AI chat — ask about any engine |

`/urgent` also lists engines marked `UNKNOWN`, directly below CRITICAL.

`/chat` returns a `session_id`. Send it back to continue that conversation; the server issues the IDs, and
sessions are limited in length and expire after 30 idle minutes. Name an engine with the `engine_id` field,
"engine 593" or "#593". Browser access is limited to `TURBINE_CORS_ORIGINS` (default
`http://localhost:8501`). There is no login or rate limit yet, so **do not expose the API or dashboard
publicly**.

Interactive docs: `http://localhost:8000/docs`

---

## Dashboard Pages

| Page | Description |
|---|---|
| **Live Stream** | Real-time engine feed, KPI cards, live charts |
| **Fleet Overview** | Priority distribution, engines requiring attention |
| **Engine Detail** | RUL gauge, ±33 cycle confidence interval, maintenance directive, review reasons. SHAP values are in the API and the AI Chat context, but are not shown here yet |
| **RUL Analysis** | RUL histogram, scatter, fleet time series with confidence band |
| **AI Chat** | Claude Haiku — ask about any engine or fleet status |

---

## Model Details

**Agent 1 — LSTM Autoencoder**
- Architecture: LSTM encoder-decoder · hidden=64 · layers=1 · dropout=0.40
- v1 is trained on **all** training windows (125,618 of them), not just healthy ones — see
  [Known limitations](#known-limitations) for what that costs in false positives
- Threshold: 75th percentile of reconstruction error per operating condition
- Tuned with Optuna (15 trials)

**Agent 2 — CNN-BiLSTM**
- Architecture: Conv1D (filters=64, kernel=3) → BiLSTM (hidden=128, layers=2) → FC
- Dropout: 0.15 · Learning rate: 8.3×10⁻⁴ · Input: (batch, 50, 16) · RUL cap: 125
- SHAP GradientExplainer — top 3 sensors per engine
- Conformal prediction — 90% coverage intervals, split conformal (no external library)
- Tuned with Optuna (15 trials)

---

## Known limitations

Numbers here are traceable to `reports/v1/metrics.json` and `reports/v2/metrics.json`, both written by
committed scripts (`scripts/evaluate_rul.py`, `scripts/evaluate_v2.py`) — see [Reproduce](#reproduce).

**Fixed for v2:**
- **Conformal calibration set was test data.** v1 calibrated on "the last 20% of `X_test`"
  (`agents/mapie.py`) — because of file concatenation order this slice is FD004 only, and it's part of
  the set used for final evaluation, so the design wasn't exchangeable even though observed coverage
  (92.9%) happened to be fine. v2 calibrates on a held-out 20% of the *training* engines instead
  (`scripts/prepare_calibration_split.py`), never touching the test set until evaluation. See the
  [v2: calibration on held-out training engines](#v2-calibration-on-held-out-training-engines) section.
- **Not reproducible from a clone.** The notebooks used Colab/Google Drive paths and `DATA/model_ready/`
  was gitignored with no way to rebuild it. `scripts/prepare_data.py` now rebuilds it from the committed
  parquet files, verified bit-for-bit identical to the original notebook output.
- **Anomaly detector (Agent 1) was weak, and regime labels collided across sub-datasets.** v1 trains on
  all 125,618 windows (not "healthy only", despite an earlier README claim) with a 75th-percentile
  in-sample threshold that flags ~25% of healthy windows by construction, and its condition labels merge
  four physically different regimes into "condition 0" (FD001 and FD003 are both hardcoded to 0). v2
  trains on early-life windows only, gives every sub-dataset's regimes a unique label (`FD002_r3`), and
  calibrates its threshold for a 5% false-alarm rate on held-out data — see
  [v2: anomaly detector trained on early life](#v2-anomaly-detector-trained-on-early-life). **v1's
  deployed agent is unchanged**; this is a documented alternative, not a swap.

**Still open (v1 behaviour, unchanged in the current default agents):**
- **The anomaly threshold is shared across sub-datasets**, so v1's detector mostly misses FD003 faults. The
  interim policy stops this from hiding a low RUL, but the threshold itself is fixed only in v3.
- **Missing readings are caught at the model's input, not earlier.** `scripts/prepare_data.py` smooths T30
  over ten cycles, which would hide a single missing T30 reading before the check sees it.
- **Frozen sensors are not detected.** A stuck T50 or Ps30 can still hide damage.
- **No validation set or early stopping for v1.** The Optuna search (15 trials, 10% subsample) minimised
  *training* loss with no held-out validation data, so the reported hyperparameters were picked without
  any check against overfitting. v2's retrain adds a validation split and early stopping for the RUL
  model; the v1 checkpoint itself hasn't been retrained.

---

## v3: frozen model and one-time holdout result

v3 (`models/v3/fleet-v3.1.0`) uses three small transformers for remaining useful life (RUL), a distance
detector for anomalies, and one priority rule, the RUL-only rule: a predicted RUL of 20 cycles or less is HIGH. **The dashboard
and API do not use v3 yet.** They still serve v1 predictions with the interim policy.

The models, thresholds and rule were frozen in `reports/v3/freeze.json` and pushed before the 81 holdout
engines were scored, once, by `training/evaluate_holdout.py`. All figures are in `reports/v3/holdout.json`.

**81 holdout engines, replayed from first cycle to failure.** Each model is compared under the same rule.
Missed means no warning 10 or more cycles before failure. Brackets are engine-level bootstrap 95% intervals.

| Model | RUL RMSE, all cycles | RUL-only rule: missed | RUL-only rule: useful life wasted (cycles) | v1's rules: missed |
|---|---|---|---|---|
| v3 | 11.32 (10.0–12.8) | 0 of 81 | 21.7 (20.7–22.8) | 10 of 81 |
| v2 weights | 12.18 (10.9–13.7) | 0 of 81 | 20.1 (19.0–21.3) | 49 of 81 |
| v1 recipe retrained on v3's training engines | 18.15 (16.5–19.9) | 0 of 81 | 22.7 (21.0–24.7) | 49 of 81 |

**The rule, not the model, removed the missed warnings.** Under the RUL-only rule every model misses none,
and v2 wastes 1.6 cycles less than v3 (0.8–2.5). Zero misses in 81 engines still allows a true miss rate up
to 3.6% (one-sided 95%). v2's scaling and thresholds used some holdout engines, which may flatter it.

v3 is more accurate than v2 when the two are paired on the same engines: its RMSE is 0.87 lower on the
holdout (0.11 to 1.66) and 1.53 lower on the 707 test engines (0.78 to 2.33). Sweeping the trigger from 5 to
40 cycles ([decision_curves.png](reports/v3/decision_curves.png)) and comparing at equal wasted life, v3 misses
fewer engines: at 17 cycles wasted, 0 against 3.4 for v2, a difference whose interval (−7.0 to −0.03) only just
excludes zero, and includes it at 16 cycles. This is read off spent engines and nothing was chosen from it, so
it is a pointer, not a result (`reports/v3/posthoc_paired.json`).

The RMSE above averages every cycle, and half of them have a label capped at 125, so it cannot be compared
with published C-MAPSS results. On cycles with at most 125 true cycles left, v3's RMSE is 12.79 (v2 13.55,
v1 recipe 18.85). The comparable figure is the last-cycle RMSE on the 707 test engines below.
Figures: `reports/v3/posthoc_baselines.json`, `decision_curves.json` and `holdout_intervals.json`, written by
`training/posthoc_baselines.py`, a logged post-freeze run that chose nothing.

**707 test engines, last recorded cycle**

| | v1 | v2 | v3 |
|---|---|---|---|
| RMSE | 17.58 | 14.08 | **12.55** (11.6–13.5) |
| MAE | 12.20 | 9.88 | **8.61** |

These are the last recorded cycle of each test engine, label capped at 125, as in the C-MAPSS literature.
v3's interval is an engine bootstrap; v1 and v2 are their published figures. v1's low-RUL fault was found on
these test engines, so they are not independent evidence that v3 fixes it. The holdout is.

**What did not work or is still weak**

- There is no evidence that the anomaly detector helps. The 800 richer policies tried on validation engines
  could hardly have shown it: the RUL-only rule missed only 1 of those 49 engines, leaving almost nothing to
  improve. The simple rule ships, so the anomaly detector does not affect priority.
- The 90% prediction intervals cover 91.5% (89.1–93.6) of holdout cycles overall, but only 78.2% (72.4–83.7)
  when 60 to 100 cycles remain, where the model also over-predicts remaining life. On the test engines the
  figures are 89.0% and 72.3%, and FD003 reaches only 84.0%.
- On validation engines the anomaly detector flags 37% of cycles with 100 or more cycles left, so a flag alone
  does not mean failure is near.
- All engines are simulated by C-MAPSS. Nothing here shows how v3 would perform on real engines.

## v3.1: in-flight sensor-fault detector (N-CMAPSS DS02)

C-MAPSS has one reading per flight. NASA's N-CMAPSS DS02 has one per second, from nine simulated engines
flown through recorded flight conditions. The detector estimates each of the 14 measured sensors from the
flight conditions and the other sensors, using three small networks trained on engines 2, 5, 16 and 18.
Rules catch missing readings and readings frozen for 30 seconds. A finding names the sensor, the fault
type and the second it was detected, or says "cannot tell". **It is not connected to the dashboard yet.**

The DS02 file came from a public copy on Kaggle, because NASA's download link refuses requests. Its SHA-256
matches independent copies on Figshare and Hugging Face. NASA's copy could not be checked. The data is not
in this repository; set `NCMAPSS_FILE` to it.

**Engine wear never changes during a flight.** In all 298 flights of the training engines, every wear
parameter stayed exactly constant within the flight (`reports/v3/flight_wear_check.json`). This is how
N-CMAPSS was built, not a finding about engines: wear is updated between flights. In DS02 only HPT efficiency
and LPT efficiency and flow change, so the detector has seen one kind of wear. The sensor estimator was
trained on every flight of its four engines, worn ones included, so it may partly treat wear as normal.

**Results with synthetic faults, noise-free data, 3 test engines** (one fault per flight, random sensor,
type, size and start). The test engines were scored once, after a freeze (`reports/v3/flight_test.json`).
Brackets are exact 95% intervals (`reports/v3/flight_intervals.json`); they treat flights as independent,
but all come from 3 engines, so the real uncertainty is larger.

| | Validation engines 10 and 20 | Test engines 11, 14 and 15 |
|---|---|---|
| Faults found | 89% of 296 | 82% of 404 (78–86%) |
| Correct sensor named | 87% | 81% (77–85%) |
| Named sensors that were wrong | 0 of 258 | 0 of 327 (at most 1.1%) |
| Detected faults answered "cannot tell" | 5 of 263 | 6 of 333 |
| Clean flights with a false alarm | 3 of 148 (2.0%) | 12 of 202, 5.9% (3.1–10.1%) |
| Clean flights where a sensor was wrongly blamed | 0 | 1 (T50, called a spike) |

The validation thresholds were set on the same two engines they were scored on, so only the test column counts.
At 5.9% per flight, an engine would have about a 70% chance (47–88%) of a false alarm in 20 flights, which is
too many to use.

On the test engines it found 90% of the largest faults (0.1 of the sensor's spread over whole flights, about
5 degrees on T50) but only 53% of the smallest (0.01). Noise faults were found least often, 53%. Drift took a
median of about 5 minutes to detect. Measured as a share of the reading, the faults were 0.02% to 2.5%
(`reports/v3/fault_sizes.json`); published studies isolate biases of 1.6% to 6.7%. Against the 65 dB noise of
N-CMAPSS DS04 they would be 0.4 to 43 noise sigma, but DS02 has no noise.

**What did not work or is still weak**

- 7 of the 12 test false alarms came in the first minute of the recording. This is a start-up bug, not a
  flight phase: N-CMAPSS starts above 10,000 ft, and the detector decides before its 60-second window has
  filled. Each flight reports only its first finding, so 17 injected faults on the test engines were preceded
  by an earlier alarm and counted as missed. Fixing this needs a new, separately tested version.
- DS02, the file the detector was built and tested on, has no detectable measurement noise. Of the nine readable
  N-CMAPSS files only DS04 carries the documented 65 dB noise (`reports/v3/noise_audit.json`, from
  `training/check_noise.py`). Real sensors are noisier still, so real detection would be worse.
- The faults are synthetic and follow simple shapes. Real faults may look different.
- No in-flight remaining-life model was built. The specification lists it as the first thing to cut.

## v2: calibration on held-out training engines

v1's conformal calibration set was "the last 20% of `X_test`" — because of file order that's FD004 only,
and it's part of the data used for final evaluation (see [Known limitations](#known-limitations)). v2
fixes this properly: the CNN-BiLSTM is retrained (same v1 hyperparameters, no re-tuning) on 510 of the 709
training engines, with a held-out validation slice for early stopping, and calibrated on the other 142
training engines — one prediction per engine, at a random cut point in its life. The 707 test engines are
evaluated exactly once, at the end, having never been touched by training or calibration. Every number
below is written by `scripts/evaluate_v2.py` to `reports/v2/metrics.json`.

Training stopped early at epoch 13 (patience 10, CPU-only) rather than running the full 100 epochs v1 used
with no validation set at all.

**Point prediction — v1 (all 709 engines, 100 epochs, no validation) vs v2 (510 engines, early-stopped):**

| Sub-dataset | v1 RMSE | v2 RMSE | v1 MAE | v2 MAE | v1 NASA score | v2 NASA score |
|---|---|---|---|---|---|---|
| FD001 | 16.98 | **13.25** | 12.21 | **9.58** | 810 | **323** |
| FD002 | 18.05 | **13.52** | 12.86 | **9.47** | 2126 | **1037** |
| FD003 | **14.52** | 14.97 | **9.93** | 10.24 | **602** | 952 |
| FD004 | 18.43 | **14.60** | 12.42 | **10.29** | 2841 | **1586** |
| **Pooled** | 17.58 | **14.08** | 12.20 | **9.88** | — | — |

v2 is better everywhere except FD003, where it's slightly worse on every metric, including a notably
higher NASA score (952 vs 602) driven by a handful of late (over-)predictions that the asymmetric NASA
score penalises heavily. Reported as-is, not smoothed over.

**Conformal calibration:**

| | v1 | v2 (split-conformal) |
|---|---|---|
| Calibration set | last 20% of test set (142 engines, FD004 only) | 142 held-out **training** engines, all 4 sub-datasets |
| Interval | ± 33.3 cycles | **± 27.8 cycles** |
| Evaluated on | 565 test engines (the rest weren't calibration data) | **all 707** test engines |
| Coverage (target 90%) | 92.9% | 92.8% |

v2's interval is ~17% narrower at essentially the same marginal coverage — and unlike v1, it can honestly
report coverage on the full test set, because calibration never touched it.

**Coverage by true-RUL band (v2, split-conformal)** — v1 never measured this:

| RUL band | n | Coverage | Mean width |
|---|---|---|---|
| 0–30 | 159 | 100.0% | 45.4 |
| 31–60 | 114 | 93.9% | 55.1 |
| 61–100 | 177 | **82.5%** | 49.6 |
| >100 | 257 | 94.9% | 36.9 |

Marginal coverage (92.8%) hides real unevenness: the 61–100 band is under the 90% target despite the
pooled number looking fine. This is a real limitation of a single pooled quantile, not a bug — it's
exactly why we checked band-level coverage instead of stopping at the marginal number.

**Mondrian (group-conditional) conformal, by predicted-RUL band** — tried per Phase 3's "if time allows":
quantiles are computed separately per band of the model's own prediction, using each band's own
calibration engines.

| | Split-conformal | Mondrian |
|---|---|---|
| Marginal coverage | 92.8% | 89.1% |
| Mean width | 44.9 | **36.2** |
| RUL 61–100 coverage | 82.5% | 72.9% (worse) |
| RUL 0–30 coverage / width | 100.0% / 45.4 | 96.2% / **22.5** |

Mondrian gives a much tighter interval for engines the model thinks are near end-of-life, but its overall
marginal coverage falls *below* the 90% target and the already-weak 61–100 band gets worse, not better —
that band has only 29 calibration engines, so its quantile is a noisy estimate. We're reporting this as an
experiment, not adopting it as the default: **the split-conformal ±27.8 cycles is the v2 headline number**,
Mondrian is a documented alternative with a real trade-off, not a strict improvement.

---

## v2: anomaly detector trained on early life

v1's autoencoder (Agent 1) is trained on all 125,618 training windows — not "healthy windows only" as an
earlier README claimed — and its threshold (75th percentile of its own training error, per condition)
flags ~25% of healthy windows by construction, on top of merging four different physical regimes into
"condition 0" (see [Known limitations](#known-limitations)). v2 fixes both:

- Trained only on **early-life windows** (the first 30% of each engine's life) from the same 510
  fit-train engines used in the RUL retrain (`scripts/prepare_anomaly_v2_data.py`)
- Regimes are unique across sub-datasets (`FD002_r3`, not just `3`) — 14 regimes instead of 6
- Threshold picked per regime for a **5% false-alarm rate**, measured on held-out early-life windows from
  the 142 calibration engines (achieved 5.2%), instead of an arbitrary 75th percentile on its own training
  data

Numbers from `scripts/evaluate_anomaly_v2.py`, saved to `reports/v2/anomaly_metrics.json`:

| RUL band | v1 flag rate | v2 flag rate |
|---|---|---|
| ≤ 30 (near failure) | 39.6% | **56.6%** |
| 31–60 | — | 24.6% |
| 61–100 | — | 10.2% |
| > 100 (healthy) | 19.5% | **5.4%** |

v2 is a clear improvement in both directions: it catches *more* near-failure engines (56.6% vs 39.6%) while
raising *far fewer* false alarms on healthy ones (5.4% vs 19.5%, close to the 5% target it was calibrated
for). For "RUL ≤ 30", precision is 0.60 and recall is 0.57 (150/707 engines flagged overall, vs 190/707 for
v1). v1's threshold and behaviour are unchanged in the deployed agent — this is a documented alternative,
not a swap.

---

## Roadmap

- [x] LSTM Autoencoder — anomaly detection
- [x] CNN-BiLSTM — RUL prediction (MAE: 12.2 cycles)
- [x] Rule-based Decision Engine — 5-tier triage
- [x] Claude Haiku LLM orchestrator + interactive chat
- [x] asyncio event bus + LangChain tools
- [x] Live-streaming Streamlit dashboard (5 pages)
- [x] SHAP sensor-level feature importance
- [x] Conformal prediction — RUL confidence intervals (±33 cycles, 90%)
- [x] MLflow experiment tracking
- [x] FastAPI REST API (4 endpoints)
- [x] Docker containerisation
- [x] pytest unit tests + CI
- [x] Reproducible pipeline from a clean clone (`scripts/prepare_data.py`)
- [x] v2 — engine-level conformal calibration, coverage by RUL band
- [x] v2 — anomaly detector trained on early life, 5% false-alarm threshold

---

## License

MIT License — see [LICENSE](LICENSE) for details.

