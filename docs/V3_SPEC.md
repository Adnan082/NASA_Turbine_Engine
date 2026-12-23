# TurbineAgent v3: Engineering Specification

| | |
|---|---|
| **Repository** | `Adnan082/NASA_Turbine_Engine` |
| **Baseline commit** | `4776155ad86796d892c1953aa6052bb5992951af` |
| **Working branch** | `feat/v3`, local only |
| **Your role** | Lead engineer, responsible for design, code, testing and evidence |
| **Stage** | Phase 0 is complete. This file approves **Phase 1 only** |
| **System status** | Simulated research and demonstration project. Not for operational or flight use |
| **Version** | Final, 18 December 2026. Replaces every earlier version |

## 1. Working instructions

1. **Do not push.** Commit locally on `feat/v3`. Do not push any branch, open a pull request, deploy, buy services or commit secrets unless I ask for it in this session.
2. **Stop after every phase** and wait for my approval. End each phase with the report in section 14.3.
3. **Check the baseline first.** If `HEAD` is not the baseline commit, list the differences and recheck the lines cited in section 3.3.
4. **Keep this file in the repository.** In Phase 1, save it as `docs/V3_SPEC.md`. Add a short `CLAUDE.md` that points to it, gives rules R1–R11 in one line each, and names the current phase. Reread both at the start of every phase and after any context reset.
5. **Report conflicts.** If this file conflicts with the code or the data, stop, explain the conflict and propose a fix. Do not choose silently.
6. **Be exact about evidence.** Separate what you ran from what you only wrote. Never claim a test you did not run.
7. **Ask first** before any paid API call, any download over 1 GB, or any run expected to take more than 4 hours. State the expected cost, size or time.
8. **Environment.** The project was last built on Windows with CPU only. Commands must work in PowerShell and bash, so do not rely on `make`. Use Python 3.11, which matches CI and Docker.

## 2. Purpose

TurbineAgent v3 monitors simulated turbofan engines, detects developing problems and helps people decide what to do about them. It replaces a demo that reads precomputed results from a JSON file.

| User | Need | Product |
|---|---|---|
| **Maintenance engineer** | Know which engines need attention, why, and when to act | Operations console |
| **Flight operator (simulated)** | Understand an alert in plain words, type "what to do", and get a sourced answer in seconds | In-flight view |
| **Event visitor** | Understand and try the system in two minutes | Event mode |

**Out of scope:** use on real aircraft, control of any engine or aircraft system, certification, and real airline data.

### 2.1 Design decisions

The project owner can change any of these by editing the table. If a change conflicts with a later section, ask.

| # | Decision | Adopted option |
|---|---|---|
| 1 | Priority rule until v3 is trained | Predicted RUL of 20 or less is always at least HIGH (section 7.2) |
| 2 | Data split | 407 fit, 98 validation, 99 calibration, 81 holdout and 24 demonstration engines |
| 3 | Holdout | Opened once, after a recorded freeze. Never used in demonstrations |
| 4 | Main measure | Share of engines with no HIGH or CRITICAL priority while at least 10 cycles remain, judged against the RUL-only rule |
| 5 | In-flight claim | Detects injected sensor faults and shows gradual wear. Does not claim to detect a new engine fault in flight |
| 6 | Agents | Build one first. Add the six-agent team only if it passes a test fixed in advance |
| 7 | Visitor questions | Kept in session memory only, never stored |
| 8 | Database failure | Stop visibly. No partial backup monitor |
| 9 | Release order | v3.0 fleet monitoring, v3.1 in-flight view, v3.2 agent team and event |

**RUL** means remaining useful life, in flight cycles. The **RUL-only rule** is "HIGH when predicted RUL is 20 or less".

## 3. Current state

### 3.1 Published results

| Measure on the 707 test engines | v1 (served) | v2 (not served) |
|---|---:|---:|
| Mean absolute error, cycles | 12.20 | 9.88 |
| Root mean squared error, cycles | 17.58 | 14.08 |
| 90% interval half-width, cycles | 33.3 | 27.8 |
| Interval coverage | 92.9% of 565 | 92.8% of 707 |

v2 is worse than v1 on FD003.

### 3.2 Phase 0 measurements

v1's models were replayed over the full lives of 567 training engines, none of them in the holdout or demonstration pool. v1 was trained on these engines, so the results are optimistic.

| Measure | v1 rules | Interim policy (section 7.2) |
|---|---:|---:|
| HIGH or CRITICAL with at least 10 cycles left | 237 of 567 | 567 of 567 |
| Never HIGH or CRITICAL before failure | 188 | 0 |
| Priority changes per 1,000 cycles | 177 | 145 |

- **Missing data reads as healthy.** Removing one T50 reading five cycles before failure turned all 567 engines into "No action required". That included 205 that had been HIGH or CRITICAL.
- **A frozen sensor hides damage.** Freezing T50 for the whole window dropped 121 of those 205 below HIGH. Freezing Ps30 dropped 149.
- **v1's anomaly signal mostly identifies the dataset.** One threshold is shared across FD001, FD003 and part of FD002 and FD004. No FD003 engine was flagged near failure. In the saved results, all 100 FD003 engines are healthy, and 171 of the 190 flags are in FD002.
- **The models are fast.** Both together take about 4 ms per window on two CPU cores.

### 3.3 Confirmed defects

Line numbers refer to the baseline commit.

| ID | Severity | Defect | Evidence | Fix in phase |
|---|---|---|---|---|
| D1 | **Critical** | `NORMAL` engines are always "HEALTHY", whatever their RUL. Missing, invalid and unknown values fall through to the same answer. A shared anomaly threshold hides FD001 and FD003. | `agents/agent4_decision.py:26,34`; `scripts/prepare_data.py:84-86` | 1 (rules), 2 (threshold) |
| D2 | High | All visitors share one chat history that grows without limit. One visitor's Clear button wipes everyone's. `/chat` has no login or rate limit, and CORS allows every origin. | `api.py:35,40,114-123`; `agents/agent5_orchestrator.py:21,170-180`; `dashboard/app.py:283-287,658` | 1 (history, CORS), 4 (roles, limits) |
| D3 | Medium | Agents 1 and 2 are called parallel but run in sequence and block the event loop. The Claude call blocks it too. | `pipeline/orchestrator.py:32`; `pipeline/tools.py:36,63,120` | 1 (Claude call), 4 (models) |
| D4 | Medium | Error figures are hardcoded into MLflow. All five runs in `mlflow.db` hold the same values. | `main.py:131-132` | 2 |
| D5 | Medium | Scalers and regimes are fitted before the engine split. 114 of 448 scaling limits change when fitted on fit engines only. The effect on accuracy is unknown. | `scripts/prepare_calibration_split.py:115-117`; `scripts/prepare_data.py:90-116` | 2 |
| D6 | Low | The README says Engine Detail shows SHAP sensors. It does not. | `README.md:303`; `dashboard/app.py` | 1 (README), 7 (display) |
| D7 | Low | A mean full width of 36.2 is reported as ±36.2. The half-width is about 18. | `FIX_REPORT.md:161` | 1 |
| D8 | Low | Engine and test counts are out of date. The correct figures are 709 training engines, 249 of them in FD004, and 12 tests. | `README.md:175,180,200-201`; `FIX_REPORT.md:3,249` | 1 |
| D9 | **Critical** | An AI outage stops the pipeline at the first urgent engine, before its result is saved. | `pipeline/tools.py:118-131` | 1 |
| D10 | High | Chat can answer about the wrong engine. "Is engine 593 likely to fail within 10 cycles?" fetches engine 10. | `agents/agent5_orchestrator.py:126-142` | 1 |
| D11 | High | Fitted scalers and regimes are never saved, so neither version can score a new reading. v2's anomaly file holds uncalibrated thresholds, as low as 39% of the published value. | `scripts/prepare_data.py:106-116,254-268`; `scripts/evaluate_anomaly_v2.py:81` | 2 |
| D12 | Medium | Predictions such as 30.5 fall between interval bands and get a zero-width interval. | `scripts/evaluate_v2.py:45,75-76,111-118` | 2 |
| D13 | Medium | The test that should prove the data matches the original compares the script with its own output. | `tests/test_data.py:70-85`; `.github/workflows/ci.yml:24-28` | 2 |
| D14 | Medium | Model files load without restrictions. Three of the four fail under `weights_only=True`. An unknown regime silently uses the first threshold. | `agents/agent1_anomaly.py:42,89`; `agents/agent2_rul.py:58` | 1 (regime), 2 (loading) |
| D15 | Medium | Running `main.py` overwrites the saved v1 results. | `main.py:15,41` | 1 |

### 3.4 Protected files

These files must never change. Check their git blob IDs, not file hashes, because Windows line endings alter text files.

```
0962c3e39b53bf9c39adaa55c83ad9317ab9e6ad  dashboard/live_results.json
cc1494deaf6f96d8fe3802e78b9e449ec4e4fb59  models/agent1_autoencoder.pt
3eb1a13ea6f20065a3cd806ae25e0cf468523380  models/agent2_rul_predictor.pt
9cb07f39546fccef771ac61f2482e83ae7025989  models/v2/agent1_autoencoder.pt
a1fa8e477f7a6cbc27e6394643f924416dde5436  models/v2/agent2_rul_predictor.pt
d623a5ebc2c6e6574b3cb86fd31e1eee06d8bf96  reports/v1/metrics.json
8aeaefebfa29a6bbbbfd7e16cc4fd81f252721b5  reports/v2/anomaly_metrics.json
3eb577406620bec2480a938476f073a000438f5a  reports/v2/metrics.json
```

## 4. Governing rules

These rules override every other instruction in this file.

**Safety**

- **R1.** No LLM sets or lowers a priority. Models predict, a deterministic policy decides, agents investigate and explain, and a person approves. Agents may recommend raising a priority.
- **R2.** In-flight use is a simulation. Every in-flight screen permanently shows "Simulation, not for flight use". The system never tells anyone to ignore an aircraft warning.
- **R3.** Missing, invalid or stale data never reads as healthy.

**Scientific integrity**

- **R4.** Never use the 707 test engines, the holdout or the demonstration engines to choose models, thresholds, policy settings or prompts. Score v3 on the test engines and the holdout once each, after a recorded freeze. Tests on the frozen v1 and v2 files may read the test engines but must not score v3. Log every evaluation and its reason.
- **R5.** Every published number comes from a committed script that writes to `reports/`. Report worse results as clearly as better ones.
- **R6.** Claim only what the data supports. FD003 and FD004 contain two fault modes without labels for each engine, so causes on that data are hypotheses.
- **R7.** State in the interface and README that the data is simulated. Label invented data, such as hangar slots, parts and costs, as synthetic.

**Engineering**

- **R8.** Never change the files in section 3.4. Write new models to `models/v3/` and new reports to `reports/v3/`.
- **R9.** Commit locally in small steps. Do not push, deploy, buy services or commit secrets.
- **R10.** Use the simplest design that meets the requirement. Do not add Kubernetes, Kafka, a separate vector database or a model-serving platform without a measured need.
- **R11.** Every agent must earn its place in the test in section 8.5. Remove or merge any that does not.

## 5. Architecture

### 5.1 Components

```
 C-MAPSS replay                N-CMAPSS replay with injected sensor faults
 one row per flight            one row per second
        │                                  │
        └────────────► API ◄───────────────┘     validate, store, authorise
                        │
                        ▼
              Postgres + pgvector                data, queues, audit, knowledge
                 │             │
                 ▼             ▼
          Alert worker     Agent worker          separate processes
          data quality     case investigation
          features         typed answers
          models           all LLM calls
          policy
                 │             │
                 ▼             ▼
        Decision + alert   Case entries, draft work order
                 └──────┬──────┘
                        ▼
              Human review in Next.js            console, in-flight view, event mode
```

- Build one Python package that runs as three processes: API, alert worker and agent worker. Add one Next.js application.
- The API runs no models. Only the agent worker calls an LLM.
- The alert worker saves the decision and its alert in one transaction, before any agent job is queued.
- Give alerts and agents separate queues in Postgres, using `FOR UPDATE SKIP LOCKED`. Use a separate database role for the agent worker that cannot write decisions.
- Use the same feature code for training and serving. Test that streaming features match batch features.
- Every reading carries a fleet ID (FD001–FD004), because scaling differs by sub-dataset. Refuse unknown fleets.
- Suggested layout: `backend/turbine/{data,features,models,policy,agents,knowledge,api,db}`, `web/`, `training/`, `evals/`, `docs/`.

### 5.2 Permissions

A call runs only if the person, the agent and the case all allow it. The server sets the engine and case from the session. The model cannot set them. Automatic cases run under a service account limited to that case.

**People**

| Action | Visitor | Operator (simulated) | Engineer | Admin |
|---|---|---|---|---|
| Read engine data and alerts | Own session | Current flight | All | All |
| Read cases and findings | Own session | No | All | All |
| Ask the Assistant | Own session | Current alert | Open engine or case | Open engine or case |
| Inject a fault, control replay | Own session | No | Yes | Yes |
| Approve or reject work | Sandbox copy | No | Yes | No |
| Close a case | No | No | Yes | No |
| Approve a fault card | No | No | Named reviewer | No |
| Change model or policy version | No | No | No | Yes |
| Read labels or holdout | No | No | No | No |

Only the evaluation script can read labels or the holdout. Event presenters get a separate narrow grant: reset, skip, next engine, and live or recorded mode.

**Agents**

| Tool | Coordinator | Diagnostics | Prognostics | Challenger | Planner | Assistant |
|---|---|---|---|---|---|---|
| Engine state, trends, data quality | No | Yes | No | Yes | No | Yes |
| SHAP values | No | Yes | No | Yes | No | No |
| Predictions, coverage, similar engines | No | No | Yes | Yes | No | Yes |
| Approved knowledge base | No | Yes | No | Yes | No | Yes |
| Delay scenarios | No | No | No | No | Yes | Yes |
| Slots and scheduler | No | No | No | No | Yes | No |
| Add a case entry | Yes | Yes | Yes | Yes | Yes | No |
| Draft a work order | No | No | No | No | Yes | No |
| Recommend escalation, request review | Yes | No | No | No | No | No |
| Set priority, approve, reject, close | No | No | No | No | No | No |

While only one agent exists, it holds every "Yes" in the first five columns. The Assistant stays separate and read-only.

### 5.3 Case transitions

| From | To | Who | Condition |
|---|---|---|---|
| None | Open | Policy engine | Priority reaches HIGH or CRITICAL, or input is invalid |
| Open | Investigating | Agent worker | Job starts |
| Open or Investigating | Awaiting review | Agent worker or timeout | Draft is ready, or a template if the agents fail |
| Awaiting review | Approved | Engineer | Revision is current and unexpired |
| Awaiting review | Rejected | Engineer | Reason given |
| Approved | Awaiting review | System | Evidence or order changed, so the approval is cancelled |
| Approved or Rejected | Closed | Engineer | Reason given |

Refuse every other transition. Priority is not a state, so it can rise at any point. Engineers see a case as soon as it opens. A new trigger after closing opens a new linked case.

### 5.4 Approvals

- An approval names one work-order revision. It stores the reviewer, engine, prediction, policy version, model bundle and expiry.
- Check and record it in one transaction.
- Any edit, or any change in priority, data quality, policy or model version, cancels it.

### 5.5 Failure behaviour

| Failure | Still works | Screen shows |
|---|---|---|
| **Agent worker overloaded** | Scoring, alerts, approvals | "Investigation queued" with its age, then a template |
| **Alert worker down** | Saved data, read-only | "Monitoring interrupted", never healthy |
| **Network lost** | Everything local | "Offline" or "Recorded" |
| **AI provider down** | Same as network loss | "AI unavailable. Priorities are unaffected." |
| **Database down** | Incoming readings are saved to a local file | Last view marked stale, with approvals disabled |

After a database outage, load the saved readings exactly once.

## 6. Data and models

### 6.1 Engine split

Split the 709 C-MAPSS training engines by engine, before any preprocessing.

| Subset | Fit | Validation | Calibration | Holdout | Demonstration | Total |
|---|---:|---:|---:|---:|---:|---:|
| FD001 | 55 | 13 | 13 | 15 | 4 | 100 |
| FD002 | 152 | 37 | 37 | 26 | 8 | 260 |
| FD003 | 55 | 13 | 13 | 15 | 4 | 100 |
| FD004 | 145 | 35 | 36 | 25 | 8 | 249 |
| **Total** | **407** | **98** | **99** | **81** | **24** | **709** |

| Split | Use |
|---|---|
| Fit | Train models; fit scalers and regimes; supply the similar-engine index |
| Validation | One half for early stopping and model selection, the other for policy and prompt tuning |
| Calibration | Prediction intervals and anomaly thresholds |
| Holdout | Final backtest, once |
| Demonstration | Event mode and guided stories. Never used for fitting, tuning, calibration or scoring |

**Holdout and demonstration engines.** These were drawn once at random from v2's 142 calibration engines, with seed 20261218. v2 never trained on those engines, so its original weights can be scored on the holdout too. Use the lists as given and do not redraw.

| Subset | Holdout units | Demonstration units |
|---|---|---|
| FD001 | 1, 11, 19, 23, 31, 32, 34, 45, 54, 71, 74, 77, 78, 84, 91 | 5, 13, 40, 46 |
| FD002 | 4, 26, 34, 40, 47, 65, 77, 85, 88, 110, 114, 127, 146, 148, 157, 178, 180, 183, 184, 200, 203, 209, 224, 230, 251, 255 | 6, 43, 56, 74, 107, 125, 136, 223 |
| FD003 | 3, 10, 11, 18, 27, 41, 55, 59, 61, 69, 82, 86, 87, 91, 94 | 29, 34, 56, 83 |
| FD004 | 11, 15, 26, 41, 47, 55, 72, 79, 82, 92, 98, 104, 106, 118, 119, 122, 133, 134, 153, 167, 170, 182, 216, 239, 243 | 77, 97, 121, 148, 149, 175, 245, 249 |

Assign the other 604 engines to fit, validation and calibration at random within each subset, with seed 20261219. Commit the membership file before preprocessing.

**What these sizes allow**
- If the policy misses none of the 81 holdout engines, the true miss rate is below 3.6% with 95% confidence. Results for a single subset are descriptive only.
- The 99 calibration engines give an exact 90% level on average. Actual coverage will usually fall between 85% and 94%.
- Fit has 103 fewer engines than v2 had. Measure the cost with a learning curve on validation. If more engines are needed, take them from validation, never from the holdout.
- By chance, holdout engines live longer than average. The FD003 median is 295 cycles, against about 220 for all FD003 engines. Report results by engine life as well.

### 6.2 Protecting the holdout

- All v3 code reads engines through one loader. It refuses holdout engines unless `reports/v3/freeze.json` exists and matches the running version.
- The freeze file records the commit, model bundle hash, policy version, date and reason. After it is written, models, thresholds and policy must not change. If they do, the holdout is spent, and the report must say so.
- Log every evaluation in `reports/v3/evaluation_log.csv`. Start it with these entries, all dated 18 December 2026:

| Data | What was run | Reason |
|---|---|---|
| 707 test engines | v1, through the existing tests | Phase 0 baseline |
| 707 test engines | v1 and v2, as reported by an external reviewer | External review |
| Saved v1 results and test labels | Counts only, no model run | Confirm D1 |
| All 709 training engines | v1 missing-sensor check, totals only. No setting was chosen from it | Confirm D1 |
| 567 training engines outside v2's calibration set | v1 replay, sensor checks and the interim policy | Size the holdout, check the policy |

### 6.3 Preventing leakage

| Leak | Control | Test |
|---|---|---|
| **Future information** | Every read takes an "as of" cycle. Rolling features look backward only. RUL labels and failure cycles sit in a separate database schema that the application roles cannot read. | Change every row after cycle *t*: features and predictions at *t* stay identical |
| **Synthetic-fault copies** | Assign the split by source engine before injecting faults. Store fault type, size and start time only as labels. | No source engine appears in two splits. Shuffling the fault labels changes no prediction |
| **N-CMAPSS labels** | Allow only the flight-descriptor group (`W`) and measured-sensor group (`X_s`). Exclude virtual sensors, health parameters, RUL, health state, unit, cycle and flight class. | Loading any other column fails |
| **Reused feature names** | Do not reuse `FEATURE_NAMES` from `agents/agent2_rul.py:8-12` for N-CMAPSS. P30, phi, W31, W32, NRf and NRc are simulator-computed there, not measured. | Covered by the same column check |
| **Similar engines** | Index fit engines only. | Every returned engine is in the fit split |
| **Preprocessing** | Split first, then fit scalers and regimes on fit engines only. | Changing a calibration row changes no fitted value |

### 6.4 Fleet models (C-MAPSS)

- **RUL:** retrain the CNN-BiLSTM and compare it with a gradient-boosted baseline, over at least three seeds. Report the spread. Add one stronger sequence model only if time allows.
- **Inherited settings:** v1's hyperparameters came from a search over all 709 engines. Either repeat the search on fit and validation engines, or state that they were inherited.
- **FD003:** v2 got worse there. Look for the same errors on validation engines.
- **Regimes:** FD002 and FD004 each have six operating points that match the rounded first operating setting exactly. Use the nearest fitted centre, with a maximum distance. Refuse anything further away.
- **Anomaly detection:** train on early-life windows. Give each regime in each sub-dataset its own threshold, calibrated for a 5% false-alarm rate. Require persistence, such as *k* of the last *n* cycles, chosen on validation.
- **Intervals:** use split conformal prediction as the baseline and test one adaptive-width method. Report coverage by sub-dataset and by RUL band, with continuous band edges. The 90% level is an average over engines, not a promise at every cycle. v2 reached only 82.5% in the 61–100 band.
- **Abstention:** return `LOW_CONFIDENCE` with a reason for short histories, suspect sensors and unfamiliar conditions.
- **Expected time:** v2 took about two minutes per epoch on CPU for 89,451 windows. v3 has about 71,000 fit windows, so expect roughly 1.6 minutes.

### 6.5 Model bundle

Serve only complete bundles. Check every hash before a worker starts. Refuse unknown regimes and partial bundles. Rolling back restores the whole previous bundle.

```json
{
  "bundle_id": "fleet-v3.0.0",
  "git_commit": "<sha>",
  "split_manifest_sha256": "<hash>",
  "features": {
    "order": ["T24", "T30", "..."],
    "window": 50,
    "smoothing": {"T30": "trailing mean, 10 cycles"},
    "rul_cap": 125
  },
  "regimes": {
    "FD002_r3": {"centre": [], "max_distance": null, "sensor_min": [], "sensor_max": []}
  },
  "models": [{"role": "rul", "file": "rul.safetensors", "sha256": "<hash>"}],
  "calibration": {
    "engines": 99,
    "interval": {"method": "split_conformal", "alpha": 0.10, "half_width": null},
    "anomaly_thresholds": {"FD002_r3": null}
  },
  "policy_version": "2.0.0",
  "evaluation_report_sha256": "<hash>"
}
```

Load the old v1 and v2 files only in an offline evaluation or conversion script, never in the v3 API or workers. Log metrics to MLflow only from evaluation output.

### 6.6 Fair comparison with v1 and v2

| Question | Data | Comparison |
|---|---|---|
| Are the rules better? | Holdout, full lives | The same frozen v3 predictions go through v1's rules, the RUL-only rule, fixed-interval maintenance and the v3 policy |
| Is the whole system better? | Holdout, full lives | v1's recipe retrained on the same fit engines, including its shared regime labels, against v3 and v2's original weights |
| How do the original models compare? | 707 test engines, once, at the freeze | Original v1 and v2 against v3 |

- Exclude v1's original weights from the holdout comparison, because they were trained on every engine.
- v2's scalers and thresholds did use the holdout engines. Report its accuracy there, not its interval coverage.
- D1 was found on the test engines, so fixing it there is expected. It is not independent evidence that v3 is better.

### 6.7 In-flight models (N-CMAPSS)

C-MAPSS holds one reading per flight, so it cannot show change during a flight. N-CMAPSS provides readings every second, from 14 measured sensors and four flight descriptors. It combines recorded flight conditions with simulated wear.

- **Start with DS02.** It has nine engines. Use units 2, 5, 16 and 18 for fit, units 10 and 20 for validation, and the published test units 11, 14 and 15 once at the end. With three test engines, report case studies, not rates.
- **First task:** check in the training units whether the wear parameters change within a flight. The published papers do not say. The answer limits what the in-flight view may claim.
- **Before downloading,** confirm the size. The dataset paper gives a CC0 licence, but NASA's download page states none.
- Train separate models, and report their results separately from C-MAPSS.

**Sensor-fault detection**
- **Start with rules** for missing and frozen readings. Measure how often clean readings repeat before setting the frozen limit.
- **C-MAPSS caution:** P15, Nf_dmd and htBleed repeat naturally, sometimes for a whole engine life. In a check of 407 training engines, no other sensor repeated more than five times in a row.
- **Then estimate each sensor from the others** to find drift, bias, spikes and noise.
- **Output** the sensor, fault type, start time and confidence, or "cannot tell".
- **Report** detection rate, correct sensor, delay, and false alarms per flight.
- **Report separately** how often gradual wear is mistaken for a sensor fault, including worn engines with an injected fault. This is the most dangerous error.
- **Exclude a faulty sensor from RUL,** lower the confidence and say so. Keep the raw reading beside any replacement.

## 7. Decision policy

### 7.1 Output

Store these as separate fields, because an engine can be both urgent and uncertain.

| Field | Values |
|---|---|
| `priority` | `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `NONE`, `UNKNOWN` |
| `data_quality` | `OK`, `SUSPECT`, `INVALID`, `STALE` |
| `review_status` | `NOT_NEEDED`, `NEEDS_REVIEW` |
| `reasons` | Codes such as `MODELS_DISAGREE`, `MISSING_SENSOR`, `UNKNOWN_REGIME`, `LOW_CONFIDENCE` |
| `rule_id`, `policy_version`, `bundle_id` | What produced the decision |

- RUL alone sets a minimum priority. Anomaly evidence can only raise it.
- Missing, invalid or stale input keeps the last valid priority and requests review.
- With no earlier valid priority, use `UNKNOWN`. Show it as "Needs review", directly below CRITICAL and never in green.

### 7.2 Interim policy, version 1.1.0 (Phase 1)

| Predicted RUL | `NORMAL` | `SUSPICIOUS` | `CRITICAL` |
|---|---|---|---|
| 0 to 10 | **HIGH** (was NONE) | HIGH | CRITICAL |
| Above 10, to 20 | **HIGH** (was NONE) | **HIGH** (was MEDIUM) | HIGH |
| Above 20, to 50 | **LOW** (was NONE) | LOW | MEDIUM |
| Above 50, to 100 | NONE | LOW | LOW |
| Above 100, to 125 | NONE | LOW | LOW |

- Four cells change from v1, and all of them rise.
- A RUL that is missing, not finite, below 0 or above 125, or an unknown anomaly status, gives `UNKNOWN`.
- `NORMAL` with RUL of 20 or less also sets `NEEDS_REVIEW` with the reason `MODELS_DISAGREE`.
- Keep v1's wording for each level. HIGH means inspection within 24 hours at RUL 10 or less, and within 48 hours at RUL 20 or less.

The table is fixed. Do not adjust it after seeing any counts.

### 7.3 v3 policy, version 2.0.0 (Phase 2)

- Tune it on the policy half of the validation engines only.
- Add persistence, so priorities stop flickering.
- Use the interval's lower bound only if an adaptive interval performs better on validation. With a fixed ±27.8, the lower bound is just RUL minus a constant, so a trigger at 10 would fire at about 38.
- It beats the RUL-only rule, with or without persistence, if it misses no more warnings and either wastes less useful life or changes priority less often. **If it does not, ship the RUL-only rule** and report that.

### 7.4 Property tests

1. With everything else fixed, lowering RUL never lowers priority.
2. With everything else fixed, worsening anomaly status never lowers priority.
3. A confirmed RUL at or below the urgent limit is never below HIGH. The limit is 20 in the interim policy, where every reading counts as confirmed. In v3 it must be at least 10.
4. Every combination of RUL, anomaly status and data quality matches a named rule.
5. Nothing with missing, invalid or stale input shows as healthy.

### 7.5 Backtest definitions

Fix these before replaying the holdout.

- **Intervention:** the first cycle at which HIGH or CRITICAL is confirmed by the persistence rule.
- **Missed warning:** no intervention while at least 10 cycles remain. This is the main measure.
- **Early intervention:** more than 50 cycles remain. Every engine here eventually fails, so there are no truly false alarms, only early ones.
- **Useful life wasted:** cycles remaining at the intervention.
- **Stability:** priority changes and repeated alerts per 1,000 cycles.
- **Persistence:** v1's rules and the RUL-only rule act on the first reading. Also test the RUL-only rule with v3's persistence, so that a gain from persistence is not credited to the rest of the policy.

Include a cost comparison with adjustable costs, labelled as assumptions.

## 8. Agents

### 8.1 Build order

Build the read-only Assistant in Phase 5 and **one investigator agent** at the start of Phase 6. Then build the team and compare them. Ship whichever wins the test in section 8.5. Either way, publish the comparison and show it at the event.

### 8.2 The team

| Agent | Responsibility |
|---|---|
| **Coordinator** | Takes new cases, assigns questions, decides when evidence is sufficient, writes the summary |
| **Diagnostics** | Identifies what is changing and ranks possible causes |
| **Prognostics** | Estimates the failure window and how far to trust it |
| **Challenger** | Looks for errors and contrary evidence |
| **Planner** | Plans maintenance across the fleet |
| **Assistant** | Answers operators, engineers and visitors |

They share a structured case file and add typed entries to it.

1. The policy engine opens a case, and the Coordinator takes it.
2. Diagnostics and Prognostics work in parallel without seeing each other's conclusions.
3. The Challenger checks their claims against the source data.
4. Each challenged agent replies once. The Challenger then marks each point resolved or unresolved.
5. The Planner drafts a work order.
6. The Coordinator sends the case for human review. Unresolved points stay visible.

### 8.3 Tools

- The server enforces the matrix in section 5.2.
- `find_similar_engines` searches fit engines only.
- `simulate_delay` shows scenarios, past cases and uncertainty. It must not give a failure probability, because a 90% interval does not provide one. Show the 125-cycle cap.
- `optimise_schedule` uses a constraint solver with synthetic slots, crew and parts. The Planner sets goals and explains trade-offs.

### 8.4 Controls

- Validate every entry against a schema: claim, evidence for, evidence against, uncertainty, and the tool call behind each number.
- Check in code that each number, unit and engine matches its source. Retry once, then send the case to a person.
- Treat retrieved text and user input as data, never as instructions.
- Limit steps, time and rounds. Check the daily spending limit before each call, counting calls already in progress. At the limit, switch to templates.
- Set models per agent in configuration. Check Anthropic's current documentation for available models.
- Log every step with its time and cost, so a case can be played back.

### 8.5 Does the team add value?

Run five versions on the same sealed cases:

1. No tools
2. One agent with all tools
3. One agent with all tools and the same token budget as the team
4. The full team
5. The team without the Challenger

Version 3 matters most. Without it, a win for the team might only show that it spent more.

- **Cases:** 160 sealed, one per engine, from the fit and validation splits. Use 40 others for prompt tuning. Cover clear failures, early alarms, conflicting signals, faulty sensors, missing data, unanswerable questions and prompt injection.
- **Why 160:** a 10-point gain, where the team fixes 15% of cases and breaks 5%, would be detected about 78% of the time. With 100 cases that falls to about 54%.
- **Pass rule:** the facts are correct and cited, there are no unsupported claims, and the escalation is right. Check these in code against an answer key.
- **Decision, fixed now:** keep the team only if the 95% interval for its gain over version 3 is above zero, unsupported claims do not rise, and response times meet the targets.
- **Challenger:** plant 40 false claims. Count how many it catches, and how many valid claims it wrongly disputes.

## 9. In-flight view and knowledge base

### 9.1 Reference interaction

> **Alert:** Exhaust temperature sensor (T50) reading has been frozen for 40 seconds. Other engine readings are consistent with each other. Likely a sensor fault. Confidence: medium.
>
> **Operator:** what to do
>
> **System:** Training checklist steps, then what to monitor, possible causes, and checks after landing. Each item shows its source and page.

The wording and timing are illustrative.

### 9.2 Views

- **Flight operator (simulated):** one alert at a time, plain words, large text and few actions. Shows what happened, the confidence and the matching checklist.
- **Maintenance engineer:** full evidence, possible causes, inspection steps, similar events and a draft work order. The flight's alerts arrive as a report after landing.

No in-flight screen says that an engine fault was detected. If a sensor fault and engine wear both fit, say "cannot tell" and show both.

### 9.3 Answers

- Alerts come from code and work without an LLM.
- Every fault code links in advance to a fault card, so the first guidance needs no LLM call.
- Typed questions use the active alert as context. Switching alerts discards any pending answer.
- Show checklist steps word for word, from a versioned local file. The LLM may explain them but must not write, reorder or omit steps.
- Show no model text until its alert, source version, citations, numbers and units have been checked. Otherwise show the source passage alone.
- If no suitable source exists, reply "No suitable source found" and stop.

### 9.4 Sources

| Tier | Source | Permitted use |
|---|---|---|
| 1 | Training checklist written for the simulated engine, marked "Fictional, for demonstration" on every page | Operator steps |
| 2 | FAA handbooks, starting with FAA-H-8083-32B (Powerplant); FAA and EASA advisory material; airworthiness directives | Explanation and engineer guidance |
| 3 | Project fault cards: symptom, confirmation, likely causes, engineer checks and sources | Explanation and engineer guidance |
| 4 | NASA papers, including `DATA/Damage Propagation Modeling.pdf` | Background |
| 5 | Official accident reports and NASA ASRS reports | Examples of past events, never instructions |

- Every combination of sensor and fault type maps to a fault card. Related combinations may share one.
- Label each card "Not reviewed by an engineer" until a qualified person approves it. Record who and when.
- Record the source, version, date, licence and review status of every document.
- Do not load manufacturer manuals (AMM, FCOM, QRH or fault isolation manuals) without written permission.

### 9.5 Retrieval

- Split documents by section. Keep tables, step lists and warnings whole, and keep each warning with its step.
- Combine keyword and vector search, then rerank. Apply permissions, sensor, fault type and tier before searching, not afterwards.
- Cite the document, section and page, and open the source there in one click.
- Scope cached answers by session, role and document version.
- Keep documents, index and embedding model on the local machine.

**Evaluation:** write at least 150 questions, including short, misspelled and stressed ones such as "egt weird what do". Measure top-five retrieval, citation accuracy, unsupported claims, correct refusals and time. Compare keyword, vector, combined, and combined with reranking. One invented, altered or missing checklist step blocks release.

### 9.6 Gap to real use

Write `docs/certification-gap.md`. Cover electronic flight bag guidance (FAA AC 120-76E and the EASA equivalent), hazard assessment, approved manuals, certified data access and human factors testing. Present it as a list of gaps, not a claim of compliance.

## 10. Operations console

Replace Streamlit with Next.js and TypeScript. Keep Streamlit working until the new console passes its tests. Design for someone on a long shift: dense, calm and quick to scan. Use colour for status only, and never as the only signal.

| Page | Content | Release |
|---|---|---|
| **Fleet** | Engines ranked by urgency, filters, live updates, data freshness | v3.0 |
| **Engine** | RUL history and interval, sensor trends, anomaly timeline, SHAP, similar engines, the rule that fired | v3.0 |
| **Case** | Findings, objections, linked evidence, work-order review | v3.0 |
| **Replay** | Start, pause, speed, sensor-fault injection | v3.0 |
| **Planning** | Fleet schedule and a "what if we wait?" control | v3.2 |
| **Knowledge** | Document search, fault cards, review status | v3.2 |
| **Model health** | Coverage, drift, alert rate, versions | v3.2 |

- Explain that SHAP values show what influenced the model, not what caused a fault.
- Handle loading, empty, error, stale and disconnected states.
- Support keyboard use and meet WCAG 2.2 AA.

## 11. Event mode

Build `/event` on the same backend. A passer-by should understand it in ten seconds, and a visitor should finish the guided story in two minutes.

- **Control room:** a large-screen fleet view with a 3D cutaway engine, or a 2D version if time is short. Highlight the location of changing sensors, labelled as locations and not confirmed faults. Use an original or suitably licensed model, and credit it.
- **Guided story:** an engine degrades, an alert fires, the agents investigate, the visitor reviews the work order, and the screen reveals when the engine failed in the dataset. Show real agent output. Never script a disagreement.
- **Beat the AI:** the visitor chooses when to service a demonstration engine. Compare the visitor, v1's rules and v3 with the true failure cycle. Show v3's losses too. Label the score as a game, not a benchmark.
- **Break it:** the visitor freezes a temperature sensor, types "what to do" and gets a sourced answer. They then switch to a flight from a heavily worn engine and compare the response.
- **One agent or six?** Show the comparison from section 8.5.
- **Idle loop:** an automatic demonstration when nobody is using it.

**Venue requirements**
- Run everything on one laptop. Show Live, Recorded or Offline on every screen.
- Switch to recorded or retrieved content after a three-second provider timeout.
- Load nothing from another host. Store fonts, models and other assets locally.
- Send the browser only the readings up to the current cycle. The length of a series reveals the failure.
- Reset after 60 seconds idle.
- Support touch, large displays, strong contrast and reduced motion.

## 12. Security and privacy

- Use an established login library. Enforce the roles in section 5.2 on the server, for pages, live updates, search, cached answers and background jobs.
- Give each visitor a separate session that owns its data. Reset deletes it.
- Ask for no personal data. Keep visitors' questions in session memory only. Log event codes and timings, never text. Tell visitors that online questions go to the AI provider.
- Add rate limits, restricted CORS, input size limits, and dependency and secret scanning. Pin dependency versions.
- Keep an append-only audit log of decisions, agent actions and approvals.
- Make ingestion and jobs safe to repeat, with a visible list of failed jobs.
- Provide health checks, structured logs, database migrations, and a tested backup and restore.
- Until roles and limits exist, do not expose the API or dashboard publicly.

## 13. Targets and acceptance tests

### 13.1 Targets

These are goals, not results. Record the hardware used for each measurement.

| Requirement | Target |
|---|---|
| Alert to linked guidance on screen | Under 1 second |
| First **verified** answer to a typed question, online | Under 5 seconds. Loading messages do not count |
| Offline passage search | Under 1 second |
| Missed warnings on the holdout | No more than the RUL-only rule |
| 90% interval coverage | Report overall, by sub-dataset and by RUL band |
| Checklist steps matching the source | 100% |
| Continuous event operation | 4 hours without manual recovery |

### 13.2 Acceptance tests

| ID | Needed for | Test | Pass condition |
|---|---|---|---|
| A1 | v3.0 | Conflicting or invalid predictions | Every input combination names a rule. A CRITICAL engine stays CRITICAL when T50 drops out. Nothing with missing or stale input shows as healthy |
| A2 | v3.0 | Alerts without agents | With the provider down and 500 stand-in agent jobs queued, 50 test critical cases are all saved and shown within the alert target |
| A3 | v3.0 | Stale approvals | Two simultaneous approvals give one approval and one audit entry, and the other gets a conflict error. Approving an edited or expired order changes nothing |
| A4 | v3.0 for people; each agent when built | Permissions | Every cell in section 5.2 has an allow or deny test. A planted request for another engine is refused and logged, and returns no data |
| A5 | v3.0 | Protected data | Loading a holdout engine without a freeze record fails, in code and in CI. The files in section 3.4 are unchanged |
| A6 | v3.0 | Model bundle | Changing one threshold stops the worker from starting. Rolling back reproduces the earlier bundle's saved decisions |
| A7 | v3.0 | Leakage | Every test in section 6.3 that applies to C-MAPSS passes |
| A8 | v3.0 | Database loss | Stop Postgres for two minutes. The screen shows "Monitoring interrupted", no approval is accepted, and every reading is stored exactly once afterwards |
| A9 | v3.1 | In-flight claim | Results include worn engines with an injected sensor fault, with engine counts. The N-CMAPSS leakage tests pass |
| A10 | v3.1 | Verified answers | Answers seeded with a wrong number, unit, engine, citation or document version never reach the browser, even partly. Online and offline checklists are identical |
| A11 | v3.1 | Offline operation | Block outside traffic during the reference interaction and a document search. Both finish, and the browser makes no outside requests. Repeat with the guided story and Break it before the event |
| A12 | Any visitor access | Visitor sandbox | Session B gets "not found" for session A's cases, live updates and cached answers. Reset leaves no rows. No response contains the failure cycle before the visitor commits |
| A13 | Any visitor access | Privacy | Type a marker phrase, reset, then search the database, logs and traces. There are no matches |
| A14 | v3.2 | Agent value | The five-way comparison is published, and the decision rule in section 8.5 is applied |
| A15 | v3.2 | Event endurance | Four hours of continuous running, with a network loss and an AI outage along the way |

## 14. Delivery plan

### 14.1 Phases

Estimates are judgement, not measurement. They assume one full-time engineer using a coding agent, with no GPU.

| Release | Phase | Scope | Days | Main risk | Done when | Cut first |
|---|---|---|---:|---|---|---|
| **v3.0** | 1 | Safety fixes in the current app (section 15) | 2–4 | Rules shaped by known test failures | Section 15.3 passes | Nothing |
| | 2 | Split, bundles, models, policy, freeze, holdout | 7–12 | v3 does not beat the RUL-only rule | A1, A5, A6 and A7 pass; holdout opened once | Extra sequence model, adaptive interval |
| | 4 (core) | Database, ingestion, two workers, replay, roles | 7–11 | Queue and approval races | A2, A3, A4 and A8 pass | Tracing |
| | 7 (minimum) | Fleet, Engine, Case and Replay pages, one templated report | 5–8 | Scope growth | Alert to approved order works end to end | Phone layout |
| **v3.1** | 3 | N-CMAPSS DS02 and sensor-fault detector | 8–14 | Too few engines | A9 passes | In-flight RUL model |
| | 5 | Knowledge base, fault cards, in-flight view | 8–12 | No qualified reviewer for the cards | A10 and A11 pass | Documents beyond the FAA handbook |
| **v3.2** | 6 | One agent, then the team and the comparison | 12–18 | The team adds nothing | A14 passes | The team, the scheduler |
| | 7 (rest) | Planning, Knowledge and Model health pages | 3–5 | Low value to visitors | Page tests pass | All of it |
| | 8 | Event mode | 7–11 | Venue conditions | A12 and A13 pass; runs offline | 3D engine |
| | 9–10 | Hardening, documentation, rehearsal | 6–10 | Late faults | A15 passes | Nothing |

**Total:** 65–105 working days.

### 14.2 Shorter route for an earlier event

The full plan needs about 13 to 21 weeks. If the event is sooner, build v3.0, one agent and the guided story, with recorded output as a fallback. Make Break it work with simple rules for frozen and missing readings, one checklist and a few fault cards. Allow 37–58 working days, or about 8 to 12 weeks.

### 14.3 Phase report

End every phase with:

1. What was delivered
2. Evidence: commands run, test results and report files
3. What was written but not tested
4. Results that were worse than expected
5. Measured results, kept separate from future targets
6. Open risks and decisions needed

## 15. Phase 1: start here

**Goal:** the current application can no longer show a failing engine as healthy, lose an urgent result during an AI outage, or mix up visitors and engines.

Do not train models or call the Anthropic API in this phase. Use a stand-in client in tests. The application already starts without an API key. Keep it that way.

### 15.1 Steps

1. **Set up.** Create `feat/v3` from the baseline. Add `docs/V3_SPEC.md` and `CLAUDE.md`. Build the data with `python scripts/prepare_data.py`, then run the existing 12 tests. Each took about two minutes on two CPU cores.
2. **Protect the old files.** Add a test that checks the IDs in section 3.4.
3. **Stop overwriting v1's results (D15).** Put the results path in one setting. New runs write to `dashboard/results_v1_1.json`, through a temporary file that is then renamed. The API and dashboard read that file. If it is missing, they show "No current results". Never fall back to the v1 snapshot, because its decisions contain D1.
   - The old path appears in `main.py`, `api.py`, `dashboard/app.py`, `agents/mapie.py`, `agents/compute_shap.py` and `tests/test_agents.py`.
4. **Apply the interim policy (D1).** Implement section 7.2 in `agents/agent4_decision.py` as data, with rule IDs and a version.
   - **Watch for this:** `api.py:70-72`, `main.py:104-106`, `agents/agent4_decision.py:79-81` and `agents/agent5_orchestrator.py:62-64` count priorities with five fixed keys, so `UNKNOWN` raises `KeyError`. The colour maps and urgent filters at `dashboard/app.py:248,385,451,476` need it too.
5. **Check inputs before scoring (D1, D14).** Missing or non-finite values and unknown regimes set `data_quality` to `INVALID` and skip the models. Remove the fallback to the first threshold at `agents/agent1_anomaly.py:89`.
6. **Survive an AI outage (D9, part of D3).** Save the result with a templated report first. Then request the written report outside the event loop, with a timeout. A failure keeps the template, is logged, and never stops the stream. Reports for different engines share no history.
7. **Separate the chats (D2, D10).** Keep history per session, with a limit on messages and idle time. In Streamlit, use session state instead of the shared cache. In the API, the server issues the session ID.
   - Match engines only from an `engine_id` field, "engine 593" or "#593". If several are named, ask which one. Never read other numbers as engine IDs.
   - Limit CORS to configured origins.
8. **Rebuild the dashboard file.** Write a script that applies the interim policy to the saved v1 predictions and writes `dashboard/results_v1_1.json` with templated reports. It needs no model run and no API call.
   - Do not use `main.py` for this. It would call the paid API for 103 engines and could change `mlflow.db`.
9. **Correct the documents (D6, D7, D8).** Fix the README. Add a correction note at the top of `FIX_REPORT.md` and leave its original text unchanged.

Ask me before removing `mlflow.db` from the repository. It holds the hardcoded metrics and my Windows user path.

### 15.2 Expected results

These figures check the implementation. They do not show how well v3 performs.

| Check | Before | After |
|---|---|---|
| Saved dashboard results: CRITICAL, HIGH, MEDIUM, LOW, NONE | 10, 19, 33, 128, 517 | 10, 93, 15, 219, 370 |
| Engines flagged `MODELS_DISAGREE` | Not available | 56 |
| Replay of 567 engines: HIGH or CRITICAL with at least 10 cycles left | 237 | 567 |
| Same replay: rows marked NONE with 20 or fewer cycles left | 7,453 of 11,907 | 0 |
| T50 missing five cycles before failure: shown as healthy | 567 of 567 | 0 |
| AI outage with two critical engines: results saved | 0 | 2 |
| "Is engine 593 likely to fail within 10 cycles?" | Engine 10 | Engine 593 |

The 567 engines are v2's fit and validation engines, from `split_engines(train, 42)` in `scripts/prepare_calibration_split.py`. Write the replay as a script that saves its result to `reports/v3/phase1_interim_policy.json`. The saved-result counts must match exactly. Replay figures may shift slightly with hardware and library versions. If any differs by more than 1%, stop and explain why before continuing.

### 15.3 Done when

- The property tests in section 7.4 pass for the interim policy.
- Every row in section 15.2 matches, within the limits given there.
- Two chat sessions cannot see or clear each other's history.
- The existing 12 tests still pass.
- The files in section 3.4 are unchanged.
- Nothing has been pushed.

Then give the phase report and stop.

## 16. Documentation

- **README:** one-minute explanation, screenshots, architecture, results and limitations
- **Engineering report:** problem, method, experiments, failures and limitations
- **Technical records:** model cards, data sheets, short decision records, API reference and operations guide
- **Event kit:** 30-second, two-minute and ten-minute talks, likely questions with honest answers, setup checklist, recovery guide, one-page handout and a backup video

## 17. Sources

- [N-CMAPSS dataset paper](https://www.mdpi.com/2306-5729/6/1/5) and [NASA's earlier description](https://ntrs.nasa.gov/api/citations/20205001125/downloads/Run_to_Failure_Simulation_Under_Real_Flight_Conditions_Dataset.pdf), including sensor lists and DS02 units
- [NASA prognostics data repository](https://www.nasa.gov/ames/intelligent-systems/pcoe-2/pcoe-data-set-repository/), items 6 and 17
- [FAA Powerplant Handbook, FAA-H-8083-32B](https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/amt_powerplant_handbook.pdf)
- [FAA AC 120-76E, electronic flight bags](https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_120-76E_FAA_Web.pdf)
- [OWASP: AI agent security](https://cheatsheetseries.owasp.org/cheatsheets/AI_Agent_Security_Cheat_Sheet.html), [RAG security](https://cheatsheetseries.owasp.org/cheatsheets/RAG_Security_Cheat_Sheet.html) and [spending limits](https://api-security.owasp.org/editions/2023/en/0xa4-unrestricted-resource-consumption/)
- [scikit-learn: avoiding data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
