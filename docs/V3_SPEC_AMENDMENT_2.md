# TurbineAgent v3: Specification Amendment 2

| | |
|---|---|
| **Repository** | `Adnan082/NASA_Turbine_Engine`, branch `feat/v3` |
| **Reviewed commit** | `cbb89c8` (pushed state on 22 December 2026). The owner's unpushed Phase 3 test-results commit was not reviewed |
| **Applies to** | `docs/V3_SPEC.md`. Where they conflict, this file wins |
| **Approves** | **Step A only** (section 6). Stop after it and report |
| **Status** | Simulated research and demonstration project. Not for operational or flight use |

## 0. Instructions for Claude Code

1. Save this file as `docs/V3_SPEC_AMENDMENT_2.md`. Update `CLAUDE.md`: name this file, the current step (Step A), and rules R12–R18 in one line each.
2. Reread `docs/V3_SPEC.md`, this file and `CLAUDE.md` at the start of every step and after any context reset.
3. Commit locally in small steps. **Do not push, merge, deploy or open a pull request.** The owner pushes.
4. Do not start Steps B onwards until the owner approves Step A's report.
5. Every number you write in a report, README or paper must come from a committed script that writes to `reports/` (R5).
6. Separate what you ran from what you only wrote. Never claim a test you did not run.
7. If this file conflicts with the code or the committed reports, stop and explain before choosing.

## 1. Why this amendment exists

An external review of Phases 1–3 checked the progress report against the committed JSON reports. The process (split before preprocessing, freezes, evaluation log, recorded amendments) is sound and stays. The headline claims go further than the evidence. These findings were confirmed in the committed files:

| ID | Finding | Evidence |
|---|---|---|
| F1 | **"v3 missed 0 of 81, v2 and the v1 recipe missed 49" compares rules as well as models.** `whole_systems` scores v2 and the retrained v1 recipe through v1's rules. v3 uses the RUL-only rule. The shipped policy block is identical to the RUL-only block. v3's own predictions under v1's rules miss 10 of 81. v2's predictions under the RUL-only rule were never scored. | `reports/v3/holdout.json`, `training/evaluate_holdout.py:158` |
| F2 | **Zero misses is close to guaranteed by the rule.** v3's error in the last 30 cycles is 4.4 cycles, so a miss needs a prediction above 20 at 10 cycles left. Mean useful life wasted (21.7) roughly equals the trigger. One threshold gives one point, not a comparison. | `holdout.json` |
| F3 | **The holdout RMSE (11.32) is not comparable with published C-MAPSS results.** It averages 20,390 windows, 12,209 of them in the capped 100–125 band. The literature reports last-cycle RMSE on the test engines. | `holdout.json` |
| F4 | **Prediction ranges fail where they matter.** Coverage in the 60–100 band was 78% on the holdout and 72% on the test engines, against 90%. On validation, the model over-predicts remaining life by 3 to 10 cycles in that band, which is the unsafe direction. | `holdout.json`, `validation.json` |
| F5 | **"800 rules, none better" had almost no power.** The RUL-only rule missed 1 of 49 policy-validation engines, leaving no room to improve. The correct statement is "no evidence that the anomaly detector helps". The distance detector flags 37% of windows in the 100–125 band against 4% in early life. | `validation.json` |
| F6 | **Detector thresholds were set and scored on the same two validation engines (10, 20).** Only the test result counts. | `flight_validation.json` |
| F7 | **The false-alarm rate is too high to use.** 12 of 202 clean test flights: 95% interval 3.1–10.1% per flight. At 5.9%, an engine has about a 70% chance of a false alarm in 20 flights. | Progress report |
| F8 | **"False alarms at take-off" is wrong.** N-CMAPSS covers climb, cruise and descent above 10,000 ft only. Alarms at row 0 are a start-up artefact of a trailing window with too few readings. This is a detector bug. | `flight_validation.json` (`detected_at: 0`) |
| F9 | **"Never blamed the wrong sensor" needs an interval and the abstention rate.** About 0 of 327 gives a 95% upper limit near 1.1%, before allowing for all faults coming from 3 engines. | Progress report |
| F10 | **Fault sizes are stated in standard deviations over whole flights,** which include the flight-profile variation. The claim that they are "far below published fault sizes" is not established until they are converted to % of reading and to noise σ. | `backend/turbine/sensor_faults.py:22-28` |
| F11 | **DS02 has no detectable measurement noise; DS04 matches 65 dB.** The project's own measurement. Both are quieter than NASA's sensor-fault studies. | Research report |
| F12 | **The wear check is true by construction.** N-CMAPSS changes health parameters between flights. In DS02 only HPT efficiency and LPT efficiency and flow vary, so the detector has seen one kind of wear. | `flight_wear_check.json` |
| F13 | **It is unknown whether the sensor estimator was trained on healthy flights only or on all flights.** If on all, it may partly explain wear away, which weakens any later link to remaining life. Find out and record it. | — |
| F14 | **The two datasets cannot feed each other.** The remaining-life model lacks 9 of its 16 sensors in N-CMAPSS, and the detector needs per-second data C-MAPSS lacks. | Progress report |

### 1.1 Corrections to the research report

| Claim | Correction |
|---|---|
| Kobayashi & Simon noise is "proportional to the reading" | Their σ is 0.25% (spool speeds), 0.5% (pressures) and 0.75% (temperatures) **of each sensor's trimmed value at maximum power**. It is a fixed σ per sensor, so relative noise is larger at cruise. Implement it as fixed σ, not proportional |
| Wf noise about 1% | Kobayashi & Simon give no fuel-flow noise (they treat it as an actuator). Label 1% as an assumption |
| Published fault sizes | Supported: their smallest isolable biases were 1.6% to 6.7% of the maximum-power value |
| AGTF30 data card says only DS04 is noisy | Not verified. Measure every N-CMAPSS file yourself |
| AGTF30 v1.1 date | Published 27 November 2026, modified 30 November 2026 |
| ProDiMES noise table | Not verified. Check against the PDF before quoting, or drop it |
| No public sensor-fault protocol exists | Overstated. See section 5.1 |

## 2. New rules

- **R12. Compare like with like.** A model comparison uses the same rule; a rule comparison uses the same predictions. Never report a headline that changes both.
- **R13. Report curves, not single points,** for any decision rule: missed warnings against useful life wasted, across thresholds.
- **R14. Every rate has an engine-level interval.** Use engine-level bootstrap or Clopper–Pearson, and state the number of independent engines next to the number of samples.
- **R15. Detection results are reported at a fixed false-alarm budget,** stated per flight hour, with detection delay.
- **R16. Fault sizes are stated three ways:** in noise σ, in % of reading, and in the sensor's spread. Results on noise-free data are labelled "noise-free".
- **R17. Spent data stays spent.** Already used: the C-MAPSS holdout (81), the 707 test engines (for v3), and N-CMAPSS DS02 test engines 11, 14 and 15. They may be used again only to score **unchanged** frozen models or baselines, logged as "post-freeze baseline run". They may never choose anything.
- **R18. Write the protocol before opening sealed data.** Metrics, false-alarm budget, fault grid, noise levels and pass rules go in a committed file first.

## 3. Changed priorities

The original spec spent too much on product and too little on evaluation. In order of value:

1. Correct the claims and add the missing baselines (Step A)
2. Fix noise and faults, and unify on N-CMAPSS (Steps B–C)
3. Paper evaluation and write-up (Step D)
4. A small live system (Step E)
5. RAG and one agent (Step F)
6. Event mode, kept small (Step G)

**Cut unless time remains:** the six-agent team (build only if the single-agent comparison in spec section 8.5 is run and won), the 3D engine, the Planner and scheduler, and the full Next.js console. Streamlit is acceptable for the portfolio.

## 4. Data plan

### 4.1 C-MAPSS

- Keep v3 as the comparison with the published C-MAPSS literature. Report last-cycle RMSE and NASA score on the 707 test engines as the comparable figure.
- No new fleet model is trained on C-MAPSS for publication. If one is, it needs a new test set, and none is left except the 24 demonstration engines, which stay reserved.

### 4.2 N-CMAPSS

1. **Measure noise first,** on development rows only, for every file. Do not open test arrays.
2. **Develop on** DS01, DS03, DS05 and DS06 (development units). Keep their test units sealed.
3. **Seal completely:** DS04 (the noisy file) and DS07 (unseen LPT fault). Check DS08's contents and noise before assigning it.
4. **Already spent:** DS02 test units 11, 14 and 15. DS02 development units may be used for development.
5. **Inputs allowed:** flight descriptors (`W`) and measured sensors (`X_s`) only. Never health parameters, virtual sensors, RUL, health state, unit, cycle or flight class. The loader must refuse them.
6. Split by engine. Injected-fault copies stay with their source engine.
7. Confirm file sizes before downloading, and ask the owner for anything over 1 GB.

### 4.3 External check

The Zenodo AGTF30 dataset (DOI 10.5281/zenodo.24294565; 480 engines, 336/144 split, CC BY 4.0, about 106 GB, not peer reviewed) is sealed for one final check of the frozen detector. Download one subset only, with the owner's approval. Normalise it separately from N-CMAPSS.

## 5. The paper track

### 5.1 Closest work

Read these before writing any novelty claim. Then run a Google Scholar search for "N-CMAPSS" together with "sensor fault".

- **Turbofan Sensor-FDI-Bench** (Yildirim, Bolemant, Noethen, DLR; PHM Society European Conference 2026; DOI 10.36001/phme.2026.v9i1.4966). A synthetic steady-state cruise-snapshot benchmark with degradation and step, drift and stochastic sensor faults. The main novelty threat. Confirm from the full paper how it differs from this work.
- **Sahin, Zenodo 25015744** (December 2026, submitted, not peer reviewed). Maintenance-visit confounding; includes a residual CNN on DS02. Read its result tables.
- **PRIME** (Computer Modeling in Engineering & Sciences, 2026, doi 10.32604/cmes.2026.083272). Residual disentanglement on C-MAPSS and N-CMAPSS.
- **Lövberg, PHM 2021 data challenge.** Healthy-baseline network from flight conditions to the 14 sensors at 0.1 Hz, residuals fed to the RUL model.
- **Kobayashi & Simon, NASA/TM-2004-213203.** Bank of Kalman filters for sensor faults; noise levels; isolable bias sizes.
- **GE patent US 6598195B1.** The consistency approach the detector resembles. Present the detector as part of this family.
- **Javanmardi & Hüllermeier, conformal prediction for RUL** (split conformal, CQR, non-exchangeable variant).

### 5.2 Framing

Do not claim "a new sensor-fault detector". Claim, if the results hold:

1. A measured noise audit of all N-CMAPSS files
2. An open sensor-fault injection protocol on 1 Hz flights with recorded flight profiles
3. How often engine wear is called a sensor fault, and the reverse, measured against true health parameters, with abstention

### 5.3 Minimum experiments

| Element | Requirement |
|---|---|
| Noise | Sweep: 0, 65 dB, 0.5×, 1× and 2× Kobayashi levels (fixed σ per sensor). Fuel flow labelled as assumed |
| Faults | Bias, drift, spike, extra noise, stuck, missing. Sizes in noise σ (0.5 to 5) and % of reading (0.5% to 5%) |
| Detection | Fixed false-alarm budget per flight hour; detection rate and delay per fault type and size |
| Isolation | Accuracy against coverage curve (abstention) |
| Confusion | Worn fault-free flights called sensor faults; injected faults called wear or "cannot tell" |
| Baselines | PCA with SPE and contributions; autoencoder; per-sensor regression; Kalman-filter bank or simplified equivalent; CUSUM on residuals |
| Statistics | Engine-level intervals; number of independent engines on every figure |
| Final test | One frozen run on sealed DS04, DS07, development-subset test units, and one AGTF30 subset |
| Release | Code, injection protocol and seeds |

### 5.4 Venues

Primary: Annual Conference of the PHM Society 2027 (listed for 27–29 September 2027; confirm dates and deadlines on the official site; in 2025 abstracts were due in May and full papers in late June). Alternatives: IEEE PHM 2027 (Karlsruhe, 1–4 June 2027), the International Journal of PHM later. Post a preprint on arXiv.

## 6. Step A: correct the record (approved now)

**Goal:** the published claims match the evidence, and the missing baselines exist. No new model is trained. No sealed data is opened.

### 6.1 Tasks

1. **Push nothing.** Confirm the local Phase 3 commit exists and list it in the report for the owner to push.
2. **Post-freeze baselines (R12, R17).** Write `training/posthoc_baselines.py`. On the spent C-MAPSS holdout, using **frozen** predictions only:
   - v2's original weights under the RUL-only rule
   - the retrained v1 recipe under the RUL-only rule
   - v3 under v1's rules (already known: 10 misses; recompute)
   Log one line in `reports/v3/evaluation_log.csv` with reason "post-freeze baseline run; nothing chosen from it". Write `reports/v3/posthoc_baselines.json`.
3. **Decision curves (R13).** For v1-recipe, v2 and v3 predictions, sweep the RUL trigger from 5 to 40 cycles. For each: missed warnings, mean and median useful life wasted, early interventions, alerts per 1,000 cycles. Write `reports/v3/decision_curves.json` and a plot.
4. **Intervals (R14).** Add engine-level bootstrap 95% intervals (at least 2,000 resamples) to every rate and RMSE in `holdout.json`, `flight_validation.json` and the Phase 3 test results, as new files. Do not edit frozen report files.
5. **Comparable accuracy (F3).** Report, as new files: last-cycle RMSE and NASA score on the 707 test engines (already computed; restate clearly), and holdout RMSE split into windows with true RUL ≤ 125 uncapped and the capped 100–125 band.
6. **Fault sizes (F10, R16).** Compute, for every injected fault already scored, its size as % of reading and in the spread of the sensor. Write `reports/v3/fault_sizes.json`. Do not rescore anything.
7. **Estimator training data (F13).** Read the training code and record whether the sensor estimator used healthy flights only or all flights. If all, say so.
8. **Correct the documents.**
   - Progress report and README: replace "0 vs 49" with the like-for-like table from task 2; call the shipped policy "the RUL-only rule"; replace "take-off" with "first minute of the recording (start-up artefact)"; add intervals to every rate; label the detector results "noise-free, 3 test engines"; say the anomaly detector has "no evidence of benefit".
   - Research report: apply every correction in section 1.1.
   - Add a "Corrections, 22 December 2026" note at the top of each document rather than silently rewriting.
9. **Housekeeping.** Ask the owner before removing `mlflow.db` (it contains a Windows user path).

### 6.2 Done when

- `posthoc_baselines.json`, `decision_curves.json`, the interval files and `fault_sizes.json` exist and are produced by committed scripts.
- No frozen report file has changed (check git diff on `reports/v3/*.json` except new files and the evaluation log).
- The README and progress report make no claim from section 1 in its old form.
- All existing tests pass, and the protected-file test passes.
- Nothing has been pushed.

### 6.3 Report

Use spec section 14.3. Add one paragraph answering: **does v3's model, not its rule, improve decisions?** State the answer from task 2 and task 3, even if it is "no measurable difference".

## 7. Later steps (need approval)

| Step | Work | Done when | Time |
|---|---|---|---|
| **B** | Noise audit script (`training/check_noise.py`) on every N-CMAPSS file's development rows; new fault injector (fixed-σ noise, sizes per R16, full fault set); detector start-up wait (no decision until the trailing window is full); false-alarm budget per flight hour; protocol file `docs/paper_protocol.md` committed (R18) | Noise table for all files; protocol committed before any sealed file is opened | 1–1.5 weeks |
| **C** | One healthy-baseline residual model on N-CMAPSS development units (trained on healthy flights only, using the health-state label for selection, never as input); detector rerun across the noise sweep with all baselines; RUL model on per-flight residual summaries, trained with random sensor masking; measure RUL error with the flagged sensor removed (the detector-to-RUL link). Calibrate prediction ranges by predicted band or with CQR; at least 85% in every band on validation | Validation results for every row of section 5.3; masking link measured | 2.5–3.5 weeks |
| **D** | Freeze; one run on sealed DS04, DS07, development-subset test units and one AGTF30 subset; write the paper | Frozen results reported with intervals; draft complete | 3–4 weeks |
| **E** | Phase 4, small: replay, Postgres, alert worker, approvals, roles; minimal pages (fleet trend chart in EGT-margin style with alert bands, engine page, in-flight replay). Acceptance tests A1–A8 that apply | End-to-end replay to approved work order | 2 weeks |
| **F** | Phases 5–6, small: fault cards and RAG with exact checklist rendering; one investigator agent; the comparison in spec section 8.5 against a no-tools prompt and a matched-budget single agent. Build the team only if the owner approves after that result | Comparison published, including if the agent loses | 2 weeks |
| **G** | Event mode, small (guided story, Beat the AI, Break it with the noisy detector); hardening; four-hour rehearsal | A11–A15 that apply pass | 1.5 weeks |

If the paper matters more than the event, finish A–D before E. If the event comes first, do A, E, then a short version of B.

## 8. Industry practice to follow

Design the live system like real engine health monitoring:

- Per-flight **deltas** of key parameters (EGT, fuel flow, core speed) against a healthy baseline model, corrected to reference conditions.
- **Smoothing and persistence** before alerting, to control false alerts.
- **Comparison across the fleet** (in simulation: across engines on similar flights).
- An explicit **alert budget**, and a **person** deciding on every alert.

## 9. Claims that must never appear

- That v3's model, rather than its rule, removed missed warnings, unless task 2 shows it.
- Detector rates without "noise-free" and the number of engines.
- "Take-off" alarms.
- Any first-of-its-kind claim before section 5.1 is complete.
- Any statement that the system suits real aircraft.
