# Sensor-fault paper: evaluation protocol

| | |
|---|---|
| **Status** | Revised 22 December 2026 after the external review of Steps A and B (section 10). Fixed before any sealed data is opened (R18). Awaiting the owner's approval |
| **Governs** | Amendment 2 Steps C and D (`docs/V3_SPEC_AMENDMENT_2.md`) |
| **Code** | `backend/turbine/fault_protocol.py` (noise, faults, false-alarm budget), `training/check_noise.py` (noise audit) |
| **Data** | Simulated (NASA N-CMAPSS and, for one external check, the Zenodo AGTF30 set). Not for flight use |

Changing anything below after a sealed file is opened makes that file's result exploratory, and the
change and its reason go in the "Changes" section at the end.

## 1. Questions

1. How do detection, isolation and false alarms change as realistic measurement noise is added?
2. How often is engine wear called a sensor fault, and how often is an injected fault called wear or "cannot tell"?
3. Does abstaining ("cannot tell") buy a lower wrong-sensor rate, and at what cost in coverage?
4. How does the detector compare with simple baselines at the same false-alarm budget?

## 2. Data

From `reports/v3/noise_audit.json` (development rows only; no test array was read). Noise ratio is the
estimated white-noise sigma over the sigma 65 dB would give; it is an upper limit.

| File | Wear that changes | Development engines | Flight hours | Noise ratio to 65 dB | Role |
|---|---|---|---|---|---|
| DS01 | HPT efficiency | 6 | 1,363 | 0.02-0.38 | **Development**; its test units sealed |
| DS02 | HPT and LPT | 6 (2, 5, 10, 16, 18, 20) | 1,462 | 0.03-0.48 | **Development**; test units 11, 14, 15 **spent** |
| DS03 | HPT and LPT | 9 | 1,548 | 0.02-0.38 | **Development**; its test units sealed |
| DS05 | HPC | 6 | 1,209 | 0.02-0.38 | **Development**; its test units sealed |
| DS06 | LPC and HPC | 6 | 1,183 | 0.02-0.38 | **Development**; its test units sealed |
| DS04 | Fan | 6 | 1,772 | 1.01-1.49 (**noisy**) | **Sealed**, whole file: unseen fan wear, the one file with noise |
| DS07 | LPT only | 6 | 1,208 | 0.02-0.38 | **Sealed**, whole file: LPT wear on its own |
| DS08a | All ten health parameters | 9 | 1,357 | 0.02-0.39 | **Sealed**, whole file: wear in every component |
| DS08c | All ten health parameters | 6 | 1,194 | 0.03-0.43 | **Sealed**, whole file |
| DS08d | Not known | - | - | - | **Left out**: the Kaggle copy is truncated by 32 bytes and will not open |

Development has 33 engines and about 6,800 flight hours, all noise-free. Only DS04 carries noise; noise in
every other experiment is added by `fault_protocol.add_noise`.

**Checksums.** The SHA-256 of every readable file, sealed ones included, was recorded in
`reports/v3/noise_audit.json` before any sealed data was used for anything. The final-test script checks them
and refuses a file whose hash differs.

**DS04 tests two things at once:** its own noise and fan wear, which no development file contains. It is scored
at its native noise and again with 1x noise added, and reported as "unseen fan wear", not as a pure noise test.

Rules:

- **Inputs:** flight conditions `W` (alt, Mach, TRA, T2) and the 14 measured sensors `X_s` only. Never health
  parameters `T`, virtual sensors `X_v`, RUL `Y`, health state, unit, cycle or flight class. The loader refuses them.
- **Labels for scoring only:** unit and cycle for grouping; health state (`hs`) to pick healthy training
  flights and to score confusion with wear; health parameters only to describe each file's fault modes.
- **Residual model:** trained on healthy flights only (`hs` = 1), chosen by the label, never using it as an
  input. This fixes F13 (the v3.1 estimator learned from worn flights) and keeps wear visible to the
  remaining-life link.
- **Split by engine.** Every synthetic copy of a flight stays with its engine.
- **Development engines: 5-fold cross-validation grouped by engine and stratified by file** (no fixed split;
  33 engines are too few). Seed 20261223.
    - *Cross-fitting:* every engine's residuals come from a model that never saw that engine.
    - *Thresholds:* set on out-of-fold residuals of fault-free flights, never on the engines they are measured on (F6).
    - *Model selection:* leave one development file out at a time, so each choice is tested on a wear type it
      did not train on.
    - *Final model:* retrained on all 33 engines, keeping the out-of-fold thresholds.
- **Sealed** files and units are opened once, after the freeze in Step D, by a script that refuses to run twice.
- **Spent:** DS02 test units 11, 14 and 15 (used for `flight-v3.1.0`). They may only rescore unchanged frozen
  models, logged as a post-freeze baseline run (R17).
- **External check:** one AGTF30 subset (Zenodo 10.5281/zenodo.24294565, CC BY 4.0, not peer reviewed),
  normalised on its own development engines, downloaded only with the owner's approval.

## 3. Noise

Gaussian noise with a **fixed sigma per sensor**, added to the 14 sensors only (the flight conditions are
recorded data and already noisy).

| Level | Sigma per sensor |
|---|---|
| none | 0 (DS02-like data; labelled "noise-free") |
| 65 dB | 10^(-65/20) x the sensor's RMS, as N-CMAPSS describes |
| 0.5x, 1x, 2x | that multiple of Kobayashi & Simon: 0.75% (temperatures), 0.5% (pressures), 0.25% (shaft speeds) of the value at maximum power; fuel flow 1% (**assumed**; they give none) |

The value at maximum power is approximated by the 99.5th percentile of each sensor, and the RMS from the
development rows, both taken as the median over the five development files in `reports/v3/noise_audit.json`
(`fault_protocol.reference`). At 1x this gives, for example, 14.3 degR on T48, 2.0 psia on Ps30 and 22 rpm on Nc.

Noise is added on top of files that already carry noise (DS04-like) without removing it first; the audit
records which files these are.

## 4. Faults

One fault per faulty flight, on one random sensor, with a random sign.

| Type | Shape |
|---|---|
| bias | a step of the size |
| drift | reaches the size after 10 minutes and keeps growing |
| spike | 5 single-second spikes of the size, within 10 minutes |
| noise | extra Gaussian noise with SD equal to the size |
| stuck | holds the value at the fault start |
| missing | no reading from the fault start |

Sizes are absolute, so the same fault is the same size at every noise level:

- **in noise sigma:** 0.5, 1, 2, 3 and 5 times the 1x Kobayashi sigma;
- **in % of the maximum-power value:** 0.5, 1, 2, 3 and 5%.

Every result also states the size in the sensor's spread (R16). A fault starts between 10 and 30 minutes
before the end of a flight of 40 minutes or more, and in the second quarter of shorter flights. Seeds are fixed
in the scripts.

## 5. Detector settings

- **Warm-up: on for every new detector**; off only to reproduce v3.1. No model decision until the trailing
  window is full; the missing and frozen rules apply from the first second (F8). Length chosen on development
  data from 60, 120 and 300 seconds, by the lowest out-of-fold false-alarm rate at equal detection.
- **What is counted:** alarm *episodes*. Alarms within one flight are merged into one episode. Rates are per
  **engine flight hour**, never per fleet.
- **False-alarm budget: 1 episode per 100 engine flight hours** (the primary point), split equally between
  the detector's three statistics. 1 per 10 and 1 per 1,000 are reported as a curve with wide intervals: about
  6,800 development hours give only about 7 calibration events at 1 per 1,000, so that threshold is unstable.
  Operational monitoring would need a stricter budget than any public dataset can calibrate; no industry
  figure is quoted.
- **Thresholds are calibrated on all fault-free flights, worn ones included,** at each noise level. False-alarm
  rates on healthy and worn flights are reported separately; the worn rate is the main measure of confusion
  with wear.
- Every threshold, the estimator and its size are chosen on development engines only.

## 6. Baselines

All run on the same flights, noise and faults, at the same false-alarm budget:

1. **PCA** on standardised sensors and conditions, with the squared prediction error (SPE) for detection and
   reconstruction contributions for isolation.
2. **Autoencoder** with the same inputs, residual per sensor.
3. **Per-sensor regression:** each sensor estimated from the flight conditions only.
4. **CUSUM** on the healthy-baseline residuals, one per sensor.
5. **Linear leave-one-sensor-out bank (analytical redundancy).** Kobayashi & Simon's Kalman-filter bank
   needs an engine model, which N-CMAPSS does not provide; the paper says so and cites it as the model-based
   method that could not be reproduced. It is never called a Kalman bank.

**Equal tuning budget:** each baseline gets the same tuning effort as the detector (the same cross-validation,
the same number of settings tried, the same false-alarm calibration).

## 7. Measures

Each at the fixed false-alarm budget, by noise level, fault type and size:

- **False-alarm episodes per engine flight hour** on fault-free flights, healthy and worn separately.
- **Detection rate** and **median detection delay** (seconds).
- **Isolation:** correct sensor, wrong sensor and "cannot tell", and an accuracy-against-coverage curve made
  by varying the confidence needed to name a sensor.
- **Confusion with wear:** fault-free worn flights (`hs` = 0) that raise an alarm or name a sensor; injected
  faults on worn flights that are missed or answered "cannot tell", against healthy flights.
- **Statistics:** engine-level bootstrap 95% intervals (2,000 resamples); the number of independent engines
  next to every figure (R14).
- **Records:** every scored flight and fault is saved as one row (file, engine, flight, length, noise level,
  sensor, type, size, start, finding), so any interval can be recomputed without rescoring. The v3.1 scoring kept
  only totals, which forced flight-level intervals in Step A.

## 8. Primary result

Fixed now, so no metric is picked after the results are seen:

> **Detection rate at 1 alarm episode per 100 engine flight hours, at 1x noise, over the whole fault grid,
> against the best baseline, paired by flight, with an engine-clustered bootstrap 95% interval.**

Everything else is secondary and is labelled so.

**Remaining-life question carried over from C-MAPSS** (where no fresh engines are left): "wasted life at a
fixed number of missed warnings, paired by engine", measured once on the sealed test units in Step D. On
C-MAPSS it stays a pointer: at equal wasted life v3 missed fewer engines than v2, but the interval only just
excludes zero at 17 cycles and includes it at 16 (`reports/v3/posthoc_paired.json`).

## 9. Final test and what may be claimed

- After the freeze, one run on the sealed files with the frozen detector and baselines, logged in
  `reports/v3/evaluation_log.csv`. Results are reported whether better or worse.
- **False alarms carry over** if the sealed rate's 95% interval includes the budget.
- **"Better than a baseline"** needs a paired engine-bootstrap interval of the difference that excludes zero.
- **Wrong-sensor rate** is always given with its upper 95% limit and the "cannot tell" rate beside it.
- No first-of-its-kind claim before the literature check in Amendment 2, section 5.1.
- **A bug found after a sealed file is opened** is fixed and logged, and both the old and the fixed results
  are reported, as was done for v3.1.
- Results on noise-free data are labelled "noise-free"; nothing is claimed about real aircraft.

## 10. Decisions taken

Adopted on 22 December 2026 from the external review of Steps A and B, which the owner passed on for action:

1. False-alarm budget: 1 episode per 100 engine flight hours; curve at 1 per 10 and 1 per 1,000.
2. The Kalman-filter bank is replaced by the linear leave-one-sensor-out bank, named honestly.
3. DS08a and DS08c are sealed as a third final test (wear in every component, 15 engines).
4. DS08d is left out unless an intact copy matches on two independent sources.
5. Order: Step C, then Step D's freeze and one-time run, then Step E; the paper is written last.

## Changes

None yet.
