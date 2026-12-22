# TurbineAgent v3: Amendment 2, Steps A and B report

| | |
|---|---|
| **Date** | 22 December 2026 |
| **Branch** | `feat/v3`. Step A is pushed (up to `0d08c5c`); Step B is 7 local commits (up to `d555a2b`) |
| **Applies** | `docs/V3_SPEC_AMENDMENT_2.md`, Steps A and B |
| **Status** | Both steps done. Step C waits for the owner's decisions in section 5 |
| **Data** | Simulated (NASA C-MAPSS and N-CMAPSS). Not for operational or flight use |

Every number below comes from a committed script that writes to `reports/v3/`. Brackets are 95% intervals.

## 1. Headline: does v3's model, not its rule, improve decisions?

**At the shipped trigger, no.** Under the same RUL-only rule (warn when predicted RUL is 20 or less), all three
models miss **0 of 81** holdout engines. v2 wastes 1.6 cycles less life than v3 (0.8 to 2.5). The old "0 vs 49"
headline came entirely from the rule.

**Along the trigger curve, v3 looks better.** v3 reaches zero misses at a trigger of 15, wasting 16.3 cycles on
average. v2 and the v1 recipe need a trigger of 20, wasting 20.1 and 22.7. That suggests about 4 cycles of life
saved per engine, but it is read off spent engines with nothing chosen from it, so it is a pointer only.

## 2. Step A results (correct the record)

### 2.1 Same rules for every model (R12), 81 spent holdout engines

| Model | RMSE, all cycles | RUL-only: missed | RUL-only: life wasted (cycles) | v1's rules: missed |
|---|---|---|---|---|
| v3 (fleet-v3.1.0) | 11.32 (10.0-12.8) | 0 | 21.7 (20.7-22.8) | 10 |
| v2 original weights | 12.18 (10.9-13.7) | 0 | 20.1 (19.0-21.3) | 49 |
| v1 recipe, retrained | 18.15 (16.5-19.9) | 0 | 22.7 (21.0-24.7) | 49 |

- v2's scaling and thresholds used some holdout engines, which may flatter it.
- Zero misses in 81 engines still allows a true miss rate up to 3.6% (one-sided 95%).
- Logged as a "post-freeze baseline run; nothing chosen from it" (R17). The script was rehearsed on the 49
  validation engines first, and it checks that the shipped policy and a plain threshold rule give identical results.

### 2.2 Decision curves (R13), trigger swept 5 to 40 cycles

| Trigger | v3: missed / wasted | v1 recipe: missed / wasted | v2: missed / wasted |
|---|---|---|---|
| 10 | 39 / 10.2 | 40 / 11.3 | 49 / 9.3 |
| 12 | 15 / 12.9 | 16 / 14.2 | 29 / 11.6 |
| 14 | 4 / 15.2 | 10 / 16.4 | 17 / 13.3 |
| 15 | **0** / 16.3 | 4 / 17.4 | 9 / 14.4 |
| 18 | 0 / 19.9 | 2 / 20.8 | 3 / 17.4 |
| 20 | 0 / 21.7 | **0** / 22.7 | **0** / 20.1 |

Plot: `reports/v3/decision_curves.png`.

### 2.3 Accuracy that can be compared (F3)

- **707 test engines, last cycle** (the figure papers use): v3 12.55 (11.6-13.5); published v2 14.08, v1 17.58.
- **Holdout, only cycles with at most 125 true cycles left:** v3 12.79, v2 13.55, v1 recipe 18.85. Half the
  holdout's cycles have a label capped at 125.

### 2.4 Prediction ranges (F4)

The 90% ranges cover 91.5% (89.1-93.6) of holdout cycles overall, but **78.2% (72.4-83.7)** when 60 to 100 cycles
remain, where the model also over-predicts remaining life.

### 2.5 Sensor-fault detector (flight-v3.1.0), noise-free data, 3 test engines

| | Test engines 11, 14, 15 |
|---|---|
| Faults found | 333 of 404, 82% (78-86%) |
| Correct sensor named | 327 of 404, 81% (77-85%) |
| Named sensors that were wrong | 0 of 327 (at most 1.1%) |
| "Cannot tell" | 6 of 333 detected |
| Clean flights with a false alarm | 12 of 202, 5.9% (3.1-10.1%) |
| Chance of 1 or more false alarms in 20 flights | about 70% (47-88%) |

- Intervals are exact binomial and treat flights as independent. All flights come from 3 engines, so the real
  uncertainty is larger. The scoring script kept only totals, so no engine-level bootstrap was possible beyond a
  rough 3-engine one.
- 7 of the 12 false alarms came in the first minute: a start-up bug (F8), not take-off.

### 2.6 Fault sizes (F10)

The faults were **0.02% to 2.5%** of each sensor's mean reading. Kobayashi & Simon's smallest isolable biases were
1.6% to 6.7%. Against 65 dB noise they would be 0.4 to 43 noise sigma, but DS02 has no noise.

### 2.7 Estimator training data (F13)

The sensor estimator was trained on **all flights** of DS02 units 2, 5, 16 and 18, worn ones included. It may
partly treat wear as normal.

## 3. Step B results (noise, faults, protocol)

### 3.1 Noise audit of every N-CMAPSS file (development rows only; no test array read)

| File | Wear that changes | Dev engines | Flight hours | Noise vs 65 dB |
|---|---|---|---|---|
| DS01 | HPT efficiency | 6 | 1,363 | 0.02-0.38 |
| DS02 | HPT, LPT | 6 | 1,462 | 0.03-0.48 |
| DS03 | HPT, LPT | 9 | 1,548 | 0.02-0.38 |
| DS04 | Fan | 6 | 1,772 | **1.01-1.49 (only noisy file)** |
| DS05 | HPC | 6 | 1,209 | 0.02-0.38 |
| DS06 | LPC, HPC | 6 | 1,183 | 0.02-0.38 |
| DS07 | LPT | 6 | 1,208 | 0.02-0.38 |
| DS08a | All ten health parameters | 9 | 1,357 | 0.02-0.39 |
| DS08c | All ten health parameters | 6 | 1,194 | 0.03-0.43 |
| DS08d | - | - | - | **Unreadable: the Kaggle copy is truncated by 32 bytes** |

Method: white-noise sigma within flights from the second difference (robust SD / sqrt 6), against
10^(-65/20) x RMS. It is an upper limit, because real fast changes in the signal also count.

### 3.2 Built

- **Noise:** fixed sigma per sensor (Kobayashi & Simon: 0.75% temperatures, 0.5% pressures, 0.25% speeds of the
  maximum-power value; fuel flow 1%, assumed). Levels: none, 65 dB, 0.5x, 1x, 2x. The maximum-power value is
  approximated by each sensor's 99.5th percentile, as the median over the five development files. At 1x: 14.3 degR on
  T48, 2.0 psia on Ps30, 22 rpm on Nc, which is 13 to 15 times DS04's 65 dB noise.
- **Faults:** bias, drift, spike, extra noise, stuck, missing. Sizes in noise sigma (0.5, 1, 2, 3, 5) and % of the
  maximum-power value (0.5, 1, 2, 3, 5), absolute so a fault is the same size at every noise level.
- **False-alarm budget:** thresholds set on clean calibration flights to stay within a budget per flight hour.
- **Start-up fix:** an optional 60-second warm-up for the detector's model decisions; the missing and frozen rules
  still apply from the first second. Off by default, so v3.1's recorded results are unchanged.
- **Protocol:** `docs/paper_protocol.md`, committed before any sealed file is opened (R18). Every new scoring run
  must save one record per flight and fault.
- **Tests:** 348 pass, including 16 new ones.

### 3.3 Proposed data roles

| Role | Files |
|---|---|
| Development (33 engines, about 6,800 flight hours, all noise-free) | DS01, DS02 dev units, DS03, DS05, DS06 |
| Sealed until the Step D freeze | DS04 (fan, noisy), DS07 (LPT alone), test units of the development files |
| Sealed, proposed | DS08a and DS08c (wear in every component) |
| Spent | DS02 test units 11, 14, 15 |
| Unusable | DS08d (truncated copy) |

## 4. Deviations from the amendment and things to know

1. **Kalman-filter bank baseline.** No engine model exists for N-CMAPSS. The protocol proposes a substitute: a bank
   of linear leave-one-sensor-out regressions.
2. **The DS02 test split is locked for good.** `sensor_faults.py` changed after the v3.1 freeze, so the freeze
   check now refuses it. Rescoring v3.1 would need the old commit.
3. **Maximum power is approximate.** N-CMAPSS starts above 10,000 ft and has no take-off point, so the
   99.5th percentile stands in for the maximum-power value.
4. **Development is small.** 33 engines will give wide intervals.
5. **Detector intervals from Step A are flight-level,** because v3.1's scoring kept only totals.
6. **`mlflow.db`** is still tracked in git and contains a Windows user path. Not removed; waiting for the owner.

## 5. Decisions needed before Step C

1. **False-alarm budget:** 1 per 100 flight hours as the main point, with 1 per 1,000 and 1 per 10 as a curve.
2. **Kalman-bank substitute:** linear leave-one-sensor-out regressions, or drop the baseline.
3. **DS08a and DS08c:** seal them as a third final test, or use them for development (more engines, but no
   unseen wear left for testing).
4. **DS08d:** find an intact copy (Figshare or Hugging Face, about 2.9 GB) or leave it out.
5. **Paper or portfolio first:** finish Steps C and D before E, or do a small live system (E) first.
6. **`mlflow.db`:** remove it from the repository or keep it.

## 6. Questions for the reviewer

1. Is the false-alarm budget of 1 per 100 flight hours sensible for an engine-health-monitoring paper, and should
   it be per engine-flight-hour or per fleet?
2. Is the 99.5th percentile an acceptable stand-in for the maximum-power value, or is there a better reference
   for N-CMAPSS?
3. Is a leave-one-sensor-out linear regression bank a fair stand-in for a Kalman-filter bank, or would a reviewer
   reject it?
4. Given the decision curves, is "v3 reaches zero misses with about 4 cycles less wasted life" worth testing
   properly, and if so on what data, since the C-MAPSS holdout is spent?
5. With 33 development engines, how should fit, calibration and validation engines be split?
6. Anything in the protocol that should change before Step C, while no sealed data has been opened?

## 7. After the review (22 December 2026)

The external review's recommendations were applied before any sealed file was opened.

**Paired comparisons** (`training/posthoc_paired.py`, a logged post-freeze run; v2 and v1 rescored on the 707
test engines reproduced their published RMSE exactly):

| Paired difference, v3 minus v2 | Value (95% interval) |
|---|---|
| Holdout RMSE | -0.87 (-1.66 to -0.11) |
| 707 test engines, last-cycle RMSE | -1.53 (-2.33 to -0.78) |
| Missed warnings at 16 cycles wasted | -2.95 (-7.2 to 0.9) |
| Missed warnings at 17 cycles wasted | -3.42 (-7.0 to -0.03) |
| Missed warnings at 18 cycles wasted | -3.0 (-6.0 to 0.0) |

v3 is reliably more accurate. Fewer misses at equal wasted life is suggestive only.

**Protocol revised** (`docs/paper_protocol.md`): thresholds calibrated on all fault-free flights, worn ones
included; residual model trained on healthy flights only; warm-up on for every new detector (60, 120 or 300 s,
chosen on development data); alarm episodes per engine flight hour; 5-fold cross-validation grouped by engine and
stratified by file, with leave-one-file-out model selection; DS04 scored at native noise and with 1x noise added,
reported as unseen fan wear; one primary result fixed in advance; equal tuning budget for baselines; the
regression bank named as analytical redundancy, not a Kalman bank; a rule for bugs found after opening; the
remaining-life question carried to N-CMAPSS as "wasted life at a fixed miss count, paired by engine". Checksums
of every sealed file were already recorded by the noise audit.

**Decisions taken:** budget 1 episode per 100 engine flight hours; DS08a and DS08c sealed; DS08d left out; order
Step C, then D, then E. **Still open:** removing `mlflow.db` from tracking (the owner's call).
