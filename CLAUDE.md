# TurbineAgent: working notes

The full specification is [docs/V3_SPEC.md](docs/V3_SPEC.md), changed by
[docs/V3_SPEC_AMENDMENT_2.md](docs/V3_SPEC_AMENDMENT_2.md), which wins where they conflict. Reread both
and this file at the start of every step and after any context reset. If they conflict with the code or
data, stop and report it.

**Current step: B of Amendment 2 is finished (22 December 2026); Step C needs approval. Follow [docs/paper_protocol.md](docs/paper_protocol.md) for all new sensor-fault work.**
All ten N-CMAPSS files are in `NCMAPSS_DIR` (default C:/Data/N-CMAPSS), outside the repository. Read only their development rows; DS04, DS07, DS08a, DS08c and every test unit are sealed until the Step D freeze. `backend/turbine/sensor_faults.py` changed after the v3.1 freeze, so the DS02 test split stays locked for good.
N-CMAPSS test engines 11, 14 and 15 were scored once, for `flight-v3.1.0`. Never tune on them or score them again. Set `NCMAPSS_FILE` to the DS02 file, which is kept outside the repository.
Working branch: `feat/v3`, pushed at the freeze (`8e3670b`). Later commits are local. Ask before pushing again.

## Governing rules (section 4)

- **R1.** No LLM sets or lowers a priority. Policy decides, agents explain, a person approves.
- **R2.** In-flight use is a simulation, always labelled "Simulation, not for flight use".
- **R3.** Missing, invalid or stale data never reads as healthy.
- **R4.** Never tune on the 707 test, holdout or demonstration engines. Score v3 on them once, after a freeze. Log every evaluation in `reports/v3/evaluation_log.csv`.
- **R5.** Every published number comes from a committed script that writes to `reports/`. Report worse results as clearly as better ones.
- **R6.** Claim only what the data supports. Causes on FD003 and FD004 are hypotheses.
- **R7.** Say in the interface and README that the data is simulated. Label invented data as synthetic.
- **R8.** Never change the protected files in section 3.4 (`tests/test_protected_files.py` checks them).
- **R9.** Commit locally in small steps. Do not push, deploy, buy services or commit secrets.
- **R10.** Use the simplest design that meets the requirement.
- **R11.** Every agent must earn its place in the section 8.5 test.
- **R12.** Compare like with like: a model comparison uses the same rule, a rule comparison the same predictions.
- **R13.** Report curves (missed warnings against useful life wasted, across thresholds), not single points.
- **R14.** Every rate has an engine-level interval, with the number of independent engines beside it.
- **R15.** Detection results are reported at a fixed false-alarm budget per flight hour, with delay.
- **R16.** Fault sizes are stated in noise sigma, % of reading and the sensor's spread; noise-free results are labelled so.
- **R17.** Spent data stays spent. It may only score unchanged frozen models or baselines, logged as "post-freeze baseline run", and never choose anything.
- **R18.** Write the protocol (metrics, false-alarm budget, fault grid, noise levels, pass rules) in a committed file before opening sealed data.

## Commands

Python 3.11. These work in PowerShell and bash.

    python scripts/prepare_data.py              # build DATA/model_ready
    python -m pytest tests/ -q                  # all tests; no API key needed
    python scripts/rebuild_results_v1_1.py      # rebuild dashboard/results_v1_1.json; no model or API call
    python scripts/replay_interim_policy.py     # write reports/v3/phase1_interim_policy.json

    python training/build_bundle.py <new-id>    # select, calibrate, tune and write a v3 bundle (needs training/runs)
    python training/evaluate_holdout.py --rehearse   # dry run on validation engines

The holdout was scored once, for `fleet-v3.1.0`. Never tune on it. Under R17 it may only score unchanged frozen models. Editing
backend/turbine/{features,models,policy,scoring,bundle}.py or models/v3 now needs a new version, whose
holdout result would no longer be independent.
Never add a Claude co-author line to commits.

`python main.py` calls the paid Anthropic API and writes to `mlflow.db`. Ask before running it.
