# TurbineAgent: working notes

The full specification is [docs/V3_SPEC.md](docs/V3_SPEC.md). Reread it and this file at the start of
every phase and after any context reset. If it conflicts with the code or data, stop and report it.

**Current phase: 3 (N-CMAPSS DS02 sensor faults; section 6.7), done before phases 4 and 7 at the owner's request. Phases 1 and 2 are finished and the C-MAPSS holdout is spent. Stop after the phase report.**
N-CMAPSS test engines 11, 14 and 15 stay locked until `reports/v3/flight_freeze.json` exists. Set `NCMAPSS_FILE` to the DS02 file, which is kept outside the repository.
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

## Commands

Python 3.11. These work in PowerShell and bash.

    python scripts/prepare_data.py              # build DATA/model_ready
    python -m pytest tests/ -q                  # all tests; no API key needed
    python scripts/rebuild_results_v1_1.py      # rebuild dashboard/results_v1_1.json; no model or API call
    python scripts/replay_interim_policy.py     # write reports/v3/phase1_interim_policy.json

    python training/build_bundle.py <new-id>    # select, calibrate, tune and write a v3 bundle (needs training/runs)
    python training/evaluate_holdout.py --rehearse   # dry run on validation engines

The holdout was scored once, for `fleet-v3.1.0`. Never tune on it or score it again. Editing
backend/turbine/{features,models,policy,scoring,bundle}.py or models/v3 now needs a new version, whose
holdout result would no longer be independent.
Never add a Claude co-author line to commits.

`python main.py` calls the paid Anthropic API and writes to `mlflow.db`. Ask before running it.
