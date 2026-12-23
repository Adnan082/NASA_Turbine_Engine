# Where the work stopped (22 December 2026)

## State

- Branch `feat/v3`. Pushed up to `0d08c5c` (Step A). Local commits after that (Step B and the review changes)
  are **not pushed yet**; `git log origin/feat/v3..HEAD` lists them.
- Amendment 2 Steps A and B are done. `docs/paper_protocol.md` was revised after the external review and
  waits for the owner's approval. Step C has **not** started.
- Reports: `reports/v3/STEP_A_B_REPORT.md` (sections 1-7), `posthoc_baselines.json`, `decision_curves.json`,
  `holdout_intervals.json`, `posthoc_paired.json`, `flight_intervals.json`, `fault_sizes.json`, `noise_audit.json`.
- Progress report doc: https://claude.ai/artifact/7UvBu2F57r8879ke9hDTQX
- Data: all ten N-CMAPSS files in `C:\Data\N-CMAPSS` (DS08d copy is truncated). The full Kaggle zip is in Downloads.

## Open decisions for the owner

1. Push the local commits.
2. Remove `mlflow.db` from git tracking (keep the local file; it contains a Windows user path).
3. Approve the revised protocol and start Step C (multi-file loader, then the Colab pack for the healthy-only
   residual model).

## Next step planned: gap review in Claude Opus chat

Before sending: pick the newest Opus model, turn on Research or web search and extended thinking, and upload
`reports/v3/STEP_A_B_REPORT.md`, `docs/paper_protocol.md` and `README.md` (or push first so it can read GitHub).

Prompt:

```
Go back through this whole conversation from the start: the v3 spec you wrote, Amendment 2, the Steps A and
B report, your review of it, and the three files I've just uploaded (the updated report with section 7, the
revised paper protocol, and the README). Your review's recommendations have now been applied.

Act as a final gatekeeper before Step C starts and before any sealed data is opened. Be critical, not
encouraging. Use web search where a fact needs checking.

1. Follow-through: list every recommendation, finding (F1-F14) and rule (R12-R18) from this conversation,
   and mark each as done, partly done, not done, or done differently, with evidence from the uploaded
   files. Flag anything that was dropped silently.
2. Consistency: find contradictions between the spec, Amendment 2, the protocol, the report and the README
   (numbers, data roles, rules, wording). Quote both sides.
3. Gaps in the protocol: anything still undefined that Step C will need, such as fault-start rules,
   episode merging, how noise interacts with the healthy-only training, how the five folds handle 9-engine
   DS03, the remaining-life model's design, or what counts as "best baseline". Say what to decide and
   suggest an answer.
4. Threats to validity a PHM reviewer would raise: leakage, multiple comparisons, too few engines,
   simulator realism, the 99.5th-percentile reference, DS04 confounds. Rank them and say how to handle each.
5. Overclaiming: any sentence in the README or report that still claims more than the evidence supports.
   Give corrected wording.
6. Improvements: what would most raise the paper's quality and the project's value to an energy or
   aerospace employer, for the effort. Rank them, each marked paper / portfolio / both, with a rough time.
7. Literature: check the closest work named so far (Turbofan Sensor-FDI-Bench, Sahin's Zenodo 25015744,
   PRIME, Lövberg) and anything newer. Say whether the planned contribution still looks new, and what to
   cite or compare against.
8. Finish with a short, ordered list of the changes to make before Step C, in a form I can pass straight to
   Claude Code.

Separate what you verified in the files from what you are inferring. Say when you are unsure.
```

Then paste Opus's answer into Claude Code to act on.
