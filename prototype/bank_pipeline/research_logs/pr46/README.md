# PR 46 research records

## Commit 2, Step 2A — frozen inputs and the Step 2B registration

`research_logs/pr46/stage_value_diagnostics_v1.json` (version 1.0.0) registers the Step 2B diagnostics D1–D7 under comparison specification 1.0.0. Its canonical SHA-256 is pinned in `feature_research/stage_value_inputs.py` (`REGISTRATION_SHA256`). It is descriptive and screening evidence only. It selects nothing, and its decision table names the gaps that later fits must address. Changing it requires a new version registered before any outcome it governs.

From `prototype/bank_pipeline`, run these commands in order:

1. `python -m feature_research.stage_value_inputs --check` lists every local input and what its absence restricts. It opens nothing.
2. `--run` writes one fit-free `c2_*` run containing three records:
   - `input_boundary`: one authenticated replay of the six producers, the Commit 3 seal, the Step 4B landscape and the Commit 6 artifacts. It also checks alignment, folds, base rates and score semantics, reproduces the adopted policies, records the evidence lineage and the E5 calibration structure, and binds every array Step 2B may read by digest. Its `dependencies` section is the run's dependency manifest.
   - `evidence_inventory`: the per-arm evidence inventory.
   - `diagnostic_registration`: binds the registration to both records, to the comparison specification and to the PR 45 baseline.

   The run also writes `step2a_runtime`, which holds only timing.
3. `--read RUN_ID` exercises the Step 2B reader and prints a JSON summary.
4. `--verify RUN_ID` (optional) repeats the authentication and must reproduce all three content digests.

Inputs that block the run stop it before anything is opened. A missing optional input, such as the Step 4B landscape archive or a Commit 6 artifact, is recorded with the diagnostics it restricts.

**Step 2B handoff.** `feature_research.stage_value_inputs.read_boundary(RUN_ID)` first re-checks every manifest dependency:
- A changed dependency fails closed.
- So does a missing dependency that Step 2B reads and requires.
- A missing optional dependency becomes a current restriction.
- Anything else is reported.

It then returns the authenticated tables, the pooled Stage 4 streams, the fitting-local reference decisions and the bound landscape arrays. It keeps the recorded Step 2A restrictions separate from the current ones. It reopens no producer and replays no selection.

Accepted Step 2A run: `c2_20261205_142337` (content digests pinned in `feature_research/stage_value.py`, `STEP2A`).

## Commit 2, Step 2B — stage value, recoverable errors and headroom

`research_logs/pr46/stage_value_supplement_v1.json` (version 1.1.0) fixes the procedural clarifications Step 2B needs (S1–S21), such as integer count resolution inside the safeguarded region, integer safeguards, contrast and screen edge cases, the research directions, the registered G2 and H3 evidence, the fixed-call binding of reused PR 45 curves, interruptible cap checks and authentication without replay. Both versions were registered before any real Step 2B outcome. It changes no registered rule or threshold. Its canonical SHA-256 is pinned in `feature_research/stage_value.py` (`SUPPLEMENT_SHA256`).

From `prototype/bank_pipeline`:

1. `python -m feature_research.stage_value --run` reads the accepted Step 2A run through `read_boundary`, checks its three content digests and writes one fit-free `c2_*` run containing these records, in order:
   - `stage_value`: D1 stagewise metrics and contrasts, and D2 error tables.
   - `voter_recovery`: D3.
   - `headroom`: D4 hard-selector ceilings, D5 deferral references and headroom, and D6 band screens with the E5 procedure.
   - `decision_table`: D7 gaps, hypotheses, stops, the Abstention Dilemma attribution and research directions per commit.

   Every record carries the same binding: registration, supplement, Step 2A run and digests, comparison specification, recorded and current availability, and source identities. A Git-ignored `stage_value.npz` beside them holds the per-row decisions, bands, strata, E5 groups, oracle paths and bootstrap replicates. Every array digest is listed in `stage_value`. `step2b_runtime` holds timing, warnings and stops, and is not part of replay.
2. `--authenticate RUN_ID` checks a completed run without replay: every record and its shared binding, the accepted Step 2A parent records and pins, and every `stage_value.npz` array against its manifest. Current dependency status is reported separately from availability at run time.
3. `--verify RUN_ID` recomputes everything and must reproduce every content and array digest. It honours the original stop list.
4. `--summary RUN_ID` prints the decision-table summary as JSON. It reads records only.

All results are training-side OOF diagnostics, conditional on the frozen producers, with the inherited dependence recorded in `input_boundary.lineage` (F39). They are screening evidence only. Nothing is selected or adopted.
