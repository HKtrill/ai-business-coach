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

Accepted Step 2B run: `c2_20261205_190212` (content digests pinned in `feature_research/predictive_registration.py`, `STEP2B`).

## Commit 3, Step 3A — prospective predictive-arbitration registration

`research_logs/pr46/predictive_arbitration_v1.json` (version 1.0.0) registers the procedure that Step 3B executes. It was registered before any Step 3B estimator fit, calibration fit or candidate outcome. Its canonical SHA-256 is pinned in `feature_research/predictive_registration.py` (`REGISTRATION_SHA256`). It binds comparison specification 1.0.0, protocol 1.0.1, the Step 2B registration 1.0.0 and supplement 1.1.0, the accepted Step 2A and Step 2B records, and the PR 45 receipts. It copies the Step 2B dispositions unchanged.

What it fixes:
- **One primary challenger per arm, C.** C is the anchored additive fusion of `feature_research/anchored_fusion.py`: `eta = b0 + alpha*a + theta_1*u_1 + theta_2*u_2`.
  - The anchor `a` is the logit of the GLASS raw EBM score (R4) or of the OPAQUE calibrated XGB score (R4 stop). It is unpenalized and constrained to `alpha >= 0`.
  - The Stage 1 and router terms are winsorized and standardized fitting-locally, constrained to `theta >= 0` and penalized by `lam`.
  - `lam` is chosen from {inf, 1, 0.1, 0.01} by pooled inner OOF AP on `eta`. `lam = inf` is the anchor-only kind, `eta = b0 + alpha*a`. It reads, transforms and fits the anchor alone, so Stage 1 and router evidence cannot change or stop it.
  - The calibration map is the identity, so the probability is `expit(eta)`.
  - Each partition's model and class cut form a lock with a digest. `reconstruct(lock, trace, rows)` authenticates a trace's inputs and cut and replays every field with exact numerical equality, including at the all-negative boundary. A selected cut is kept exactly, including a saturated 0.0 or 1.0.
- **Ranking.** Within one fitted anchor-only model with `alpha > 0`, rows keep the anchor's order (ties from the clip or rounding only). Pooled predictions of several fitted models do not. Pooled AP is the endpoint of the complete procedure. Attribution uses procedure-matched contrasts only: C vs F for the Stage 1 and router terms, and GLASS C vs A0 for raw Stage 3 information. Within-fold AP, ranking diagnostics and degenerate-anchor flags (`alpha = 0`, kept as fitted) are reported.
- **Controls.**
  - The PR 45 reference, the sealed Linear (native and matched) and the other PR 45 streams.
  - Stage 1, Stage 3 (raw ranking, as in Step 2B), calibrated Stage 3, C_mean, C_logit and C_gate (descriptive).
  - GLASS A0 (C with the calibrated anchor), and in both arms F: C's anchor-only member fitted by the same procedure, which reuses C's `lam = inf` inner fits by fit identity.
  - The refitted Stage 3 research control does not apply, because no raw feature enters Stage 4.
- **Routes.**
  - Route A (superiority): C must improve on the reference on both AP and loss at matched effective recall.
  - Route B (simplification): the fitting-local strongest simple reference must be noninferior on both endpoints, with a traceability gain.
- **Primary family.** The family has m = 8 slots (two arms, Routes A and B, AP and loss), tested at 1 - 0.05/8 on the Step 2B paired draws. The companions are fixed-sequence chains after each Route A slot: C vs F, then C vs S*, then (GLASS) C vs A0. They carry the added-Stage-4-value and GLASS new-evidence labels, and do not enlarge the family. F, S* and A0 are never carried.
- **Decisions and budgets.**
  - The carry rule allows at most one new classifier per arm.
  - It also registers the safeguards and failure dispositions.
  - Fit tree: GLASS 90 and OPAQUE 70 fits against caps of 150, with no calibration fits and no budget transfer. The time caps total 7,200 s.
- **Raw Stage 3 inference contract.** It covers GLASS `stage3_raw`, for training OOF rows now and new rows in Commit 4.

From `prototype/bank_pipeline`:

1. `python -m feature_research.predictive_registration --check` authenticates everything above from tracked records and prints a JSON summary. It writes nothing. It checks:
   - the governing files;
   - the Step 2A and Step 2B records and their binding;
   - the PR 45 receipts and the population fingerprints, including Stage I/O `d6cddadc3439`;
   - eligibility against the decision table;
   - the fit tree and the companion chains;
   - the raw Stage 3 contract at records level;
   - the code constants, inputs, fitted-quantity counts and trace sizes.
2. `--register` writes one fit-free `c3_*` run with the record `predictive_registration` and verifies it.
3. `--verify RUN_ID` recomputes that record and must reproduce its content digest.
4. `--tree` prints the fit tree and accounting table.

Step 3A opens no model artifact, prediction archive or test row, fits nothing and evaluates no candidate. There is no notebook change: the PR 46 cells are Commit 6.

**Step 3B handoff.** Step 3B first verifies the Step 3A record, reads training rows only through `read_boundary`, and reuses the registered folds, matching, verdicts and draws. It writes `arbitration_plan`, `arbitration_fits`, `arbitration_evaluation` and `arbitration_handoff` with a Git-ignored `arbitration_predictions.npz`, and stops at the carry decision.

## Commit 3, Step 3B — executing, evaluating and sealing the predictive arbitration

`feature_research/predictive_arbitration.py` executes registration 1.0.0 exactly as accepted in the Step 3A run `c3_20261206_193423`. It adds no candidate, optimizer, calibration estimator, evidence block, interaction or selection rule. Nothing is chosen from outer-fold outcomes.

From `prototype/bank_pipeline`:

1. `python -m feature_research.predictive_arbitration --check` authenticates every input and prints the plan. It writes nothing. The inputs are:
   - the Step 3A record (pinned bytes and recomputed content);
   - the Step 2A boundary and the Step 2B records, through the Step 3A check;
   - the fold contract (`stage4_nested.nested_folds`) and the Step 2B targets `T_k`;
   - the PR 45 seal record and the sealed Linear inner rankings.
2. `--run` writes one write-once `c3_*` run. Each phase is sealed before the next:
   - `arbitration_plan`, written before any fit.
   - `arbitration_fits` with `arbitration_predictions.npz`, sealed before any evaluation label is read. Per arm and partition it holds:
     - C's inner screen and its pooled-inner-OOF-AP selection;
     - the fitting-local matched and native cuts and the lock digests of C, A0 and F;
     - the fit-free choices: every member's matched cut, S*_AP, S*_L and the sealed Linear's matched cut;
     - the ledger of charged fits, failures and cache hits, against the caps and the tree;
     - every inner and outer prediction, decision and confidence.
   - `step3b_fit_runtime`: the fit seconds, warnings and stops, sealed at the same boundary.
   - `arbitration_evaluation` with `arbitration_evaluation.npz` (the bootstrap replicates). It holds the metrics, the contrasts on the Step 2B draws, the chains and labels, the safeguards, the routes, capacity and the carry decision.
   - `arbitration_handoff`: the carried classifier per arm, or none, and its Commit 4 obligations.
   - `step3b_runtime`: the evaluation seconds, warnings, stops and inference cost. Both runtime records sit outside replay.
3. `--resume RUN_ID` evaluates a run whose plan, fits and fit runtime are sealed and replay exactly, and whose evaluation was never written. The code and environment must be the run's own. The evaluation time counts against the total left by the original session. It never refits and never overwrites.
4. `--verify RUN_ID` replays without refitting:
   - the registered procedure: the screen's membership, the selection, each component's registered anchor and `lam` (C the selected spec, A0 C's `lam` on the calibrated anchor, F `lam = inf`) and its availability;
   - the fit identities against the authenticated rows;
   - every inner and outer prediction, cut, lock digest, decision, confidence and trace replay, recomputed from the recorded models;
   - the unavailable sentinels wherever no locked output exists (unavailable components, failed matches, stopped partitions), and an archive holding exactly the arrays the procedure produces;
   - the fit-free choices;
   - the fit journal against the registered sequence of fits and the recorded outcomes (a reused fit must be the same saved model; an unavailable fit needs a recorded failure or stop), and the ledger against the caps and the tree.
   It then recomputes the evaluation and the handoff, which must reproduce their content digests. A recorded bootstrap stop is replayed as a stop. Only `--verify` reports `replayed: true`.
5. `--authenticate RUN_ID` checks the records, sidecars, binding and both archive manifests, without replay (`replayed: false`). `--summary RUN_ID` prints the results.

The registration names one archive, `arbitration_predictions.npz`. The predictions are sealed with the fits, so that a resumed evaluation starts from an authenticated boundary, and the replicates go to a second archive. `arbitration_evaluation` lists both manifests. Both archives are Git-ignored.

Failures and stops follow the registered conventions and are never retried, rescued or extended:
- A failed fit is charged and makes that spec, or that component, unavailable in its partition. The affected contrasts stay in the family as inconclusive. This is part of the registered evaluation.
- A fit cap or time cap stops the arm's remaining partitions, and a bootstrap stop leaves every contrast inconclusive. A run with a stop is partial (`complete: false`). It is not a completed registered evaluation. Its completed evidence stays authenticated, and the stop is recorded with its scope.

The results are training-side nested OOF evidence, conditional on the frozen Stage 1–3 producers, with the inherited F39 dependence. They are not independent generalization evidence. Carrying a classifier is not adoption: Commit 5 adjudicates. Commit 4 starts from `arbitration_handoff`. There is no notebook change in Step 3B.
