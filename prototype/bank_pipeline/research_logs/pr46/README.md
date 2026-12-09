# PR 46 research records

## Commit 6 — Selection and limitations

The accepted Windows checkpoint authenticated six inputs, 22 cross-step agreement checks, 25 scientific findings and eight historical replays. Its canonical SHA-256 is `90bdf02635bc3fc5e371696925e7abbddfd13b605363d25bc46f886f33a84dd9` and its record byte SHA-256 is `1dba9b6ad3198be25b4d1550a5b4a49d3e59d912a4a31c3a42275967ce94ce8b`. The record's `matrix` includes model and policy hashes, nested cuts, alternatives, fit counts, warnings and timings. [Sealed checkpoint](c6_20261208_153446/pr46_checkpoint.json)

| Decision or limitation | GLASS | OPAQUE |
|---|---|---|
| Cascade implementation and reproduction | LR → symbolic two-pass ILP router → EBM → numerical arbiter | MLP → two-pass RF router → XGBoost → Meta-XGBoost arbiter |
| Experimental procedure | Raw EBM B qualified through noninferior simplification with a traceability gain. Superiority required both endpoints and did not qualify. | Retained native Meta-XGBoost. The challenger's descriptive AP gain of 0.01608 accompanied a partial-AURC increase of 0.00733, failing the safeguard. |
| Stage value | The historical arbiter failed to establish incremental value over the strongest upstream control. | The historical arbiter also failed the registered incremental-value gate. Stage 3 XGBoost was its strongest AP control. |
| Review and fallback | The policy sent 126 issued positives to review (112 FP, 14 TP). Under the registered costs, rejecting those rows cost 0.26862 per observation across the population, versus 0.26873 for perfect review and 0.27117 with review disabled. Review failed its deferral-value safeguard. | Error-probability recalibration improved log loss from 0.518 to 0.277 and ECE from 0.280 to 0.0015. The policy reviewed zero rows at both registered capacities. |
| Frozen operating policy | Full coverage at raw cut 0.40572009452268815. No review policy promoted. | Full coverage at native cut 0.5. No review policy promoted. |
| Transfer | The registered raw B sensitivity failed at the fitting-pool cut 0.40333219937223774. The differing frozen cut leaves exact-policy transfer inconclusive. The historical GLASS formula had its own failed transfer. | Historical native Meta transfer remains inconclusive. The pool specification matched no nested selection. |
| Artifact and scoring scope | Frozen raw EBM producer and full-coverage policy. Stage 4 compares the supplied raw score with the frozen cut. | Frozen full-coverage policy reuses the PR 45 fitted Meta artifact and its native scoring procedure. |
| Executability and deployment | Verified on 16 caller-aligned training-side fixture rows. Deployment validation remains open. | Verified on 16 caller-aligned training-side fixture rows. Deployment validation remains open. |

The opt-in Stage 4 scorer establishes this limited executability for both references. Both existing four-stage defaults and their evidence contracts remain available. Neither cascade achieved the intended intelligent abstention. The full-coverage policies resolve the PR 46 research selection only. Step 3B charged 86 GLASS and 70 OPAQUE fits. Step 4B charged 114 and 50 respectively. Steps 2B, 5A and 5B used zero estimator fits. The checkpoint records historical processing time by step, including shared elapsed time, separately from scoring scope. Serving latency remains unmeasured here.

**Numerical stability.** All 32,950 frozen training predictions were reproduced. Across inference batches, seven sampled rows had engineered-feature differences (maximum about 1.73e-18 feature units), and two of 256 sampled rows crossed EBM bin boundaries. Maximum absolute term-contribution and additive-score differences were each about 0.00233178453 log-odds. Maximum uncalibrated probability difference was about 0.00057613809. The calibrated probability difference was unmeasured. Batch invariance and the precise numerical mechanism remain unresolved.

**Evidence and ownership.** Frozen-input evaluation is conditional on the training-side producers and inherits F39 stacking dependence. The historical test split was examined previously. Genuinely independent Tier 3 evidence is unavailable. Both PR 45 transfer pools and the PR 46 exact-policy allocation are spent. PR 47 owns complementary-model ablations, fitting-local selective prototypes and operating-policy stability. Its contribution or new-row scoring paths need batch-reproduction evidence if they re-score the EBM. PR 52 owns residual numerical and stacking sensitivity. Independent generalization and deployment claims require fresh independent evidence and validation of the applicable end-to-end policy.

The prospective comparison amendment v1.1.0 binds these roles and preserves historical comparisons. Its canonical SHA-256 is `4ec6df5e425ba42436aae4d6ce51415a37202632934a5118f4f6a726e9119ef2`. [Comparison amendment](comparison_amendment_v1_1.json)

**Figure provenance.** The accepted six-page PDF is 90,422 bytes, SHA-256 `acd0e4f4a8754a1f3eca94f57919d2950a658cf92b0b9e67506e1284f89e9dcc`. It reports training-side stage value, predictive arbitration, reliability, selective risk and coverage, review and cut-transfer evidence from checkpoint `c6_20261208_153446`. Step 6C corrected the page 6 presentation. Individual PNGs and intermediate exports remain in the external evidence archives. [Final figure PDF](pr46_c6_figures.pdf) · [Training Research notebook map](../../documentation/notebook_map.md)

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

## Commit 4, Step 4A — prospective reliability and review-policy registration

`research_logs/pr46/reliability_policy_v1_1.json` (version 1.1.0) registers the procedure that Step 4B executes, before any Step 4B reliability fit, policy selection or outcome. Its canonical SHA-256 is pinned in `feature_research/reliability_registration.py` (`REGISTRATION_SHA256`). It binds the four governing files of Step 3A, the Step 3A registration, the accepted Step 2A, 2B, 3A and 3B records and the PR 45 receipts, and copies the Step 2B dispositions, gaps, screens and stops unchanged. The mathematics is `feature_research/review_reliability.py`.

What it fixes:
- **Calls stay fixed.** GLASS uses the carried raw EBM classifier B (`stage3_raw` at the five locked matched cuts of the Commit 3 handoff). OPAQUE uses the PR 45 Meta-XGBoost reference at its native cut of 0.5. No accepted call, cut or configuration is refitted or re-chosen. The PR 45 formula is GLASS's comparator and the source of its matching targets.
- **Target and probabilities.** The target is `e = 1[y != d]` and its estimate is `q = Pr(e = 1 | d, evidence)`. Because the call is a function of the score, `p = q` for an issued negative and `1 - q` for an issued positive, so no separate probability estimator is needed. `stage3_raw` is never read as a posterior.
- **Estimators.**
  - The score-only control is an issued-class logistic calibration of the classifier's own score logit, with registered slope signs. Within a class it orders rows exactly as the score.
  - GLASS's one rich method, the router-state regions, adds one log-odds offset per issued class and router state (pass1, pass2, uncertain) on that anchor. Each offset has a Gaussian prior of precision `kappa`, selected from {inf, 100, 10} by inner log loss. `kappa = inf` is the control. A cell outside the Step 2B support rule keeps the control.
  - Ablations: the raw score, the frozen calibrated score and the reused Commit 3 F. They separate miscalibration and issued-class composition from the regions' incremental value. OPAQUE has the control and the raw ablation only, because R6 is stopped.
- **Classifier-call lineage (version 1.1).** Every training-side call is built only from labels outside its own inner fold and outside the inner validation fold: complete new-layer label isolation, in both arms.
  - GLASS: B's training-side cuts are matched to targets cross-fitted inside their own row set by the PR 45 formula (single-fold subfits for the outer-training targets, half-fold subfits for the single-fold targets). The accepted outer cuts keep the sealed targets.
  - OPAQUE: outer-training and inner-validation calls and scores are the sealed Meta inner decisions and rankings; inner-training calls and scores come from one output of Meta subfits on one inner fold at each partition's sealed configuration (no proposal or cut re-selected). Every reliability level reads the score and the call of the same construction, checked for alignment, row identity, finiteness, [0, 1] and exact reconstruction at the cut (`lineage.scores`).
  - A reproduction gate refits every sealed inner subfit of both arms first and requires the sealed predictions (formula within 1e-12, Meta exactly). A failure stops that arm before any reliability fit; its slots are inconclusive and its accepted full-coverage calls stand.
  - Still inherited and disclosed (`lineage.dependence`): F39, OPAQUE's configuration selection on F_k, B's selection in Commit 3, and the smaller training sizes of the new subfits. The disjoint-partition alternative was evaluated and not adopted: it would cut OPAQUE's selection support to a third (19 reviewable positives per partition).
- **Review policy.** Each issued class has its own threshold on `q`. They are selected on pooled inner OOF rows from a grid of 17 x 13 review fractions. The constraints hold in the pool and in every inner fold: the 2% per-true-class capacity, a review-induced effective-recall drop of at most 0.01 and the protocol floors. The objective is the PR 45 loss at review cost 0.25 with the perfect reviewer, and full coverage is kept unless the gain is at least 0.005. Reviewer scenarios 0.90/0.90 and 0.80/0.95, costs 0.10 and 0.50 and a 5% capacity are sensitivities on identical or separately locked actions. They are never promoted.
- **Primary family (m = 3, Bonferroni 0.05/3).**
  - `glass.review` (B with review vs B without review), followed by `glass.joint` (vs the adopted PR 45 formula).
  - `blackbox.review` (Meta with review vs Meta, its PR 45 arm).
  - `glass.reliability` (log loss of the regions vs the control on identical calls), followed by `glass.reliability_operational`. An improvement is incremental value over the score-only procedure, not conditional router information beyond the score.
  - Margins are 0.005, and verdicts come from `arbiter_refinement.verdict` with the 0.01 recall-matching rule. Promotion needs the review slot (and, for GLASS, the joint companion) improved and every safeguard met. The safeguards include a deferral-value safeguard: review must not cost more than auto-rejecting the same rows.
- **Budget.** GLASS 115 (55 reliability fits, 45 formula subfits, 15 reproduction refits) and OPAQUE 50 (20 reliability fits, 15 Meta subfits, 15 reproduction refits) against caps of 300, with Commit 3 F's 20 sealed fits reused. Time caps total 7,200 s.

From `prototype/bank_pipeline`:

1. `python -m feature_research.reliability_registration --check` authenticates the registration, its governing files, the parents, the handoff, eligibility, the fit tree, the family, the code constants and the classifier subfits (against the code and the sealed PR 45 locks). It reads tracked records only and writes nothing.
2. `--register` (Windows) also:
   - authenticates the sealed evidence Step 4B reads: the Step 2A boundary, the Step 3B records and archive, B's decisions rebuilt from `stage3_raw` and the cuts, Commit 3 F's inner and outer predictions, the Meta inner rankings and calls and the formula inner predictions in the PR 45 seal (the reproduction references), and it records every partition's half-folds;
   - completes the raw Stage 3 new-row contract on the pinned EBM artifact and the training rows: identity, serving path, OOF alignment, features, exact in-sample reproduction, raw-to-calibrated consistency, typing, reload, invalid inputs, the EBM additive trace on like-for-like engineered inputs (full training batch and a 256-row batch, each against itself, at 1e-9) and Stage 4 compatibility. The numerical batch sensitivity of the engineering is recorded beside the checks (`observations.batch_sensitivity`), never as a pass condition.

   It writes one `c4_*` run with `reliability_registration`, `reliability_boundary` and `raw_stage3_contract`, then verifies it. It refuses to seal a failed contract (exit code 2, nothing written) unless `--allow-failed-contract` is given after review. A sealed failure blocks every GLASS fit of Step 4B; OPAQUE does not depend on it.
3. `--verify RUN_ID` recomputes all three records. `--authenticate RUN_ID` checks them without recomputation. `--boundary` and `--contract` print the Windows receipts without writing. `--tree` prints the fit tree.

Step 4A fits nothing (no reliability fit and no classifier subfit), selects no policy, evaluates no outcome and reads no test field. There is no notebook change.

### Step 4A finding: numerical batch sensitivity of the frozen Stage 3 engineering

The first authoritative Windows preflight (Python 3.14.3; evidence `pr46_step4a_20261207_133223_evidence.zip`, kept with the PR 46 evidence outside the repository) failed the raw contract on the trace check alone: 0.0023317845303449103 against 1e-9, with every other check passing, including exact reproduction of all 32,950 raw training probabilities. Nothing was registered. Two fit-free training-side diagnostics (`raw_trace_diagnostic.log`, `raw_bin_diagnostic.log`) found the cause:

- **The check mixed inputs.** It compared the logits of probabilities from engineering all training rows with the additive terms of the first 256 rows engineered as their own batch. On identical engineered inputs the additive identity holds to 1.3e-15 in both batches, the native and serving probabilities agree exactly, and the margin and inverse-link reconstructions agree to 9e-16 and 1.7e-16. The corrected check (`raw_trace`) compares like-for-like inputs at the unchanged 1e-9.
- **The engineering is batch-sensitive at machine precision.** Of the 256 rows and 13 engineered features, seven rows differed between the two batches, all in `decay_x_density` (= `joint_economic_decay` × `neighborhood_subscription_density`), by one to three ULPs (largest 1.7e-18). Five stayed in their EBM bins. Two crossed a bin boundary, changing only the `decay_x_density` contribution:

| Position | Full batch | 256-row batch | Bin boundary | Bin, full → sample | Contribution, full minus sample |
|---:|---:|---:|---:|---|---:|
| 64 | 1.8120429281075531e-06 | 1.8120429281075533e-06 | 1.8120429281075533e-06 | 8 → 9 | -0.0003748380211672231 |
| 87 | 0.007719652374517468 | 0.007719652374517466 | 0.007719652374517467 | 108 → 107 | 0.002331784530345049 |

  Position 87 is the failed check's maximum. Across the two batches the probabilities differed by at most 0.00058.
- **Mechanism.** Established: the batch size changes `decay_x_density` at machine precision, two rows cross discrete EBM bin boundaries, their contributions change discontinuously, and a cross-batch trace therefore fails while both same-batch reconstructions hold. Hypothesis, not isolated on Windows: batch-size-dependent floating-point accumulation in the KDE weighted reduction (`weights @ y_ref` in `integrals.py` and `derivatives.py`). This is not target leakage, not a failure of EBM explainability and not evidence of batch-local normalization, and it is not generalized beyond the evaluated sample.
- **What is and is not supported** (`raw_stage3_contract.claims`). Mathematical traceability and frozen artifact reproducibility are supported. Numerical batch invariance is not established, and deployment stability needs further investigation. A passed contract makes the frozen training-side streams eligible for the conditional development research of Step 4B; it is not a deployment or batch-invariance clearance. No classification change or measurable predictive degradation has been established.
- **Deferred to Phase 3** (`deferred.numerical_stability`; not authorized in PR 46): isolating the accumulation mechanism; deterministic or controlled row-wise KDE reductions; batch-size, singleton and row-order invariance; sensitivity near EBM bin boundaries; effects on classification, reliability estimation and abstention; regression against the historical feature and prediction streams. The preferred candidate is an explicit fixed-precision contract for `decay_x_density`, comparing rounding at 10, 12 and 15 decimal places applied identically in training, validation and inference, with equivalent contracts for GLASS and OPAQUE wherever applicable; deterministic row-wise accumulation (`np.sum(weights * y_ref, axis=1)`) is the alternative. Rounding is not assumed to guarantee universal invariance. Resolution is required before claiming batch-independent deployment behaviour, and the finding is kept even if the correction proves negligible.

**Step 4B handoff.** Step 4B authenticates this registration and the Step 4A run before any fit, then runs the reproduction gates before any matching target or reliability fit. Every GLASS fit also requires a passed contract receipt; OPAQUE does not read `stage3_raw` and does not depend on it. The receipt's batch-sensitivity observation and the deferred numerical-stability task travel to Commit 5. It reads its inputs through the same accepted readers and reuses `review_reliability`. It writes `reliability_plan`, `reliability_fits`, `reliability_evaluation` and `reliability_handoff` with a Git-ignored `reliability_predictions.npz`, and stops at the promotion decision.

## Commit 4, Step 4B — executing and evaluating the reliability and review-policy procedure

`feature_research/reliability_execution.py` executes registration 1.1.0 as accepted in the Step 4A run `c4_20261207_161037`. It reuses `review_reliability` and the registered utilities and adds only the executor. Nothing is chosen from outer-fold outcomes, and no landscape point, capacity sensitivity or reviewer scenario becomes a preset.

From `prototype/bank_pipeline`:

1. `python -m feature_research.reliability_execution --check` authenticates every input and prints the plan. It writes nothing. Before any fit:
   - `reliability_registration.verify` recomputes the three Step 4A records, which must equal the accepted digests (the raw Stage 3 contract receipt must be `passed` for any GLASS fit);
   - the Step 2A boundary, the Step 2B records, the Step 3B records and archive, and the PR 45 seal (Meta inner rankings, formula inner predictions, Meta lock configurations) are read through their accepted readers;
   - the historical references are read, never recomputed: the PR 45 operating landscape (required, because Step 2A recorded it available) and the registered primary two-cut policies;
   - B's outer cuts are recomputed from the formula's sealed inner decisions and must equal the Commit 3 handoff.
2. `--run` writes one write-once `c4_*` run. Each phase is sealed before the next:
   - `reliability_plan`, before any fit.
   - `reliability_reproduction`: the reproduction gates of both arms (15 formula and 15 Meta refits) and their journal. It is written before any matching target, training-side call or reliability fit. The registration lists these receipts first in `reliability_fits`; because records are write-once, they are sealed in their own record, which `reliability_fits` binds by digest. A failed gate stops its arm only.
   - `reliability_fits`: per arm and partition the training-side calls with their receipts and subfit lineage, the journal of every classifier subfit and reliability fit (identity, rows, role, seconds, status, coefficients and offsets), kappa selection, the primary, control and 5% selections with every grid pair, the locks and their digests, the landscape and historical-procedure locks with their achieved coverage on the selection rows, the outer estimates and review actions, and the row traces of the primary and control policies. Each partition reads only its fitting rows' labels.
   - Label release: the sealed fits record must hold all five partitions of both arms locked, or with their registered unavailable disposition, before the first evaluation-fold label is read.
   - `reliability_evaluation`:
     - the reliability endpoints and ladder;
     - the family contrasts on the Step 2B draws with chains, labels, safeguards and promotion evidence;
     - the prediction-only contrast re-reported from Step 3B;
     - every locked review, pooled and per fold with the fold SD: the FP, FN, TP and TN sent to review with their issued- and true-class composition, compliance with both capacities, the review-disabled, auto-reject and equal-volume band counterfactuals with their issued-class parts, and every reviewer and cost scenario on the identical actions. The registered policies and the historical-procedure locks are reported alike; the historical locks stay descriptive and outside the family;
     - the 91 + 31 point landscapes of every ordering: the comparison specification's metrics, requested and achieved coverage on the selection and evaluation rows with their deviation, support and failed safeguards, and random and oracle references at each point's own deferred count. Each estimate ordering is compared with the native ordering at the same prescription and evaluation-matched (`descriptive_frontier`), with 95% intervals on the shared draws at deployable points. The PR 45 landscape and two-cut policies are compared as read, with point estimates only;
     - the oracle headroom on each arm's actual calls, reconciled with the registered bounds. Each policy's captured headroom uses the oracle at its own capacity: 2% for the primary and control policies, 5% for the capacity sensitivity. Ratios to the unrestricted oracle are descriptive;
     - the reconstruction of every trace; the failures, fallbacks and stops; and each arm's scientific verification.
   - `reliability_handoff`: per arm the promotion evidence or the full-coverage fallback, and the Commit 5 obligations. Nothing is adjudicated. A failed scientific verification blocks that arm's handoff.
   - `step4b_runtime`: seconds, warnings, stops and the measured inference cost, outside replay.

   `reliability_predictions.npz` (Git-ignored) is written once, after the evaluation. The digests of its pre-label arrays are sealed in `reliability_reproduction` and `reliability_fits` before any evaluation label is read; those of the replicates are in `reliability_evaluation`.
3. `--verify RUN_ID` replays without fitting. Reliability estimates come from their recorded coefficients and offsets. Formula subfits are re-scored from their recorded cuts and weights. Meta subfit outputs are served from the archive, because the pinned procedure exposes no model; they are authenticated by digest and pass the registered checks again. Every call, target, cut, selection, lock, estimate, review action, trace and the evaluation are recomputed against the re-authenticated inputs and must reproduce every content and array digest. Only the journal's observed seconds and warnings are carried from the record, after every other field of each entry matches.
4. `--authenticate RUN_ID` checks the records, sidecars, binding, record chain and archive without replay. `--summary RUN_ID` prints the results.

**Scientific verification.** Each arm's evaluation checks three things.
- Every trace of the primary and control policies is in one of three states:
  - exact;
  - unavailable under a registered disposition (no locked partition, or an unavailable estimate or policy);
  - failed (a selected policy whose trace is missing or does not reconstruct exactly).
- The oracle reconciles with the registered bounds and, for OPAQUE, with the Step 2B record.
- For GLASS, the re-reported prediction-only contrast reproduces exactly.

A failed check blocks that arm's handoff: there is no candidate, the promotion evidence is recorded but not actionable, and the accepted full-coverage calls stand. The other arm, the endpoints and the family are unchanged. A failure that replays exactly is still a failure. `--run` and `--verify` exit with code 3 when any arm failed, after the records are sealed or replayed.

Failures and stops follow the registration and are never retried, rescued or extended. A failed reproduction gate, or a failed raw contract for GLASS, stops that arm before any matching target; its slots stay in the family as inconclusive, and its accepted full-coverage calls stand. A failed fit is charged and makes the estimates or policies it serves unavailable in its partition. A fit or time cap stops the arm's remaining fits and records its scope; a time cap in the evaluation leaves the affected intervals inconclusive. A run with a stop is partial (`complete: false`).

The results are fitting-local development evidence about the registered procedure, conditional on the frozen Stage 1–3 producers (F39), the inherited configuration selection, the examined rows and the disclosed population sizes. They are not independent generalization evidence. The Step 4A numerical batch-sensitivity finding stays an accepted limitation with its deferred Phase 3 task. There is no notebook change in Step 4B.
