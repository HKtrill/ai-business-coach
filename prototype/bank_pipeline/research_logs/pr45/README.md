# PR 45 production decisions

## Commit 2, Step 2A

Use the six PR 39 Commit 4 pins in `c4_20261115_204125/artifact_manifest.json`. PR 43 `c2_20261125_111609/frozen_inputs.json` binds each path and SHA-256 to its extracted configuration, probability spaces, cuts and fold identity. PR 44 `c2_20261128_100705` verified the ordered tables. Reuse in this matrix means the configuration is compatible and the local bytes must pass the existing pin checks before use.

| Producer (artifact SHA-256 prefix) | Retained production contract | PR 44 adoption decision and dependent inputs |
|---|---|---|
| LR (`d3a05760fa75`) | Stage 1 features v2, standardized balanced SAGA, sigmoid, F2 cut 0.11 | Reuse. Step 3B (`c3_20261128_160240`) LR was comparable. Correction off for the retained full fit, pending the local pin check below. Preserve GLASS Stage 1 probability, flag, cut and stack inputs. |
| MLP (`dd8922d94bb7`) | Same ordered three features, pinned MLP settings, fold-local preprocessing, sigmoid, F2 cut 0.09 | Reuse. Step 3B MLP was inconclusive. Preserve black-box Stage 1 probability, flag, cut and stack inputs. |
| Symbolic router (`889c8bd57204`) | Ordered 29 bins, unrestricted two-pass GLASS, OOF Pass 1 remainder, first-issued rule precision | Reuse. Keep fitted rule order, routes, base rates and confidence for the arbiter. Step 5B.2 (`c5_20261129_224417`) found zero eligible confidence transfers. |
| RF router (`aadde1ea93d0`) | Same ordered bins, pinned PR 35 two-pass RF, PR 38/39 cross-fit, inner-OOF band precision | Reuse. Keep fitted band cuts, routes, deferral population, confidence and base rates. Step 5B.1 (`c5_20261129_203014`) supplied no production replacement. |
| EBM (`d886ae5dcbdb`) | Shared 13-feature block `9cc10fa1f5cf…`, three reference interactions, ECE-gated isotonic, global raw F2 cut 0.53 | Reuse. Retain reference interactions and the GLASS raw/calibrated voter, nested cuts and flags. |
| XGBoost (`8bf1d66ecd54`) | Same ordered block, pinned XGBoost settings, ECE-gated isotonic, global raw F2 cut 0.50 | Reuse. Conditional research shortlist closed for this integration. Preserve black-box raw/calibrated scores, fold-specific cuts, flags and stack inputs. |

The EBM pairs are campaign × emp_var_rate_sigmoid_slope, euribor3m_sigmoid_slope × economic_curvature_intensity, and prior_x_stress × decay_x_density. Stage 1 retains cellular_downturn, subscribe_rate_by_euribor_bin and subscribe_rate_by_dow_month in order. Its ten-fold preprocessing excludes held-out labels. The retained target-derived features can use later fitting contacts and in-sample training encodings can include the row's own label. PR 42's temporal audit limits chronological claims. The Stage 1 F2 cut is selected on pooled OOF labels. The Stage 2 and 3 five-fold design remains distinct.

### XGBoost evidence

The Step 4B record `c4_20261129_110110` deferred the joint feature revision because both outer procedures did not qualify. F10 registration `c6_20261130_131706` binds the shortlist to `jed_alone`, balanced fitting-local weights and inner-OOF isotonic in folds 0–3, then unit weights and identity calibration in fold 4. Its raw F2 cuts also vary by fold. These outcomes do not identify a deployable all-training lock under the retained shared contract. Choosing the most frequent fold outcome would use evaluation results to select a new procedure.

In `c6_20261130_151231`, the calibrated log-loss benefit on 10,839 common RF deferrals was −0.00016625 for historical-to-matched producer drift (C1) and −0.00018956 for the matched procedure contrast (C2). C3 combines both effects. Both arbiters classified the whole-system contrasts as comparable. The candidate had 47 exact zeros across all rows, including one positive. F10 scored all saturated rows. No transfer threshold crossed and zero transfer fits ran. There is no need for a new fit or saturation remedy to adopt the reference.

### Full-fit SAGA evidence

PR 44 `c3_20261128_163341` reproduced the monthly W1/W3 failures. Corrected fits converged after 20/15 iterations with zero maximum probability change at double cap. The windows used past-monthly features and different training populations. Their evidence supports the rescaling method. It cannot activate it for the production full fit or identify all seven PR 42 warning emissions.

The train-only production reference check used `draw_training_side(indices_only=True)`, `LRFeatureEngineer.fit_transform`, the production scaler, and the accepted PR 39 LR settings from `temporal_validity.accepted_settings()`. On scikit-learn 1.8.0 the ordinary full fit converged at 19 of 5,000 iterations on 32,950 rows (3,712 positives). Reproduced nonconvergence is therefore absent. Leave the production option off. The local real-data test checks the actual pinned full estimator and its scaler without a refit. A different artifact result reopens the LR disposition.

When explicitly requested, the calibrated trainer checks the original standardized full fit. Only a capped balanced SAGA fit proceeds to matched corrected fits at the original and doubled cap. Both must converge and their maximum absolute positive-class probability difference on the fitting matrix must be at most 0.001. The requested setting and outcome travel in the saved configuration. Tuning, OOF clones and calibrators keep their original contracts. A full-fit result supplies no diagnosis of an individual tuning or calibration fold.

### Step 2B handoff

Verify the local six-role manifest and parents and assemble both frozen OOF tables through the existing training-input boundary. Require the PR 43 table digests, label fingerprint `b984d2a50527`, Stage 1 fold fingerprint `e4da0b4442f71ecf` and shared five-fold fingerprint `8aea082fcaf371b7`. Verify probabilities, cuts, route states, producing-model base rates and the separate full-refit identities before accepting either Stage 4 input. A missing pin requires restoring its exact bytes. A changed producer requires tracing the affected stream through its calibration, flags and stacking input.

The six reuse decisions schedule zero regeneration fits and leave the shared-DAG consolidation trigger inactive. Keep Deferred Engineering open through Step 2B production verification. Step 2A awaits independent review and the local pinned LR result.

## Commit 2, Step 2B verification

Step 2A passed independent review and 104 distinct Windows tests. The pinned LR full estimator converged in 19 of 5,000 iterations. The calibrated training path, the activated-case fold isolation test, and that specific artifact establish nonactivation for the retained production fit.

From `prototype/bank_pipeline`, run `python -m feature_research.final_upstream_inputs`. This rechecks the PR 39 acceptance chain and PR 38 router manifest, opens each immutable producer through the PR 43 training boundary, and compares its extracted configuration and ordered table with the accepted PR 43/44 evidence. It hashes the shared Stage 3 block cache without deserializing it. Available versioned producer sidecars are checked against the inventory. Missing ancillary exports are identified in the receipt. It checks the saved EBM interaction settings against the registered baseline and the current production definition.

| Stage 4 input | Rows × columns | Ordered OOF table SHA-256 |
|---|---|---|
| GLASS | 32,950 × 11 | `c493bc50d99a0e3aa9f293157b1a4fb712e878679651498e2b87d38c22686551` |
| Black-box | 32,950 × 11 | `365c849535d660d6a7de02cb102008a35bcb23f43bdce1ab7c19e864edf6f9af` |

A successful run prints both digests and a write-once `research_logs/pr45/c2_*/final_upstream_inputs.json` path. Preserve that receipt and its checksum. Commit 3 can call `feature_research.final_upstream_inputs.verified_inputs()` to obtain both DataFrames and their compact evidence in memory. The formula consumes calibrated voter probabilities, router evidence, route masks and producing-fold base rates. The Meta-XGBoost adapter uses the three route flags and a missing router probability on abstentions. PR 39's pinned run record covers production loading and the separate OOF and full-refit contracts. Stage 1 and Stage 3 cuts retain their recorded score spaces and selection scopes. These random-split OOF inputs retain the temporal limitations described above.

Keep Step 2B and Deferred Engineering open until independent review and a successful authoritative receipt binding the same LR digest to both verified inputs. At that point the SAGA item is eligible for closure for the retained production configuration. Its seven historical warning emissions still lack individual fit identities. A failure identifies a dependency to inspect before proceeding to Commit 3. Restore missing originals by pin and investigate mismatches before considering regeneration.

## Commit 4 extension — complete operating landscape

`python -m feature_research.arbiter_landscape` reads the sealed Commit 3 streams (`c3_20261202_013515`) and the accepted Commit 4 run (`c4_20261202_111406`). It fits no models and leaves protocol 1.0.1, its dispositions and both runs unchanged. A new `c4_*` run writes two records:

- `landscape_locks`: fitting-local locks for every outer training partition, written before any outer label is read. Locks cover 1-percentage-point tie-preserving cuts per confidence construction and three post hoc joint-threshold rules: complete registered objective, reference-recall anchor and safeguard-aligned. They also cover the replayed PR 39 rule (retained F2, coverage ≥ 0.50) for the four crossover cells.
- `operating_landscape`: the authenticated inventory of searches Commit 4 actually executed, with the inner condition behind each exclusion; locked outer evidence for every lock; exploratory pooled-outer sweeps, heatmaps and exact frontiers; and confidence-quality diagnostics.

Detailed arrays stay in the Git-ignored `landscape_locks.npz` and `operating_landscape.npz`. Every array digest is recorded in the tracked JSON, and `arbiter_landscape.read` checks them. `--verify RUN_ID` recomputes both records and archives fit-free and requires identical digests.

**Joint search.** Issuing the top g distinct-score groups as positive and the bottom h as negative (g + h ≤ G) covers every classification threshold combined with every score-monotone abstention threshold. That family includes the registered |score − threshold|, the issued-class probability and the within-class rank. Counts are separable, so frontiers are exact over all (G + 1)(G + 2)/2 pairs: about 3.7 × 10⁶ to 5.5 × 10⁷ per pooled outer stream here. They are computed with cumulative counts and range-minimum queries and never stored. The formulas' winning-vote confidence is not monotone in the vote margin. Its family is swept exhaustively, every margin partition times every abstention tie group. Each run checks that no swept family beats the exact frontier.

**Scopes.** Locked points are nested, but the alternative rules were defined after Commit 4 outcomes, so they are diagnostic until prospectively registered. Exploratory curves choose cuts on the rows they describe. Results become evidence only after review of an authoritative local run; record its run ID and interpretation here.

## Commit 5, Step 5A — bounded Stage 4 refinement

`research_logs/pr45/stage4_supplement_v1_1.json` (version 1.1.0, canonical SHA-256 `5c3777876b9271316adb2db7283943d82ecd19a09b32c41180ee9d255856ba6e`) registers the supplementary questions separately from protocol 1.0.1. Commit 4 and Step 4B training-side results informed them, so Step 5A results are nested, post hoc refinements that support Step 5B selection, not independent confirmation.

**Supplement amendment.** Version 1.0.0 (`stage4_supplement_v1.json`, `2c29396cde955e0ab8a8205028567bed667d9785c1fdf4a7cc87fc7be895860f`) stays unchanged beside 1.1.0, and the code checks that it is unchanged. It was used only for provisional, non-authoritative Linux executions, never committed or accepted; their run IDs and digests are listed in the amendment. Review before authoritative execution led to four corrections, all to verification and reporting:

- L0 reconstruction is an identity check within 1e-12, not bit-for-bit equality.
- Decisions at the implied class threshold must equal the locked two-cut decisions on every retained row.
- Outer compliance is reported per fold against each partition's own target and per-class budget, and pooled against the positive-weighted target.
- Matched coverage and the secondary-metric intervals are defined.

Fits, selections, cuts, targets and the primary contrasts do not depend on them.

1. `python -m feature_research.arbiter_refinement --register` authenticates the supplement and its seven parent records in a fit-free `c5_*` run (`supplement_registration`).
2. `python -m feature_research.arbiter_refinement --registration <RUN_ID>` writes a second `c5_*` run. Its first record, `refinement_locks`, holds:
   - every Linear routing fit receipt, within a hard aggregate cap of 120 ridge fits;
   - each partition's variant selection;
   - every two-cut profile lock.

   This record is written and authenticated before any outer label is read. It then writes `refinement_evaluation`, with:
   - the locked outer evidence, recording fitting-local feasibility apart from outer compliance;
   - the primary matched-recall contrasts;
   - the descriptive contrasts: full coverage, the 0.05 budget, matched coverage and the policy effect;
   - secondary-metric intervals on the same draws;
   - the fit-free mechanism diagnostics.
3. `--verify <RUN_ID>` replays the fits from their recorded coefficients without optimizing and must reproduce both records and both archives.

The Git-ignored `refinement_locks.npz` (variant scores) and `refinement_evaluation.npz` (outer actions) stay beside their digest-bearing records. Sealed L0 scores are rebuilt from their recorded coefficients as an identity check. The check allows 1e-12 for platform rounding and requires identical decisions; the sealed values are used everywhere downstream.

Results become evidence only after review of the authoritative Windows runs. Record both run IDs and the interpretation here.

## Commit 5, Step 5B — selection, transfer and crossover

`research_logs/pr45/stage4_selection_v1.json` (canonical SHA-256 `b78a283d93f2ca4eeb92bd7587a83b1c2c2dc2924d9770266805ec57f8b67e3f`) records how protocol 1.0.1 and supplement 1.1.0 apply to the accepted Step 5A records (`c5_20261202_153448`, `c5_20261202_153537`). It was written after those results had been examined. Four questions the registered text left open were decided by the research owner from two readings each:

- Partial AURC of the implied-threshold distance is a hard safeguard.
- Matched-recall loss is the only promotion endpoint.
- Own recall is measured against each model's native recall.
- Outer compliance is a reported diagnostic.

No threshold, margin, target or budget changed.

1. `python -m feature_research.arbiter_selection --select` writes a fit-free `c5_*` run with two records:
   - `selection`: dispositions, safeguards, adopted and registered policies, presets, the deferral-only effects and the transfer plan;
   - `crossover`: the original 2 x 2 at full coverage, plus normalized GLASS as a secondary comparison.
2. `python -m feature_research.arbiter_selection --check` lists every missing local input and stops, opening and fitting nothing. Those inputs are the Commit 3 archive and fit journal, the PR43 nested archive, the Step 5A archives and the PR43 holdout caches. If none is missing, it authenticates all of them through their existing readers. `--transfer <SELECTION_RUN>` repeats the same check, then spends the one registered pool per upstream on the selected procedure:
   - Both arms' pools are fitted and locked.
   - `transfer_locks` and its archive are authenticated before any held-out arbiter score.
   - Held-out labels are read after all scoring.
   - It writes `transfer_evaluation` and `step5b_handoff`.

   A fit, scoring or time failure is recorded as an inconclusive status for that arm, and replay reproduces it without re-executing.
3. `--verify <RUN_ID>` replays either run without fitting. For a transfer run, also pass `--transfer <SELECTION_RUN>`.

Linear is rejected for adoption on both upstreams because it fails the partial AURC safeguard. It stays as a research comparator for PR 46 and the controlled comparisons in PR 49. Normalized GLASS is comparable, so the original formula keeps the arm. Both native recall-oriented 2% policies fall short of their native recall by about 0.001, so each arm adopts its native full-coverage decision. The 2% primary policy and both presets remain registered experimental configurations; none is deployment-validated. The deferral-only effect holds the call cut fixed and auto-rejects the review band instead. It is kept beside the native-recall finding for PR 46.

PR 45 is the accepted research baseline, not necessarily the final Stage 4 architecture. PR 46, Alternative Arbitration and the Abstention Dilemma, starts from these selections, comparators and unresolved findings. PR 46 was inserted during Step 5B. The selection rules and the Step 5A and 5B records keep the numbering in force when they were written: their "PR 48" refers to work now in PR 46 and PR 49 (see the roadmap's numbering note).

Results become evidence only after review of the authoritative Windows runs. Record the run IDs and the interpretation here.

## Commit 5, Step 5C — PR 45 baseline and comparison specification

`python -m feature_research.arbiter_baseline --register` writes a fit-free `c5_*` run from JSON records only; no archive is opened and nothing is fitted. `--verify <RUN_ID>` rebuilds both records and checks their digests. The run has two records:

- `baseline_specification` freezes the PR 45 research baseline. It authenticates every parent and the chain between the Step 5A and 5B records, and it references existing artifacts and records by digest instead of copying them. It contains:
  - the Stage 1–3 producers, contracts, folds and routing profiles (Commit 2 receipt and PR 39 records);
  - the selected Stage 4 procedures: the original formula on GLASS and searched Meta-XGBoost on black-box;
  - the adopted native full-coverage policies;
  - the registered primary policy and candidate presets, with their adoption and transfer status;
  - the research comparators;
  - the structured PR 46 handoff.
- `comparison_registration` registers `research_logs/pr45/stage4_comparison_v1.json` (version 1.0.0, canonical SHA-256 `4f36b4d4ed1082cccc0ebe296a04d6d55712dd0a35342a562c0b5665bbc0ad75`) against that baseline. PR 46 evaluates against it; PR 49 applies it, with any PR 46 amendment, to the final architectures. No comparison has been executed.

  Before registration the specification was clarified on four points (no comparison had been computed):
  - **Coverage prescriptions:** the scalar confidence cut is the reference procedure. A mechanism may register its own fitting-local procedure before evaluation, such as an exact two-cut policy or an independent reliability estimator. Locks are applied unchanged, ties are never split, requested and achieved coverage are reported, and the full 10–100% grid is kept.
  - **Matching:** locked training-selected policies are the only policy, adoption, compliance or transfer evidence. Label-free coverage matching on evaluation rows is descriptive.
  - **Verdicts:** the training side keeps the protocol 1.0.1 rule with its fold-SD condition. The test split has no outer folds, so test-side verdicts use the same margins and bootstrap interval without that condition and are labelled interval-only. Every contrast is a benefit; for lower-is-better metrics such as loss and AURC, benefit is reference minus candidate.
  - **Stage-wise populations:** Stage 4 decides every row only at full coverage. Comparisons name the whole, retained or shared issued-decision population. Stage 2 keeps its frozen routing contract; a prescription it cannot meet is unavailable. Safeguard failures are flagged but never remove a result from reporting.

The baseline is a selected research reference, not a deployment-validated architecture. GLASS native transfer **failed**: replacing fold-average upstream inputs with full-refit inputs raised held-out loss by 0.011, against a 0.005 limit, and flipped 2.7% of decisions; the arbiter replica contrast was unchanged. Black-box native transfer is **inconclusive**: the pool chose Meta proposal 6, but the nested partitions chose proposals 2, 9, 4, 2 and 8. Both pools are spent.

**PR 46 handoff (details and sources in `baseline_specification.pr46_handoff`):**

- **Linear:** AP improved in Commit 3 (GLASS +0.016, black-box +0.015), but matched-recall loss was only noninferior or comparable. It fails the partial AURC safeguard (+0.011 GLASS, +0.026 black-box).
- **Normalized GLASS:** comparable.
- **Routing-indicator variants:** none advanced (largest inner gains about 0.0001 AP and 0.0002 loss, against a 0.005 margin).
- **Winning-vote confidence:** inverts across issued classes.
- **Native recall:** both native recall-oriented 2% policies fall short of the floor by about 0.001, so each arm falls back to full coverage.
- **Deferral-only effect:** small (loss within 0.0005).
- **Outer compliance:** 3 of 63 policies.
- **Chow rule:** its effective recall is at most 0.0024, the conflict between cost-optimal deferral and effective recall.
- **Open question:** whether any mechanism makes abstention worthwhile across the 10–100% coverage grid.

The developer configuration surface is documented in `documentation/developer_configuration.md`. Notebook controls go to PR 47 and consolidation to PR 48.
