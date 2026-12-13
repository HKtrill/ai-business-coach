# PR 47 — Commit 3, Step 3A: partition graph, computation and label isolation

**Status.** Implemented and registered (revision 4). Validated on fixtures and fit-free on the training rows. The first authoritative Windows profiling attempt (`c3_20261210_160315`) completed but was insufficient: the registered GLASS configuration was proven infeasible on the corrected inputs. Revision 4 registers a bounded GLASS amendment, a feasibility validation and a GLASS-only profiling continuation (below). The execution design is **pending**: it is locked by the registered decision rule from the composed Windows profile and an approved allocation. Step 3B is not authorized before that record exists. No corrected score, router state, lock or outcome exists.

## Registrations

| File | Id and version | Canonical SHA-256 | Governs |
|---|---|---|---|
| `step3a_execution_v1_r4.json` | `pr47-step3a-partition-graph` 1.0.0, revision 4 | `42229500…` | revision 3, plus the GLASS amendment binding, the feasibility validation, the GLASS-only profiling continuation and the composed decision |
| `step3a_execution_v1.json` | `pr47-step3a-partition-graph` 1.0.0, revision 3 | `c338b041…` | kept byte for byte: the first profiling attempt was made under it |
| `step2b_glass_amendment_v1.json` | `pr47-step2b-glass-pass1-cardinality` 1.0.0 | `742fe669…` | amends Step 2B `procedures.stage2` (`4cb9a60a…`): GLASS `min_pass1_rules` 2 → 1 |
| `development_comparisons_v1.json` | `pr47-development-comparisons` 1.0.0 | `3baef45d…` | the outstanding Commit 1 comparison registrations |

They are pinned in `corrected_cascade/step3a.py` and `corrected_cascade/amendment.py`. `python -m corrected_cascade --graph` re-derives them from the code and the historical records (32 checks, including the preserved revision 3 file and the code and settings reconciliation). The Step 2A and Step 2B registration files and records are unchanged; the Step 2B code reads the amendment in two places (`registration.procedures`, `stage2.settings`).

**Revision 4** corrects the GLASS configuration after the first authoritative profiling attempt, `c3_20261210_160315` (content `d470da08…`). That attempt completed in 3,001 s. Every pool, the ten non-GLASS P2 kinds and the two-copy LR probe finished. Both GLASS steps stopped with `SelectorInfeasibleError` in an inner out-of-fit Pass 1 selection: CBC proved infeasibility, so this was not a time limit, memory failure or concurrency failure. The record is kept as legitimate evidence.

- **Diagnosis.** The router received the registered configuration. Candidate generation, the quality gates and the label-excluded inner features worked. The conflict is between three settings: the two-rule minimum, the 20 % unique-row floor and the union NPV floor of ≥ 95 %. Relaxing any one of them restores feasibility; relaxing union support or the leakage cap does not. The gated corrected candidates nest heavily, so no two keep 20 % unique rows each while their union keeps its NPV, yet single candidates meet every union obligation.
- **Amendment** (`step2b_glass_amendment_v1.json`). `min_pass1_rules` goes from 2 to 1 for every corrected GLASS fit. The union NPV floor is a contract class obligation, and the novelty floor guarantees that every selected rule covers rows of its own; the minimum is a structural profile setting. Nothing else changes: per-rule gates, the novelty floor, the eight-rule maximum, every union obligation, all of Pass 2, the objective, the 300 s CBC limit, gap 0 and the selection semantics. The amendment is not a fallback: one value applies to every fit. An infeasible selection still fails its fit, and a further change needs a new registration. The PR 37 profile, the PR 38 primary and every historical control keep the value 2.
- **Feasibility validation** (`--feasibility`, registered before execution). The two failing GLASS steps (router fit and cross-fit fold 0 on `pair_0_1`, each with its M3 repeat) run side by side under the profile's GLASS step limit, and every rule selection is recorded. To be accepted, both fits must be accepted, every fit must make 7 feasible selections with 2 CBC phase states each, the registered constraints must hold, and the label-excluded inner pathway must pass its isolation checks. An infeasible selection is diagnosed by single relaxations run on copies, never by continuing. A finished validation is final.
- **GLASS-only continuation** (`--profile-glass`). This runs only after an accepted validation. It re-measures P2 `glass_router`, P2 `glass_crossfit` and P3 `glass` at the base W, with the profile's functions, limits and outputs. The other base observations are retained, and the base profile's single repeat is not consumed.
- **Composed decision** (`--decide <base> --continuation <run>`). The base steps, with the three GLASS steps replaced, go to the unchanged decision rule. That happens only when the composition reconciles. The base record must be the pinned one. The continuation must use the current registration, code, environment, population, W, hardware, limits and outputs. Re-deriving the code identity with the changed files' profiled digests must reproduce `2f40cb71…`: the profile harness `profiling.py`, `execution.py` and `graph.py`, and every producer, are unchanged. Every retained kind's settings section must equal its profiled section.

**Revision 3** replaces revision 2 (`7bc5d1f7…`) before acceptance, after a second independent review; nothing was profiled, decided or executed under either earlier revision. It closes one concurrency boundary, recorded in the registration's `revision.changes`:

1. **Complete concurrency evidence.** Parallel GLASS needs more than equal sequences. The serial step and every copy must reconcile their rule digests, selection records and CBC phases with their metered counts. Those counts must equal the registered per-fit expansion (7 selections and 14 CBC phases per GLASS fit) times one fit, or two with an M3 repeat. The copies must be exactly copies 0 to W − 1, each once. Anything missing or inconsistent selects the serial fallback.
2. **Solver-only concurrency.** P3 measured GLASS fits running beside each other with nothing else running, so GLASS now runs only beside other GLASS fits. Nothing else starts beside a GLASS fit, and a GLASS fit never starts beside other work; mixed workloads would need prospectively registered evidence. Cleared parallel GLASS (up to W at once) is kept. The executor and the makespan projection share one lane rule (`execution.admit`).

**Revision 2** replaced revision 1 (`2c7ff889…`), and its changes are kept in `revision.history`:

1. **Profiling limits are enforced.** Steps run in supervised workers. A step over its limit, or over what is left of the 6 h total, is stopped with its whole process tree (CBC included) and recorded with its progress.
2. **The decision authenticates its evidence.** It checks the profile and the approved W against the profiled one. Parallel GLASS needs complete, nonempty, exactly equal concurrency evidence.
3. **Contracts bind raw predictor values.** Every session re-derives all planned contracts before any cache hit.
4. **Completion is separate from sufficiency.** The record says whether the attempt finished and, separately, whether it supplies the evidence the decision needs. The Stage 4 reserve is sized by a preliminary conservative expansion.

The comparison registration and every count, population, procedure and isolation rule are unchanged.

## The graph

The five existing outer assignments (`make_folds(y, 5, 42)`, fingerprint `8aea082fcaf371b7`) are the blocks.

| Design | Bundles per arm | Fold k: Stage 4 fitting streams | Fold k: outer stream | Final Stage 4 | Deployment producers |
|---|---|---|---|---|---|
| `excluded_block` | 16: 10 `pair_i_j`, 5 `outer_k`, 1 `full` | block j ≠ k scored by `pair(min(k,j), max(k,j))` | block k scored by `outer_k` | the five outer streams | `full` |
| `economical` | 11: 5 `upstream_k`, 5 `outer_k`, 1 `full` | S_k = {k+1, k+2} scored by `upstream_k`, fitted on U_k = {k+3, k+4} (mod 5) | block k scored by `outer_k` | the five outer streams | `full` |

A pair bundle is fitted once and scores both of its omitted blocks through two scoring requests. Each bundle's as-of history is its own pool, and the rows it scores are new rows of that reference. Every procedure keeps its Step 2B seeds; the economical split is positional and has no seed. The six `full` and `outer_k` bundles have identical contracts in both designs. The economical design is not the excluded-block design made cheaper. It halves each fold's Stage 4 fitting rows, puts weaker producers behind the fitting streams and doubles the training-size shift. In exchange, no S_k label reaches an S_k stream's producers.

Fit-free populations (each pool's own reference; the 16 excluded-block pools equal the accepted Step 2A contexts):

| Pools | Fitting rows | Positives | History-only rows | First eligible day |
|---|---|---|---|---|
| `full` | 32,033 | 3,697 | 917 | 3 |
| `outer_k` | 25,620–25,634 | 2,955–2,960 | 726–740 | 3 |
| `pair_i_j` | 18,810–19,224 | 2,210–2,217 | 546–960 | 3–5 |
| `upstream_k` | 12,339–12,675 | 1,467–1,476 | 505–841 | 4–7 |

Stage 4 fitting rows per fold: 25,219–25,498 (excluded-block) and 12,338–12,669 (economical). Outer evaluation rows: 32,033 eligible over the five folds, with 917 refused (15 positives). A scored row is eligible iff its contact day is at least its producers' pool's first eligible day. Refused rows are counted and never scored.

## Nodes

Each bundle holds the Step 2B procedures as nodes. The pool and the shared Stage 3 block are one node each, read by both arms.

| Kind | Arm | Procedure | Parents | Lane |
|---|---|---|---|---|
| `pool` | shared | `FittingPool` | — | parallel |
| `stage3_block` | shared | `stage3.make_block` | pool | parallel |
| `lr` / `mlp` | GLASS / OPAQUE | `stage1.fit_lr` / `fit_mlp` | pool | parallel |
| `glass_crossfit` / `rf_crossfit` | GLASS / OPAQUE | `stage2.crossfit_glass` / `crossfit_rf` | pool | solver / parallel |
| `glass_router` / `rf_router` | GLASS / OPAQUE | `stage2.fit_glass` / `fit_rf` | pool | solver / parallel |
| `ebm_lock` / `xgb_lock` | GLASS / OPAQUE | `stage3.ebm_interaction_lock` / `xgb_training_lock` | block, Stage 1, router cross-fit | parallel / **exclusive** |
| `ebm_producer` / `xgb_producer` | GLASS / OPAQUE | `stage3.fit_producer` | block, lock | parallel |

A scoring request (`<bundle>.<arm>.score_b<k>`) reads its bundle's pool and the arm's three producers and scores one block through the ordinary training-row paths. Every row's canonical contact day is authenticated.

**Router protocol inside the graph.** Step 2B kept the PR 38 evidence and fit status unchanged but did not register their consequence inside the graph. Step 3A adopts the frozen PR 38 consequence unchanged for every GLASS and RF fit, cross-fit folds included. An unproven ILP incumbent gets the M3 documentation repeat (the identical fit once). A fit whose status is not accepted (`valid_optimal`, `valid_unproven_documented`, `fallback_accepted_after_review`) is never scored (M4). PR 44 needed the M3 repeat on four of five outer GLASS fits, so M3 roughly doubles the dominant GLASS cost. Because CBC keeps its registered 300 s elapsed-time limit, a time-limited incumbent can depend on machine load. Whether GLASS fits may run in parallel is therefore measured, not assumed.

**Persistence.** The stored GLASS router is a serving copy without its fit-time machinery (closures, selectors, generators, rankers and the disabled rejection logger, which hold unpicklable lambdas). It must route the fitting rows identically before it is stored.

## Isolation

| Layer | How outer block k is excluded | Evidence |
|---|---|---|
| Supervised features, scaling, fitting, MLP stopping, calibration, router selection, Pass 1 remainder, Stage 3 locks, cuts | every as-of context and fit is a pool (or a subset of one) that excludes block k; Step 2B procedures inside the pool | `graph.verify`, Step 2B tests |
| Scoring | block k reaches fold k only through `outer_k`'s scoring request | `test_partition_graph` |
| Stage 4, reliability, review policy | fold k reads fitting streams of other blocks only (Stage 4 plan) | `graph.verify`, Step 4A |

Direct isolation: a fitting block's own labels never reach its own upstream stream. Indirect dependence remains in the excluded-block design. Block j's stream comes from producers fitted on blocks outside {k, j}, whose own streams train the same Stage 4. This within-pool stacking dependence is disclosed, not removed. Neither design is full recursive nesting or a chronological experiment (PR 53).

The perturbation test flips every label of blocks 0 and 1 and reruns the whole `pair_0_1` bundle. The bundle's contracts and every output stream (OOF probabilities and flags, router states, Stage 3 locks and scores, request scores) are bit-for-bit unchanged.

## Identity, store and recovery

A producer's contract holds:

- its kind, arm, entry point and lane;
- its context's ordered rows, labels, canonical contact days and raw inputs (`inputs_sha256`: every column of every fitting and history-only row), and the block fingerprint;
- the feature construction and schema digests;
- the settings section digest;
- its parents' contract digests (Merkle);
- the LF SHA-256 of the production code, the environment (Python, OS, packages, thread caps, CBC binary) and the output schema.

A request's contract holds the producers' digests and the target rows, days and raw inputs, never their labels. A target block's predictors therefore change its requests only, never the producers that score it, and an excluded block's labels change neither. The plan's population identity binds the whole training frame (`inputs_sha256` included).

Every session, first or resumed, re-derives every planned contract from the population, settings, code and environment it would run with. It refuses to start unless they equal the plan (`execution.authenticate_dependencies`), so a completed node is never reused after any dependency changed. A cache hit also needs every output's recorded SHA-256 and size. Anything else raises `StateError` and is never rebuilt under that identity.

The run folder holds the plan and session records (tracked). Node contracts, attempts, outputs and receipts are Git-ignored and bound by the session records' receipt digests. Outputs are written to a temporary folder, moved into place, then receipted. A crash before the receipt leaves an interrupted attempt, which is set aside and re-executed on resume. Exceptions, unaccepted router fits, deadlines and lineage failures are terminal for the run and block descendants only.

| Situation | Registered handling |
|---|---|
| Infeasible router fit | node fails (`not_accepted`) with its evidence; dependants blocked; the affected streams and contrasts are unavailable (inconclusive); nothing relaxed, re-searched, dropped or replaced |
| Solver time limit | incumbent and gap recorded; M3 repeat; undocumented → not accepted |
| Greedy fallback | `fallback_unreviewed`, not accepted; only the PR 38 review, as a registered continuation, can accept it |
| Invalid lineage | the run stops; recovery is a new run id |
| Unusable artifact | node fails (terminal) |
| Interruption or crashed worker | re-executed on resume as a new attempt |
| Worse component metrics | not a failure |

## Execution

Each node runs in a spawned process with one BLAS/OpenMP thread, `LOKY_MAX_CPU_COUNT=1` (so `n_jobs = -1` runs serially instead of oversubscribing) and `PYTHONHASHSEED=0`. Each worker re-derives its node's contract from what it loaded and refuses to run unless it equals the plan. Stopping a worker stops everything it started. On Windows, `taskkill /T /F` ends the process tree, CBC included. On POSIX, each worker leads its own process group, which is killed as a whole.

The executor runs at most W nodes at a time. At most `solver_workers` GLASS fits run at once (W when the profile clears parallel GLASS, else 1), and only beside each other: nothing else runs beside a GLASS fit. This is solver-only concurrency, the workload the profile measured. The XGBoost weighting lock is exclusive: its registered matched-fitting-time tie rule then reads uncontended wall seconds. Deterministic nodes produced bitwise-identical output streams serially and in parallel on the fixture bundle.

## Ledger (registered shape)

| Per pair bundle (both arms) | LR | MLP | GLASS fits | Selections | CBC phases | GLASS forests | RF forests | EBM | XGB | As-of contexts |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed | 111 | 111 | 6 | 42 | 84 | 36 | 222 | 37 | 25 | 312 |
| conditional maximum | +2 | — | +6 (M3) | +42 | +84 | +36 | — | — | — | +36 |

| Design | Bundles | Nodes + requests | GLASS fits (+M3 max) | CBC phases (+M3 max) | RF forests | LR / MLP fits | CBC theoretical ceiling |
|---|---|---|---|---|---|---|---|
| `excluded_block` | 16 | 192 + 50 | 96 (+96) | 1,344 (+1,344) | 3,552 | 1,776 / 1,776 | 112 h (224 h with M3) |
| `economical` | 11 | 132 + 30 | 66 (+66) | 924 (+924) | 2,442 | 1,221 / 1,221 | 77 h (154 h with M3) |

The expansion reproduces the Step 2B preliminary table. An LR or MLP fit builds 3 + K + K² as-of references but computes 2 + K + K²: the served state computes nothing until it scores. On fixtures, every node kind's metered trainer calls fall inside [fixed, fixed + conditional] (`graph.reconcile`).

## Time: what is known

| Basis | Value |
|---|---|
| Theoretical ceiling | 300 s per CBC phase × phases (table above); not an expected runtime |
| Historical (Windows) | PR 44: 9 GLASS fits (5 + 4 M3 repeats), 63 selections, 126 CBC phases in 5,064 s, every time limit a Pass 2 Phase 1 (300–405 s); 5 RF fits, 185 forests in 387 s. Step 2A: 16 as-of contexts in 78 s. Step 2B: 16 pools in 74 s |
| Sandbox (Linux, 2 cores, not authoritative) | one fold context 3.4–4.8 s; one synthetic fit: LR 0.03 s, MLP 0.8 s, RF forest 3.7 s, EBM 3.4 s, XGBoost 1.8 s; fit-free preflight 83–118 s |
| Estimate (projection model, estimated node costs) | about 37 CPU hours (excluded-block) and 27 (economical). GLASS in parallel at W = 4–8: about 6–10 h of wall time (excluded-block) or 4–8 h (economical). GLASS serialized: about 31 h and 23 h |

No corrected Windows timing exists yet, and no wall-time ceiling is registered.

## Optimizations

| Status | Item | Effect |
|---|---|---|
| adopted | one bundle per unordered pair, two requests | 10 of 20 three-block bundles eliminated |
| adopted | shared pool and Stage 3 block nodes (stored once, loaded verified) | ~11 pool and 3 block rebuilds per bundle eliminated (estimate ~1–3 CPU-min per bundle) |
| adopted | design-independent contracts | six bundles shared by both designs |
| adopted | worker thread caps | no W × cores oversubscription; serial = parallel streams |
| adopted | write-once receipts and verified resume | no recomputation of completed nodes |
| not adopted | sharing the H∪E as-of reference across stages | < 1% of projected CPU; touches accepted Step 2B entry points |
| not adopted | sharing GLASS and RF cross-fit contexts | ~1–2%; touches the accepted router integration |
| rejected | forest or ranker reuse across arms | prohibited by PR 37 cross-arm independence |
| rejected | Phase 2 warm start | CBC's MIP start produced a wrong proven optimum (historical) |
| amendment candidate | CBC `timeMode="cpu"`; a deterministic node limit | would change the registered solver limit; needs a prospective amendment and parity checks |
| amendment candidate | a numpy as-of state construction | would change the accepted Step 2A construction digest |

## Profiling and the decision

`python -m corrected_cascade --profile --workers W` is registered and bounded. It runs four steps:

- **P0**: environment, hardware, the code and registration identities.
- **P1**: times all 21 pools, fit-free.
- **P2**: runs every node kind once, serially, on `pair_0_1`. A GLASS step is the whole PR 38 procedure: the fit, its conditional M3 repeat and its fit status. The GLASS cross-fit runs its first fold only. The EBM lock reads the RF abstentions as a timing stand-in.
- **P3**: runs W simultaneous copies of the identical P2 GLASS router step, then W simultaneous LR fits.

**Enforcement.** P1 and P2 run in one spawned worker, and each P3 copy in its own; the command only supervises. Each step has its own limit:

| Step | Limit |
|---|---|
| P1 (all pools) | 1,800 s |
| a P2 node | 5,400 s |
| a P2 GLASS step (fit and M3 repeat) | 2 × 5,400 s |
| a P3 probe | 7,200 s |

No step ever gets more than what is left of the 21,600 s total. When a step exceeds its limit, its whole process tree is stopped (CBC included) and the step is recorded as `timed_out` with the progress it had reported; the run stops there. An interruption or exception stops every worker first, and the record is still written, marked incomplete.

**What it records.** Workers send permitted fields only: timings, call counts, epochs, iterations, CBC states and gaps, router status categories, M3 outcomes and rule-set digests. Nothing fitted leaves a worker. No score, metric, threshold, gate or lock decision is recorded, and no row outside the pool is scored.

The record separates the **attempt** (complete, stopped, interrupted or failed) from its **sufficiency**. A sufficient profile has:

- the fitting rows of every pool;
- one valid observation of each of the 12 node kinds;
- accepted GLASS cross-fit and full-fit steps;
- the LR node's measured as-of state seconds.

An insufficient profile may be repeated once, and `--profile` refuses any other attempt.

`--decide` applies the registered rule:

- **Authentication.** The record's sidecar and content digest must hold. Its procedure, registration digest, context, limits, permitted outputs, configuration (W, worker environment, the production source and settings), code SHA-256, node environment and population identity must equal the current ones. Otherwise there is no design.
- **Sufficiency.** A missing or invalid observation stops the decision: the profile may be repeated once. A GLASS step that is not accepted stops it with no design. A stopped attempt that is still sufficient may decide.
- **Workers.** The approved W must lie between 1 and the profiled W. Only W equal to the profiled W can clear parallel GLASS. A smaller W takes the registered conservative rule: GLASS runs alone, and other lanes keep the slowdown measured at the profiled W.
- **Solver policy.** GLASS runs in parallel, up to W fits at once and only beside each other, only if all of these hold:
  - the serial step's evidence is nonempty and complete: one metered GLASS fit (two with an M3 repeat), one rule digest and one selection record per fit, and metered selections and CBC phases equal to 7 and 14 per fit and to the recorded counts and phase sequence;
  - exactly copies 0 to W − 1 completed, each once, each with complete evidence;
  - every copy reproduced the serial step exactly: fit status, M3 outcome, every fit's rule digest and the whole phase sequence (no prefix comparison).

  Failed, incomplete, inconsistent, duplicated or timed-out probes never clear it. Otherwise GLASS fits run one at a time with nothing beside them.
- **Projection.** The makespan of each design is projected by list scheduling the actual graph under the executor's lane rule, with the profiled node costs. Costs are scaled by fitting rows. GLASS per-fit costs are multiplied by the M3 factor (2.0 if M3 was observed, else 1.8) and by the measured slowdown of their lane. Without a complete LR probe, other work assumes no parallel gain (× W). Requests are never profiled, because no held-out row may be scored; they take a registered allowance: 4 × 3 × the LR node's measured seconds per as-of state + 60 s.
- **Design.** The excluded-block design is chosen if its makespan plus a 25% recovery share fits the approved allocation minus the reserves (Stage 4 2.5 h, replay 1 h, standalone 1.5 h). Otherwise the economical design is chosen if it fits. Otherwise the step stops; a larger allocation or a registered amendment is needed, decided without outcomes.

It prints the decision and writes nothing. The write-once `step3a_design` record follows the review and the approval of the allocation.

## Stage 4 dependency plan

All downstream consumers read the same sealed request streams by receipt digest:

- the PR 45 formula and Meta-XGBoost;
- the PR 46 anchored fusion and its score-only ablation;
- the issued-class reliability control;
- the router-state offset models;
- policy and review evaluation.

No consumer regenerates an upstream model.

The preferred plan is recursive. The PR 45 inner plan (3 stratified folds, seed 42) is rebuilt on each fold's Stage 4 fitting rows. Risk targets come from classifier calls on rows outside the classifier fit (the PR 46 `lineage.subfits` pattern), and policy locks use out-of-fit risk estimates.

**Stage 4 reserve (preliminary conservative expansion).** Step 4A registers the exact tree. Until then, the 2.5 h reserve is sized from historical caps as upper bounds. The expansion covers, per arm, six Stage 4 sites (five outer folds and the final fit):

| Category (per arm and site) | Upper bound | Basis |
|---|---|---|
| Classifier selection, calibration maps included | 118 | PR 45 predictive plan caps: formula 4, Meta trees 42, linear ridge 62, sigmoid 10 |
| Classifier subfits for out-of-fit risk targets | 9 | PR 46 `lineage.subfits`: 3 single-fold and 6 half-fold refits |
| Fusion challenger and score-only ablation | 30 | PR 46 Step 3B cap 150 per arm over five partitions |
| Reliability: controls, regions, offsets, H3 challenger | 60 | PR 46 Step 4B cap 300 per arm over five partitions |
| Conditional: replay refits | 15 per arm | PR 46 Step 4B reproduction gates, only if Step 4A registers a replay gate |
| Policy, cut and review-band selections | not fits | seconds: PR 45 Commit 4 took 6.1 s for ten partitions |

**Measured (Windows, frozen upstream inputs).** PR 45 predictive seal: 18.3 s for ten partitions. PR 45 full-population fits: 1.4 s and 24.0 s. PR 46 Step 3B: 156 fusion fits in 6.35 s. PR 46 Step 4B: 164 fits in 34.8 s; the largest fit took 0.923 s and the step 90.7 s in total.

**Estimate.** 2,604 fits (+30 conditional) × 2.5 s, plus 998 s for evaluation, authentication and policy, gives about 2.1 serial hours.

**Outstanding.** The exact tree, Stage 4 caps and limits (Step 4A), and the corrected streams' inference cost (Step 4B).

A disjoint fallback (StratifiedKFold(4, 42): classifier 50%, risk 25%, policy 25%) is fully specified. It activates only if Step 4A's registered tree is projected to exceed the reserve, and that is decided before any Stage 4 outcome. Step 3A fits no Stage 4 model.

## Development comparisons (Commit 1, outstanding)

`development_comparisons_v1.json` governs training-side development evidence only. Any test-side use needs comparison amendment 1.2.0 (as 1.1.0 requires). Amendment 1.1.0, specification 1.0.0 and protocol 1.0.1 are bound by digest and unchanged.

| Element | Registration |
|---|---|
| Populations | native historical denominators unchanged; corrected outer rows 32,033 (917 refused, counted); paired contrasts on these common rows |
| Primary family (m = 8) | P1 corrected GLASS vs PR 45 GLASS; P2 corrected OPAQUE vs PR 45 OPAQUE; P3/P4 each corrected Stage 4 vs its strongest fitting-local upstream control; each on whole-system loss at matched effective recall and on AP |
| Control selection | per fold, largest AP on the fold's Stage 4 fitting rows among Stage 3 raw, Stage 3 calibrated and Stage 1 scores; ties in that order (`comparisons.select_control`) |
| Matching | `stage_value_inputs.matched_cut` on fitting rows; P1/P2 to the PR 45 arm's fitting-local recall, P3/P4 to the Stage 4's; the 0.01 recall gap of `arbiter_refinement.verdict` |
| Margins, verdicts, safeguards | protocol 1.0.1 (0.005; lower bound and fold-SD rule; recall and retention ≤ 0.02, Brier ≤ 0.005, ECE ≤ 0.05 for probabilities) |
| Uncertainty | paired bootstrap stratified by fold × class on the common rows, 12,000 replicates, seed 4506, identical draws; resampling identity recorded before outcomes (`comparisons.resampling_identity`); Bonferroni 1 − 0.05/8 |
| Missing and infeasible | unavailable fold → contrast inconclusive (no fold dropped); unattainable match → inconclusive |
| Descriptive | everything else, at 95%, never promoting |

## Commit 1 disposition

| Item | Status |
|---|---|
| Corrected configuration | registered (Step 2B); completed for the graph (router protocol) |
| Comparison populations and common rows; primary contrasts, endpoints, margins, safeguards, family, uncertainty, fold consistency, infeasible matches; fitting-local control | registered (`development_comparisons_v1.json`) |
| Trainable-node inventory and fit ledger | registered (both designs) |
| Windows time limits, allocation and executed design | **pending**: the registered profile, the decision rule and an approved allocation close it in the `step3a_design` record |

## Commands

```
python -m corrected_cascade --graph
python -m corrected_cascade --preflight --out <file>
python -m pytest tests/corrected_cascade -q -p no:cacheprovider
python -m pytest tests/realdata/test_pr47_partition_graph.py -m realdata -q -p no:cacheprovider
python -m corrected_cascade --profile --workers W            (Windows, after review; first attempt c3_20261210_160315)
python -m corrected_cascade --check                          (Step 2B and the GLASS amendment)
python -m corrected_cascade --feasibility                    (Windows, revision 4)
python -m corrected_cascade --profile-glass                  (Windows, after an accepted validation)
python -m corrected_cascade --decide c3_20261210_160315 --continuation <run> --allocation-hours H --workers W
```

## Not claimed

The amended GLASS configuration has not yet been validated on Windows; the sandbox diagnosis behind it is not an authoritative record. Other pools' GLASS selections are not screened: under the registered rule an infeasible one stops its node in Step 3B and needs a new registered amendment. The graph, isolation, identities, ledger, store, executor, resume and profiling procedure are executable. They are verified on fixtures, and fit-free on the training rows. The profiling limits, process-tree termination, authentication, sufficiency and concurrency rules are verified on fixtures with short synthetic deadlines. No corrected producer has been fitted on the training rows. No predictive, routing, calibration or runtime result of the corrected graph is claimed.
