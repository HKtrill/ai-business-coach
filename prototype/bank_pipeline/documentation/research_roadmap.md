# Roadmap

**Numbering:** PR 46 was inserted during PR 45, shifting subsequent PRs up by one. Historical research records retain their original numbering.

## Phase 2 — Research Organization, Training Research, and Optimized Cascades

## PR 46 — Alternative Arbitration and the Abstention Dilemma

**Objective.** Determine what Stage 4 adds to the frozen voters, whether different fusion improves decisions, and whether an independent reliability estimate makes review worthwhile. Select a research architecture and operating policy for GLASS and OPAQUE separately; full coverage, a simpler upstream combination, a research-only challenger and an unresolved transfer disposition are all legitimate outcomes.

**The Abstention Dilemma.**
- At about 11% prevalence, with Stage 4 ranking near an average precision of 0.40, calibrated posteriors rarely justify a positive call over review. Under the registered costs the Chow rule called only 0.24% of positives.
- Cost-optimal deferral therefore removes low-confidence positive calls and lowers effective recall. Recall-constrained review bands instead fall among correct rejections.
- PR 45 consequently adopted native full-coverage decisions on both arms.

PR 46 asks whether better evidence, reliability estimation or a clearer objective can resolve this trade-off, and reports where it cannot.

**Boundaries.**
- Stages 1–3 stay frozen at the PR 45 Commit 2 producers. Revisiting them requires compelling evidence of a necessary upstream limitation and a separately justified investigation.
- GLASS keeps mathematical interpretability and traceable decisions as requirements. The black-box arm (OPAQUE) may use more flexible mechanisms. The arms need not share a mechanism if the controlled comparisons stay defensible.
- Register candidates, objectives, endpoints and selection criteria before evaluating them. Diagnostics and empirical evidence decide which candidates advance; no method is assumed to succeed, and added complexity must earn its place.
- Do not repeat rejected PR 43–45 experiments without new evidence:
  - routing-indicator Linear variants;
  - winning-vote confidence as an abstention mechanism;
  - Meta-XGBoost on the same three inputs as a fusion upgrade;
  - the Chow rule under the current costs;
  - symmetric distance bands at recall-oriented thresholds.
- Results remain conditional on the upstream OOF producers and on previously examined training rows. Independent generalization claims need genuinely independent data.

### Commit 1 — Roadmap Planning and Root README Update

- [x] Approve this plan, the six-commit order and the fit ceilings in Commits 2–5; ceilings are not commitments, and no budget transfers after outcomes. A negative gate closes a branch of research and still produces a result.
- [x] Record PR 45 comparison specification v1.0.0 (canonical SHA-256 `4f36b4d4ed1082cccc0ebe296a04d6d55712dd0a35342a562c0b5665bbc0ad75`) as the common contract. Any amendment must name the new comparison it governs.
- [x] Deliver each step as an incremental patch with base SHA, patch SHA-256, footprint, PowerShell commands, required inputs, expected receipts and targeted tests of the changed scientific boundaries. Reuse existing modules, adding an adapter only where a new target or contract requires it.
- [x] Run substantial numerical stages through a thin PowerShell wrapper that validates pins, writes a transcript, propagates failures and resumes only from an authenticated boundary.
- [x] Include the accepted root README update. Preserve PR 45 records, historical numbering and comparison roles.

### Commit 2 — Frozen Inputs, Stage Value and Available Information

**Objective.** Identify whether the actionable limitation is voter disagreement, discarded evidence, poor error ordering or a conflict between review cost and recall, with zero estimator fits and one authenticated replay per needed archive.

#### Step 2A — Authenticate inputs and register diagnostics

- [x] Authenticate the frozen Stage 4 inputs through `training_side`, `training_inputs`, `final_upstream_inputs.verified_inputs()`, the PR 45 seal and existing archive readers. Use fold base rates for OOF rows and the stored full-population rate for new rows; no test loader.
- [x] Inventory candidate evidence per arm (scores, routed evidence, disagreement, margins, rule or band identity, compatible Stage 3 inputs) with its alignment, target exposure, new-row availability and inference cost. Missing archival inputs restrict dependent work by name.
- [x] Register diagnostic populations, contrasts, subgroup minimums and tie conventions before running them, keeping whole, retained and shared issued populations as separate denominators.

#### Step 2B — Measure stage value and locate recoverable errors

- [x] Apply the specification's stagewise comparisons (Stages 1 and 3 alone, simple combinations, router then Stage 3, PR 45 arbiters) at native decisions and at cuts matched to the adopted Stage 4 effective recall. Preserve Pass 1 / Pass 2 / uncertain states and record infeasible matches.
- [x] Extend the PR 43 `voter_diagnostics` tables with Stage 4 recoveries and regressions by class, route and fold, including joint misses, sole-correct votes and conditional error association.
- [x] Bound attainable gains with a hard-selector ceiling and error-first deferral at fixed calls, against full coverage and random deferral. Neither oracle is an available policy.
- [x] Screen whether disagreement, support or residual errors vary within posterior bands, reusing PR 45 exact frontiers for the frozen streams. This is screening evidence only.
- [x] Publish a decision table per arm naming the supported fusion and review hypotheses, the cheapest competing explanation and any mechanism stopped for lack of headroom or evidence. Every later fit must address a named gap.

### Commit 3 — Registered Predictive Arbitration

**Objective.** Test whether different fusion improves full-coverage decisions after controlling for the operating point.

#### Step 3A — Register the procedure and controls

- [ ] Before any new outcome, version the evidence blocks, transformations, candidate spaces, complexity caps, inner objective, cut and calibration procedures, controls, endpoints and selection rules. Register the primary family size across both arms and all promotion routes; optional variants are inner choices, never extra outer chances.
- [ ] Register GLASS candidates that stay additive and traceable, such as sparse log-odds models with bounded piecewise terms and interactions only where Step 2B supports them. Require row-level reconstruction through any calibration map and compare with sealed global Linear and the same procedure without the new evidence.
- [ ] Register OPAQUE candidates motivated by Step 2B, such as residual correction to a valid fitting-local probability or dynamic voter selection where the hard-selector ceiling supports it. Keep searched Meta-XGBoost as the baseline and disclose capacity and cost differences between arms.
- [ ] For richer evidence, compare scores only, scores plus the block and a matched feature-only control. Raw-feature challengers must also beat a fitting-local refitted Stage 3 research control within the cap, or remain unresolved.
- [ ] Register at most one primary challenger per arm against its PR 45 reference, requiring improved AP and improved full-coverage loss at matched effective recall; claims of added Stage 4 value must also beat the strongest fitting-local simple reference. A fit-free Step 2B combination may take the slot, and any simplification route is registered separately as noninferiority with a measurable runtime or traceability gain.
- [ ] Reconcile the exact fit tree and cap predictive work at 150 estimator fits per arm and 2 hours in total, counting calibration and any Stage 3 research control. Run the ablation and control at the selected inner specification (20 fits each, against 65 for a four-specification procedure) unless their own search is registered within the cap.

#### Step 3B — Evaluate and seal

- [ ] Reuse `stage4_nested`, `arbiter_predictive*` and `stage4_policy` to fit every transformation, calibration, model choice and class cut on fitting rows within the five outer partitions and three inner folds. Record every configuration, fold, failure and numerical stop as an outcome.
- [ ] Report AP, ROC-AUC, confusion, calibration on valid probability scales, paired matched-recall loss, fold SD, runtime, inference cost and trace size. Keep formula margins, raw Meta ranks and posteriors separately typed.
- [ ] Seal streams, choices and cuts. A fusion claim needs incremental value over its ablation; carry at most one new classifier per arm into Commit 4, and keep the PR 45 native calls if arbitration fails.

### Commit 4 — Independent Reliability and the Value of Review

**Objective.** Test whether decision-time information identifies costly errors beyond the posterior, and whether acting on it pays at a defensible recall and review burden.

#### Step 4A — Register reliability targets, reviewer scenarios and decision rules

- [ ] Estimate q = Pr(Y ≠ d | d, evidence) for each issued call d, with expected automatic cost q for an issued positive and 2q for an issued negative. Each richer estimate must beat a score-only issued-class calibration control on identical calls, with ablations separating miscalibration from new information.
- [ ] Register reliability estimators per arm without fixing the mechanism in advance: interpretable shrinkage tables or sparse additive risk models for GLASS, and nonlinear or local-competence estimators for OPAQUE. Specify sparse-cell fallbacks, neighbor isolation and reconstruction where they apply.
- [ ] Train risk models only on errors of honest out-of-fit classifier calls, validating the whole classifier→risk procedure fitting-locally with audited row lineage. Record residual stacking dependence under F39, and use a preregistered disjoint partition if deeper cross-fitting exceeds the cap.
- [ ] Keep the PR 45 whole-system loss (FP 1, FN 2, review 0.10/0.25/0.50) with reviewer scenarios s/t of perfect, 0.90/0.90 and 0.80/0.95, where expected review loss is c + 2p(1−s) + (1−p)(1−t). Report review-inclusive recall, (issued TP + s × deferred positives) / all positives, as a scenario, and keep automatic effective recall as a separate constraint.
- [ ] Register one promotion policy per arm: whole-system loss improvement at matched effective recall against the PR 45 arm (margin 0.005, review cost 0.25) and over its own no-review control. Register comparators, recall floor, safeguards, coverage rule, support and multiplicity first; an unachievable comparison is inconclusive.
- [ ] The inherited 0.02 class-retention safeguard caps review at 2% per class against full coverage. Any other review capacity is a separate scenario registered beforehand and never rescues a failed primary policy.
- [ ] Register conditional methods (replica spread, conformal or risk-controlled selection) only with a distinct hypothesis and their required calibration subset, target and exchangeability unit. Record the reason for any omitted branch.
- [ ] Cap reliability work per arm at two classifier streams, one score-only control and one rich method with at most three inner settings, within 300 additional estimator fits and 3 hours. Share identical classifier subfits by digest.

#### Step 4B — Evaluate the operating landscape and isolate the source of gain

- [ ] Using `arbiter_operating`, `arbiter_landscape` and `arbiter_refinement`, separate the review-only contrast (fixed cut), the prediction-only contrast (full coverage) and the joint system, with review-disabled and PR 45 auto-reject counterfactuals for each locked band. Distinguish a changed ordering from simply lowering the positive-call rate.
- [ ] Apply the specification's 91-prescription grid, metrics, references and matching rules against the PR 45 baseline, research comparators and historical abstention mechanisms, reporting every point including failures. Share one 12,000-draw index per report and compute in chunks, without draws × rows × 91 arrays or all-pairs neighbor distances.
- [ ] Quantify oracle headroom captured, errors found per 100 reviews and correct decisions lost, and publish the full landscape even if only full coverage survives. No outer frontier point or reviewer scenario silently becomes a preset.

### Commit 5 — Final Selection, Policy-Specific Transfer and Artifact Freeze

**Objective.** Select one research architecture and adopted policy per arm, with separate transfer and executability decisions.

#### Step 5A — Adjudicate the locked outer evidence

- [ ] Apply the comparison specification and protocol 1.0.1 unchanged through `arbiter_selection`: paired training-side bootstrap (seed 4506), Bonferroni across the registered primary family including inactive slots, practical margins, the fold-SD rule, safeguards and operational support. Never relax a rule after a failure.
- [ ] Rank only qualifying procedures, breaking ties by simpler auditable procedure, lower inference cost, then the frozen reference, and record wins over upstream-only controls separately from arm-level superiority. Keep the native full-coverage fallback, experimental presets and negative findings with their identities.

#### Step 5B — Exact-policy transfer and freeze

- [ ] Register finalists, reviewer assumptions, caches, contrasts and any fresh allocation before new transfer output: at most one new fitting-pool procedure per arm, no rerun of a spent PR 45 pool and no replacement after outcomes. Historical evidence gets credit only for the exact policy it tested.
- [ ] Through `arbiter_transfer` and `stage4_holdout.verify` with the PR 43 holdout caches, authenticate every lock before scoring and release labels after scores are sealed. Apply the PR 45 transfer contrasts and limits: a failure blocks clearance, and a missing cell or crossing interval is inconclusive.
- [ ] Cap transfer and final fitting per arm at one new sensitivity procedure and one full-training selection, within 150 estimator fits and 2 hours combined and zero upstream fits. A compatible existing artifact costs zero fits.
- [ ] Through `arbiter_freeze`, apply the preregistered full-population rule once to all 32,950 training rows, or reuse a compatible PR 45 artifact, and compare its choice with the nested and pool choices. A policy is deployment-validated only when its own transfer requirements are met; a freeze may be executable with transfer unresolved.
- [ ] Record artifact identity, parents, score semantics, input contract, locks and new-row behaviour, and verify reload through ordinary `shared/stage4/` scoring with a new-row fixture. Rescoring establishes artifact fidelity only.

### Commit 6 — Comprehensive Validation, Notebook Evidence and Handoff

**Objective.** Deliver a replayable research result, the final configuration for PR 47 and a versioned comparison amendment for PR 49.

- [ ] Add concise Training Research cells that read authenticated PR 46 records through `research_records`, with a few stage-value and review plots from `operating_figures`. Verify by fit-free replay that records, archives and loadable artifacts agree on every action and disposition, including full-coverage fallbacks and negative outcomes, or block the affected handoff.
- [ ] Run comprehensive Windows regression, clean-kernel execution and `notebook_packaging`, recording distinct test counts. Preserve output-free notebooks and historical research bytes.
- [ ] Publish a per-arm selection matrix (architecture, policy, alternatives, transfer scope, operating range, artifact status, fallback reason) with fit accounting, warnings, timing and scoring cost. Record unresolved issues with an owner and the evidence needed to resolve them.
- [ ] Version the comparison-specification amendment against v1.0.0, naming every changed comparison, and freeze comparison roles and policies before downstream test access.
- [ ] Hand final architectures, operating policies and configuration to PR 47 and the comparison amendment to PR 49, keeping the PR 45 baseline reportable alongside the final selection. The result is complete when it states Stage 4's incremental predictive and selective value, the strongest supported architecture and policy per arm with its transfer disposition, and where review fails, why, and what evidence would change that conclusion.

---

## PR 47 — Comparison-Ready Notebooks and Developer Configuration

**Objective:** Finalize the GLASS and black-box cascade notebooks as clear, reproducible presentations of the architectures selected in PR 46, and implement the developer configuration surface.

- [ ] Consolidate verbose notebook outputs into concise stage summaries.
- [ ] Build or reuse shared plotting and diagnostic utilities.
- [ ] Present architecture diagrams, feature and voter contributions, and performance results.
- [ ] Show routing as Pass 1 / Pass 2 / abstain rather than a binary outcome, including in the cascade trace.
- [ ] Include coverage, calibration, and stage-level diagnostics.
- [ ] Distinguish the frozen PR 39 baseline, the PR 45 research baseline and the architectures selected in PR 46.
- [ ] Relocate research and comparison cells to the Training Research and Comparative Analysis notebooks, and remove duplicate training logic and unnecessary computation.
- [ ] Reproduce Phase 1 from the Phase 1 tag: its reproduction tooling depends on the PR 39 notebook cell headers.
- [ ] Standardize comparison-ready artifact manifests and loaders.
- [ ] Run both notebooks in clean kernels and confirm deterministic reproduction and preserved contracts.
- [ ] Implement the developer configuration for all four stages documented in PR 45 Step 5C and updated in PR 46. Show each preset's operating range, adoption status and transfer status.
- [ ] Freeze and tag the comparison-ready optimized cascade implementations.

**Deliverable:** Two finalized cascade notebooks, a documented developer configuration, and a versioned, reproducible comparison baseline.

---

## PR 48 — Repository and Configuration Consolidation

**Objective:** Resolve remaining technical debt, consolidate the repository and its configuration, and establish a clean, reproducible foundation for Phase 3 comparative research.

- [ ] Review and resolve or formally disposition all remaining deferred engineering tasks, excluding the optional lightweight GLASS development utility.
- [ ] Investigate and address the Joblib/Loky shutdown traceback, subject to upstream compatibility and validation.
- [ ] Measure repository size, lines of code, duplication, and artifact inventory before consolidation.
- [ ] Consolidate duplicated code, utilities, tests, documentation, and unnecessary infrastructure.
- [ ] Consolidate stage configuration behind the developer configuration surface established in PR 47, preserving historical configurations and replay.
- [ ] Remove obsolete code, dependencies, and redundant computation while preserving required compatibility.
- [ ] Consolidate research-log organization and archive redundant artifacts without destroying historical scientific evidence.
- [ ] Preserve run identities, checksum integrity, artifact compatibility, historical reproduction paths, and frozen comparison contracts.
- [ ] Measure and document repository size and complexity reductions.
- [ ] Finalize repository structure, navigation, README, and public-facing documentation.
- [ ] Run comprehensive regression, reproducibility, and artifact-integrity validation to confirm that consolidation preserves accepted scientific behavior.
- [ ] Review Phase 2 deliverables and deferred-task resolutions, and verify readiness for Phase 3.
- [ ] Freeze and tag the finalized Phase 2 repository.

**Deliverable:** A consolidated, validated, publicly presentable research repository with minimal technical debt, preserved scientific provenance, and a reproducible Phase 2 comparison baseline.

**Phase 2 completion gate:** All required scientific and engineering objectives are complete or formally dispositioned. The optional lightweight GLASS development utility does not block completion.

---

## Phase 3 — Comparative Research and Robustness

**Objective:** Compare the finalized cascades and standalone models under the registered protocol, with robust statistical analysis and explicit claim boundaries.

## PR 49 — Controlled Cascade Comparisons

### Comparison Infrastructure

- [ ] Establish the Comparative Analysis Notebook.
- [ ] Load frozen artifacts without retraining.
- [ ] Enforce feature, split, model, and provenance compatibility, and reject stale or mismatched artifacts.
- [ ] Add targeted tests for comparison loaders and metric calculations.
- [ ] Implement the comparison questions, metrics, and result schemas registered in PR 45 Step 5C, with any amendment registered in PR 46 before test-side evaluation.
- [ ] Before any test-side evaluation, register and fit the one crossover arbiter PR 45 did not freeze: searched Meta-XGBoost on the GLASS upstream, on all training rows under the PR 45 full-population procedure. The other three cells are frozen: the GLASS formula and black-box Meta from PR 45 Commit 6, and the formula on the black-box upstream from PR 39.

### Cascade Comparison

- [ ] GLASS versus black-box end-to-end performance.
- [ ] Stage-level performance and complementarity.
- [ ] Registered 2×2 Stage 4 arbiter crossover (four cells).
- [ ] Report the prospectively registered GLASS normalized-margin contrasts separately from the four-cell crossover, carrying forward their PR 45 disposition.
- [ ] Report the PR 45 baseline, the architectures selected in PR 46 and the research comparators by their registered roles.
- [ ] Matched positive-flag-budget comparisons.
- [ ] Matched abstention-coverage comparisons.
- [ ] Coverage-prescription comparison:
  - registered coverage grid (10–100%; coverage below 50% diagnostic)
  - training OOF cutoffs applied to test
  - retained and whole-system metrics per coverage
  - risk–coverage curves / AURC
- [ ] Stage 4 abstention drift, per-class exclusion, and retained base rate.
- [ ] Test-side compliance with training-side obligations (the Stage 4 coverage floor, Stage 2 Pass 1 leakage and Pass 2 precision).
- [ ] Prediction agreement, disagreement, and unique-correct analysis.
- [ ] Between-arm OOF score correlation per stage.
- [ ] Paired bootstrap confidence intervals.
- [ ] Calibration-quality comparisons on appropriate probability scales (the GLASS Arbiter's weighted score is not a calibrated probability).
- [ ] Documented differences in model capacity, interpretability, and optimization budgets.
- [ ] Interpretation of performance, complexity, and transparency tradeoffs.

**Deliverable:** Reproducible primary cascade-comparison results and visual evidence.

---

## PR 50 — Standalone Model Baselines

### Glass-Box Candidates

- [ ] Logistic Regression.
- [ ] Classical GAM.
- [ ] EBM.
- [ ] Shallow Decision Tree.
- [ ] Sparse Rule List or RuleFit-style model.

### Black-Box Candidates

- [ ] XGBoost.
- [ ] Random Forest.
- [ ] MLP.
- [ ] RBF SVM.
- [ ] CatBoost or LightGBM.

### Methodology

- [ ] Define the shared, audited standalone feature population explicitly, and fit all preprocessing within folds.
- [ ] Apply common split, fold, tuning-budget, calibration, and evaluation obligations as appropriate, and record each model's budget.
- [ ] Generate leakage-safe OOF and held-out predictions.
- [ ] Compare at matched coverage: each standalone model abstains on its own confidence under the registered policy, so the cascades' abstention does not confound the comparison.
- [ ] Compare the strongest standalone alternatives against the respective cascades.
- [ ] Evaluate whether cascade complexity delivers measurable additional predictive or decision-making value.
- [ ] Optionally include a compressed-cascade baseline from PR 44.
- [ ] Record the additional dependencies (GAM, rule-list or RuleFit, CatBoost or LightGBM), and use a kernel approximation if an RBF SVM is impractical at about 33,000 training rows.

**Deliverable:** Controlled standalone baselines and evidence of the cascades' incremental value.

---

## PR 51 — Robustness and Further Investigations

### Robustness

- [ ] Five-fold versus ten-fold sensitivity on both arms.
- [ ] Repeated seeds and splits for model-family claims, refitting procedural feature decisions within each split.
- [ ] Whether GLASS/black-box differences persist across protocol changes.
- [ ] Stage-removal ablations.
- [ ] Decision-threshold sensitivity.
- [ ] Abstention and coverage sensitivity.
- [ ] Tuning-budget sensitivity.
- [ ] Router-contract and feature-binning sensitivity, including NSD/ECI drift using PR 42 evidence.
- [ ] Temporal robustness using the PR 42 protocol (train on earlier months, test on later), reported as robustness evidence rather than independent validation.
- [ ] Build the past-only Stage 2–3 constructions and run them in the chronological cascade (PR 42 Step 6A, sections 5.2–5.3):
  - NSD, ECI and the day × month rate;
  - a past-only fallback for the past-only density.

  Refit bin cuts and interaction pairs inside each split, with their reference inputs stated.

### Stacking Methodology Sensitivity (F39; includes the PR 36 deferral)

- [ ] Assess indirect label dependence in the upstream OOF stacking features of the retained learned arbiter (Meta-XGBoost).
- [ ] Evaluate the feasibility of fully nested upstream fitting within each meta-fold.
- [ ] Compare standard OOF stacking against fully nested stacking where computationally feasible.
- [ ] Measure effects on calibration, thresholds, abstention, and predictive performance.
- [ ] Document the methodological trade-offs and implications for the GLASS versus black-box comparison.

### Independent Evaluation and Claim Boundaries

- [ ] Record that no Tier 3 data exists for this dataset: every row has been used for training or in the previously exposed test split, and the other UCI Bank Marketing files come from the same campaigns.
- [ ] Identify any genuinely independent dataset or prospective evaluation, and freeze model selection and evaluation procedures before accessing new labels.
- [ ] Report independent findings separately from development and robustness results.
- [ ] Where independent evaluation is unavailable, explicitly limit generalization claims.

### Interpretability Boundaries

- [ ] Define which components the interpretability claims cover, including calibration maps, training-time guidance such as RF-guided rule search, and the GLASS Arbiter's weighted score.

**Deliverable:** Robustness evidence, quantified methodological sensitivity, and a transparent statement of scientific validity and claim boundaries.

---

## Phase 4 — Paper Readiness and Final Research Freeze

## PR 52 — Publication-Ready Research Exports

- [ ] Finalize the research questions and accepted comparison claims.
- [ ] Export publication-quality figures and tables.
- [ ] Consolidate model, cascade, calibration, and abstention results.
- [ ] Present interpretability/performance tradeoffs.
- [ ] Document statistical uncertainty and limitations.
- [ ] Distinguish development findings, robustness evidence, and independently validated findings.
- [ ] Verify experiment provenance, dependency versions, and artifact identities.
- [ ] Run final end-to-end reproducibility and regression validation.
- [ ] Freeze the research implementation and experiment artifacts.
- [ ] Tag the research release.
- [ ] Prepare paper-ready methods, results, and supplemental evidence.

**Deliverable:** Reproducible, publication-ready research artifacts and a finalized experimental record.

---

## Deferred Engineering and Optional Research

- [x] **Windows notebook-execution warning (deferred from PR 40; resolved in PR 41)** On Windows, nbclient ran on Python's default Proactor event loop, which lacks the reader methods zmq needs, so pyzmq added a tornado selector thread and emitted one `RuntimeWarning` per process. PR 41 Commit 4 added a Windows-only path to `upstream_regeneration/vehicle.py` (`_run_notebook`): on Windows with Python 3.11 or later and no running event loop, `client.async_execute()` runs under `asyncio.Runner` on its own `SelectorEventLoop`, which is closed and unset afterward. Other platforms, older Pythons, and calls from a running loop still use `client.execute()`. No global event-loop policy changes, the deprecated `WindowsSelectorEventLoopPolicy` is not used, and the warning is not suppressed. The change is a reviewed exception to the provenance-sensitive execution code. PR 41 Commit 6 validated it with the vehicle tests (`tests/upstream_regeneration/test_execution_path.py`) and a representative Windows kernel execution, confirming the warning's elimination, subprocess compatibility, exception propagation, and cleanup.
- [x] **PuLP 3.3.2 deprecations (resolved in PR 41)** The GLASS Router's ILP code constructed `LpVariable` objects directly and solved with `PULP_CBC_CMD`, both deprecated in PuLP 3.3. PR 41 Commit 6 replaced them with `prob.add_variable(...)` (`ilp_builder.py`, `novelty_analyzer.py`) and with `COIN_CMD` on the CBC executable bundled with PuLP 3.x (`PULP_CBC_CMD.pulp_cbc_path`; CBC 2.10.3 with the recorded PuLP 3.3.2), which is what `PULP_CBC_CMD` ran. The CBC version, solver options, ILP objectives, constraints, and solver-status semantics are unchanged, and a regression test pins the solver path and options (`tests/stage2/test_ilp_rule_selector_union.py`). Both PuLP warning filters were removed from `pytest.ini`; `requirements.txt` keeps `pulp>=2.8,<4`.
- [x] **Checksum-protected JSON checkout (resolved in PR 44 Step 2A)** Preserve raw run-record and sidecar bytes under Git CRLF conversion. Verified historical blob hashes against their sidecars in a controlled checkout.
- [x] **Optuna notebook widget rendering (resolved in PR 44 Commit 6)** Investigate interactive progress-bar rendering warnings in saved executed notebooks. At PR 44 packaging, check saved output. Use a local presentation-only fix if a warning obscures evidence and verify identical trial results. PR 44 Step 3B disables the interactive Optuna bar in the Stage 1 LR and MLP tuning paths. A seeded tuner comparison checks trial order, proposals, objective values, states and winner. A saved representative IPython trial table contains completed trials and no widget MIME output. Confirm the published notebooks at Commit 6.
- [x] **SAG/SAGA convergence warnings (resolved in PRs 44-45)** Seven convergence warnings occurred during PR 42 temporal-validity real-data validation. PR 44 Step 3B owns reproduction, numerical diagnosis and the shortlist decision before PR 45 regeneration. Do not suppress the warnings. PR 44 Step 3B reproduced capped balanced SAGA in the original monthly lag-consistent W1 and W3 fits. With standardized inputs, dividing class weights by their maximum and multiplying C by that maximum preserved the objective and converged in 20 and 15 iterations. Doubling the corrected cap changed no probabilities. The opt-in path preserves historical replay. The PR 42 warning summary lacks individual fit IDs for all seven emissions.
- [ ] **Cross-platform compatibility (planned for PR 47)** Evaluate Windows, Linux, and macOS portability, including LF/CRLF, paths and notebook execution. Fix reproducible blockers in touched PR 44 paths with focused checks. Defer platform-wide CI and dependency changes to separate work.
- [ ] **PuLP 4.x migration (planned for PR 47)** PuLP 4.0 removes the bundled CBC binary and `PULP_CBC_CMD`, from which `ilp_builder.py` reads its pinned CBC path (`_BUNDLED_CBC`). CBC then comes from the `pulp[cbc]` extra or a `cbc` executable on `PATH`, possibly a different build from CBC 2.10.3, and PuLP 4.0 changes other modelling and solve APIs (see its 3.x-to-4.0 migration guide). Migrating requires a dependency change, a new solver pin, and solver-parity validation against the accepted Stage 2 selections (objectives, termination statuses, time-limit and feasible-but-not-optimal outcomes, and the CBC log parsing in `parse_cbc_log`), as a separately versioned Stage 2 change. Until then, keep `pulp>=2.8,<4`.
- [ ] **Joblib/Loky shutdown traceback (planned for PR 48)** On Windows (Python 3.14.3, Joblib 1.6.0 with vendored Loky 3.6.0, ipykernel 6.31.0), the Joblib/Loky resource tracker can print a `KeyError` traceback for a `joblib_memmapping_folder_` entry during kernel shutdown, after notebook execution has completed. Local reproduction supports a shutdown-order conflict: ipykernel terminates the tracker, and Joblib's exit-time cleanup restarts it with an empty registry. No effect on notebook results, accepted artifacts, or execution records has been observed, and no repository change is required (`research_logs/pr41/pr41_loky_resource_tracker.md`). [Joblib PR #1829](https://github.com/joblib/joblib/pull/1829) concerns temporary-folder registration and cleanup and may address it; before upgrading Joblib, repeat the isolated reproduction with the candidate release.
- [ ] **Repository consolidation (planned for PR 48)** After PR 47 and before announcing Phase 2 completion, measure and reduce duplicated code, tests, documentation, and unnecessary infrastructure. Consolidate research-log organization while preserving historical scientific evidence, run identities, checksum integrity, artifact compatibility, and reproduction paths. Archive redundant artifacts without destroying evidence. Resolve or formally disposition remaining engineering issues, verify scientific behavior through regression and reproducibility validation, and finalize public-facing documentation. PR 48 serves as the Phase 2 completion gate. The optional lightweight GLASS development utility does not block completion.
- [ ] **Lightweight GLASS development utility (optional feature)** A small command-driven tool (`run script`, `run notebook`, `run cell`, `apply test`, `scan artifacts`) that reuses existing Python, pytest, notebook, and artifact utilities, protects accepted artifacts, never retrains unexpectedly, and leaves Git operations to Git. Evaluate when its workflow benefit justifies implementation.
