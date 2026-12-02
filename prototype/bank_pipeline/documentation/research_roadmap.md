# Roadmap

## Phase 2 — Research Organization, Training Research, and Optimized Cascades

## PR 45 — Final Upstream Integration, Stage 4 Optimization, and Comparison Registration

**Objective.** Freeze one reproducible GLASS cascade and one black-box cascade. Carry forward the upstream references retained by PR 44, resolve production adoption before regeneration, and select each arbiter and its operating policy under a prospectively registered protocol. Deliver frozen artifacts and a comparison specification that PR 48 can execute without retraining.

### Commit 1 — Roadmap Planning

- [x] Approve the six-commit sequence and its evidence boundaries. PR 42 defines the feature contracts and adoption requirements. PR 43 supplies the Stage 4 references, policy v1, candidate dispositions and refit evidence. PR 44 supplies the upstream decisions, conditional XGBoost shortlist and production handoff. Use the accepted records when an earlier roadmap describes a candidate more favorably than its final disposition.

### Commit 2 — Upstream Integration and Regeneration

#### Step 2A — Lock adoption decisions and resolve the production SAGA path
[Six-producer decision matrix, SAGA evidence and Step 2B handoff](../research_logs/pr45/README.md)

- [x] Record a rebuild-or-reuse decision for each of the six upstream producer roles and its dependents. Start from the retained Stage 1 LR/MLP references, Stage 2 symbolic/RF references and shared Stage 3 reference contract. Preserve the ordered Stage 2 bins, the EBM interaction configuration and the documented temporal limitations of the retained features.
- [x] Resolve the conditional Stage 3 XGBoost shortlist against the PR 44 F10 registration and evaluation (`c6_20261130_131706`, `c6_20261130_151231`). Its evidence depends on the deferred shared `jed_alone` revision, fold-local weighting and calibration decisions. Keep historical producer drift separate from the matched procedure contrast. F10 triggered no additional transfer fits. Retain the reference unless a prospectively specified, bounded adoption check establishes a common ordered contract for EBM and XGBoost and a reproducible full-fit procedure. If isotonic saturation requires a remedy for adoption, register the remedy and acceptance criteria before evaluating it, and retain saturated rows in scoring.
- [x] Integrate the existing `stabilize_balanced_saga` option into the applicable production LR training and configuration path before regeneration. Use accepted Step 3B record `c3_20261128_163341`, its supporting W1/W3 monthly-window diagnostics and the Commit 6 disposition. Enable it only for **standardized, class-balanced SAGA with reproduced nonconvergence** when a matched corrected fit at twice the iteration cap changes predicted probabilities by **at most 0.001** in maximum absolute difference. Reuse matching evidence and run only the production-specific check needed to establish applicability. Preserve the default `False`, historical artifact loading and replay, and visible convergence warnings. Record activation or the reason the production fit is ineligible. The historical warning summary did not identify all seven emitting fits.

#### Step 2B — Regenerate affected artifacts and verify both Stage 4 inputs

- [x] Version each adopted change and follow its dependency chain through OOF predictions, full fits, calibration, flags, routes and stacking inputs. Reuse `upstream_regeneration`, the existing stage trainers and their acceptance checks. With the **first adopted Stage 2 or Stage 3 revision**, consolidate the shared feature DAG under production ownership, preserve the PR 39 import aliases and verify feature-value, order and artifact-loading parity. Apply the PR 42 leakage checks and fitting-local G13 checks to the affected contracts.
- [x] Run one coordinated regeneration for affected roles. If every producer remains compatible, verify the existing artifacts and assemble the final inputs directly. For both arms, verify the ordered **32,950 training rows and 3,712 positives**, Stage 1 ten-fold and Stage 2/3 shared five-fold identities, producer configuration and parent digests, probability spaces, cuts, route states and producing-model base rates. Preserve OOF and full-refit identities separately. Reject stale or misaligned inputs before Stage 4 fitting.
- [x] Verify the production SAGA configuration through the normal training path and any affected regenerated artifact. Close the Deferred Engineering item only after successful production-path resolution or verified nonactivation with no outstanding applicable convergence issue. If production nonconvergence persists, retain the item as unresolved and document the blocker. Keep the monthly diagnosis and its historical attribution limit in the record.

### Commit 3 — Stage 4 Research Registration and Training Optimization

#### Step 3A — Register the decision procedure before screening

- [x] Preserve `research_logs/pr43/stage4_policy_v1.json` and its dispositions. Under v1, the normalized formula advanced on GLASS only, and the corrected Linear Arbiter was rejected on **both** upstreams despite lower whole-system loss. Register a separate PR 45 protocol for the new all-row predictive and operating-policy questions. Assign inferential roles to the four-cell crossover, normalized-formula contrasts, Linear contrasts and policy sensitivities before inspecting new comparative results.
- [x] Lock primary endpoints, comparators, practical margins, fold-variability requirements, paired uncertainty, multiplicity, support and calibration safeguards, tie-breaks and reference fallbacks. Register finite candidate spaces, fit and elapsed-time budgets, reuse criteria and conditional expansions. Specify the common coverage grid, review costs, class-retention and effective-recall requirements, tie handling and full-refit transfer checks now so Commit 4 can apply them without choosing criteria from observed results.
- [x] Reuse `stage4_policy`, `stage4_nested`, `linear_arbiter`, `stage4_comparators` and the accepted stability and holdout records. Use common outer partitions and fitting-local inner selection. Fit preprocessing, calibration and every data-dependent cut inside its permitted boundary. Carry the complete Commit 3–4 selection procedure through each outer fold before scoring it. Label the resulting estimates **conditional on the upstream OOF producers**. Fully nested upstream refitting remains a PR 50 sensitivity question.

#### Step 3B — Fit predictive candidates and establish full-coverage performance

- [x] On each final upstream, establish the original GLASS formula and searched raw Meta-XGBoost as common controls. On GLASS, compare normalized log-odds margins with the original fitted voter cuts, weights and routing gate. Keep the fixed-parameter Meta deployment check distinct from the searched reference. Reuse a prior fit only when its parents, partition, candidate configuration and score semantics match.
- [x] Evaluate the global nonnegative regularized Linear Arbiter on both upstreams under the new protocol. Preserve additive, monotonic voter contributions. Permit route-specific coefficients only when the registered independent-support and incremental-benefit criteria are met. Bound one-factor comparisons of the historical F2-at-0.5 objective, threshold-free objectives, weighting, regularization and fitting-local calibration. Advance combinations only through the registered inner procedure.
- [x] Save aligned fitting-local and locked outer scores, predictions and fit receipts for policy evaluation. Establish all-row discrimination, classification performance and voter complementarity at full coverage. Evaluate probability quality on valid probability scales. The formula’s weighted score supports ranking and decisions. Keep predictive fitting, classification cuts, confidence construction and deferral cuts identifiable throughout.

### Commit 4 — Abstention and Operating-Policy Optimization

**Objective:** Establish reliable selective prediction behavior, investigate confidence-ranking deficiencies, and characterize the attainable trade-offs between predictive performance, coverage, effective recall, and whole-system loss before final arbiter selection.

#### Step 4A — Registered operating-policy evaluation and transfer assessment

- [x] Reuse Commit 3 prediction streams. Compare full coverage with attainable operating points across the registered grid, including less aggressive deferral. Evaluate alternative confidence rankings or jointly selected classification and deferral cuts only for registered deficiencies. Keep confidence ties intact. Record the realized coverage of each locked deployable cut alongside any matched-coverage diagnostic.
- [x] Select policies on inner predictions and score locked actions on outer rows. Report all-row and retained accuracy, precision, recall and F-scores, overall and class-specific retention, retained prevalence, effective recall, and correct and incorrect decisions deferred. Evaluate whole-system loss, risk–coverage curves and partial AURC. Preserve the v1 reference loss of `(retained FP + 2 × retained FN + 0.25 × deferred) / all rows` and rescore fixed actions at review costs 0.10 and 0.50. Retain full coverage as an eligible policy when deferral fails to justify its cost.
- [x] Assess transfer of locked policies to full-refit predictions on the same held-out rows using compatible PR 43 evidence where available. Distinguish upstream refit effects from arbiter refit effects, and report gross decision and retention flips alongside net changes. Require independent **first-issued** support for any rule-specific confidence transfer. PR 44 found zero eligible symbolic transfers. Carry unsupported rules and unresolved transfer dispositions explicitly, and authorize additional fits only for a registered, decision-relevant gap.

#### Step 4B — Comprehensive abstention and joint operating-threshold investigation

**Context:** Accepted registered run `c4_20261202_111406` evaluated eight base coverage prescriptions per partition and candidate (six deployable), with conditional expansions of six formula or eighteen scalar operating points. No intermediate coverage prescriptions between 85% and 100% were evaluated. The formula's classification margin threshold remained fixed. Policy selection used candidate-relative recall safeguards, while final adoption imposed reference-relative retention and effective-recall safeguards.

The exploratory extension investigates these limitations without modifying protocol 1.0.1, its historical dispositions, or accepted research records.

- [x] Inventory the actual operating-policy search, conditional expansions, excluded configurations, selected thresholds, and discrepancies between selection and adoption criteria. Reuse authenticated Commit 3 prediction streams and Commit 4 operating locks through `feature_research.arbiter_landscape`, with zero additional model fits.
- [x] For all applicable arbiters across both upstream architectures, comprehensively sweep every attainable abstention threshold while preserving confidence ties. Evaluate coverage prescriptions at one-percentage-point intervals, including full coverage and diagnostic low-coverage regions. Lock fitting-local policies before joining outer outcomes.
- [x] Jointly investigate classification and abstention thresholds across the complete attainable operating landscape. Evaluate alternative formula margin thresholds, probability-based decision thresholds, and corresponding abstention thresholds using efficient cumulative-count calculations.
- [x] Investigate confidence-ranking reliability using correctness AUROC, margin-based confidence, winning-vote confidence, within-predicted-class confidence rankings, and applicable probability-based confidence. Compare correct and incorrect deferrals against random and oracle references. Identify confidence constructions that preferentially defer correct predictions or increase selective risk.
- [x] Characterize the effects of class imbalance, class-specific retention, effective-recall constraints, review costs, and comparative safeguards on attainable operating points. Compare arbiters at matched coverage and matched effective-recall requirements. Distinguish genuine predictive improvements from changes attributable to operating thresholds.
- [x] Produce comprehensive threshold curves, risk–coverage curves, deferral-composition plots, joint threshold heatmaps, performance frontiers, and numerical summary tables through `feature_research.operating_figures` and Training Research Notebook Cell 28.
- [x] Complete authoritative numerical execution and fit-free replay. Preserve the research records and visualization report under `research_logs/pr45/`. Document confidence-ranking deficiencies, promising alternative operating policies, unresolved transfer requirements, and limitations of the post hoc investigation. Carry decision-relevant findings into Commit 5.

**Research boundary update:** Alternative policies developed after observing Commit 4 results remain exploratory. Any revised confidence construction, predictive candidate, optimization objective, or adoption safeguard must be separately registered before further selection and validation. Final architecture and operating-policy selection remain within Commit 5.

### Commit 5 — Final Arbiter Selection and Comparison Registration

#### Step 5A — Apply the registered selection rules

- [ ] Select one arbiter and operating policy per arm using paired outer effects, practical margins, fold variability, attainable coverage, class retention, effective recall, support, applicable calibration checks, partial AURC and full-refit transfer. For GLASS, weigh interpretability and numerical simplicity under the registered comparability rule. Adopt Linear only if it qualifies under the new protocol. Record accepted, rejected, comparable and inconclusive outcomes, with the reference retained when evidence is insufficient.
- [ ] Assemble the **2 × 2 crossover** from the original formula and raw Meta controls on each final upstream. Reuse the four verified streams from Commit 3. Report normalized GLASS versus original formula and versus raw Meta separately, with Linear, revised-policy and selected-architecture results identified by their registered roles. Preserve the frozen PR 39 crossover and PR 43 v1 outcomes.

#### Step 5B — Lock the downstream comparison specification

- [ ] Freeze the selected feature contracts, training procedures, calibration, classification cuts, confidence definitions and operating policies before PR 46 notebook execution. Register PR 48’s comparison questions, denominators, primary contrasts, paired intervals, multiplicity treatment and result schemas. Cover full coverage, matched positive-flag budgets, matched abstention coverage, the **30–80% coverage-prescription grid** with training-OOF cuts applied unchanged to test, and test-side compliance with training obligations.
- [ ] Distinguish selected-cascade performance, controlled crossover effects and policy sensitivities. Identify results already examined during development and the previously exposed test split. Reserve independent generalization claims for genuinely independent data.

### Commit 6 — Final Validation, Artifact Freeze, and Handoff

- [ ] Fit the selected Stage 4 procedures once on the complete training population wherever compatible full-fit artifacts do not already exist. Apply the registered full-fit calibration, classification and operating-policy procedures without reopening candidate selection. Verify the exact deployable artifacts and preserve their identities separately from the nested research producers.
- [ ] Run comprehensive regression, integration, real-data, frozen-baseline and clean-kernel validation through the affected production and Training Research Notebook paths. Verify training isolation, loading and replay, calibration and cut semantics, three-state routing, stacking compatibility, locked actions and comparison outputs. Cover the Commit 2 SAGA resolution through this suite and its accepted receipt.
- [ ] Freeze the selected cascades and required comparison streams under new run identifiers. Record reused parent identities, versions, hashes, folds, seeds, environment, training cost, artifact size and available inference-cost evidence. Package the executed research notebook and update the notebook map and research log. Verify that the frozen outputs support the registered comparisons without retraining.
- [ ] Hand presentation, comparison-ready manifests and tagging, platform/dependency validation and PuLP 4.x solver parity to **PR 46**. Preserve **PR 47** ownership of repository consolidation and Joblib/Loky disposition. Keep the resolved Windows notebook warning, PuLP 3.3 deprecations, checksum-protected JSON checkout and Optuna rendering items checked. The optional lightweight GLASS utility remains outside the completion gate.
- [ ] Hand the frozen comparison protocol to **PR 48**, standalone baselines to **PR 49**, chronological and repeated-split robustness, past-only Stage 2/3 constructions and fully nested stacking sensitivity to **PR 50**, and publication exports and final reproducibility to **PR 51**. Use these current assignments in the handoff while preserving historical records under their original identifiers.

**Deliverable.** Two frozen cascades with traceable upstream adoption decisions, a verified production SAGA disposition, evidence-backed arbiter and abstention choices, and a registered comparison protocol executable from the frozen artifacts.

---

## PR 46 — Cascade Notebook Presentation and Comparison-Ready Freeze

**Objective:** Finalize the GLASS and black-box cascade notebooks as clear, reproducible presentations of the optimized architectures.

- [ ] Consolidate verbose notebook outputs into concise stage summaries.
- [ ] Build or reuse shared plotting and diagnostic utilities.
- [ ] Present architecture diagrams, feature and voter contributions, and performance results.
- [ ] Show routing as Pass 1 / Pass 2 / abstain rather than a binary outcome, including in the cascade trace.
- [ ] Include coverage, calibration, and stage-level diagnostics.
- [ ] Distinguish the frozen PR 39 baseline from the optimized Phase 2 candidates.
- [ ] Relocate research and comparison cells to the Training Research and Comparative Analysis notebooks, and remove duplicate training logic and unnecessary computation.
- [ ] Reproduce Phase 1 from the Phase 1 tag: its reproduction tooling depends on the PR 39 notebook cell headers.
- [ ] Standardize comparison-ready artifact manifests and loaders.
- [ ] Run both notebooks in clean kernels and confirm deterministic reproduction and preserved contracts.
- [ ] Freeze and tag the comparison-ready optimized cascade implementations.

**Deliverable:** Two finalized cascade notebooks and a versioned, reproducible comparison baseline.

---

## PR 47 — Repository Consolidation and Phase 2 Finalization

**Objective:** Resolve remaining technical debt, consolidate the repository, and establish a clean, reproducible foundation for Phase 3 comparative research.

- [ ] Review and resolve or formally disposition all remaining deferred engineering tasks, excluding the optional lightweight GLASS development utility.
- [ ] Investigate and address the Joblib/Loky shutdown traceback, subject to upstream compatibility and validation.
- [ ] Measure repository size, lines of code, duplication, and artifact inventory before consolidation.
- [ ] Consolidate duplicated code, utilities, tests, documentation, and unnecessary infrastructure.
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

## PR 48 — Comparison Framework and Cascade-to-Cascade Evaluation

### Comparison Infrastructure

- [ ] Establish the Comparative Analysis Notebook.
- [ ] Load frozen artifacts without retraining.
- [ ] Enforce feature, split, model, and provenance compatibility, and reject stale or mismatched artifacts.
- [ ] Add targeted tests for comparison loaders and metric calculations.
- [ ] Implement the comparison questions, metrics, and result schemas registered in PR 45.

### Cascade Comparison

- [ ] GLASS versus black-box end-to-end performance.
- [ ] Stage-level performance and complementarity.
- [ ] Registered 2×2 Stage 4 arbiter crossover (four cells).
- [ ] Report the prospectively registered GLASS normalized-margin contrasts separately from the four-cell crossover, carrying forward their PR 45 disposition.
- [ ] Matched positive-flag-budget comparisons.
- [ ] Matched abstention-coverage comparisons.
- [ ] Coverage-prescription comparison:
  - registered coverage grid (30–80%)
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

## PR 49 — Standalone Model Baselines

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

## PR 50 — Robustness, Ablations, and Scientific Validity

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

## PR 51 — Paper Exports, Reproducibility, and Final Freeze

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
- [ ] **Cross-platform compatibility (planned for PR 46)** Evaluate Windows, Linux, and macOS portability, including LF/CRLF, paths and notebook execution. Fix reproducible blockers in touched PR 44 paths with focused checks. Defer platform-wide CI and dependency changes to separate work.
- [ ] **PuLP 4.x migration (planned for PR 46)** PuLP 4.0 removes the bundled CBC binary and `PULP_CBC_CMD`, from which `ilp_builder.py` reads its pinned CBC path (`_BUNDLED_CBC`). CBC then comes from the `pulp[cbc]` extra or a `cbc` executable on `PATH`, possibly a different build from CBC 2.10.3, and PuLP 4.0 changes other modelling and solve APIs (see its 3.x-to-4.0 migration guide). Migrating requires a dependency change, a new solver pin, and solver-parity validation against the accepted Stage 2 selections (objectives, termination statuses, time-limit and feasible-but-not-optimal outcomes, and the CBC log parsing in `parse_cbc_log`), as a separately versioned Stage 2 change. Until then, keep `pulp>=2.8,<4`.
- [ ] **Joblib/Loky shutdown traceback (planned for PR 47)** On Windows (Python 3.14.3, Joblib 1.6.0 with vendored Loky 3.6.0, ipykernel 6.31.0), the Joblib/Loky resource tracker can print a `KeyError` traceback for a `joblib_memmapping_folder_` entry during kernel shutdown, after notebook execution has completed. Local reproduction supports a shutdown-order conflict: ipykernel terminates the tracker, and Joblib's exit-time cleanup restarts it with an empty registry. No effect on notebook results, accepted artifacts, or execution records has been observed, and no repository change is required (`research_logs/pr41/pr41_loky_resource_tracker.md`). [Joblib PR #1829](https://github.com/joblib/joblib/pull/1829) concerns temporary-folder registration and cleanup and may address it; before upgrading Joblib, repeat the isolated reproduction with the candidate release.
- [ ] **Repository consolidation (planned for PR 47)** After PR 46 and before announcing Phase 2 completion, measure and reduce duplicated code, tests, documentation, and unnecessary infrastructure. Consolidate research-log organization while preserving historical scientific evidence, run identities, checksum integrity, artifact compatibility, and reproduction paths. Archive redundant artifacts without destroying evidence. Resolve or formally disposition remaining engineering issues, verify scientific behavior through regression and reproducibility validation, and finalize public-facing documentation. PR 47 serves as the Phase 2 completion gate. The optional lightweight GLASS development utility does not block completion.
- [ ] **Lightweight GLASS development utility (optional feature)** A small command-driven tool (`run script`, `run notebook`, `run cell`, `apply test`, `scan artifacts`) that reuses existing Python, pytest, notebook, and artifact utilities, protects accepted artifacts, never retrains unexpectedly, and leaves Git operations to Git. Evaluate when its workflow benefit justifies implementation.
