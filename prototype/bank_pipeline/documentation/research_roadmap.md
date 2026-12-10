# Roadmap

**Numbering:** PR 46 was inserted during PR 45. Corrected cascade integration then became PR 47, moving selective architecture development to PR 48. The former notebook, consolidation, comparison, standalone, robustness and export PRs are now PRs 49–54, respectively. The PR 48 handoff table maps their original numbers to their current owners. Sealed records, artifact identities and comparison keys retain their historical identifiers.

## Phase 2 — Research Organization, Training Research, and Optimized Cascades

## PR 47 — Corrected Cascade Integration and Baseline Evaluation

**Objective.** Train and execute the existing GLASS and OPAQUE four-stage cascades on corrected upstream evidence. Measure the cumulative change in prediction, calibration, arbitration and selective decisions against historical controls and compact standalone baselines. PRs 41–46 established the evidence for this work. PRs 45–46 held the upstream producers fixed, so their arbitration results leave the integrated system-level question open.

**Boundaries.**

- GLASS retains LR → two-pass symbolic ILP router → EBM → interpretable arbiter. OPAQUE retains MLP → two-pass RF router → XGBoost → Meta-XGBoost. Both corrected cascades must run through their ordinary scoring paths. Full coverage is a valid operating result.
- Use the Bank Marketing training population only. Keep the previously exposed final test split closed, including in notebook execution. Preserve the PR 39 and PR 45 four-stage artifacts, PR 46 experimental references, historical record bytes and spent transfer allocations. Corrected producers, tables, policies and artifacts receive new identities. Past-only feature construction and outer-label isolation do not make the random-fold evaluation a forward-in-time experiment: model parameters and other fitted state may still use later fitting contacts. State outcome-availability assumptions and reserve chronological generalization claims for PR 53.
- Scientific validity determines which corrections are required. Predictive superiority, research selection, exact-policy transfer and deployment validation are separate decisions. A component loss or negative review result must be reported and carried through to the integrated comparison.
- This PR owns the temporal corrections needed to score an eligible contact, the compact standalone comparison and the end-to-end development evaluation. PR 48 takes up selective architecture changes if the integrated evidence warrants them. Comprehensive standalone research belongs to PR 52, chronological robustness, repeated splits and broader stacking or numerical sensitivity to PR 53.

### Commit 1 — Roadmap Planning

- [ ] Accept the integration order, revised ownership and historical comparison roles. Use Git titles in the established form, beginning with `#47 Roadmap Planning`. For each implementation step deliver an incremental patch, base and patch hashes, footprint, targeted checks and required Windows inputs, command and receipts. Reuse existing PowerShell preflight, journal and authenticated resume patterns.
- [ ] Register the corrected configuration and comparison populations before outcomes. Start from the 32,950 training row IDs and the existing five outer assignments. Specify eligibility, prior-history availability, class counts and the common-row rule for each contrast. Preserve native historical denominators alongside paired common-row estimates. Register primary contrasts (each corrected cascade versus its PR 45 arm, and its Stage 4 versus its strongest fitting-local upstream control), endpoints, signs, practical margins, safeguards, family size, paired uncertainty, fold consistency and infeasible-match rules. Treat remaining comparisons as descriptive unless registered in the family. Carry forward v1.1.0 and its historical roles. Register PR 47 development comparisons separately and require a prospective amendment before future test-side use. [Comparison amendment](../research_logs/pr46/comparison_amendment_v1_1.json)
- [ ] Inventory each trainable node, fitting population and expected output before authorizing numerical work. Derive per-stage fit counts and Windows time limits from the partition design and accepted journals, including both router passes, solver limits, early stopping, calibration, policy subfits and full-data refits. Share identical parents by digest. Preflight software, local artifacts, memory, disk and replay inputs before issuing run receipts. Lock the affordable design before scoring and record failures and partial runs. Reserve the final regression and clean-kernel run for Commit 6.

### Commit 2 — Correct Feature Construction and Training Contracts

#### Step 2A — Make the as-of feature contract executable

- [ ] Extend the PR 42 past-only construction from the two Stage 1 target rates to the Stage 2–3 day × month rate, neighborhood subscription density (NSD), economic curvature intensity (ECI) and their dependent features. Specify the contact-day key, assumed outcome availability, minimum history, earlier eligible fitting rows, unseen-bin/cell fallbacks and the past-only density fallback. Exclude own, same-day, future and evaluation labels from every query, including fitting rows. Persist sufficient dated reference state for new-row inference. Retain cold-start rows in the availability report and state how their actions enter each denominator. PR 42’s lag-zero rule covered 32,033 of 32,950 rows before additional partition restrictions. Recompute eligibility inside each partition. [Temporal protocol and Stage 2–3 handoff](../research_logs/pr42/temporal_validity.md)
- [ ] Bind the Stage 1, ordered router-bin and shared Stage 3 schemas to versioned builders used by both training and serving. Fit edges, fallbacks, scaling, selection and learned interaction choices on the permitted fitting rows. Check known discrepancies between the Stage 2 feature copy and the research builders, including held-out local-rate values. Test ties in contact day, missing history, unseen bins and invariance to changing excluded labels. Record changed features and affected rows. [Feature contract evidence](../research_logs/pr42/feature_contract_recommendations.md)
- [ ] Test the corrected shared block from raw input through inference on full, subset, singleton and reordered batches. PR 46 traced two EBM bin crossings to machine-precision changes in `decay_x_density`. That feature leaves both corrected Stage 3 producers. Preserve the historical trace and check the remaining features, bins, terms, raw/calibrated scores and actions for batch effects. Require same-input additive reconstruction at 1e−9. Register a deterministic reduction or fixed-precision contract only for a reproduced issue on an active feature. Record any residual limitation and the reproducible scoring scope. [PR 46 numerical evidence](../research_logs/pr46/README.md#commit-6--selection-and-limitations)

#### Step 2B — Integrate the supported learner and router procedures

| Component | Corrected training decision |
|---|---|
| Stage 1 LR | Refit the balanced, standardized LR and sigmoid calibration on corrected inputs. Reuse the implemented full-fit SAGA guard only when its predicates hold. The historical fit took 19 of 5,000 iterations. A newly capped eligible fit requires convergence at both registered caps and probability agreement within 0.001. Identify the fit emitting each new warning. |
| Stage 1 MLP | Promote the encoder-isolated stopping procedure from the PR 44 research implementation into the ordinary trainer. Split gradient and stopping rows before fitting supervised encoders or scaling. Keep calibration and outer evaluation distinct. Retain the supported learner settings and record the selected epoch, seeds and parent populations. |
| Stage 2 routers | Refit both routers on the same ordered bin definitions. Recompute fitting-local bin values, OOF Pass 1 remainder, Pass 2 eligibility and first-issued rule or RF-band precision. Preserve Pass 1, Pass 2 and uncertain, solver termination status and class obligations. Retain the supported two-pass procedures. The PR 42 gap-placement and warm-ECI screens alone do not authorize new router rules, bins or confidence transfers. |
| Stage 3 EBM | Use the ordered 13-column `jed_alone` contract on both arms. Replace the label-derived density product `decay_x_density` with `joint_economic_decay`. PR 42 measured regime-step SD of 0.064 versus 0.632 and found the strongest supported pair contribution in campaign × emp_var_rate_sigmoid_slope. Record main-effect shapes by fold, supported interaction cells, contribution size and trace fidelity after refitting. |
| Stage 3 XGBoost | Fit the same ordered `jed_alone` block. Fix the PR 44 control tree parameters and binary logistic training objective across fits. Compare fitting-local class-balanced versus unit weights and apply the inner-OOF calibration and raw-cut procedure below. This tests the F10 shortlist under corrected features and routing. |

- [ ] **EBM interaction lock.** PR 42’s fixed-two design retained `campaign × emp_var_rate_sigmoid_slope` and `euribor3m_sigmoid_slope × economic_curvature_intensity`. Removing the density product also removed `prior_x_stress × decay_x_density`. PR 44 R6 evaluated zero, campaign-only, fixed-two and fitting-local pair searches. Its five locks were campaign-only, zero, zero, campaign-only, zero. For PR 47 register the compact R6 choice between zero and the single fixed campaign pair. Reuse its fitting-local eligibility, practical-loss margin and complexity tie-break on these two candidates, with the corrected fixed-two design as the fitting-local reference where the gate requires one. Include that reference in the fit ledger. If neither qualifies, execute the prespecified PR 42 fixed-two design as the experimental fallback and record the failed simplification gate. Apply the same rule on full training. Top-one, top-two and auto-three selected identities within fits and supply no fixed replacement pair. [PR 42 feature and pair definitions](../research_logs/pr42/stage3_simplification.md) · [PR 44 R6 record](../research_logs/pr44/c4_20261128_223746/stage3_r6.json)
- [ ] **XGBoost training lock.** Reuse the PR 44 weighting rule on corrected fitting-local RF deferrals and all-row safeguards. Compute weights from each fit’s labels. Score both modes on the same inner folds by raw F2 at 0.5, log loss and AP. For the weight decision use calibrated deferred log-loss benefit, the registered guards and margin, with the existing 20% time-saving tie rule and balanced fallback. Keep the distinction between the estimator’s objective, the model-selection endpoints and the operating cut. All five PR 44 XGBoost locks retained the control hyperparameters, so the six perturbations and early-stopping search need no repeat.
- [ ] Recompute the PR 44 calibration gate on fitting-pool three-fold inner OOF scores (ECE above 0.05 activates isotonic, otherwise identity). Select the raw F2 cut on fitting-local predictions. Seal raw rankings, calibrated probability outputs, flags and thresholds separately. Apply the identical weight, map and cut selection once on full training. F10’s balanced/isotonic folds 0–3 and unit/identity fold 4 are historical outcomes. Retain all saturated values in evaluation, report exact zeros and ones by true class and show their contributions to log loss under the registered numerical convention. The historical shortlist included 47 exact zeros, one positive. PR 44 retained the EBM reference, shortlisted XGBoost and deferred the shared production revision. PR 47 evaluates the corrected experimental pair regardless of component superiority. [Optimization record](../research_logs/pr44/c4_20261129_110110/stage3_optimization.json) · [F10 evaluation](../research_logs/pr44/c6_20261130_151231/f10_evaluation.json)
- [ ] Reuse `shared/stage1`, `shared/stage2`, `shared/stage3` and the relevant PR 44 research implementation for each change. Demonstrate activation through normal training and reload on small fixtures. Check that corrected state cannot load as historical state or silently fall back to it. Capture decisions on proposed optimizations in the configuration manifest. [PR 45 producer inventory and adoption evidence](../research_logs/pr45/README.md)

### Commit 3 — Regenerate Corrected Producers and Stacking Inputs

#### Step 3A — Build the partition graph and verify label isolation

- [ ] Use the five outer folds as reusable blocks. For outer fold k, train Stage 4 on the other four blocks. Generate each training block j’s upstream stream from producers fitted on the three blocks excluding k and j. One producer bundle per unordered excluded pair can score both omitted blocks separately. Train the outer-scoring producers on all four fitting blocks. Train the final Stage 4 on the resulting five outer upstream streams and refit its producers on all eligible training rows. This gives at most 10 three-block, five four-block and one full-training producer bundle per arm before internal subfits. Reuse across directions only when rows, temporal history, seeds, selection inputs and configuration are identical. Align by row ID and record the effective training sizes.
- [ ] Inside each bundle retain required learner calibration, corrected router OOF remainder construction and local evidence for Stage 3 weight/pair selection. Generate each dependency once. Use the same sealed streams for formula, Meta, anchored fusion, ablations and risk models. To generate honest risk targets economically, prespecify disjoint classifier-fit, risk-fit and policy-lock subsets inside each outer fitting pool where recursive downstream fits exceed budget. Keep direct risk targets out of their own classifier fit. Trace indirect within-pool stacking dependence, class/route support and any loss of precision. Protect the entire outer fold at every layer. Historical F39 streams remain descriptive controls. PR 53 owns the deeper stacking sensitivity.
- [ ] Cost the graph by expanding each bundle into actual trainer calls. PR 44’s router outer work recorded nine GLASS fits, 63 selections and 126 CBC phases in 5,064 s, and five OPAQUE fits comprising 185 forests in 387 s. Stage 3 optimization accumulated 850 EBM and 610 XGBoost fits across its research stages. Use these timings by role to budget the smaller fixed search. Separately count base fits, rankers, forests, CBC phases and time limits, stopping probes, calibration maps, classifier and reliability subfits, cut/policy selections, final refits and failed attempts. PR 46’s historical fusion and reliability totals apply to frozen inputs. Reserve full-training and both mandatory cascades first. If the 16-bundle design exceeds the Windows budget, register a disjoint upstream-fit/stack-fit split within each outer pool before numerical work, including the matching final-training rule, support minima, refit cost and resulting training-size shift. In either design seal outer labels away from all selection. No outcome-triggered switch of partition design. [Router execution](../research_logs/pr44/c5_20261129_203014/router_outer.json)
- [ ] Verify the graph, fit ledger and cache keys with synthetic data and a fit-free preflight. Changing evaluation labels must leave producer training inputs, choices and score locks unchanged. A cache hit requires identical rows, order, fold graph, feature state, configuration, code and parent identities.

#### Step 3B — Execute on Windows and seal both arms

- [ ] Generate LR and MLP probabilities and flags, both routers’ states, evidence and base rates, and raw and calibrated EBM/XGBoost streams with their own cuts. Produce fitting-side OOF, outer-scoring and full-training artifacts through the same procedures. Persist the history and feature state required by each. Feed these outputs through the existing stage I/O adapters and authenticate schema, row order, folds, score meaning, parent digests and reload fidelity.
- [ ] Report convergence, saturated scores, calibration fallbacks, sparse routes, solver gaps or timeouts, realized fits and elapsed time. Fail the affected dependency on invalid lineage or an unusable artifact. A valid producer with worse component metrics still proceeds to arbitration.

### Commit 4 — Retrain Arbitration and Execute Both Cascades

#### Step 4A — Train the corrected decision stages and lock their policies

- [ ] Refit the PR 45 interpretable formula procedure and native Meta-XGBoost on their respective corrected parents. Recompute weights, base rates, calibrators and decision cuts where the procedure learns them. Evaluate raw EBM B at a newly fitted matched cut as the GLASS simplification control, and Stage 3 XGBoost as the OPAQUE ranking control. Bound the PR 46 fusion comparison to the registered anchored challenger per arm and its applicable score-only ablation. Reuse the registered implementations and fitting-local selection rules. Historical cuts, fitted maps and predictor outputs retain only their historical role.
- [ ] Retrain the issued-class error-probability control on each arm and the existing GLASS router-state offset model on honest out-of-fit calls. For OPAQUE, rerun the PR 46 H3 within-score-band error screen on corrected fitting-side calls under the registered support, fold and effect criteria. Register one conditional challenger up front: the existing issued-class × router-state offset procedure on the OPAQUE router, with the existing shrinkage grid and sparse-cell fallback. Activate it only if the corrected screen supports router-state information beyond score and issued class. Compare it with score-only calibration on identical calls, then test whether its ordering improves review at matched recall and burden. Record gate failures, insufficient support and each outer fold’s branch. Historical R6 stopped on the frozen streams; its score recalibration and zero-review outcomes retain that scope. [PR 46 decision table](../research_logs/pr46/c2_20261205_190212/decision_table.json)
- [ ] For every policy identify the classifier stream, score semantics and own full-coverage recall reference. Evaluate review on the corrected four-stage calls for each arm; keep any review on a standalone or simplified control separately identified. Do not substitute the Stage 3 control for the required four-stage result. Lock class cut, reliability mapping, review band and safeguards on fitting rows before releasing outer scores or outcomes. Keep native full-coverage actions as comparators.

#### Step 4B — Execute, freeze and replay from original inputs

- [ ] Run both complete cascades on each held-out training fold from eligible original inputs, including as-of features, calibrated upstream predictions, both router passes, Stage 3, Stage 4 and final actions. Seal row-level score and action streams before evaluation. Apply the registered full-training procedure once per arm, freeze new artifacts and replay an eligible raw-input fixture through ordinary inference after reload. Bind all four stages, transforms, schema, policy and parent hashes. Compare intermediate and final outputs with the recorded execution, including row order, ties, history fallbacks and any observed batch sensitivity.
- [ ] Reconstruct the GLASS decision from fired rules, EBM terms, formula weights and cuts. For OPAQUE, record router bands, inputs to Meta, score and decision cut. Measure end-to-end training cost and inference latency with batch size, hardware and feature-construction cost. Keep artifact fidelity, training-side system performance and policy transfer as separate dispositions. PR 45’s two pools and PR 46’s B allocation remain spent. The failed GLASS formula transfer, failed B pool sensitivity, inconclusive B frozen-cut transfer and inconclusive native Meta transfer retain their respective identities.

### Commit 5 — Compare Complete Systems and Compact Baselines

#### Step 5A — Execute the eight standalone cells and verify external references

- [ ] Fit LR, MLP, EBM and XGBoost on (i) eligible original decision-time fields and (ii) corrected engineered fields. Publish both ordered feature lists. Define the engineered representation for each learner before fitting, and identify any across-learner feature differences. Apply identical row eligibility within paired comparisons, leakage exclusions, outer folds, fitting-local transforms, calibration access and operating rules. Count cold starts and exclusions. Evaluate each learner’s full-coverage and own selective policy. Reuse a corrected cascade producer only when its entire standalone contract matches.
- [ ] Budget each standalone at one fixed learner specification per feature set, with five outer folds and three inner folds. Use fixed sigmoid for LR/MLP and the Stage 3 inner-OOF ECE gate for EBM/XGBoost. Keep standalone weights, tree parameters and EBM interaction rules prespecified and compatible with each feature schema. Hold the learner procedure constant across its two feature cells where feasible; disclose unavoidable differences and distinguish a feature-only contrast from a comparison of learner pipelines. Publish differences from cascade-specific selection. Supply one shared inner score matrix per cell to the existing calibration and cut utilities. This costs 160 base fits (8 × 5 × [3 inner + 1 outer]) and at most 40 outer-fold map fits. Budget the pooled map fits separately: the Stage 1 OOF trainer fits one more per cell even with a fixed family; the Stage 3 calibrator may do so when its pooled gate fires. Reserve up to **208 fits** for evaluation, plus eight base refits for optional full-data models (**216 total**) when pooled maps and OOF scores are reused. Count any actual recovery fits separately in the Commit 1 preflight. The 200/240 illustration is superseded by this call graph. Auto-family selection, extra calibration CV, duplicated inner predictions or a newly searched cell require a prospective revised ledger. Debit matching producer fits once. PR 52 owns broader tuning.
- [ ] Verify only Moro et al. (2011), Moro et al. (2014) and the reported Gehad et al. (2026) study from primary sources. Record bibliographic identity, campaign/data variant, feature timing (especially call duration), leakage exclusions, split, calibration, cut and metric definition. Check the reported stacking versus calibrated LightGBM comparison before quoting it. Label unverified or incomparable values explicitly.

#### Step 5B — Publish the system comparisons and explain the operating range

- [ ] Lead with corrected GLASS and OPAQUE beside the PR 39 and PR 45 cascades, PR 46 full-coverage references and eight standalone cells. Identify the exact configuration, population, feature access, denominator, score type and evaluation design for every column. Use paired common-row differences only where compatible. Identify reused historical development rows and differences in fitting protocol. Common rows permit paired descriptive differences but do not by themselves isolate the effect of the corrections when fitting or eligibility protocols differ. Do not claim independent validation or causal attribution to individual changes. Show external figures in a separate descriptive table.
- [ ] Report AP and ROC-AUC on ranking scores (identify integration convention if reporting PR-AUC), confusion counts, accuracy, balanced accuracy, precision, recall, specificity, NPV, F1 and F2. For valid probabilities report Brier score, log loss, ECE, reliability diagrams and fold variation. Keep raw EBM scores, formula margins, Meta rankings and calibrated probabilities separately identified. Report pooled results, fold SD and paired intervals using common resampling indices under the registered protocol.
- [ ] Show both routers’ Pass 1 / Pass 2 / uncertain counts and final positive / negative / abstain counts. Report coverage, per-class retention, positive leakage, selective risk, risk–coverage curves, precision at matched automatic effective recall, effective recall at matched precision, and risk at matched coverage. Effective recall counts issued true positives over **all** eligible positives. For error enrichment compare the error rates of locked full-coverage calls among deferred and retained rows, including counts and undefined cases. Show stagewise recoveries and regressions and Stage 4’s increment over Stage 3, simple combinations and the eligible standalone controls.
- [ ] Reuse the 10–100% coverage landscape, flag the sub-50% diagnostic region, respect ties, and report achieved coverage and infeasible matches. Separate fit-locked operating points from outer descriptive matching. Evaluate fixed-cut review, full-coverage prediction changes, and the joint policy. Compare review with auto-rejecting the same band. Report automatic losses with FP cost 1 and FN cost 2, then reviewer scenarios with cost 0.10/0.25/0.50 and sensitivity/specificity perfect, 0.90/0.90 and 0.80/0.95. Keep review-inclusive recall separate. Carry the 0.25 primary cost, matched recall, own-recall and per-class safeguards into the registered comparison. Report how many mistakes and correct calls review removes. A full-coverage fallback and an infeasible selective range each warrant an explicit row.

### Commit 6 — Validate, Document and Hand Off

- [ ] Add concise Training Research tables and plots from authenticated records. In a clean kernel, replay the manifests, paired comparison populations, decision traces, full-coverage fallbacks and operating tables without fitting. Verify historical paths against their existing pins. Run authoritative Windows scientific authentication, default, real-data, slow and notebook-contract suites, clean-kernel execution and final packaging. Report distinct counts, overlap, warnings, errors, durations, versions and archive checksums. Keep executed archives outside Git. Distinguish the seven historical convergence warnings and the documented post-execution Loky cleanup issue from new numerical or execution failures.
- [ ] Publish a per-arm handoff with the executable four-stage configuration, strongest upstream and standalone controls, matched incremental value, feasible operating ranges, evidence and cost of complementary inputs, and specific failure modes. Identify whether PR 48 is justified by recoverable disagreement, poor error ordering, weak complementarity or an operating constraint that remains infeasible. Preserve a supported corrected configuration even when its predictive or review gain is negative. List unresolved dependencies, transfer and generalization limits, and the evidence needed for each claim.

**Deliverable.** Two regenerated, executable four-stage research cascades with authenticated end-to-end training-side results, eight compact standalone comparisons, reproducible notebook evidence and an evidence-based decision on the need for selective architecture work in PR 48.

---

## PR 48 — Selective Cascade Architectures

**Objective.** Where PR 47 demonstrates a remaining limitation, build and evaluate a final stage that can issue a positive call, issue a negative call or abstain after observing complementary model evidence. Determine whether the new decision improves selective risk and coverage while preserving subscription recovery. GLASS decisions must remain mathematically and symbolically traceable. Optimize OPAQUE independently.

**Boundaries.**

- Use the corrected PR 47 four-stage cascades as the primary development references. For each arm, identify the observed limitation, affected rows and evidence that a proposed architecture could address it. Close an arm at Commit 1 if its corrected cascade meets the objective. If an objective remains unmet, execute the applicable initial prototype unless a concrete feasibility, evidence or resource limitation prevents it; document any skipped work as an unresolved disposition, not a successful resolution. Historical rejection or isolated component performance alone does not veto an integrated prototype.
- Inherit the partition design **actually executed** in PR 47, including its excluded-block producer bundles or registered economical split, as-of feature state, eligibility, calibration and score semantics. Authenticate fitting-side OOF, outer-scoring and full-training artifacts by role, row ID and parent digest. Fit new predicates, rules, thresholds and remainder membership inside the appropriate fitting pools. Carry forward any documented within-pool dependence and training-size shift. Historical F39 qualifications remain attached to the historical streams.
- Reuse PR 47’s original-feature and engineered-feature standalone results and verified external descriptive comparisons. Preserve PR 39 and PR 45 four-stage controls, PR 46 raw EBM B and native Meta-XGBoost references, and their original reproduction paths and transfer dispositions. Keep the exposed final test population and all spent transfer allocations closed.

### Commit 1 — Decision Contract and PR 47 Reference Comparisons

- [ ] From each arm’s PR 47 operating table, lock the corrected reference policy, strongest eligible standalone with its own selective policy, common evaluation rows and full-coverage comparator calls. Identify whether errors concentrate in disagreement, whether the final stage discards useful routing evidence, or whether referral cost explains the apparent opportunity. Name which of GLASS-A0, OPAQUE-A0 or OPAQUE-B0 the evidence warrants and the condition for trying a four-stage alternative.
- [ ] Maximize automatic coverage subject to positive precision, NPV (or a precisely defined negative-call leakage bound) and automatic effective recall. Define positive precision and NPV over their respective issued classes. Automatic effective recall is issued true positives divided by **all eligible actual subscribers**, including deferred subscribers. Register tie and conflict handling, class support, margins, multiplicity and infeasibility. Use PR 47 to set the final arm-specific constraints before prototype outcomes. The following values are starting points.

| Arm | Positive precision | NPV | Automatic effective recall | Coverage range to inspect |
|---|---:|---:|---:|---:|
| GLASS | ≥0.33 | ≥0.967 | ≥0.59 | 50–98% |
| OPAQUE | ≥0.45 | ≥0.963 | ≥0.52 | 50–98% |

- [ ] Preserve full coverage as an eligible result. Quantify any recall concession against the corrected arm in percentage points and subscribers lost. A ten-point concession requires explicit business justification. Register the continuation criteria described in Commit 5, the fit and wall-time ledger, and the full-training selection rule here, before prototype outcomes. Reserve first evaluations, ablations and final artifact fitting before allocating discretionary refinement.
- [ ] Reuse PR 47’s matched metrics and reviewer scenarios. Report precision at matched effective recall, effective recall at matched precision, selective risk at matched coverage, class retention, F1/F2, and the complete feasible frontier. Report AP and ROC-AUC for defined ranking scores and calibration on probability outputs. For error enrichment, divide the locked full-coverage comparator’s error rate on abstained rows by its error rate on issued rows. Show both counts and denominators and identify undefined ratios. Include random deferral and the D5 oracle as reference curves. Report autonomous abstention separately from whole-system loss under the PR 45/46 reviewer assumptions. Register any new reviewer scenario prospectively.

### Commit 2 — Working GLASS-A0 and First Evaluation

#### Step 2A — Implement the EBM filter and symbolic decision

- [ ] Build LR → EBM → symbolic three-action arbiter from corrected PR 47 inputs. Fit the EBM certainty filter locally and construct the remainder from honest out-of-fit filter decisions. Reuse the two-pass ILP predicates, binning and CBC machinery on that remainder. Supply LR and EBM scores, agreement, disagreement and supported conditional evidence. Record the filter result, fired rules in issue order, thresholds and final action. Verify trace reconstruction for filter-issued, rule-issued and abstained rows.

#### Step 2B — Evaluate the first locked GLASS policy

- [ ] Execute the authorized configuration on Windows. Lock rules and cuts before outer scoring. Compare the filter alone and the complete prototype on identical rows. Show coverage, recovered subscribers, newly introduced errors and class support from each pass. Record CBC termination, feasible solutions, runtime and the disposition against the corrected GLASS and standalone references.

### Commit 3 — Working OPAQUE-A0 and OPAQUE-B0 and First Evaluations

#### Step 3A — Implement and exercise the authorized decision mechanisms

- [ ] **OPAQUE-A0.** Build MLP → XGBoost → RF three-action arbiter. Reuse two-pass RF thresholds, nested eligibility checks and inner OOF remainder construction. Trace the selected band, pass, evidence and final action.
- [ ] **OPAQUE-B0.** Build MLP → XGBoost → dual one-sided Meta-XGBoost. Fit positive eligibility under the precision constraint and negative eligibility under the NPV or leakage constraint. Issue the unique eligible action. Abstain when both or neither qualify and report those cases separately. Validate achieved constraints empirically; class weighting alone supplies no formal Neyman–Pearson guarantee.

#### Step 3B — Evaluate on common corrected evidence

- [ ] Run each authorized prototype against the same corrected OPAQUE and standalone references. Share authenticated upstream outputs and matched rows. Record joint eligibility, class-specific constraint failures, coverage, effective recall and scoring cost. If both prototypes ran, compare them at matched operating points. Record the rationale for any unopened branch.

### Commit 4 — Empirical Corrections, Justified Alternatives and Ablations

#### Step 4A — Address an observed architectural limitation

- [ ] Allow one correction cycle with at most two written-hypothesis iterations per arm across Commits 4–5. Before each iteration, name the failure, proposed change and expected effect. For GLASS consider negative-first, positive-first or EBM-filter-plus-ILP ordering when the observed error distribution warrants it. Open **GLASS-B** when the corrected upstream router has useful evidence lost by A0. Keep LR → symbolic router → EBM and pass that routing evidence to a symbolic final arbiter. Open **OPAQUE-C** when the corrected MLP → RF router → XGBoost arrangement supplies useful evidence lost by the initial design. Revise only its final selective decision. Treat changes informed by first outer results as development refinements and record that reuse in their interpretation.

#### Step 4B — Measure each model’s contribution

- [ ] Remove each upstream model’s evidence in turn, including derived agreement or margin terms that would reveal the removed model. Refit affected final-stage components under matched partitions, opportunities and constraints. Compare selective risk, coverage and effective recall. For B/C, isolate routing evidence as a separate contrast. Document insufficient complementarity when the ablated system performs as well.
- [ ] Start GLASS with authenticated probabilities. If the error pattern supports a contribution-based change, reuse PR 47’s aligned LR additive and EBM term/interaction traces under its actual `jed_alone` lock. Check same-input additive reconstruction and whole-fold raw-score reproduction for every required stream. Allow at most five fitting-local EBM refits once, only if the complete needed lineage fits that allowance and the Commit 1 ledger. Report mismatched rows before use. If fidelity or coverage of the required partitions fails, close the contribution variant and retain the probability-based result. PR 53 owns broader numerical sensitivity.

### Commit 5 — Bounded Refinement and Operating-Policy Stability

- [ ] Set final ceilings from PR 47’s Windows timings and accepted partition graph before PR 48 outcomes. Starting limits per active arm per iteration are four configurations, up to 30 GLASS two-pass fits per configuration or 60 OPAQUE RF/XGBoost fits per configuration, and two hours total for GLASS or one hour total for OPAQUE. Count both Meta heads, constituent forests and rankers, CBC phases, calibration, ablation and failed fits; record cut selections separately. Reuse identical parents by digest with zero routine upstream refits. Optional Optuna work belongs only here, up to 50 trials per arm across the commit, inside the configuration, fit and time caps. Stop at the first applicable limit.
- [ ] Apply the criteria sealed in Commit 1. Proposed thresholds are both certainty constraints and the recall floor, ≥2× counterfactual error enrichment, and ≥10% relative reduction in selective risk at matched coverage against **each** of the corrected cascade and strongest eligible standalone. Require pooled benefit with consistent direction in at least four of five folds, fold coverage SD ≤0.05, and measured degradation when either model’s evidence is removed. Register the endpoint and margin for that ablation and the treatment of zero reference risk or infeasible matches. Report fold-specific rules, cuts, class support and paired uncertainty using shared draws. Preserve full coverage, inconclusive comparisons and failed branches in the final table.

### Commit 6 — Validate, Freeze and Hand Off

- [ ] Apply the registered full-training procedure once for each qualifying architecture. Bind the trained decision stage, corrected upstream parents, score contracts, policy locks and traces in the artifact manifest. Replay eligible original inputs through ordinary inference after reload and verify each action, including conflicts and abstentions where applicable. Run comprehensive Windows regression, artifact and trace checks, clean-kernel notebook execution and final packaging. Report distinct test counts and preserve historical artifacts.
- [ ] Publish a per-arm selection table with the PR 47 reference, architectures tried or skipped, operating range, complementary value, fold stability, compute, fallback and unresolved limitations. For every executed architecture, report complete system-level prediction and abstention metrics under the matched PR 47 comparison contract, including negative results. Authenticate the end-to-end held-out development scoring path from original inputs through the corrected upstream producers and the new final decision stage; reuse compatible sealed upstream streams and require raw-input replay fidelity rather than unnecessary refits. Distinguish development scoring from full-training artifact freeze and deployment validation. Preserve the corrected reference for any arm with no qualifying alternative. Register comparison amendment v1.2.0 against v1.1.0 before any downstream test-side use of new architectures or PR 46 references. Name PR 47 and PR 48 identities, roles, populations, denominators, coverage matching, contrast families, margins and multiplicity. Leave independent generalization and deployment claims to evidence for the exact policy.

**Deliverable.** A reproducible decision for each arm on whether a selective architecture improves on the corrected four-stage cascade, with executable artifacts for qualifying designs, fit-free notebook evidence and explicit dispositions for negative or unresolved results.

### Downstream Handoffs

| Historical roadmap PR | Current PR | Responsibility |
|---|---:|---|
| 47 | 49 | Comparison-ready notebooks and developer configuration for corrected references and qualifying selective architectures |
| 48 | 50 | Repository and configuration consolidation, historical replay and Phase 2 completion gate |
| 49 | 51 | Controlled cascade comparisons under the applicable registered amendment |
| 50 | 52 | Comprehensive standalone baselines, reusing compatible PR 47 cells |
| 51 | 53 | Chronological and repeated-split robustness, deeper stacking, binning and remaining numerical sensitivity |
| 52 | 54 | Publication-ready research exports and final research freeze |

Preserve sealed identifiers, including `contrasts.pr49`; PR 51 owns execution of that contrast. PR 42’s historical PR 49 temporal handoff now maps by responsibility to PR 53. PR 47 supplies the corrected as-of features and fitting-local baseline. PR 53 tests their sensitivity, including the deferred `past_density` comparison. Report any promising but unstable result with its evidence gap at the PR 50 completion gate.

---

## PR 49 — Comparison-Ready Notebooks and Developer Configuration

**Objective:** Finalize the GLASS and OPAQUE notebooks and developer configuration for the corrected PR 47 four-stage cascades and any qualifying PR 48 selective architectures. Preserve the historical reproduction paths.

- [ ] Consolidate verbose notebook outputs into concise stage summaries.
- [ ] Build or reuse shared plotting and diagnostic utilities.
- [ ] Present architecture diagrams, feature and voter contributions, and performance results.
- [ ] Show Pass 1, Pass 2 and uncertain routing where applicable. Trace the final positive, negative or abstain action separately so an intermediate deferral remains distinguishable from a final abstention.
- [ ] Include coverage, calibration, and stage-level diagnostics.
- [ ] Label the PR 39 and PR 45 historical four-stage controls, PR 46 experimental references, corrected PR 47 cascades and qualifying PR 48 alternatives. Carry forward each configuration’s operating range, score semantics, artifact scope and exact-policy transfer disposition.
- [ ] Consolidate research cells in Training Research and prepare reusable tables and plots for the PR 51 Comparative Analysis Notebook. Read authenticated PR 47–48 results and remove duplicate training and evaluation logic.
- [ ] Reproduce Phase 1 from the Phase 1 tag: its reproduction tooling depends on the PR 39 notebook cell headers.
- [ ] Standardize comparison-ready artifact manifests and loaders.
- [ ] Run both notebooks in clean kernels. Verify reproduction against the frozen artifact and batch-scoring contracts, with the recorded tolerances and limitations.
- [ ] Extend the PR 45 developer configuration to three- or four-stage architectures and positive, negative and abstention traces. Show each preset's operating range, adoption status and transfer status.
- [ ] Freeze and tag the comparison-ready optimized cascade implementations.

**Deliverable:** Two finalized cascade notebooks, a documented developer configuration, and a versioned, reproducible comparison baseline.

---

## PR 50 — Repository and Configuration Consolidation

**Objective:** Resolve remaining technical debt, consolidate the repository and its configuration, and establish a clean, reproducible foundation for Phase 3 comparative research.

- [ ] Review and resolve or formally disposition all remaining deferred engineering tasks, excluding the optional lightweight GLASS development utility.
- [ ] Investigate and address the Joblib/Loky shutdown traceback, subject to upstream compatibility and validation.
- [ ] Measure repository size, lines of code, duplication, and artifact inventory before consolidation.
- [ ] Consolidate duplicated code, utilities, tests, documentation, and unnecessary infrastructure.
- [ ] Consolidate stage configuration behind the developer configuration surface established in PR 49, preserving historical configurations and replay.
- [ ] Remove obsolete code, dependencies, and redundant computation while preserving required compatibility.
- [ ] Consolidate research-log organization and archive redundant artifacts without destroying historical scientific evidence.
- [ ] Preserve run identities, checksum integrity, artifact compatibility, historical reproduction paths, and frozen comparison contracts.
- [ ] Measure and document repository size and complexity reductions.
- [ ] Finalize repository structure, navigation, README, and public-facing documentation.
- [ ] Run comprehensive regression, reproducibility, and artifact-integrity validation to confirm that consolidation preserves accepted scientific behavior.
- [ ] Review Phase 2 deliverables and deferred-task resolutions, and verify readiness for Phase 3.
- [ ] Freeze and tag the finalized Phase 2 repository.

**Deliverable:** A consolidated, validated, publicly presentable research repository with minimal technical debt, preserved scientific provenance, and a reproducible Phase 2 comparison baseline.

**Phase 2 completion gate:** Verify by arm that the corrected PR 47 four-stage cascade executes from eligible original inputs, reproduces its sealed results and has comparable predictive, calibration and selective metrics. Account for every PR 48 branch as qualified, failed, inconclusive or unopened with justification. For each executed alternative, report complementary-model value, abstention quality, operating stability and trace fidelity, including mathematical reconstruction for GLASS. Full coverage and retention of the corrected reference are legitimate outcomes. Separate unresolved scientific objectives from missing required executions or evidence. Record each gap, owner and claim boundary before tagging. The optional lightweight GLASS utility is outside this gate.

---

## Phase 3 — Comparative Research and Robustness

**Objective:** Compare the finalized cascades and standalone models under the registered protocol, with robust statistical analysis and explicit claim boundaries.

## PR 51 — Controlled Cascade Comparisons

### Comparison Infrastructure

- [ ] Establish the Comparative Analysis Notebook.
- [ ] Load frozen artifacts for comparison and reuse authenticated development results. The outstanding historical crossover fit below is the sole training exception within PR 51.
- [ ] Enforce feature, split, model, and provenance compatibility, and reject stale or mismatched artifacts.
- [ ] Add targeted tests for comparison loaders and metric calculations.
- [ ] Implement the questions, metrics and result schemas registered in PR 45 Step 5C under v1.1.0. Authenticate PR 48’s prospective v1.2.0 amendment before test-side use of PR 46 references, corrected PR 47 cascades or qualifying PR 48 architectures. Apply each contrast only to its named artifacts, population and policy. Report results on the previously exposed test split as controlled comparisons with that limitation.
- [ ] Before any test-side evaluation, register and fit the one crossover arbiter PR 45 did not freeze: searched Meta-XGBoost on the historical GLASS upstream, on all training rows under the PR 45 full-population procedure. The other three cells are frozen: the GLASS formula and black-box Meta from PR 45 Commit 6, and the formula on the black-box upstream from PR 39.

### Cascade Comparison

- [ ] GLASS versus black-box end-to-end performance.
- [ ] Stage-level performance and complementarity.
- [ ] Registered 2×2 Stage 4 arbiter crossover (four cells).
- [ ] Report the prospectively registered GLASS normalized-margin contrasts separately from the four-cell crossover, carrying forward their PR 45 disposition.
- [ ] Compare the PR 39 and PR 45 historical cascades, PR 46 experimental references, corrected PR 47 four-stage cascades and qualifying PR 48 selective architectures under their registered roles. Keep PR 47’s verified external benchmarks descriptive. Use common eligible rows for paired contrasts and retain each reference’s native denominator.
- [ ] Matched positive-flag-budget comparisons.
- [ ] Matched abstention-coverage comparisons.
- [ ] Coverage-prescription comparison:
  - registered coverage grid (10–100%; coverage below 50% diagnostic)
  - training OOF cutoffs applied to test
  - retained and whole-system metrics per coverage
  - risk–coverage curves / AURC
- [ ] Stage 4 abstention drift, per-class exclusion, and retained base rate.
- [ ] Check each policy’s applicable registered obligations on the test split, including historical Stage 4 coverage and Stage 2 pass constraints, and the positive precision, NPV or leakage, and automatic effective recall requirements of qualifying selective architectures.
- [ ] Prediction agreement, disagreement, and unique-correct analysis.
- [ ] Between-arm OOF score correlation per stage.
- [ ] Paired bootstrap confidence intervals.
- [ ] Calibration-quality comparisons on appropriate probability scales (the GLASS Arbiter's weighted score is not a calibrated probability).
- [ ] Documented differences in model capacity, interpretability, and optimization budgets.
- [ ] Interpretation of performance, complexity, and transparency tradeoffs.

**Deliverable:** Reproducible primary cascade-comparison results and visual evidence.

---

## PR 52 — Standalone Model Baselines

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

- [ ] Start from PR 47’s eight original-feature and corrected engineered-feature cells. Reuse results or fitted artifacts when feature access, population, folds, tuning, calibration and scoring contracts match. Fit the additional model families or missing comparison cells under the registered Phase 3 protocol; record the reason for any refit.
- [ ] Specify the shared eligible population and ordered feature contracts, apply the leakage exclusions and fit preprocessing within each partition. Use comparable split, tuning-budget, calibration and evaluation obligations and record each model’s budget.
- [ ] Generate leakage-safe OOF and held-out predictions.
- [ ] Compare at matched coverage: each standalone model abstains on its own confidence under the registered policy, so the cascades' abstention does not confound the comparison.
- [ ] Compare the strongest standalone alternatives against the respective cascades.
- [ ] Evaluate whether cascade complexity delivers measurable additional predictive or decision-making value.
- [ ] Optionally include a compressed-cascade baseline from PR 44.
- [ ] Record the additional dependencies (GAM, rule-list or RuleFit, CatBoost or LightGBM), and use a kernel approximation if an RBF SVM is impractical at about 33,000 training rows.

**Deliverable:** Controlled standalone baselines and evidence of the cascades' incremental value.

---

## PR 53 — Robustness and Further Investigations

### Robustness

- [ ] Five-fold versus ten-fold sensitivity on both arms.
- [ ] Repeated seeds and splits for model-family claims, refitting procedural feature decisions within each split.
- [ ] Whether GLASS/black-box differences persist across protocol changes.
- [ ] Test whether stage-removal effects persist across the registered sensitivity conditions. Reuse the PR 47 stage comparisons and any PR 48 matched evidence ablations as the development reference.
- [ ] Decision-threshold sensitivity.
- [ ] Abstention and coverage sensitivity.
- [ ] Tuning-budget sensitivity.
- [ ] Router-contract and feature-binning sensitivity, including NSD/ECI drift using PR 42 evidence.
- [ ] Temporal robustness using the PR 42 protocol (train on earlier months, test on later), reported as robustness evidence rather than independent validation.
- [ ] Reuse PR 47’s corrected as-of Stage 1–3 constructions, history rules and cold-start accounting in the chronological cascade. Apply the PR 42 Step 6A temporal protocol to NSD, ECI and the day × month rate, including the deferred `past_density` comparison and its past-only fallback. Refit learned bin cuts and any procedurally selected interactions inside each split. Preserve fixed pair definitions where specified.
- [ ] Investigate residual numerical sensitivity identified by PR 46 or the corrected PR 47–48 runs. Distinguish the historical `decay_x_density` EBM bin crossings from the corrected `jed_alone` contract. Assess batch size, row order and downstream effects on calls or abstentions where applicable, reusing existing reproduction evidence.

### Stacking Methodology Sensitivity (F39; includes the PR 36 deferral)

- [ ] Trace historical F39 indirect label dependence for Meta-XGBoost. Use the actual PR 47 partition graph and any PR 48 downstream lineage as the corrected reference, including disjoint-subset support and residual within-pool dependence where applicable.
- [ ] Evaluate the feasibility of fully nested upstream fitting within each meta-fold.
- [ ] Compare historical OOF stacking, the executed corrected procedure and deeper nesting where feasible under matched conditions. Reuse existing predictions for identical partitions and report changes in effective training size.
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

## PR 54 — Publication-Ready Research Exports

- [ ] Finalize the research questions and accepted comparison claims.
- [ ] Export publication-quality figures and tables.
- [ ] Consolidate PR 51 cascade comparisons, PR 52 standalone results and PR 53 robustness evidence alongside the PR 47–48 development findings. Preserve comparison roles, negative results, conditional findings and external benchmark qualifications.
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

- [ ] **Cross-platform compatibility (planned for PR 49)** Evaluate Windows, Linux, and macOS portability, including LF/CRLF, paths and notebook execution. Fix reproducible blockers in touched PR 44 paths with focused checks. Defer platform-wide CI and dependency changes to separate work.
- [ ] **PuLP 4.x migration (planned for PR 50)** PuLP 4.0 removes the bundled CBC binary and `PULP_CBC_CMD`, from which `ilp_builder.py` reads its pinned CBC path (`_BUNDLED_CBC`). CBC then comes from the `pulp[cbc]` extra or a `cbc` executable on `PATH`, possibly a different build from CBC 2.10.3, and PuLP 4.0 changes other modelling and solve APIs (see its 3.x-to-4.0 migration guide). Migrating requires a dependency change, a new solver pin, and solver-parity validation against the accepted Stage 2 selections (objectives, termination statuses, time-limit and feasible-but-not-optimal outcomes, and the CBC log parsing in `parse_cbc_log`), as a separately versioned Stage 2 change. Until then, keep `pulp>=2.8,<4`.
- [ ] **Joblib/Loky shutdown traceback (planned for PR 50)** On Windows (Python 3.14.3, Joblib 1.6.0 with vendored Loky 3.6.0, ipykernel 6.31.0), the Joblib/Loky resource tracker can print a `KeyError` traceback for a `joblib_memmapping_folder_` entry during kernel shutdown, after notebook execution has completed. Local reproduction supports a shutdown-order conflict: ipykernel terminates the tracker, and Joblib's exit-time cleanup restarts it with an empty registry. No effect on notebook results, accepted artifacts, or execution records has been observed, and no repository change is required (`research_logs/pr41/pr41_loky_resource_tracker.md`). [Joblib PR #1829](https://github.com/joblib/joblib/pull/1829) concerns temporary-folder registration and cleanup and may address it; before upgrading Joblib, repeat the isolated reproduction with the candidate release.
- [ ] **Repository consolidation (PR 50)** Execute the consolidation and Phase 2 completion gate specified above after the PR 49 notebook and developer configuration freeze. Preserve historical scientific evidence and all accepted replay paths.
- [ ] **Lightweight GLASS development utility (optional feature)** A small command-driven tool (`run script`, `run notebook`, `run cell`, `apply test`, `scan artifacts`) that reuses existing Python, pytest, notebook, and artifact utilities, protects accepted artifacts, never retrains unexpectedly, and leaves Git operations to Git. Evaluate when its workflow benefit justifies implementation.
