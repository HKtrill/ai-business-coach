# PR 45 Commit 5: Independent Review of Stage 4 Abstention and Revised Roadmap

**Basis.** Authoritative Step 4B run `c4_20261202_130211` with all 311 archived arrays checked against their recorded digests. The sealed Commit 3 streams (`c3_20261202_013515`), the accepted Commit 4 records (`c4_20261202_111406`) and the PR 39, PR 43 and PR 45 research logs on the pushed branch. Additional fit-free diagnostics were computed from the existing outer streams for this review only. They were not recorded, no files were modified, and no models were fitted. Every number in this document comes from training-side rows that have already been examined, so all of it is exploratory and motivates a registration rather than confirming anything.

**Reproducibility note.** The authoritative operating-landscape content matches my cloud execution exactly. Only the `landscape_locks` digest differs, by one unit in the last place in three AURC diagnostics, which is consistent with platform-dependent summation order in `@`. Every lock, cut and selection is identical. Windows remains authoritative. See §7.

---

## 1. Interpretation of the authoritative Commit 4 findings

1. **The registered search could not express the policies that matter.** Commit 4 evaluated at most 8 base prescriptions per partition and candidate, plus 6 (formula) or 18 (scalar) conditional points. It evaluated nothing between 85% and 100% coverage and never moved the formula's decision threshold. Every reference and both Meta streams locked full coverage. GLASS Linear locked class cut 0.20 at 85% coverage.
2. **Both Linear rejections are retention and effective-recall rejections, not failures of predictive performance.**
   - GLASS Linear: positive retention 0.797 against a full-coverage reference at 1.0; effective recall 0.481 against 0.694.
   - Black-box Linear: effective recall 0.510 against Meta's 0.616.
3. **The formula's weakness is its threshold, not its coverage.** Inner-selected margin thresholds lower locked outer loss at about full coverage:

   | Stream | Loss, native threshold | Loss, shifted threshold | Effective recall | Accuracy |
   |---|---:|---:|---|---|
   | GLASS formula | 0.2802 | 0.2590 | 0.694 → 0.678 | 0.754 → 0.777 |
   | Black-box formula | 0.3037 | 0.2813 | 0.712 → 0.698 | — |
   | Normalized formula | 0.2747 | 0.2525 | — | — |
4. **At matched effective recall, the arbiters are close.** On the exact frontiers at effective recall ≥ 0.60 (exploratory):

   | Upstream | Formula | Normalized | Meta | Linear |
   |---|---:|---:|---:|---:|
   | GLASS | 0.194 | 0.192 | 0.193 | 0.189 |
   | Black-box | 0.190 | — | 0.184 | 0.184 |

   Precision at matched recall is almost identical across arbiters: 0.473–0.490 at effective recall ≥ 0.45 and 0.313–0.342 at ≥ 0.65. Most of Linear's headline loss advantage (0.18 vs 0.28) reflects a different operating point, not better ranking.
5. **GLASS Linear can satisfy every registered outer safeguard.** The safeguard-aligned inner choice (full coverage, loss 0.2466, effective recall 0.674, accuracy 0.790) passes all of them against the formula reference. Its advantage over the formula's own best threshold is about 0.012. The criterion was defined after Commit 4, so this is nested but post hoc. On black-box, Linear at Meta's recall beats Meta by 0.0039, below the 0.005 margin.
6. **Replaying the original PR 39 rule reproduces the PR 39 problem in all four crossover cells.** Coverage is about 0.50, negative retention 0.46–0.49, accuracy falls below full coverage, and the absolute outer floors fail.

---

## 2. The underlying Stage 4 abstention problem

Five separable mechanisms are involved. Only the first is specific to winning-vote confidence.

### M1. Winning vote fails through cross-class scale incomparability (Simpson's paradox), not uninformativeness

| Outer pooled, registered decision | Issued positive | Issued negative | Pooled |
|---|---|---|---|
| GLASS: correct share / mean confidence | 0.270 / 0.184 | 0.951 / 0.034 | — |
| GLASS: correctness AUROC within class | **0.752** | **0.577** | **0.269** |
| Black-box: correctness AUROC within class | **0.777** | **0.586** | **0.306** |

Within each issued class the confidence ranks reliability in the right direction. Pooled, it inverts. Each voter's confidence is `|p − t|`, and the recall-0.70 voter cuts (t ≈ 0.07–0.085) sit below the 0.113 prevalence. A negative vote's confidence is therefore bounded by about 0.08, while a positive vote's can reach 0.92. The positive side is also where errors concentrate (precision about 0.27). Deferring the lowest pooled confidence removes correct negatives first. Class imbalance and asymmetric recall-targeted cuts together produce the inversion. Meta's `|p − 0.5|` on a class-balanced raw score fails similarly: inside Pass 2 its AUROC is 0.43 (GLASS) and 0.375 (black-box).

### M2. The formula delegates Pass 2 to the router

The formula issues a positive decision on **100%** of Pass 2 rows. Pass 2 prevalence is 0.31 on GLASS and 0.30 on black-box, so Pass 2 supplies 66% (GLASS) and 74% (black-box) of the formula's false positives. Linear splits Pass 2 (48–49% positive) because it weighs Stage 1 and 3 evidence against the rule rate; 93% (GLASS) and 100% (black-box) of Linear's false positives are in Pass 2. Routing state therefore locates the errors, but see M4 on whether it carries *missing* information.

### M3. The registered loss and effective recall assign contradictory values to a deferred positive

With costs FP = 1, FN = 2 and deferral 0.25, a calibrated probability p gives the Bayes selective rule (Chow):

- issue positive if p ≥ 0.75;
- issue negative if p ≤ 0.125;
- defer otherwise.

Only 0.19% (GLASS) and 0.0% (black-box) of positives have Linear p ≥ 0.75, and 62% fall inside the deferral band. The loss-optimal policy therefore has coverage 0.82 and **effective recall 0.002 / 0.000**. The loss gives no credit for a true positive, so a deferred positive costs 0.25, eight times less than a miss. Effective recall counts the same deferral as a miss. Any loss-minimizing selector is pushed toward deferring positives, and the recall and retention safeguards then reject it. This is the structural conflict behind Commit 4.

The review cost decides the conclusion. At matched effective recall ≥ 0.55, the loss-optimal GLASS Linear coverage is 0.587 at cost 0.10, 0.971 at 0.25 and 0.993 at 0.50. Every other arbiter shows the same pattern. The protocol itself calls 0.25 "a design tolerance, not an estimate of bank costs".

### M4. The comparative retention safeguard is an implicit review budget

Against a full-coverage reference, the ±0.02 class-retention tolerance permits at most 2% deferral per class. The tolerance is defensible, but it is expressed as a comparison with whatever policy the reference happened to select, not as a stated review capacity. Commit 4 also selected on the candidate's *own* recall while adoption tested against the *reference's*, so the selector never targeted the gate it was judged by.

### M5. A discrimination ceiling remains that no Stage 4 policy can lift

Within-route AUROC of Linear is 0.64 (GLASS) and 0.58 (black-box) in Pass 1, and 0.66 and 0.56 in router-deferred rows. About 38% of all positives have Linear p < 0.125. Those positives are indistinguishable from bulk negatives under every attainable policy. This is a Stage 1 and Stage 3 limitation in the router remainder and belongs to PR 50, not Commit 5.

### Why Stage 2 abstention looks better

The difference is attributable to three things. Symbolic rules per se are not among them.

1. **Structure.** The router controls error separately for each class: Pass 1 NPV is 0.953 (GLASS) and 0.959 (black-box); Pass 2 precision is 0.31 and 0.30. It defers everything in between. That is a two-cut policy, not a single pooled confidence cut.
2. **Construction.** Its confidence is an empirical rule rate, which is calibrated within class.
3. **Accounting.** Router deferral is a free handoff to Stage 3 and is never scored as missed recall. Stage 4 deferral is a paid human review that the safeguards treat as a miss.

The recommendation below gives Stage 4 the router's structure while keeping Stage 4's stricter accounting explicit.

---

## 3. Recommended confidence and operating-policy approach

### 3.1 Make the policy, not the confidence, the primitive

For each arbiter's native decision score *s*, define a policy by two cuts:

- **call threshold a:** issue a positive decision when s ≥ a (for the formula margin, use the native tie rule);
- **auto-reject threshold b ≤ a:** issue a negative decision when s ≤ b;
- **review band** (b, a): defer.

The cuts are the Stage 4 analogue of Pass 2 and Pass 1. Step 4B showed this family contains every class threshold combined with every score-monotone abstention threshold. That includes the registered distance, issued-class probability, expected decision risk and within-class rank. Frontiers over it are exact. The exhaustive winning-vote family adds nothing material: at effective recall ≥ own − 0.02 its loss is 0.2557 against 0.2556 for the margin. Once both cuts are free, the choice of confidence construction only determines which one-dimensional path a single "abstention dial" follows through this plane.

### 3.2 Optimal structure under a recall target

Fix an effective-recall target R. Two results follow:

1. **R fixes the call threshold.** Effective recall depends only on the issued-positive set {s ≥ a}, so the target determines a (the smallest set meeting R).
2. **The review band lies entirely below the call threshold.** For fixed a, loss is separable in the negative side. A row is issued negative instead of deferred exactly when its expected FN cost is at most the review cost: c_FN·p ≤ c_rev, that is p ≤ c_rev / c_FN = 0.125 for calibrated p. The band therefore never contains calls and **can never reduce effective recall**. It replaces auto-rejects with reviews.

Step 4B confirms both results empirically. The frontier lower cut is about 0.14 for every Linear recall level, close to 0.125. The upper cut moves with R: 0.33 at R ≥ 0.45 and 0.25 at R ≥ 0.55. Symmetric |s − t| deferral necessarily removes calls, which is why every registered selective prescription failed the recall guards.

### 3.3 Operating profiles

The evidence supports profiles along the **recall–precision axis**. Moving effective recall from 0.45 to 0.70 changes precision from about 0.48 to 0.27, accuracy from 0.89 to 0.75 and loss from 0.16 to 0.28. The review band is a secondary knob, and its value depends on review cost or capacity.

- Define profiles by a recall target relative to the native reference's full-coverage effective recall R_ref, measured on the same inner rows:
  - recall-oriented: R_ref − 0.02;
  - balanced: R_ref − 0.10;
  - precision-oriented: R_ref − 0.20.
- Combine each target with an explicit **review budget** B ∈ {0, 2%, 5%} per class. B = 2% restates the registered ±0.02 retention tolerance as a capacity.
- Report the review cost needed to justify each band (0.10 / 0.25 / 0.50), rather than relying on 0.25 alone.

For developer configuration, each stage and arm then exposes a few interpretable numbers: a call threshold, an auto-reject threshold and a review budget. Presets are validated (target, budget) pairs.

### 3.4 Confidence constructions: keep, revise or replace

- **Winning vote:** retain as a historical construction only. It should no longer drive abstention.
- **Formulas:** policies use the margin with two cuts. For display, use the within-issued-class percentile, which is label-free and fitted on fitting-local rows.
- **Linear:** it is calibrated in every routing state (see §4), so issued-class probability and expected decision risk are valid for display and reporting.
- **Meta raw score:** it is miscalibrated (ECE 0.20–0.37 by route), so make no probability or expected-risk claims. Use rank-based reporting only.
- **Formula calibration:** a monotone calibration of the formula margin is not needed for policy selection. Defer it to PR 46 presentation if a probability display is wanted.

### 3.5 Safeguards

Keep protocol 1.0.1's safeguards and dispositions unchanged for its registered contrasts. For the supplementary question, register the same tolerances with explicit semantics. Make two additions to reporting:

- **review-inclusive recall**: issued true positives plus deferred positives, divided by all positives;
- **review volume.**

This is not a relaxation. The recall floor still binds through the call threshold, and the review budget binds the band.

---

## 4. Assessment of the abstention-aware and route-aware Linear Arbiter

**Formulation.** Router evidence is `logit(r) − logit(b)` on routed rows and exactly 0 on deferred rows. An abstention indicator (L1) adds one intercept for deferred rows. Pass 1 and Pass 2 indicators (L2) add an intercept per route, with deferral as the reference.

**Fit-free test of the question.** For a fitted logistic model, the score for adding a route intercept is Σ(y − p) over that route. Out-of-fold observed-minus-expected counts for the current Linear Arbiter:

| Route | GLASS O − E (naive z) | Black-box O − E (naive z) |
|---|---|---|
| Pass 1 | −17.7 (−0.78) | −10.2 (−0.43) |
| Pass 2 | −8.5 (−0.25) | +18.6 (+0.48) |
| Router-deferred | +26.0 (+0.84) | −9.1 (−0.36) |

The implied ceiling on log-likelihood gain from route intercepts is about 0.7 nats on GLASS and 0.3 on black-box across 32,950 rows. That is negligible. The naive z ignores covariance with the fitted parameters, so this is indicative rather than formal. Decile residuals are small. The only exception is the top decile of deferred rows (+0.045 and +0.060, on 1,149 and 169 rows), which an intercept would not fix.

**Prior evidence.** Route-specific *slopes* were registered and tested in Commit 3. The trigger fired in all five black-box partitions and inner selection kept the global model every time; on GLASS the trigger never fired.

**Redundancy.** Route state is strongly associated with outcome (prevalence 0.047, 0.31 and 0.077), but the current evidence already reproduces those rates. Pass 1 and Pass 2 indicators partly duplicate the sign of the router evidence.

**Interpretability risk.** Unrestricted indicator coefficients can contradict the router's vote, for example a Pass 2 assignment lowering the logit below deferral. That would break the registered requirement for additive, monotonic voter contributions.

**Recommendation.** Keep the comparison, but as a low-cost, registered, one-factor diagnostic with a predicted null:

- **L0:** existing global Linear (reuse Commit 3 streams; no fit).
- **L1:** add the deferred-row indicator, unrestricted.
- **L2s:** add Pass 1 and Pass 2 indicators, sign-constrained to the vote direction (Pass 2 ≥ 0, Pass 1 ≤ 0). This variant is eligible for deployment.
- **L2u:** the same with unrestricted signs. Diagnostic only; report its coefficients and sign stability.

All variants use identical definitions on both upstreams: λ = 0.01, unit weights, identity map, nonnegative voter slopes. A variant advances only if it beats L0 on inner pooled AP by ≥ 0.005 *and* on inner matched-recall loss by ≥ 0.005 at the balanced profile, with vote-consistent signs in every partition. Otherwise L0 stands.

A cleaner interpretable alternative, if wanted, is a *remainder-rate* router evidence for deferred rows. It replaces 0 with `logit(remainder prevalence) − logit(b)`, computed on fitting rows. That keeps one coefficient and monotone semantics. I would register it only if L1 shows a material effect, which the diagnostics do not predict.

---

## 5. Focused experimental design

### 5.1 Supplementary registration (before any new candidate is evaluated)

Write an immutable supplement, `stage4_supplement_v1.json`, with its own digest, separate from protocol 1.0.1. It should:

- state that its questions were informed by examined training-side outer results from Commit 4 and Step 4B;
- inherit the folds, seeds, nesting, costs, floors and bootstrap unit;
- define the deferral semantics, the profile targets and budgets, the candidate spaces, the endpoints, the multiplicity family, the selection rule and the allocation of the transfer pool;
- leave historical dispositions unchanged.

### 5.2 Questions, candidates and rules

| ID | Question | Candidate space | Selection (fitting-local only) | Fits |
|---|---|---|---|---|
| Q1 | Mechanism of Stage 4 abstention failure; route-state reliability | Descriptive: within- and between-class confidence AUROC, voter-cut bounds, route-stratified calibration and score statistics, error composition, Chow analysis | None | 0 |
| Q2 | Does routing state add information beyond voter evidence? | L0, L1, L2s (L2u diagnostic) | AP ≥ +0.005 and matched-recall loss ≥ 0.005 vs L0, vote-consistent signs; else L0 | ≤ 120 ridge (3 variants × 4 fits × 10 partitions) |
| Q3 | Profile operating policies | Formula, normalized, selected Linear, Meta × 3 recall targets × B ∈ {0, 0.02, 0.05}; exact two-cut search | Least loss (c = 0.25) subject to the recall target, per-class retention ≥ 1 − B, absolute floors pooled and in each inner fold; ties to more coverage, then fewer calls | 0 |
| Q4 | Matched-recall comparison | GLASS: Linear vs formula, normalized vs formula. Black-box: Linear vs Meta. At recall-oriented and balanced profiles, B = 0.02 | Paired outer loss; margin 0.005; improvement also requires the pooled benefit to exceed the fold SD | 0 |
| Q5 | Policy effect alone | Formula with shifted threshold (recall-oriented) vs Commit 4 formula | Descriptive with 95% interval | 0 |

**Endpoints and multiplicity.**

- **Primary family:** paired loss for the 3 challenger contrasts × 2 profiles = 6 intervals, each at α = 0.05/6, from 12,000 outer-fold × class stratified replicates with a new seed.
- **Secondary (descriptive 95%):** precision, accuracy, F1/F2, effective and review-inclusive recall, review volume, class retention, partial AURC, calibration where valid, and loss at costs 0.10 and 0.50.
- **Reported, not used for selection:** full coverage and matched coverage, for continuity with PR 48.

**Out of scope for Commit 5.** These have already been tested or have no evidence base:

- new learners or learned rejectors;
- re-testing route slopes;
- re-testing Meta calibration;
- regenerating Stages 1–3.

### 5.3 Final selection and transfer

Apply protocol 1.0.1 unchanged to its registered contrasts; those outcomes stand. For each upstream, the supplementary rule then works as follows:

- **Default.** Retain the native reference with its recall-oriented profile policy.
- **Challenger adoption.** Adopt a challenger only if it is *improved* on matched-recall loss at the recall-oriented profile and noninferior at the balanced profile. It must also meet the absolute floors and fold support, pass probability checks where a probability claim is made, and clear transfer.
- **GLASS tie.** The comparability rule favors the formula.
- **Policy.** Register the recall-oriented profile at B = 2% as each arm's primary policy, and balanced and precision-oriented as validated presets.

Spend the single registered transfer pool per upstream on the selected procedure and its primary policy. That means fold replicas against the full fitting-pool arbiter, plus pooled against fold-local cuts, on the PR 43 simulated holdout. This also resolves the currently **unresolved native freeze**. If the selected procedure differs from what the fitting pool reselects, report instability and withhold clearance.

### 5.4 Computational budget

| Item | Cost |
|---|---|
| Q1 diagnostics and the Q3 policy search (exact engine) | Fit-free; about 5–10 minutes on Windows including verification |
| Q2 Linear variants | ≤ 120 ridge fits, within the registered per-partition cap of 62 (Commit 3 used about 27) |
| Q4 paired bootstrap | Within the registered 7,200 s |
| Transfer, per upstream | ≤ 5 formula, ≤ 10 ridge and ≤ 5 map fits; 1,800 s |

The total is about 160 fits at most, one supplementary run, one fit-free verification and one transfer run per upstream.

---

## 6. Revised Commit 5 roadmap

```markdown
### Commit 5 — Final Arbiter Refinement, Selection, and Comparison Registration

**Objective.** Resolve the decision-relevant Stage 4 deficiencies identified in Commit 4 and Step 4B. Select one arbiter and operating policy per arm, resolve full-refit transfer, assemble the 2 × 2 crossover, and freeze the downstream comparison specification. Preserve protocol 1.0.1, its dispositions, and all accepted research records.

#### Step 5A — Diagnose and register the supplementary investigation (fit-free)

- [ ] From the accepted Step 4B run `c4_20261202_130211`, record the mechanisms of ineffective abstention:
  - cross-class incomparability of winning-vote confidence (within-class against pooled correctness ranking, and voter-cut bounds);
  - Pass 2 delegation and the composition of errors by route;
  - the conflict between whole-system loss and effective recall for deferred positives (Chow analysis, review-cost sensitivity);
  - comparative retention acting as an implicit review budget;
  - the remaining Stage 1 and Stage 3 discrimination ceiling in the router remainder.
- [ ] Evaluate route-state reliability for Pass 1, Pass 2, and router-deferred rows on fitting-local inner predictions: confidence, calibration in the large and route score statistics, within-route discrimination, and selective behavior. State whether Stage 2 abstention carries information beyond zero router evidence.
- [ ] Prospectively register an immutable Stage 4 supplement, separate from protocol 1.0.1. State that its questions were informed by previously examined training-side outer results. Define:
  - deferral semantics (human review), effective and review-inclusive recall, and review volume;
  - two-cut operating policies (call threshold, auto-reject threshold, review band);
  - recall-oriented, balanced, and precision-oriented targets anchored to the native reference's fitting-local full-coverage recall (−0.02, −0.10, −0.20), with review budgets of 0, 2%, and 5% per class;
  - the Linear routing candidates;
  - endpoints, margins, multiplicity, the selection rule, and the transfer-pool allocation.

#### Step 5B — Bounded arbiter and operating-policy refinement (nested)

- [ ] Compare the global Linear Arbiter with a deferred-row indicator variant and a Pass 1/Pass 2 indicator variant on both upstreams, using identical definitions, nonnegative voter slopes, and the selected ridge settings. Sign-constrain indicators to the router's vote direction for eligibility; report unrestricted coefficients as diagnostics. Advance a variant only with the registered gains in inner AP and matched-recall loss.
- [ ] For each eligible score (original and normalized formula, selected Linear, searched Meta), select the profile policies on fitting-local predictions with the exact two-cut search. Lock all cuts before any outer join, and score them once on outer rows. Keep confidence ties intact and retain full coverage as an eligible policy.
- [ ] Report matched-recall contrasts (primary family), full-coverage and matched-coverage results (descriptive), and loss at review costs 0.10, 0.25, and 0.50. Report confidence for display as within-issued-class percentiles, plus calibrated probability or expected decision risk where valid. Retire winning-vote confidence as an abstention mechanism and keep it as a historical construction.
- [ ] Reuse the sealed upstream streams, the Commit 4 and Step 4B utilities, and the figures. Run the supplementary execution once, verify fit-free replay, and preserve the records. Record which refinements show credible incremental value and which are unsupported or inconclusive.

#### Step 5C — Final selection, transfer, and crossover

- [ ] Leave the protocol 1.0.1 dispositions as recorded. Apply the registered supplementary selection rule per arm using paired matched-recall effects, practical margins, fold variability, support, class retention, effective recall, review volume, applicable calibration, partial AURC, and transfer. For GLASS, apply the comparability rule in favor of interpretability. Retain the native reference when evidence is insufficient.
- [ ] Spend the single registered transfer pool per upstream on the selected procedure and its primary policy on the PR 43 simulated holdout. Resolve the native transfer freeze left unresolved by Commit 4. Do not extend clearance to unmatched configurations, and record any unresolved requirement.
- [ ] Assemble the 2 × 2 crossover from the original formula and raw Meta on each final upstream, reusing the four verified Commit 3 streams. Report normalized against original formula and against raw Meta separately. Identify the Linear, routing-variant, profile-policy, and selected-architecture results by their registered roles. Preserve the frozen PR 39 crossover and the PR 43 v1 outcomes.

#### Step 5D — Lock the downstream comparison specification

- [ ] Freeze the selected feature contracts, training procedures, calibration, call and auto-reject thresholds, review budgets, confidence definitions, and the primary and preset operating policies before PR 46 notebook execution.
- [ ] Register PR 48's comparison questions, denominators, primary contrasts (including matched effective recall), paired intervals, multiplicity, and result schemas. Cover full coverage, matched positive-flag budgets, matched abstention coverage, and the 10–100% coverage grid, marking coverage below 50% as diagnostic. Apply training-OOF cuts unchanged to test and assess test-side compliance with training obligations.
- [ ] Document the developer configuration surface for all four stages (thresholds, review budgets, hyperparameters) and the validated preset ranges. Carry notebook configuration into PR 46 and configuration consolidation into PR 47.
- [ ] Distinguish selected-cascade performance, controlled crossover effects, and policy sensitivities. Identify results already examined during development and the previously exposed test split. Reserve claims of independent generalization for genuinely independent data.

**Deliverable.** One frozen arbiter and primary operating policy per arm with validated presets, resolved or explicitly unresolved transfer, the 2 × 2 crossover, and a registered comparison protocol executable from frozen artifacts without retraining.
```

---

## 7. Concerns, prerequisites and limitations

1. **Deferral semantics are a decision for you, not for the data.** Before registration, decide what happens to a deferred contact (human review, and whether review finds the positives) and what review capacity is realistic. The profiles and the meaning of effective recall depend on it.
2. **Native transfer is unresolved for both arms, and the transfer pools are unspent.** Commit 5 must resolve this. It requires the PR 43 simulated-holdout caches (`research_logs/pr43/holdout_cache/`, ignored by Git) on the Windows machine. Please confirm they are present.
3. **Authentication inputs are local only.** The c3 `predictive_attempts.jsonl` and the PR 43 nested archive are needed for authoritative runs. Both exist on Windows; none are needed for this review.
4. **All Commit 5 evidence will be nested but post hoc.** Every training row has been examined, and the PR 48 test split was previously exposed. Supplementary results support selection, not independent validation. Label them that way and reserve generalization claims for PR 50 and new data.
5. **Cross-platform digest instability.** One-ulp AURC diagnostics inside lock records differ between Linux and Windows. Either keep Windows as the sole authority, or compute floats stored in lock records with deterministic summation (for example `math.fsum`) in Commit 5 code. Do not change the accepted Commit 4 code.
6. **Discrimination ceiling.** About 38% of positives are indistinguishable from bulk negatives (Linear p < 0.125). No Stage 4 refinement can lift it, so expectations for the recall-oriented profile's precision should reflect that.
7. **Meta's raw score is ranking-only.** Probability-based confidence and expected risk are invalid for Meta unless calibration is re-registered. I do not recommend re-registering it; PR 43 already rejected calibrated Meta on retention.
8. **Interpretability is preserved.** The GLASS formula gains one threshold shift and one auto-reject cut, both scalars. Linear keeps nonnegative voter slopes. The policies are two numbers per arm and profile.
9. **Scope discipline.** The design is deliberately bounded: one supplement, about 160 fits at most, one run and one transfer pool per upstream. Anything beyond it — new arbiters, learned rejectors, upstream changes — belongs to PR 50 or later.
