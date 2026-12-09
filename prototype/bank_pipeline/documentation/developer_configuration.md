# Developer Configuration Surface

Documented in PR 45 Step 5C. PR 48 implements it in the cascade notebooks with developer controls, and PR 49 consolidates the configuration sources behind it. PR 46 froze two opt-in full-coverage research references. PR 47 develops selective candidates using the original four-stage cascades as references. Each new preset needs its own registration.

The authoritative values are in the PR 45 `baseline_specification` record (`feature_research.arbiter_baseline`). This page names the settings, their class and where their values come from; it does not copy values that a record already holds.

## Configuration classes

| Class | Meaning | How it changes |
|---|---|---|
| Frozen scientific reference | The PR 45 baseline: the values every later comparison is measured against | Only by a new registered version and evaluation; the baseline itself is never edited |
| Experimental research configuration | Registered research settings: Step 5A operating profiles, research comparators, coverage prescriptions | Reported with their registered role; never adopted by being selected in a notebook |
| Adjustable developer control | Settings a developer may vary to explore or report: review-cost sensitivity, coverage prescription from the registered grid, choice among documented policies | Results carry the status of the policy chosen; adjustment alone never validates anything and never uses test outcomes |
| Candidate production preset | A named policy with a documented operating range, adoption status and transfer status | Becomes deployable only when adopted under registered criteria and its own transfer is cleared |
| Deployment-validated policy | Adopted and its own transfer cleared | **None at PR 45** |

## Stage settings

| Stage | Setting | GLASS | Black-box (OPAQUE) | Class |
|---|---|---|---|---|
| 1 | Model and hyperparameters | Calibrated logistic regression | MLP | Frozen (pinned artifact and sidecars) |
| 1 | Feature contract | `stage1-features` 2.0.0 | same | Frozen |
| 1 | Calibration and output | Calibrated probability to Stage 4 | as recorded in the MLP sidecar | Frozen |
| 1 | Fold plan | Ten folds, seed 42 | same | Frozen |
| 2 | Router | Symbolic GLASS Router (PR 37 profile) | Random-forest router (PR 37 profile) | Frozen |
| 2 | Routing constraints | Stage 2 contract `pr37-stage2-primary` 1.0.0; evaluation protocol `pr38-stage2-evaluation` 1.0.0 (Pass 1 leakage and Pass 2 precision obligations) | same | Frozen |
| 2 | Route states and Stage 4 inputs | Pass 1, Pass 2, uncertain; router score and route base rate | same | Frozen |
| 2 | Binning | `stage2-binning` | same | Frozen |
| 3 | Model | EBM with three interaction pairs | XGBoost | Frozen |
| 3 | Feature contract | 13 ordered features | same | Frozen |
| 1–3 | Folds and producers | Shared five-fold Stage 2/3 plan; six producers reused unchanged in Commit 2 | same | Frozen for PR 46 |
| 4 | Arbiter | Original formula (recall 0.70, alpha 0.50) | Searched Meta-XGBoost (twelve proposals, F2 at 0.5) | Frozen reference |
| 4 | Evidence representation | Stage 1 and Stage 3 votes at learned cuts, router vote, routing gate | Six channels: Stage 1 and Stage 3 probabilities, router probability and Pass 1, Pass 2 and abstain flags | Frozen reference |
| 4 | Class decision | Native vote: positive when positive weighted votes outweigh negative ones | Raw score ≥ class cut chosen on training-side predictions from {0.10, 0.20, 1/3, 0.50} (sealed nested cuts 0.50) | Frozen reference |
| 4 | Confidence | Distance from the implied class threshold (two-cut policies); winning vote retired | Distance from the implied class threshold | Experimental |
| 4 | Call and auto-reject cuts | Two-cut profiles, locked per training partition | same | Experimental |
| 4 | Review budget | 0, 2% or 5% per class (Step 5A); coverage grid 10–100% for PR 46 and PR 50 research | same | Experimental; budgets are not permanent limits |
| 4 | Review cost | 0.25 primary; 0.10 and 0.50 sensitivity | same | Adjustable for reporting |

## Operating policies and presets

The policy definitions below come from supplement 1.1.0. Effective recall (ER) and coverage are pooled over the Step 5A outer folds at a 2% budget. Transfer status comes from the Step 5B pool on the PR 43 simulated holdout.

| Policy | Definition | GLASS: ER / coverage | GLASS: status | OPAQUE: ER / coverage | OPAQUE: status | Deployment-validated |
|---|---|---|---|---|---|---|
| Native full coverage | No review band | 0.694 / 1.000 | Adopted baseline; transfer **failed** | 0.616 / 1.000 | Adopted baseline; transfer **inconclusive** | No |
| Recall-oriented, 2% | Target R_ref − 0.02 | 0.673 / 0.998 | Registered primary, not adopted: below the native-recall floor (0.6730 vs 0.6740); transfer failed | 0.594 / 0.987 | Not adopted (0.5943 vs 0.5958); transfer inconclusive | No |
| Balanced, 2% | Target R_ref − 0.10 | 0.594 / 0.992 | Candidate preset, not adopted by design; transfer failed | 0.546 / 0.996 | Candidate preset, not adopted by design; transfer inconclusive | No |
| Precision-oriented, 2% | Target R_ref − 0.20 | 0.506 / 0.993 | Candidate preset, not adopted by design; transfer inconclusive | 0.465 / 0.998 | Candidate preset, not adopted by design; transfer inconclusive | No |

These historical preset ranges cover the 2% budget only. The PR 46 operating landscape and full-coverage selections are documented separately in the [research handoff](../research_logs/pr46/README.md#commit-6--selection-and-limitations).

## Full-population artifacts (Commit 6)

`feature_research.arbiter_freeze` fits each selected procedure once on all training rows and locks every policy above on full-population inner predictions. The artifacts are `models/pr45/<run>/{glass,blackbox}_stage4_baseline.joblib`, identified by SHA-256 in that run's `artifact_freeze` record. GLASS reuses the PR 39 GLASS Arbiter's cuts and weights, which PR 43 reproduced exactly; black-box carries its own full-population Meta-XGBoost choice. Both are loadable and executable through the production scorers. New rows must carry the full-population producers' outputs, scored at the full-population router base rate recorded in each artifact, never a training fold's rate (`arbiter_freeze.score(..., new_rows=True)`). Neither is deployment-validated, and the full-population locks inherit each policy's transfer status.

## Rules

- No configuration is described as production-ready unless it is deployment-validated. Neither PR 45 baseline nor PR 46 research reference has deployment validation.
- Changing a frozen setting creates a new configuration identity, which needs registered evaluation; it never replaces the baseline silently.
- A preset keeps its own adoption and transfer status. Clearing one policy never extends to another.
- Developer controls never use test outcomes. Training-side cuts are applied unchanged to evaluation rows.
- A coverage prescription uses the reference confidence cut or a selection procedure registered before evaluation (for example an exact two-cut policy or an independent reliability estimator). Either way it selects on fitting-local predictions only.
- Matching coverage on evaluation rows is descriptive. It never produces a lock, adoption evidence or transfer clearance.
- Stage 2 runs only under its frozen routing contract. A prescription it cannot meet is reported as unavailable; its thresholds are never moved.
- Research comparators keep their roles: the Linear Arbiter (rejected), normalized GLASS (comparable), the routing variants (not advanced), the operating profiles and the historical abstention mechanisms. They stay available for PR 46 and PR 50.
