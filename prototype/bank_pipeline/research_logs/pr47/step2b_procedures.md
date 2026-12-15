# PR 47 — Commit 2, Step 2B: supported learner and router procedures

**Status.** Implemented and registered (`step2b_procedures_v1.json`, canonical SHA-256 `4cb9a60a…`, pinned in `corrected_cascade/registration.py`), revision 2 after the first independent review. Validated on bounded synthetic fixtures, plus the fit-free check of the 16 partition pools on the training rows. No corrected producer has been fitted on the training rows, and no outcome exists. Awaiting independent review and the bounded Windows validation.

## Populations

`shared.features.fitting.FittingPool(X, y, timeline=T)` is one permitted fitting context P. Its constructor authenticates every row's canonical contact day (`check_contact_days`). It then splits P under P's own reference.

| Role | Rows | Use |
|---|---|---|
| Permitted history | All of P | Contacts and labels that later contacts may use as history |
| History-only (H) | Ineligible under P: cold start or insufficient history | Never fitted, calibrated, selected on, scored or imputed. Their labels are history for every nested fit. H is a contact-day prefix of P, which the constructor checks. |
| Model-fitting (E) | Eligible under P | The only rows any learner, map, router selection or cut is fitted or evaluated on |
| Gradient / stopping (MLP) | Each MLP fit's own split (0.15, stratified, seed 42) | Split before features. The encoder's permitted context is H plus the gradient rows; the scaler is fitted on the gradient rows only. Stopping labels reach neither. |
| Outer evaluation | Training rows outside P | Scored through the authenticated path: canonical contact days checked, encoded under P's reference, refused when ineligible |
| New rows | Ids off the training timeline | The fitted serving builder with P's reference (the state an artifact persists) |

A fit on any subset S of E uses the context H ∪ S. Every row of E then stays eligible, because P's history at its first eligible day holds H rows only. This is why the existing fold machinery runs unchanged with injected engineers (`HistoryBoundEngineer`, `RouterEngineer`, `AsOfFoldLabelExcludedBins`).

## Scoring boundary

Every stage has two entry points.

| Rows | Stage 1 | Stage 2 | Stage 3 | Check |
|---|---|---|---|---|
| Training-population rows (held-out blocks) | `transform_rows`, `predict_proba_rows` | `bins_for_rows`, `route_rows` | `scores_rows` | Every row must be on the canonical timeline with its canonical `contact_day` |
| New rows | `transform_new_rows`, `predict_proba_new_rows`; after reload the artifact's `feature_state` | `bins_for_new_rows`, `route_new_rows`; after reload `artifact_route` | `scores_new_rows`; after reload `artifact_scores` | The Step 2A builder contract: reference rows keep their recorded day, ineligible rows are refused. In session, ids on the timeline must also carry their canonical day. |

Artifacts persist the serving builder only: no timeline, no history rows, no training frames. After reload, the reference rows' days are what is checked, so held-out training rows are scored through the authenticated path.

## Stage 3 producer inputs

`fit_producer(block, lock, settings)` takes the lock itself. The lock's decision fixes the design and the weighting. Its pool OOF raw stream must match `stream_identity`: the block's rows and their order, labels, tuning plan, pool reference, design, weighting and score digest. `selection_rows` accepts Stage 1 flags and Stage 2 abstentions only as binary Series indexed by exactly the block's fitting rows, with no duplicates and no missing values.

When the ECE gate opens, the pool calibration map is fitted once. The mapper equals `stage3_optimization.mapping` (tested), and the cut is that procedure's raw F2 selector. Each router fit builds one bins context plus one context per inner fold, because its provider reuses the fit's own state.

## Procedures (ordinary trainers, registered settings)

| Stage | Entry point | Trainer reused | Corrected inputs |
|---|---|---|---|
| LR | `corrected_cascade.stage1.fit_lr` | `CalibratedLRStage.fit(make_engineer=…, fixed_params=…)` | `stage1-features` 3.0.0 in every fold, inner fold and full fit. Sigmoid nested OOF calibration, F2 cut, conditional SAGA guard. Warnings are attributed to their fit. |
| MLP | `corrected_cascade.stage1.fit_mlp` | `CalibratedStage1MLP.fit(...)` | Same contract, with encoder-isolated stopping at every level: the encoder context is H plus the gradient rows, and the scaler is fitted on the gradient rows only. The learner's own stopping rows are checked. |
| GLASS router | `crossfit_glass`, `fit_glass` | `crossfit_stage2(engineer=…)`, `GlassRouterPipeline.fit` | `stage2-router-bins` 2.0.0. The as-of label-excluded inner provider, the honest OOF Pass 1 remainder and the PR 38 primary settings. |
| RF router | `crossfit_rf`, `fit_rf` | `crossfit_rf_router`, `RFRouter.fit` | Same bins and provider. `nested_t1` eligibility. |
| Stage 3 block | `corrected_cascade.stage3.make_block` | `Stage3Block.build` | `Stage3AsOfPipeline`. One block per pool for both arms. The cleaner cannot impute. |
| EBM | `ebm_interaction_lock`, `fit_producer` | R5 `fit_option`, R6 `evaluate`/`select`/`describe` | Candidates are zero and campaign against the fitting-local fixed-two reference. Fixed-two is the fallback. |
| XGBoost | `xgb_training_lock`, `fit_producer` | R5 `fit_option`, weighting `compare`/`select` | Balanced versus unit weights on identical folds. Pool ECE gate, isotonic or identity map, and raw F2 cut. |

The historical paths are unchanged when the new arguments are omitted: `make_engineer`, `fixed_params` and `engineer` default to `None`.

## Changed production files

| File | Change |
|---|---|
| `shared/stage1/crossfit.py` | Guard extended to the as-of names (`SUPERVISED_ENCODED_FEATURES`). The engineer may expose `scaler_rows_` and `stopping_rows_`. `preprocessing_record` names a corrected contract. |
| `shared/stage1/oof_calibration.py` | Fold fits check the learner's stopping rows against the excluded rows. Fold-fit warnings are recorded with their outer and inner fold. |
| `shared/stage1/stopping.py` (new) | `early_stopping_split`, the estimator's split as row positions. |
| `blackbox_pipeline/models/mlp/estimator.py` | Uses `early_stopping_split` and records `gradient_rows_` and `stopping_rows_`. Outputs are bit-identical. |
| `blackbox_pipeline/models/mlp/stage.py`, `glass_pipeline/lr/lr_stage_calibrated.py` | `make_engineer`, `fixed_params`, `feature_state_`, `transform_rows`, `predict_proba_rows` and the fit records |
| `glass_pipeline/lr/artifacts.py`, `blackbox_pipeline/models/mlp/artifacts.py` | Corrected artifacts are version 4.0, with contract 3.0.0, the persisted reference and its verification |
| `glass_pipeline/glass_router/pipeline/crossfit.py` | Optional `engineer` argument; `engineer_features` remains the default |
| `shared/features/fitting.py` (new) | Pool, engineers (training-row and new-row paths), router provider and artifact contract helpers |
| `corrected_cascade/` (new) | The procedures and the registration loader |

The Step 2A files and records are untouched. The PR 42-pinned feature modules and the Stage 3 DAG are byte-identical.

## Not claimed

Fixture fits establish executability, isolation and reload only. No predictive, calibration, routing, interaction, weighting or deployment result is claimed. Full corrected producers are Commit 3's work, and end-to-end artifact replay is Commit 4B's.
