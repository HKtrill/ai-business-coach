# PR 47 research log

## Commit 6 — Development handoff

The executable references are **GLASS** (sigmoid LR → two-pass ILP → EBM → weighted formula) and **OPAQUE** (sigmoid MLP → two-pass RF → XGBoost → Meta-XGBoost). Each row traverses all four stages. Use the frozen bundles with `corrected_stage4.inference.infer` and the matching as-of contract. The [frozen manifests](c4_20261213_173854/step4b_frozen.json) bind both bundles to the [site locks](c4_20261213_173854/step4b_locks.json). The [recovery](c4_20261213_181405/step4br_handoff.json) and [independent verification](c4_20261213_182647/step4br_verify_end.json) preserve the original reload failure and failed first verification. No unsuccessful session becomes a success.

[Step 5B](c5_20261214_164848/step5b_handoff.json) reports five outer development blocks on 32,033 common contacts (3,697 subscribers) after 917 cold starts. GLASS ranks by formula margin and OPAQUE by class-balanced Meta score. Neither is a calibrated probability. Native calls retain full coverage for both arms because economic review did not improve its slot. OPAQUE B remains a separate simplification candidate. The historical review safeguards impose no ceiling on selective abstention.

| Native system | AP | ROC-AUC | Precision | Effective recall | F2 | FP + 2 FN per row |
|---|---:|---:|---:|---:|---:|---:|
| GLASS | .3981 | .7857 | .2405 | .7290 | .5184 | .3283 |
| OPAQUE | .4166 | .7848 | .4124 | .6137 | .5591 | .1901 |

**GLASS.** Relative to the Stage 3 native calls, the formula recovers 417 subscribers and three nonsubscribers but adds 5,079 false positives. Its fitting-selected upstream control in every fold was raw EBM. Against that control, AP benefit was −.01763 (worse) and matched loss benefit −.00062 (inconclusive). Against PR 45 the AP comparison was inconclusive and matched loss was worse by .01096. The two-pass router and LR add expensive evidence. The full GLASS cross-fit and router nodes recorded 13,240.641 and 2,652.162 seconds respectively. These are nonadditive node times.

**OPAQUE.** Meta corrects 132 negative and seven positive errors from Stage 3 but loses 61 negatives and 17 positives. Raw XGBoost was the upstream control throughout. AP benefit was −.01020 (inconclusive) and matched loss benefit +.00234 (comparable). Against PR 45 both endpoints were noninferior. Full RF cross-fit and router nodes recorded 859.929 and 206.204 seconds, also nonadditive. The final H3 screen stayed negative. Neither arm established a general Stage 4 advantage. These are the registered family verdicts. Fitting-local recall matching leaves small achieved recall gaps on outer rows.

### Selective mode and PR 48

The [locks](c5_20261214_164848/step5b_locks.json) and [operating tables](c5_20261214_164848/step5b_evaluation.json) separate the fixed-call, classification-only and joint procedures from descriptive outer matching. The 10–100% requested grid respects whole ties. Below 50% is diagnostic. For independent cuts use `selective5b.selective.apply_class` with the corresponding ordering and positive then negative threshold. Grid coordinates request retention within **issued** classes. Never treat an outer surface as a deployment lock.

* **GLASS** has a strong error signal. Stage 4 errs on 87.65% of 3,442 Stage 1/3 disagreements versus 22.72% on agreements. At the 80% shared reliability request, it retains 81.04%, defers 5,524 false and 549 true positives and achieves .4180 precision and .5805 effective recall. At the reported deciles through 60% it issues no positives. Both types of call appear from the 70% request (71.1% achieved) through full coverage.
* **OPAQUE** shows weak disagreement concentration (16.15% on 3,201 disagreements versus 14.37% on agreements). Shared reliability yields no positive calls through the 80% decile, so precision is undefined and automatic effective recall is zero. At 90% requested it retains 89.6% and issues both classes. Independent reliability requests of 80% positive and 90% negative achieve 86.86% coverage, .4538 precision and .5339 effective recall. This example illustrates the operating constraint without selecting a new policy.

PR 48 is justified. Test whether disagreement and feature-space information can identify recoverable GLASS errors, and whether asymmetric thresholds can preserve subscriber access under OPAQUE's weak error ordering. Require fitting-local locks, both class retentions, achieved coverage and recall over **all** eligible subscribers. A correct stage somewhere on about 87% of rows in either arm is an oracle ceiling for hard selection. It provides no implementable rule for identifying that stage.

**Phase 3.** Keep all eight [Step 5A controls](c5_20261214_130252/step5a_handoff.json) with their [ordered schemas](step5a_execution_v1.json), fold locks, score archives and journal. By descriptive full-coverage F2 the strongest standalone is engineered XGBoost (.5594), or engineered EBM (.5556) within the interpretable pair. These are own-cut comparisons. Do not assign a matched loss verdict to them. Step 5A spent 208 fits including maps. Commit 6 reuses those scores.

**Limits.** PR 45 and PR 46 reuse development rows and differ in protocol. PR 39 results remain historical only. OPAQUE configuration selection is conditional on earlier development. No individual change has a causal attribution. Historical GLASS formula transfer and B pool sensitivity failed. Frozen B and native Meta transfer remain inconclusive. Prior pools are spent. New transfer evidence and independent chronological evaluation are needed before making transfer or generalization claims. The final population remains closed.

### Validation boundary

The Windows receipt must cover the original Step 3B and Step 4 archives, frozen bundle hashes before loading, raw fixture replay, the verified Step 5A handoff and population archive, paired row and fold identities, all Step 5B locks applied to the existing scores, route and action counts, and all seven figures. The source notebook stays output-free. Archive the two clean-kernel extracts, inventory, test summaries and logs outside Git. Retain prior executed notebooks under their existing pins. A missing local dependency blocks the corresponding gate.

Count unique pytest IDs and overlaps in `tests.json`. The notebook contracts also run in default. Five PR 42 real-data cases require experimental refits. The wrapper identifies those unexecuted IDs separately and verifies the historical temporal and Stage 3 seals. Synthetic regression fits are separate from scientific replay. The seven historical SAGA convergence warnings belong to the PR 42 LR test. The [post-execution Loky issue](../pr41/pr41_loky_resource_tracker.md) is separate. Inspect any fresh warnings and errors in their own gate logs.

---

## Historical notes at the time of registration

## Commit 2, Step 2A — The executable as-of feature contract

**Status.** Implemented and registered. Awaiting independent review and the authoritative Windows diagnostic. No accepted run yet.

Every target-derived feature of the corrected cascades is now computed *as of* its contact: from the labels of earlier contacts of the permitted fitting context only. Fitting on a partition does not make its rows temporally valid. A fitting row is encoded by the same rule as a held-out or new row.

### What this step adds

| Path | Role |
|---|---|
| `shared/features/asof.py` | The construction (`CONSTRUCTION`, SHA-256 `edcded2b…`): the contact-day index, the immutable dated reference, states, eligibility, fallbacks and the as-of encoders. It is production code and never imports `feature_research`. |
| `shared/features/schemas.py` | The versioned Stage 1, Stage 2 source and router-bin, and Stage 3 schemas, with the builders used for both training and serving. |
| `research_logs/pr47/asof_feature_contract_v1.json` | The prospective registration (canonical SHA-256 `c322ffd5…`, pinned in `feature_research/pr47_asof_features.py`). |
| `feature_research/pr47_asof_features.py` | The fit-free diagnostic on the training rows (`--check`, `--run`, `--verify`, `--summary`). |
| `tests/features/test_asof_contract.py`, `tests/feature_research/test_pr47_asof_features.py`, `tests/realdata/test_pr47_asof_features.py`, `tests/support/asof_timeline.py` | Focused tests and a dated fixture. |

The historical modules are byte-identical: `shared/stage1|2|3/feature_engineering.py`, `shared/stage2/binning.py`, `shared/stage3/data.py`, `shared/stage3/block_cache.py` and the research DAG. They keep replaying the PR 39–46 artifacts. The PR 42 pin test still checks their recorded LF SHA-256. One existing test changes: `test_pr42_feature_inventory.py` lists the new consumers as reviewed additions, as PR 44 did.

### The contract

| Element | Rule |
|---|---|
| Key | `contact_day`: the PR 42 contact day. It is numbered once on the 32,950 training rows in source order (`contact_day_index`, verified equal to `encoding_audit.build_time_index`) and is never a model feature. |
| Outcome availability | Lag 0 is assumed: an outcome is known from the next contact day. This is an optimistic bound, because outcome times are not recorded. |
| History of a row | Rows of the same permitted context contacted on an earlier day. Never its own label, a same-day label, a later label, an evaluation label or an excluded-partition label. |
| Eligibility | `contact_day - lag ≥ 3`, and a state of at least 500 rows and 10 positives. It is recomputed per (row, context). |
| Ineligible rows | No value, no fallback, no score and no automatic action. They are history only, and they are counted in every availability table. |
| Euribor bin rate | Exact `qcut(20)` edges. A value outside the edges or in an empty bin takes the median observed bin rate. |
| Weekday × month rate | `(n·mean + 100g)/(n + 100)`. An unseen cell takes the state's global rate `g`. Stage 1 and Stages 2–3 share one function. |
| Density (NSD) | The production Gaussian kernel over every history row (grown, never subsampled), with the scaler fitted on the history. A kernel mass below 1e-4 takes `g`. |
| Curvature (ECI) | The mean of three \|second differences\| of bin rates. A value outside a variable's edges or in an empty bin contributes 0.0. |
| Reference state | Row ids, contact days, three macro variables, weekday, month and labels. It is read-only, has a digest, is sorted by (day, row id) and is refitted on demand after reload. Transforms take no labels. |
| New rows | Supply `contact_day` on the training timeline. A day after the timeline uses every context row. |

### Input contract

These checks enforce the registered rules; none changes a definition, fallback or threshold. The registration (`c322ffd5…`) and the construction digest (`edcded2b…`) are unchanged.

- **Contact-day authority.** A reference refuses any of its own rows queried with a contact day other than the recorded one, so a row can never be moved after its own outcome. It cannot know the day of a row it does not hold. Whoever supplies held-out or new rows takes `contact_day` from the canonical training timeline (`contact_day_index` of the 32,950 rows; timeline identity recorded by the diagnostic) and can authenticate it with `check_contact_days`. Commit 3 and Step 2B must do so for every held-out block.
- **Encoding provenance.** An `AsOfEncoding` is bound to the digest of the reference that produced it and to its rows' as-of inputs (`contact_day` and the five history columns). `subset` keeps the binding. `frame_from` refuses an encoding from another context, for other rows or another order, or for inputs that changed after encoding.
- **Non-finite values.** Every raw column a builder reads and every assembled Stage 1–3 frame must be finite. A non-finite value is refused before `FeatureCleaner` or the router bins can see it.

### Schemas

| Schema | Columns | Identity |
|---|---|---|
| `stage1-features` 3.0.0 | `cellular_downturn`, `subscribe_rate_by_euribor_bin_past`, `subscribe_rate_by_dow_month_past` | `1d48dea8b294ff74` (the PR 42 candidate names) |
| `stage2-sources` 2.0.0 | `campaign`, `neighborhood_subscription_density_past`, `cons.conf.idx`, `economic_curvature_intensity_past`, `joint_economic_decay`, `dow_month_encoded_past`, `behavioral_favorability`, `cpi_high_cellular` | `fb973364a61feee3` |
| `stage2-router-bins` 2.0.0 | The historical 29 bins, in order, with the locked thresholds | bins `7b0d4f50…`, binning `9cdd79af…` (unchanged) |
| `stage3-features` 2.0.0 | `jed_alone` order: `joint_economic_decay` replaces `decay_x_density`; ECI and weekday × month are as-of | `00980dcea8dec36d` |

Every label-derived column carries a distinct `_past` name. The historical contracts do not recognise the corrected names, and the corrected contracts do not recognise the historical ones. Router bins keep their historical names, so a router artifact must record `stage2-router-bins` 2.0.0.

### Decisions for review

1. **Exact quantile edges.** These replace pandas' interval labels, whose first interval starts below the lowest history value. The Stage 2 copy's held-out discrepancy (8 rows) came from those labels. Stage 1 now follows the same convention. The diagnostic records the comparison with the PR 42 Stage 1 states, values and fallback flags separately.
2. **Density low-support fallback.** Some rows come from a new macro regime far from a short history. For them the production `1e-10` regularizer drives NSD towards 0, which says nothing about the local rate. Below a kernel mass of 1e-4, the regularizer would distort the average by more than one part per million. Such rows take the state's global rate, as an unseen cell does. Each row is flagged and its mass recorded. The alternative is to keep the regularized value.
3. **Per-key density evaluation.** PR 46 traced two EBM bin crossings to batch-dependent last bits of `decay_x_density`. Step 2A reproduced the vectorized kernel's batch dependence before registration. NSD remains active in both routers' sources, so it is evaluated one (state, macro key) at a time with a fixed `(1 × n)` operation. No fixed-precision contract is registered.
4. **Degenerate cuts.** Under pandas 3.0.6, `qcut` on a single distinct value returns one edge instead of raising. Such a variable now takes the equal-width cut, as the research docstring intends, so its rate is `g` and its curvature 0. It can occur in the first periods, where `nr.employed` and `emp.var.rate` are constant; the diagnostic counts the affected rows.
5. **Scaler layout.** The state scaler is fitted on the column-major history, as the production DataFrame fit is, so its last bits match the production engineers.

### Integration boundary and Step 2B dependencies

The builders share one protocol:

- `fit(X, y)` holds the permitted context.
- `encode(X)` returns values and availability for every row.
- `transform(X)` returns the stage frame and raises `IneligibleRowsError` on any ineligible row.
- `use_reference` shares a fitted context by digest.

The ordinary serving path (`Stage3ServingModel`) scores eligible rows through `transform` and survives pickling. The ordinary per-fold hooks fit and transform the same rows: `shared.stage1.crossfit` `make_engineer`, `Stage3Block` `pipeline_factory` and the router `engineer` callables. A context's earliest rows are always ineligible, so these hooks refuse the builders rather than letting `FeatureCleaner` impute them (tested).

Step 2B must do three things:

1. Separate each fit's permitted history from its eligible fitting rows, in the LR and MLP trainers (including encoder-isolated early stopping), both routers, and the EBM and XGBoost blocks.
2. Extend the Stage 1 cross-fit guard to the `_past` names.
3. Record these schemas in every new artifact.

### Numerical reproducibility: where each check is shown

| Check | Training rows (diagnostic) | Fixture (tests) | Deferred |
|---|---|---|---|
| As-of values, Stage 1, Stage 2 sources and bins, Stage 3 frames across full, subset, singleton and reordered batches | required exact | required exact | — |
| EBM bin identities, term contributions, same-input additive trace (1e-9), raw and calibrated scores, cut actions, XGBoost scores | — | required exact | Commit 4B replay on the corrected producers |
| Vectorized production kernel across batches | recorded | — | — |
| States against the production engineers on exactly their rows | 12 sampled states | every eligible day | — |

### Commands

From `prototype/bank_pipeline` with the repository `.venv`:

```
python -m feature_research.pr47_asof_features --check
python -m pytest tests/features/test_asof_contract.py tests/feature_research/test_pr47_asof_features.py tests/feature_research/test_pr42_feature_inventory.py tests/feature_research/test_pr42_contract_recommendations.py -q -p no:cacheprovider
python -m pytest tests/realdata/test_pr47_asof_features.py -m realdata -q -p no:cacheprovider
python -m feature_research.pr47_asof_features --run
python -m feature_research.pr47_asof_features --verify c2_YYYYMMDD_HHMMSS
```

`--run` writes `c2_*/asof_features.json` and `asof_runtime.json`, each with a `.sha256` sidecar. The per-row status codes go in the Git-ignored `asof_availability.npz`; their digests are in the record. The run fits no estimator. A failed registered requirement stops it before anything is written.

### Limitations and outstanding registrations

- **Scope of claims.** These results cover feature construction only. They make no claim of predictive improvement, adoption, deployment validity or forward-in-time performance. Random outer folds remain random; chronological claims belong to PR 53.
- **Per-partition eligibility.** Some 3-block contexts fall below the 10-positive floor on their first eligible days. The diagnostic records these rows per context. They are an input to the Commit 1 population registration.
- **Outstanding registrations.** These must precede Step 2B and Commit 3 numerical work:
  - the comparison populations and common-row rules;
  - the primary contrasts, margins and family;
  - the trainable-node inventory and fit ledger, with Windows time limits;
  - the partition design actually executed.
- **Consolidation.** Retiring the historical feature copies is PR 50's consolidation work, with compatibility aliases for historical replay.
