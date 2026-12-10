# PR 47 research log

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
