# Five-Notebook Research Map

PR 41, Commit 3 (Step 3A). This map assigns the existing notebook content and modules to the
five planned Phase 2 notebooks. It is documentation only: no cell, notebook, or module has moved.
The Phase 1 reproduction reference is the tag `phase1-baseline-2026-11-17`.

Paths are relative to `prototype/bank_pipeline/`. Cell references use the notebooks' own
`# CELL <id>:` headers: **G** = `glass_pipeline/glass_cascade.ipynb`, **B** =
`blackbox_pipeline/blackbox_cascade.ipynb`, **E** = `feature_research/exploratory_feature_research.ipynb`,
**F** = `feature_research/feature_research.ipynb` (added in PR 42). An asterisk marks a legacy cell (section 1).
Section 6 says where each notebook's executed copies are and how the published archives are built.

---

## 1. Current notebooks

| Notebook | Phase 1 role | Bound by |
|---|---|---|
| G | GLASS cascade, Stages 1–4, and the cascade trace | Phase 1 execution contract (section 4); notebook tests |
| B | Black-box cascade, Stages 1–4, and the 2×2 arbiter crossover | Phase 1 execution contract (section 4); notebook tests |
| E | Feature research, research stage trainers, and the research GLASS Arbiter | Notebook tests only (`tests/notebooks/`: G5, G7) |
| F | PR 42 Feature Research Notebook (section 2.1): training-side feature research, one write-once record per step | Notebook tests (G5, G7) and the PR 42 record tests (`tests/feature_research/`) |

**Legacy cells.** G 9–14 and 15–16 (not 14B) and B 19–28B start with `%%legacy_stage2` and run only when
`RUN_LEGACY_STAGE2 = True` (`shared/notebook_switches.py`, off by default). In the accepted path,
Stage 2 is read from the pinned PR 38 routers (G 8B, B 18). B 26–28B (the concluded PR 35
objective-specialization experiment) are also gated by `SPEC_RUN_PROBE`, `SPEC_RUN_TUNING`, and
`SPEC_EVALUATE_TEST`, all `False`.

---

## 2. Planned notebooks

### 2.1 Feature Research (PR 42)

**Responsibilities:** feature exploration, engineering, binning, leakage analysis, temporal
validity, and feature-selection evidence.

| Source | Cells | Content |
|---|---|---|
| E | 1–6 | Setup, database, sanity checks, the cascades' split, feature typing |
| E | 7–10 | Separation metrics, rankings, plots, interaction discovery |
| E | 11, 12A–12G, 13 | Feature builds (crisis, integral, derivative, temporal, prior-contact, overlap), stage feature sets, pre-training validation |
| E | 15A–15B | Lift-driven binning strategy and multi-bin encoding |
| G | 5, 7, 9\*, 10\* | Stage 1 features, correlation pruning, RF lift analysis, GLASS Router features |
| B | 7, 16–17 | Stage 1 data, Stage 2 binary features |

- **Research modules:** `feature_research/{separation,metrics,interactions,visualization,validation}.py`,
  `feature_research/model_training/rf/{binning,lift_analysis}.py`.
- **Research location, production use:** `feature_research/feature_engineering/` (with
  `feature_research/config.py`) is imported by the production Stage 3 pipeline,
  `shared/stage3/feature_engineering.py`, for both arms. Treat it as production code (section 3).
- **Production references (read-only):** `shared/stage1/feature_engineering.py`,
  `shared/stage2/{feature_engineering,binning}.py`, `shared/stage3/feature_engineering.py`,
  `glass_pipeline/lr/correlation_analysis.py`, `glass_pipeline/glass_router/rf/lift_analysis.py`.
- **Evidence:** the Stage 2 binning record `research_logs/pr39/c3_20261114_231604/` (`stage2_binning`); the
  PR 42 records in `research_logs/pr42/`, consolidated in `feature_contract_recommendations.md` (Step 6A).
- **Boundaries:** produces feature evidence and contract recommendations. It does not edit
  production feature code in place, including `feature_research/feature_engineering/`: a revised
  contract is a new version, adopted through Training Research and the PR 45 regeneration. It
  never binds a test row (G7).

### 2.2 Training Research (PRs 43–46)

**Responsibilities:** stage-wise training objectives, architecture-specific optimization,
calibration, tuning, and model selection.

| Source | Cells | Content |
|---|---|---|
| E | 14A–14B, 15C–15D, 16A–16B | Research LR, RF, and EBM training and diagnostics |
| E | 17A–17C, 18 | Research GLASS Arbiter (cross-fit, threshold rules, sample trace), run validation |
| G | 6, 8, 11\*–14\*, 15\*–16\* | Baseline LR, LR tuning and calibration; the legacy Stage 2 path (RF baseline and Optuna, GLASS Router fit, cross-fit, report, save), superseded by G 8B |
| B | 8–9, 19\*–22\*, 24\*–25\* | MLP tuning; the legacy Stage 2 path (configuration, single-RF ablation, cross-fit, training-OOF diagnostics, save, Stage 3 hand-off), superseded by B 18 |
| B | 26\*–28B\* | PR 35 objective specialization (concluded; gated) |

- **Research modules:** `feature_research/model_training/{lr,rf,ebm,glass_arbiter,shared}/`.
- **Production tuning and calibration (reuse by import):** `shared/stage1/oof_calibration.py`,
  `shared/thresholds.py`, `shared/stage3/{runner,tuning,calibration,thresholding}.py`,
  `glass_pipeline/lr/{tuning,calibration,penalty}.py`, `glass_pipeline/ebm/tuning.py`,
  `blackbox_pipeline/models/mlp/{tuning,calibration,thresholds}.py`,
  `blackbox_pipeline/models/rf_router/tuning/`, `glass_pipeline/glass_arbiter/{tuning,weighting}.py`,
  `shared/stage4/protocol.py` (`tune_min_confidence`), `blackbox_pipeline/models/meta_xgb/{config,estimator}.py`.
- **Step 2A entry:** `feature_research/training_research.ipynb` imports
  `feature_research.training_inputs` for both pinned OOF tables. The production
  Stage 4 loaders and `build_feature_frames` construct both split sides.
- **Step 2C nesting:** `feature_research.stage4_nested` refits both Stage 4 references inside the
  registered outer and inner folds on those tables. Upstream inputs stay fixed; PR 44 evaluates shortlisted upstream selections with outer folds.
- **Accepted PR 43 workflow:** Cells 1–5 establish the training boundary, frozen inputs and policy.
  Cell 6 fits nested Stage 4 references. Cells 7–11 report voter diagnostics, Linear and comparator
  dispositions, frozen-policy stability and the training-only simulated holdout. Cell 11 reads the
  expansion decision and recovered GLASS record. The [PR 43 research log and handoff](../research_logs/pr43/README.md)
  identifies the accepted runs, archive dependencies and PR 44–45 decision requirements.
- **PR 45 Stage 4:** Cells 26–27 read the sealed full-coverage predictions and the registered operating
  policies. Cell 28 reads the Commit 4 extension (`feature_research.arbiter_landscape`) and draws its
  figures through `feature_research.operating_figures`. Cell 29 reads Step 5A. Cells 30–33 read Commit 2's
  upstream adoption, Step 5B's selection, crossover and transfer, Step 5C's baseline and comparison
  registration, and the Commit 6 full-population fit and artifact freeze (`feature_research.arbiter_freeze`).
  Each PR 45 cell reads the accepted run named by its `PR45_*` variable and fits nothing.
- **Boundaries:** training rows only. Selection rules are registered before any test evaluation.
  It produces candidate configurations; regeneration happens in PR 45, not here. G 8 and B 8–9
  also stay in the cascades: they are the accepted training path, and Training Research studies
  alternatives to them.

For PR 47 run the [Training Research](../feature_research/training_research.ipynb) evidence sections through
`python -m pr47_validation.notebooks <external-directory>` from the bank pipeline after scientific authentication.
The two clean kernels replay PR 46 cells 34–38 and PR 47 cells 39–41. Cell 39 shows native results and matched
comparisons, 40 shows routing and stage transitions, and 41 shows shared and independent operating landscapes.
The [handoff](../research_logs/pr47/README.md) identifies dependencies, controls and limitations.
These extracts leave earlier training cells and all historical execution pins untouched.

The output-free PR 46 sections read the authenticated checkpoint. The [research handoff](../research_logs/pr46/README.md#commit-6--selection-and-limitations) identifies the accepted figure PDF and its provenance.

| Training Research cell | Evidence displayed |
|---|---|
| 34 | Checkpoint identity, cross-step agreement and the per-arm selection matrix |
| 35 | Stage value against upstream controls and the predictive arbitration routes |
| 36 | Reliability estimation and the risk–coverage operating landscape |
| 37 | Review policies, class composition of referrals and whole-system loss |
| 38 | Frozen cuts, transfer dispositions and numerical stability with scale-specific units |

### 2.3 GLASS Cascade (PR 48)

**Responsibilities:** the final interpretable cascade architecture, stage responsibilities,
inference behavior, diagnostics, and presentation.

| Source | Cells | Content |
|---|---|---|
| G | 0–4 | Environment and commit provenance, imports, database, validation, split |
| G | 5, 8 | Stage 1 calibrated LR |
| G | 8B | Stage 2 source: accepted PR 38 GLASS Router by pinned path and SHA-256 |
| G | 14B | GLASS Router selector regression checks (a test inside the notebook) |
| G | 17–18 | Stage 3 feature block and EBM |
| G | 19–20 | Stage 4 GLASS Arbiter and cascade trace |

- **Modules:** `glass_pipeline/{lr,glass_router,ebm,glass_arbiter}/`, `shared/stage1/`–`shared/stage4/`,
  `shared/{stage_io,validation,pinned_artifacts,notebook_switches}.py`, `data/`.
- **Boundaries:** presents the final architecture. Research and comparison cells move to
  Training Research and Comparative Analysis in PR 48, subject to section 4.

### 2.4 Black-Box Cascade (PR 48)

**Responsibilities:** the final black-box cascade architecture, stage responsibilities,
inference behavior, diagnostics, and presentation.

| Source | Cells | Content |
|---|---|---|
| B | 1–6 | Paths and environment, database, raw data, GLASS imports, module checks, split |
| B | 7–14A | Stage 1 MLP: data, parameters, fit, package, evaluate, plots, threshold, hand-off |
| B | 15–18 | Stage 2 constants, features, the pinned routers |
| B | 29–32 | Stage 3 XGBoost and the Stage 4 hand-off (OOF vs refit) |
| B | 35–36 | Stage 4 Meta-XGB inputs and Meta-XGB |

- **Modules:** `blackbox_pipeline/models/{mlp,rf_router,xgb,meta_xgb}/`, `shared/`, `data/`.
- **Boundaries:** as 2.3.

### 2.5 Comparative Analysis (PR 50–53)

**Responsibilities:** cascade comparisons, standalone baselines, matched operating conditions,
robustness analysis, statistical evaluation, and paper figures.

| Source | Cells | Content |
|---|---|---|
| B | 23\* | Stage 2 comparison, all arms, same metric code |
| B | 33–34 | Stage 3 EBM vs XGBoost and statistical comparison |
| B | 37–38 | Stage 4 2×2 arbiter crossover and results |

- **Comparison utilities:** `blackbox_pipeline/models/meta_xgb/comparison.py`,
  `blackbox_pipeline/models/rf_router/evaluation/{router_metrics,paired}.py`,
  `shared/stage3/comparison.py`, `shared/metrics.py`.
- **Accepted evaluation code (reuse read-only):** `stage4_regeneration/crossover.py` (the registered
  2×2 and its three-population abstention accounting), `shared/stage2/diagnostics/`,
  `stage2_crossfit/{complementarity,reporting}.py`.
- **Artifact access:** `shared/pinned_artifacts.py`, `tests/support/artifact_audit.py` (arbiter
  roots under `$BANK_ARTIFACT_MANIFEST`).
- **Records:** `research_logs/pr39/c5_20261116_153459/crossover_baseline.json`,
  `research_logs/pr38/c3_20261112_153333/report_v1/`.
- **Boundaries:** loads frozen artifacts by manifest and fits nothing. It reuses the accepted
  accounting instead of re-implementing it, and it does not modify the protected packages.

### 2.6 Shared protocol and dependencies

Every notebook, current and planned, draws the same split: `build_database()` →
`BankPreprocessor(drop_leaky=True)` → `GlobalSplitManager(test_size=0.20, random_state=42)
.create_split(..., target_col="y")`. Fold plans: 10 folds for Stage 1; 5 folds for Stages 2–3
and Meta-XGB's Stage 4 cross-fit; seed 42 (`tests/parity/test_notebook_protocol_parity.py`).

Feature Research → Training Research (feature contract versions) → GLASS and Black-Box Cascades
(registered configurations, regenerated in PR 45) → Comparative Analysis (frozen manifests from
the PR 48 freeze).

---

## 3. Utilities

| Class | Area | Modules | Notes |
|---|---|---|---|
| **Shared** | Metrics | `shared/metrics.py` (`calculate_ece`, `compute_metrics`, `binary_metrics`, `metrics_table`) | One metric code for both arms (PR 33) |
| | Thresholds | `shared/thresholds.py` (`sweep_f_beta`, `optimize_threshold_cv`) | In-stage F-beta sweep for both arms |
| | Validation ledger | `shared/validation.py` (`ValidationReport`) | |
| | Stage I/O, fingerprints | `shared/stage_io.py` (`label_fingerprint`, `split_fingerprint`) | Baseline-pinned: import only |
| | Split and data | `data/global_splits/split_manager.py`, `data/bank_database.py`, `data/preprocessing/bank_preprocessing.py` | |
| | Artifact pins and versions | `shared/pinned_artifacts.py` (`pinned_path`, `load_pinned_stage2`), `shared/artifact_versions.py` (`save_versioned`, `alias_target`) | |
| | Notebook switches | `shared/notebook_switches.py` (`register_switch`) | |
| **Research-specific** | Feature analysis | `feature_research/{separation,metrics,interactions,validation}.py` | |
| | Research trainers | `feature_research/model_training/` | Includes a separate research `tune_min_confidence` |
| | Reporting | `feature_research/visualization.py`, `feature_research/model_training/shared/report.py`, `feature_research/model_training/*/diagnostics.py` | |
| **Production** | Stage contracts | `shared/stage1/`–`shared/stage4/` (including `shared/stage2/{contract,evaluation_protocol,obligations,arm_profile}.py`) | Frozen and fingerprinted; reuse, don't edit |
| | Stage 3 feature DAG | `feature_research/feature_engineering/` (`crisis`, `integrals`, `derivatives`, `temporal`, `prior`, `overlap`, `_checks`), `feature_research/config.py` | Imported by `shared/stage3/feature_engineering.py` for both arms; part of the Stage 3 block-cache implementation identity; its classes are pickled by path in every Stage 3 artifact (`refit["feature_pipeline"]`) |
| | GLASS stages | `glass_pipeline/{lr,glass_router,ebm,glass_arbiter}/` | |
| | Black-box stages | `blackbox_pipeline/models/{mlp,rf_router,xgb,meta_xgb}/` | |
| | Per-stage loaders | `glass_pipeline/lr/artifacts.py`, `blackbox_pipeline/models/mlp/artifacts.py`, `blackbox_pipeline/models/rf_router/artifacts.py`, `shared/stage3/artifact.py`, `glass_pipeline/glass_arbiter/loader.py`, `blackbox_pipeline/models/meta_xgb/{artifact,inputs}.py` | Split-fingerprint checks are stage-specific |
| | Plotting | `glass_pipeline/lr/evaluation.py`, `glass_pipeline/glass_router/rf/{evaluation,lift_analysis}.py`, `glass_pipeline/glass_arbiter/tracer.py`, `blackbox_pipeline/models/rf_router/reporting.py` | |
| **Provenance-sensitive** | Execution and records | `upstream_regeneration/`, `stage4_regeneration/`, `phase1_reproduction/`, `stage2_crossfit/`, `stage2_binning/`, `stage1_calibration/`, `research_logs/` | Protected |
| | Baseline-pinned code | `shared/stage2/diagnostics/`, `shared/stage_io.py`, `tests/support/{router_artifacts,artifact_audit}.py`, `research_logs/baselines/stage2_baseline.py` | Hash-checked at fixed paths |
| | Archive access | `tests/support/archived_artifacts.py` | Imported by protected code |
| | Compatibility aliases | `glass_pipeline/meta_ebm/`, `blackbox_pipeline/models/rf_router/threshhold/`, `blackbox_pipeline/models/mlp/stage1_mlp.py`, `blackbox_pipeline/models/mlp/evaluation/metrics.py` | Keep: historical imports and pickles |

---

## 4. Phase 1 notebook contracts

Future restructuring must respect these until Phase 1 is reproduced only from the tag. Once G or
B changes in a way that breaks them, Phase 1 re-execution uses `phase1-baseline-2026-11-17`.

| Contract | Enforced by | What must hold |
|---|---|---|
| Notebook paths | `upstream_regeneration/vehicle.py` (`NOTEBOOKS`), `stage4_regeneration/stage4_copy.py`, `upstream_regeneration/records.py` (`CODE_FILES`) | G and B stay at their current paths |
| Entry points | `python -m upstream_regeneration execute`, `python -m stage4_regeneration execute`, `python -m phase1_reproduction execute` (`--notebook glass\|blackbox`) | Unchanged module names |
| Cell headers | `vehicle._HEADER` and `tests/notebooks/test_notebook_contracts.py` (G5) | Every code cell carries exactly one unique `# CELL <id>:` header; no copied cells; no name read before the cell that binds it |
| Stage 4 cut | `vehicle.truncated_copy` | G 19–20 and B 35–38 are the last code cells, in order; no earlier cell calls a Stage 4 entry point (`vehicle.STAGE4_CALLS`) |
| Split cells | `stage4_copy.NOTEBOOKS` | The code cells before the first Stage 1 cell are exactly G 0, 1, 2, 2B, 3, 4 (first Stage 1: G 5) and B 1–6 (first Stage 1: B 7); G 4 and B 6 bind `GLOBAL_SPLIT`. The Stage 4 cells (G 19; B 35–37) call exactly the registered arbiter fits; G 20 and B 38 fit none |
| Bound variables | `stage4_copy.NOTEBOOKS["bind"]` | G: `lr_calibrated_path`, `glass_path`, `ebm_path`. B: `MLP_S1_PATH`, `GLASS_S1_PATH`, `RF_ROUTER_PATH`, `GLASS_BUNDLE_PATH`, `XGB_STAGE3_PATH`, `_ebm_path` |
| Cross-notebook reads | `$BANK_UPSTREAM_PINS`, `shared/pinned_artifacts.py`, `upstream_regeneration/runner.py` (`CONSUMERS`) | G 8B and B 14A, 18, 33, and 35 read artifacts by pinned path and SHA-256 |
| Tracked writes | `phase1_reproduction/runner.py` (`TRACKED_WRITES`) | G 20 writes `research_logs/figures/venn_cascade_trace.png`; B 14A writes the three `models/mlp/stage1_mlp_*.csv` aliases |
| Switches | `shared/notebook_switches.py`; G6 in `tests/notebooks/test_notebook_contracts.py` | `RUN_LEGACY_STAGE2` and the three `SPEC_*` flags stay `False`; gated steps stay under their flags |
| Code identity | `upstream_regeneration/records.py` (`code_identity`) | Any notebook edit changes the recorded identity; accepted `check` commands are unaffected |

New Phase 2 notebooks are new files. They do not inherit these contracts unless a later PR
registers them.

---

## 5. Deferred utility work

| Item | Location | Why deferred | Revisit |
|---|---|---|---|
| Feature-engineering copies | `shared/stage2/feature_engineering.py` keeps self-contained copies of `feature_research/feature_engineering/{crisis,integrals,derivatives,temporal,prior,overlap}.py`, which Stage 3 imports directly. The two agree in sample but differ on held-out rows at rounded bin edges, and in how they treat non-finite values | Decided in PR 42 Step 6A (`research_logs/pr42/feature_contract_recommendations.md`, section 6): one production-owned implementation under `shared/`, imported by Stages 2 and 3, with `feature_research.feature_engineering` kept as compatibility aliases for the class paths pickled in Stage 3 artifacts. Any move changes accepted feature values or recorded identities | PR 45, with the first adopted Stage 2 or Stage 3 contract revision; if none is adopted, keep both |
| Research threshold and abstention helpers | `feature_research/model_training/glass_arbiter/{thresholds,arbiter}.py` vs `glass_pipeline/glass_arbiter/meta_stage.py` and `shared/stage4/protocol.py` | `find_recall_threshold` is an identical copy. The research `tune_min_confidence` applies the same F2-under-coverage rule over a fixed grid, while production searches every distinct confidence value. Stage 4 policy research may change both | PR 43 |
| Training helper overlap | `feature_research/model_training/rf/trainer.py` vs `glass_pipeline/glass_router/rf/rf_training.py` (`_build_pipe`, `_normalize_params`) | Small private helpers; research trainers are the Training Research starting point | PR 43 |
| Comparison-ready artifact loading | Per-stage loaders, `shared/pinned_artifacts.py`, `tests/support/artifact_audit.py` | Needs the PR 45 manifests; build on `pinned_path` and the existing loaders | PR 48 |
| Shared plotting | Production and research plotting modules (section 3) | Presentation needs are not yet defined | PR 48 |

---

## 6. Executed notebooks and published archives

PR 42, Step 6B. A notebook exists in three forms:

- **Tracked source notebook.** The file in Git (section 1, plus the two legacy notebooks in
  `prototype/churn_pipeline/notebooks/`). It holds the code and Markdown that tests and tooling read.
- **Executed copy.** One file per accepted run, written outside the repository and never edited
  afterwards. Its run's record identifies it.
- **Published archive.** A GitHub release asset built from executed copies.

**Executed copies and how each is accepted** (the listing is `notebook_packaging/accepted_executions.json`):

| Notebook | Accepted executed copy | Where it is | Accepted by |
|---|---|---|---|
| G, B | `c6_20261116_194111_{glass,blackbox}_executed.ipynb`, the PR 39 Phase 1 reproduction (each notebook run top to bottom in a fresh kernel; written by `phase1_reproduction` through the `upstream_regeneration.vehicle` path) | `C:\Users\phill\projects\pr39_c6_notebooks\` (outside the repository) | `research_logs/pr39/c6_20261116_194111/phase1_freeze.json`: `passed`, and the executed copy's SHA-256 |
| E | the outputs committed in PR 36 (commit `42753db`, Git blob `266860ba…`) | Git | `research_logs/pr42/c4_20261123_081749/binning_drift.json` pins the blob and its LF SHA-256 |
| F | one copy per accepted PR 42 run (`research_logs/pr42/feature_contract_recommendations.md`, section 1), named `<run_id>_feature_research_executed.ipynb` except the first three (below). The current one is the manifest's `current` for F: Step 6C's final run once it is registered | `C:\Users\phill\projects\notebook_outputs\pr42\` (outside the repository) | the run's record in `research_logs/pr42/<run_id>/`, intact against its sidecar, with the run id in the notebook's saved outputs |
| `feature_research/training_research.ipynb` | one copy per PR's final clean-kernel run, named `<run_id>_training_research_executed.ipynb`: PR 43 `c2_20261126_231759`, PR 44 `c6_20261130_151231`, PR 45 its Commit 6 freeze run. PR 46 reserves `c6_20261208_153446_training_research_executed.ipynb` for a successful full Windows clean-kernel execution against the accepted Step 6A checkpoint. Register it as current and in snapshot `pr46` after validation | `C:\Users\phill\projects\notebook_outputs\` (outside the repository) | the run's record (`nested_references`, `f10_evaluation`, `artifact_freeze` or `pr46_checkpoint`): its run id and content digest |
| `prototype/churn_pipeline/notebooks/*.ipynb` | none | — | listed with the reason they have none |

The validation commands of the first three PR 42 runs named their copies differently (Step 6C). The records
pin no executed copy, so each copy is accepted only if its saved outputs name its run:

| Run | Executed copy as written |
|---|---|
| `c2_20261122_124809` (Commit 2) | `%TEMP%\feature_research_executed.ipynb` |
| `c3_20261122_201830` (Step 3A) | `C:\Users\phill\projects\patches\feature_research_step3a_executed.ipynb` |
| `c3_20261122_232809` (Step 3B) | `notebook_outputs\pr42\c3_20261122_232809_feature_research_step3b_executed.ipynb` |

A copy that is missing, or that a later run overwrote, is never replaced by another file: `exclude` removes its
run from the snapshot with the reason, and the run's records and manifest entry stay. In the archive, every copy is
named `<run_id>_feature_research_executed.ipynb`.

G and B have had cell edits since PR 39 Commit 6 (PR 41's cleanup), so their executed copies are of the
notebooks as Phase 1 froze them (tag `phase1-baseline-2026-11-17`). A newer accepted execution, such as
PR 48's, replaces them.

**Archives** (`python -m notebook_packaging`, run from `prototype/bank_pipeline/`). Archives are written
outside the repository and are never tracked. The root `.gitignore` also ignores their names, executed and
input copies (`*_executed.ipynb`, `*_input.ipynb`) and preserved outputs (`*_tracked_outputs.ipynb`), in case
one is placed in the repository by hand.

| Archive | Contents | Refreshed |
|---|---|---|
| `executed_notebooks.zip` | the current accepted executed copy of every tracked notebook that has one, at the ZIP root (no nested directories), with `MANIFEST.json` (original repository path, run, SHA-256, acceptance record, output counts) and a `README.md`. Notebooks without one are named in the manifest with the reason | whenever a newly accepted execution becomes a notebook's `current` one. Rebuilding needs `--replace` and reports what changed. Linked from the root README by a stable `releases/latest/download/` URL |
| `prN_executed_notebooks.zip` | one PR's accepted executions as `prN_executed_notebooks/<run_id>_<notebook>_executed.ipynb`, with its manifest | fixed: a snapshot for that PR's description (PR 42's: `pr42`) |

**Safeguards.**

- An execution is packaged only if all of these hold:
  - it is listed in the accepted-executions file;
  - its file is found by its exact name in a folder passed with `--executed-dir`;
  - it is a valid notebook in which every non-empty code cell ran and no output is an error;
  - its record confirms it.
- Missing, failed, partial and unlisted executions are reported, never substituted.
- Every tracked notebook must be listed, with an execution or a reason, so none is left out silently.
- Executed copies are only read. The build checks that they are unchanged afterwards.
- Archive paths that collide (including differences of case only) are refused.
- An existing archive is replaced only with `--replace`. A snapshot folder never takes a differing
  copy or a stray file.
- Verification refuses an archive at once, before extracting or reading any member, if a member path, or
  a path its `MANIFEST.json` lists, is unsafe or collides with another. Unsafe means absolute, a drive
  path, a backslash, an empty, `.` or `..` part, a character or name Windows forbids or reserves, or a
  part ending in `.` or a space. Colliding means appearing twice or differing only by case. Extraction
  writes each member only below the extraction folder.

**Commands.**

- `inventory`: the status of every listed execution, and any files in the folders that are not listed. A
  snapshot member excluded with a reason is reported as excluded, not as a failure.
- `build` and `snapshot <name>`: write the archives. A snapshot's `MANIFEST.json` (`not_included`) and
  `README.md` list its excluded runs with their reasons and acceptance records.
- `register <run_id> --like <execution> --description <text> [--current] [--snapshot <name>] [--record <path>]`: lists a new run
  of the same kind as an accepted execution. Its id, executed-copy name, acceptance record and required record
  values are the template's with the run id replaced. It is written only if the run is accepted now (record
  intact and confirming it, copy found, complete and naming the run), and only with `--apply`. A PR's first run,
  with no earlier run of its kind, adds `--record <path>`: it is accepted against that record's run id and content
  digest instead, and a snapshot it names that does not exist yet is created with it.
- `exclude <snapshot> <execution> --reason <text>`: records that a snapshot member's executed copy is not
  available. It is refused while the copy is found and accepted in the folders given, or while the run is a
  notebook's current execution. It writes only with `--apply`.
- `verify <zip>`: checks member paths first, then extracts the archive and checks members, SHA-256,
  notebook validity, completeness, and output, table and plot counts. With `--executed-dir` it also
  checks each member against its source.
- `clear-outputs --verified-archive <zip> --preserve-dir <folder> --notebook <path> ... [--apply]`:
  clears outputs and execution counts from tracked notebooks. It is a separate, explicit step, run only
  after the archive has verified, and never a side effect of building or verifying. It writes nothing
  without `--apply`. It refuses unless:
  - the archive verifies;
  - the archive accounts for each notebook that has outputs;
  - `--preserve-dir` is a folder outside the repository.

  Before it clears anything, it copies each notebook's current file, saved outputs included, byte for
  byte to `<folder>/<repository path>/<stem>_<sha256[:12]>_tracked_outputs.ipynb`. It reads each copy back
  to check it and records it in `<folder>/PRESERVED.json`. A preserved copy is never overwritten. If any
  copy fails, no notebook is cleared, and a notebook that changes after it was preserved is not cleared.

  It keeps every cell, cell order and id, code and Markdown, cell and notebook metadata, the JSON layout
  and the line endings. A notebook would be restored if anything else changed. A notebook that is
  already output-free is a no-op: nothing is written or preserved. The legacy `churn_pipeline` notebooks,
  which have no accepted execution, are kept separate and refused. Executed copies and archives are
  never cleared.

**Publishing a newly accepted execution.**

1. `register` it with `--current` and `--snapshot <its PR>`, first as a dry run, then with `--apply`.
2. Rebuild both archives with `--replace`, verify them, and publish them as GitHub release assets.
