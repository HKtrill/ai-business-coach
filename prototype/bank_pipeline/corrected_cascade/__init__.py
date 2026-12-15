"""
corrected_cascade
=================
PR 47 Commit 2, Step 2B: the supported learner and router procedures of both
cascades on the corrected (as-of) feature contracts. Registered prospectively
in ``research_logs/pr47/step2b_procedures_v1.json`` (``registration``).

Every procedure takes a ``shared.features.fitting.FittingPool`` (one permitted
fitting context: its eligible model-fitting rows and its history-only rows) and
runs the ORDINARY trainer of its stage with the pool's history-bound builders:

``stage1``
    ``fit_lr`` (``CalibratedLRStage``: registered balanced elastic-net SAGA,
    sigmoid nested OOF calibration, conditional full-fit SAGA guard) and
    ``fit_mlp`` (``CalibratedStage1MLP`` with encoder-isolated stopping).
``stage2``
    ``crossfit_glass`` / ``fit_glass`` (two-pass symbolic ILP router) and
    ``crossfit_rf`` / ``fit_rf`` (two-pass RF router): corrected ordered bins
    and the as-of label-excluded inner-fold provider.
``stage3``
    the shared ``jed_alone`` block, the compact EBM interaction lock, the
    XGBoost weighting lock, and the pool-level calibration gate, map and raw
    F2 cut of each producer (PR 44 R5/R6/weighting/optimization procedures).

PR 47 Commit 3, Step 3A (``research_logs/pr47/step3a_execution_v1.json`` and
``development_comparisons_v1.json``, pinned in ``step3a``) adds the partition
graph and the machinery that executes it:

``graph``
    Both registered designs (excluded-block and economical), their nodes and
    scoring requests, structural isolation checks, the fit ledger, the
    complete execution contracts and the Stage 4 dependency plan. Fit-free.
``store`` / ``execution``
    The write-once node store (verified cache hits, interrupted, failed,
    stale and corrupted state) and the bounded executor (spawned workers with
    thread caps, solver and exclusive lanes, PR 38 M3/M4, authenticated resume).
``preflight`` / ``profiling``
    The fit-free preflight on the training rows, and the registered, bounded
    Windows profiling procedure with its decision rule.
``comparisons``
    The registered control selection and resampling identity of the PR 47
    development comparisons.

Nothing here reads the previously exposed test population. Step 3A executes
the graph on fixtures only; the corrected graph on the training rows is Step
3B, authorized only by the registered design record.
"""

__all__ = ["registration", "stage1", "stage2", "stage3", "graph", "store", "execution", "preflight", "profiling",
           "step3a", "comparisons"]
