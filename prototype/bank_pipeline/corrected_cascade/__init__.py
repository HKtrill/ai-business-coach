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

Nothing here builds the Commit 3 partition graph, reads the previously
exposed test population, or produces numerical research results: the
procedures are executed on bounded fixtures in Step 2B and governed in Commit 3.
"""

__all__ = ["registration", "stage1", "stage2", "stage3"]
