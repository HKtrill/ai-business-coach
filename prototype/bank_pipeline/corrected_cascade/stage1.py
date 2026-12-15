"""
corrected_cascade.stage1
========================
Stage 1 on the corrected contract through the ordinary trainers.

``fit_lr``
    ``CalibratedLRStage`` with the registered PR 39 settings (no search),
    balanced elastic-net SAGA, sigmoid nested out-of-fold calibration, the
    F2 threshold, and the conditional full-fit SAGA guard
    (``stabilize_balanced_saga``: active only when the full fit reaches its
    iteration cap; corrected and doubled-cap fits must converge and agree within
    0.001). Every warning is attributed to the fit that emitted it.
``fit_mlp``
    ``CalibratedStage1MLP`` with the registered settings and encoder-isolated
    early stopping (PR 44 R2): each fit's gradient and stopping rows are split
    by the estimator's own rule BEFORE its encoder and scaler are fitted. The
    encoder's permitted context is the pool's history-only rows plus the
    gradient rows; the scaler is fitted on the gradient rows only.

Populations: the pool's eligible rows are the fitting rows; its history-only
rows reach every fold's encoder as permitted history and nothing else.
"""

from __future__ import annotations

import contextlib
import io
from typing import Any, Dict, Optional

from shared.features.fitting import FittingPool
from shared.stage1.stopping import EarlyStoppingSplit

from . import registration


def _quiet(verbose: bool):
    return contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())


def _features(make, pool: FittingPool):
    """The pool's fitting-row features from one full-pool engineer (what the stage is fitted on)."""
    return make().fit(pool.X_fit, pool.y_fit).transform(pool.X_fit)


def fit_lr(pool: FittingPool, settings: Optional[Dict[str, Any]] = None, *, verbose: bool = False):
    """The corrected LR stage on ``pool`` (``settings``: the registration's ``stage1.lr``)."""
    from glass_pipeline.lr.lr_stage_calibrated import CalibratedLRStage

    s = settings or registration.procedures()["stage1"]["lr"]
    make = pool.stage1_engineer()
    with _quiet(verbose):
        X = _features(make, pool)
        stage = CalibratedLRStage(
            tune_hyperparameters=False, calibration_method=s["calibration_method"],
            cv_folds=s["cv_folds"], random_state=s["random_state"], threshold_beta=s["threshold_beta"],
            threshold_grid=tuple(s["threshold_grid"]), stabilize_balanced_saga=s["saga_guard"]["enabled"])
        stage.fit(X, pool.y_fit, X_train_raw=pool.X_fit, make_engineer=make, fixed_params=s["params"])
    return stage


def stopping_split(settings: Dict[str, Any]) -> EarlyStoppingSplit:
    """The estimator's own early-stopping rule for the registered MLP settings."""
    fixed = settings["fixed"]
    seed = settings.get("split_seed")
    return EarlyStoppingSplit(fixed["val_fraction"], fixed["random_state"] if seed is None else seed)


def fit_mlp(pool: FittingPool, settings: Optional[Dict[str, Any]] = None, *, verbose: bool = False,
            n_jobs: Optional[int] = None):
    """The corrected MLP stage on ``pool`` (``settings``: the registration's ``stage1.mlp``)."""
    from blackbox_pipeline.models.mlp.stage import CalibratedStage1MLP

    s = settings or registration.procedures()["stage1"]["mlp"]
    make = pool.stage1_engineer(stopping=stopping_split(s))
    with _quiet(verbose):
        X = _features(make, pool)
        stage = CalibratedStage1MLP(
            calibration_method=s["calibration_method"], cv_folds=s["cv_folds"],
            random_state=s["fixed"]["random_state"], max_epochs=s["fixed"]["max_epochs"],
            patience=s["fixed"]["patience"], n_jobs=s["n_jobs"] if n_jobs is None else n_jobs,
            val_fraction=s["fixed"]["val_fraction"], threshold_beta=s["threshold_beta"],
            threshold_grid=tuple(s["threshold_grid"]), verbose=verbose)
        stage.fit(X, pool.y_fit, X_train_raw=pool.X_fit, make_engineer=make, fixed_params=s["params"])
    return stage
