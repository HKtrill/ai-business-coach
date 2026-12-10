"""
PR 47 Step 2B fixtures: a dated training population split into two pools of
contact-day blocks, bounded settings for every corrected procedure, and the
loose Stage 2 test contract of the PR 38 fixtures.

population()
    ``(X, y, T)``: the Step 2A dated frame with canonical contact days and
    its timeline (``contact_day_index``), cached.
pool(rows=None)
    A ``FittingPool`` over ``rows`` (all rows by default).
split_pool()
    ``(pool, held)``: a pool of four of five stratified blocks and the fifth
    block's eligible rows, the shape of one outer fold.
new_rows(), shifted()
    New-row inputs (ids off the training timeline) and rows with a
    non-canonical contact day, for the scoring-boundary checks.
LR, MLP, EBM, XGB
    Bounded settings with the registered structure (fewer folds, rounds,
    trees and epochs; nothing else changed).
"""

from __future__ import annotations

import copy
import functools

import numpy as np
import pandas as pd

from shared.features.asof import contact_day_index
from shared.features.fitting import FittingPool
from tests.support.asof_timeline import dated_frame, split

STAGE3_CONFIG = {"beta": 2.0, "calibration_method": "isotonic", "ece_bins": 10, "ece_threshold": 0.05,
                 "force_calibration": False, "n_jobs": 1, "random_state": 42, "threshold_high": 0.9,
                 "threshold_low": 0.1, "threshold_steps": 81}
LR = {"params": {"C": 0.001756869502269086, "penalty": "elasticnet", "l1_ratio": 0.030576263600358287},
      "calibration_method": "sigmoid", "cv_folds": 3, "random_state": 42, "threshold_beta": 2.0,
      "threshold_grid": [0.05, 0.5, 0.01], "saga_guard": {"enabled": True}}
MLP = {"params": {"n_layers": 2, "width": 8, "activation": "relu", "alpha": 1e-4, "learning_rate_init": 0.01,
                  "batch_size": 64, "pos_ratio": 1.0},
       "fixed": {"max_epochs": 6, "patience": 3, "val_fraction": 0.15, "random_state": 42}, "split_seed": None,
       "calibration_method": "sigmoid", "cv_folds": 3, "n_jobs": 1, "threshold_beta": 2.0,
       "threshold_grid": [0.05, 0.5, 0.01]}
EBM = {"config": STAGE3_CONFIG, "params": {"learning_rate": 0.05, "max_bins": 32, "max_interaction_bins": 8,
                                           "max_rounds": 60}}
XGB = {"config": STAGE3_CONFIG, "params": {"colsample_bytree": 0.66, "learning_rate": 0.1, "max_depth": 3,
                                           "min_child_weight": 2.0, "n_estimators": 30, "reg_lambda": 0.005,
                                           "subsample": 0.8}}


@functools.lru_cache(maxsize=None)
def _population(rows_per_day: int, seed: int):
    X, y = split(dated_frame(rows_per_day=rows_per_day, seed=seed))
    return X, y, contact_day_index(X.drop(columns=["contact_day"]))


def population(rows_per_day: int = 60, seed: int = 5):
    X, y, T = _population(rows_per_day, seed)
    return X.copy(), y.copy(), T


def pool(rows=None, *, rows_per_day: int = 60, seed: int = 5) -> FittingPool:
    X, y, T = population(rows_per_day, seed)
    if rows is not None:
        X, y = X.loc[rows], y.loc[rows]
    return FittingPool(X, y, timeline=T)


def split_pool(k: int = 0, *, rows_per_day: int = 60, seed: int = 5):
    """Four of five stratified blocks as the pool; the fifth block's rows eligible under it."""
    from sklearn.model_selection import StratifiedKFold
    X, y, T = population(rows_per_day, seed)
    tr, va = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))[k]
    p = FittingPool(X.iloc[tr], y.iloc[tr], timeline=T)
    held = X.iloc[va]
    held = held.loc[held["contact_day"] >= p.first_eligible_day]
    return p, held, y.loc[held.index]


def policy(replicates: int = 200):
    """The PR 44 policy with fewer bootstrap replicates (fixture speed); everything else as registered."""
    from feature_research import upstream_registration as ur
    out = copy.deepcopy(ur.policy())
    out["uncertainty"]["replicates"] = replicates
    return out


def streams(index: pd.Index, seed: int = 0, deferred_share: float = 0.6, flag_share: float = 0.3):
    """Synthetic fitting-local upstream flags and Stage 2 abstentions for gate tests."""
    rng = np.random.default_rng(seed)
    return (pd.Series(rng.random(len(index)) < flag_share, index=index),
            pd.Series(rng.random(len(index)) < deferred_share, index=index))


def new_rows(rows: pd.DataFrame, offset: int = 10_000_000) -> pd.DataFrame:
    """The same contacts under ids that are not training rows: legitimate new-row inputs."""
    out = rows.copy()
    out.index = out.index + offset
    return out


def shifted(rows: pd.DataFrame, by: int = 1) -> pd.DataFrame:
    """Rows whose contact_day is not their canonical (or recorded) day."""
    out = rows.copy()
    out["contact_day"] = out["contact_day"] + by
    return out
