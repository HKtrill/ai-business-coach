"""
PR 47 Step 2B: one fixture bundle of each cascade through the corrected
procedures in order, with the Stage 3 gates reading the bundle's own
fitting-local upstream streams (Stage 1 OOF flags, Stage 2 OOF abstentions).

OPAQUE: MLP -> RF Router cross-fit -> XGBoost weighting lock -> producer.
GLASS:  LR -> GLASS Router cross-fit (scripted rule search) -> EBM lock -> producer.
Then the pool's outer rows are scored through every stage's served feature state.
Executability and lineage only: no fixture number is a result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.support import corrected_world as CW
from tests.support import stage2_crossfit_world as W


@pytest.fixture(scope="module")
def bundle():
    return CW.split_pool(0)


def _settings():
    from tests.stage2.test_stage2_operating_contract_v2 import _v2
    return W.make_settings(_v2(min_pass1_npv=0.82, max_pass1_leakage_rate=0.5, min_pass2_precision=0.20,
                               min_pass1_support=20, min_pass2_support=10))


def test_opaque_bundle_feeds_fitting_local_streams_to_the_xgboost_lock(bundle):
    from corrected_cascade import stage1, stage2, stage3
    pool, held, _ = bundle
    mlp = stage1.fit_mlp(pool, CW.MLP)
    flags = (mlp.proba_train_oof >= mlp.optimal_threshold).rename("stage1_flag")
    rf_oof = stage2.crossfit_rf(pool, _settings())
    deferred = stage2.deferred(rf_oof, "rf", pool.y_fit.index)
    block = stage3.make_block(pool)
    rows = stage3.selection_rows(block, flags, deferred)
    assert rows.index.equals(pd.RangeIndex(len(pool.y_fit)))
    assert (rows.upstream.to_numpy() == flags.loc[block.y_train.index].to_numpy()).all()
    lock = stage3.xgb_training_lock(block, rows, CW.XGB, CW.policy())
    prod = stage3.fit_producer(block, lock, CW.XGB)
    rf = stage2.fit_rf(pool, _settings())
    # the outer rows through every stage's authenticated training-row path
    s1 = mlp.predict_proba_rows(held)
    routes = rf.route_rows(held)
    s3 = prod.scores_rows(held)
    assert s1.index.equals(held.index) and len(routes[2]) == len(held) and s3.index.equals(held.index)


def test_glass_bundle_feeds_fitting_local_streams_to_the_ebm_lock(bundle, monkeypatch):
    from corrected_cascade import stage1, stage2, stage3
    pool, held, _ = bundle
    lr = stage1.fit_lr(pool, CW.LR)
    flags = pd.Series(lr.proba_train_oof.to_numpy() >= lr.optimal_threshold, index=lr.proba_train_oof.index)
    monkeypatch.setattr(W, "PASS1_SEGMENT", [("jed_cold", 1)])
    monkeypatch.setattr(W, "PASS2_SEGMENT", [("behav_hot", 1)])
    W.wired(monkeypatch, W.wired_glass_class())
    g_oof = stage2.crossfit_glass(pool, _settings())
    deferred = stage2.deferred(g_oof, "glass", pool.y_fit.index)
    block = stage3.make_block(pool)
    rows = stage3.selection_rows(block, flags, deferred)
    lock = stage3.ebm_interaction_lock(block, rows, CW.EBM, CW.policy(), margin=0.002)
    prod = stage3.fit_producer(block, lock, CW.EBM)
    assert prod.identity["terms"][:13] == list(block.X_train.columns)
    assert prod.identity["calibration_source"]["pairs"] == lock["designs"][lock["lock"]]["pairs"]
    assert np.isfinite(prod.scores_rows(held).to_numpy(dtype=float)).all()
    assert np.isfinite(lr.predict_proba_rows(held)).all()
