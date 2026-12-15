"""
PR 47 Step 2B: permitted history versus model-fitting rows, and the corrected
contract inside the Stage 1 cross-fit machinery (``shared.features.fitting``,
``shared.stage1.crossfit``).

1. A pool splits into eligible fitting rows and history-only rows; the
   history-only rows are a contact-day prefix, are never fitted or scored, and
   their labels are permitted history.
2. Canonical contact days are authenticated wherever training rows enter a fit
   or a held-out transform.
3. Fold engineers: a held-out fold's labels never reach its own features or the
   training features; the history-only labels always do.
4. Encoder-isolated stopping: stopping labels reach neither the encoder nor the
   scaler, and the estimator's own stopping rows are the excluded rows.
5. The cross-fit guard covers the corrected names.
6. The router provider: label-excluded bins per inner fold, in the ordered contract.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shared.features.asof import AsOfError, AsOfReference, IneligibleRowsError, QUERY_COLUMNS
from shared.features.fitting import AsOfFoldLabelExcludedBins, HistoryBoundEngineer
from shared.features.schemas import STAGE1_CONTRACT, STAGE2_ROUTER_SCHEMA, Stage1AsOfEngineer
from shared.stage1.crossfit import SUPERVISED_ENCODED_FEATURES, build_fold_designs
from shared.stage1.stopping import EarlyStoppingSplit, early_stopping_split
from tests.support import corrected_world as W


@pytest.fixture(scope="module")
def pool():
    return W.pool()


def _flip(y: pd.Series, rows) -> pd.Series:
    out = y.copy()
    out.loc[rows] = 1 - out.loc[rows]
    return out


# 1. populations ----------------------------------------------------------------------------------------
def test_history_only_rows_are_a_contact_day_prefix_and_never_fitting_rows(pool):
    ident = pool.identity()
    X, y, _ = W.population()
    assert ident["fitting_rows"] + ident["history_only_rows"] == len(X)
    assert ident["history_only_rows"] > 0 and ident["fitting_rows"] > 0
    assert pool.X_history["contact_day"].max() < pool.first_eligible_day <= pool.X_fit["contact_day"].min()
    assert ident["availability"]["eligible"] == ident["fitting_rows"]
    eng = pool.stage1_engineer()().fit(pool.X_fit, pool.y_fit)
    with pytest.raises(IneligibleRowsError):            # never imputed, never scored
        eng.transform(pool.X_history)


def test_a_subset_engineer_keeps_every_fitting_row_eligible_and_holds_history_plus_subset(pool):
    S = pool.X_fit.sample(frac=0.3, random_state=1)
    eng = pool.stage1_engineer()().fit(S, pool.y_fit.loc[S.index])
    out = eng.transform(pool.X_fit)                     # every E row, fitted or not
    assert list(out.columns) == list(STAGE1_CONTRACT["features"]) and np.isfinite(out.to_numpy()).all()
    ctx = pd.concat([pool.X_history, S])[list(QUERY_COLUMNS)]
    want = AsOfReference(ctx, pd.concat([pool.y_history, pool.y_fit.loc[S.index]]))
    assert eng.serving_builder.reference_.digest() == want.digest()


def test_history_labels_are_permitted_history(pool):
    eng = pool.stage1_engineer()().fit(pool.X_fit, pool.y_fit)
    base = eng.transform(pool.X_fit)
    other = HistoryBoundEngineer(Stage1AsOfEngineer, pool.X_history, _flip(pool.y_history, pool.y_history.index[:200]),
                                 timeline=pool.timeline).fit(pool.X_fit, pool.y_fit).transform(pool.X_fit)
    assert not np.array_equal(base.to_numpy(), other.to_numpy())


def test_fitting_rows_must_be_disjoint_from_history(pool):
    with pytest.raises(AsOfError, match="disjoint"):
        pool.stage1_engineer()().fit(pd.concat([pool.X_fit, pool.X_history.iloc[:3]]),
                                     pd.concat([pool.y_fit, pool.y_history.iloc[:3]]))


# 2. canonical contact days -----------------------------------------------------------------------------
def test_the_pool_and_its_engineers_refuse_a_non_canonical_contact_day(pool):
    X, y, T = W.population()
    moved = X.copy()
    moved.loc[pool.X_fit.index[0], "contact_day"] += 1
    with pytest.raises(AsOfError, match="canonical timeline"):
        type(pool)(moved, y, timeline=T)
    eng = pool.stage1_engineer()().fit(pool.X_fit, pool.y_fit)
    with pytest.raises(AsOfError, match="canonical timeline"):
        eng.transform(moved.loc[pool.X_fit.index[:5]])
    with pytest.raises(AsOfError, match="canonical timeline"):
        pool.stage1_engineer()().fit(moved.loc[pool.X_fit.index], pool.y_fit)
    with pytest.raises(AsOfError, match="canonical timeline"):
        pool.router_engineer()(pool.X_fit, moved.loc[pool.X_fit.index[:5]], pool.y_fit)


# 3. fold engineers --------------------------------------------------------------------------------------
def _designs(pool, y_fit, make, folds=3):
    X = make().fit(pool.X_fit, y_fit).transform(pool.X_fit)
    return build_fold_designs(X, y_fit, cv_folds=folds, random_state=42, X_raw=pool.X_fit, make_engineer=make)


class _Recording:
    """``make_engineer`` that keeps every engineer it makes (to read each fold's fitted context)."""

    def __init__(self, make):
        self.make, self.made = make, []
        self.builder, self.stopping = make.builder, make.stopping

    def __call__(self):
        e = self.make()
        self.made.append(e)
        return e


def test_every_fold_engineer_holds_history_and_its_training_rows_never_its_held_out_rows(pool):
    rec = _Recording(pool.stage1_engineer())
    designs = _designs(pool, pool.y_fit, rec)
    fold_engineers = rec.made[-len(designs):]          # one per fold, after the two full fits
    for d, eng in zip(designs, fold_engineers):
        ref = eng.serving_builder.reference_
        assert ref.contains(pool.X_fit.index[d.train]).all() and ref.contains(pool.X_history.index).all()
        assert not ref.contains(pool.X_fit.index[d.val]).any()


def test_one_outer_folds_nested_calibration_is_invariant_to_its_held_out_labels(pool):
    """Fixed outer partition: inner folds, encoders, scalers, models and the map see only training labels."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from shared.stage1.crossfit import FoldDesign
    from shared.stage1.oof_calibration import _outer_fold
    make = pool.stage1_engineer()
    X_raw, y = pool.X_fit, pool.y_fit
    va = np.arange(len(y))[::4]
    tr = np.setdiff1d(np.arange(len(y)), va)

    def outer(labels):
        eng = make().fit(X_raw.iloc[tr], labels.iloc[tr])
        F_tr, F_va = eng.transform(X_raw.iloc[tr]), eng.transform(X_raw.iloc[va])
        sc = StandardScaler().fit(F_tr)
        d = FoldDesign(0, tr, va, sc.transform(F_tr), sc.transform(F_va), labels.to_numpy()[tr],
                       labels.to_numpy()[va], labels.index[tr], labels.index[va])
        X = make().fit(X_raw, labels).transform(X_raw)
        base = LogisticRegression(C=0.5, solver="saga", class_weight="balanced", max_iter=5000, random_state=42)
        return _outer_fold(base, d, X, labels, X_raw, 3, 42, ("sigmoid",), make)

    a = outer(y)
    b = outer(_flip(y, y.index[va]))
    np.testing.assert_array_equal(a[2], b[2])                 # held-out base scores
    np.testing.assert_array_equal(a[4]["sigmoid"], b[4]["sigmoid"])   # held-out calibrated output
    c = outer(_flip(y, pool.y_fit.index[tr[:50]]))              # a training label does move them
    assert not np.array_equal(a[4]["sigmoid"], c[4]["sigmoid"])


def test_the_cross_fit_guard_covers_the_corrected_names(pool):
    assert set(STAGE1_CONTRACT["features"]) - {"cellular_downturn"} <= set(SUPERVISED_ENCODED_FEATURES)
    X = pool.stage1_engineer()().fit(pool.X_fit, pool.y_fit).transform(pool.X_fit)
    with pytest.raises(ValueError, match="target encodings"):
        build_fold_designs(X, pool.y_fit, cv_folds=3, random_state=42)
    with pytest.raises((ValueError, KeyError)):        # the historical engineer cannot rebuild them
        build_fold_designs(X, pool.y_fit, cv_folds=3, random_state=42, X_raw=pool.X_fit)


# 4. encoder-isolated stopping --------------------------------------------------------------------------
def test_the_stopping_split_is_the_estimators_own_split():
    from blackbox_pipeline.models.mlp.estimator import Stage1MLPClassifier
    rng = np.random.default_rng(3)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + rng.logistic(size=400) > 1.0).astype(int)
    m = Stage1MLPClassifier(hidden_layer_sizes=(4,), max_epochs=2, patience=1).fit(X, y)
    g, s = early_stopping_split(y, 0.15, 42)
    assert np.array_equal(m.gradient_rows_, g) and np.array_equal(m.stopping_rows_, s)
    assert len(np.intersect1d(g, s)) == 0 and len(g) + len(s) == len(y)


def test_stopping_labels_reach_neither_encoder_nor_scaler(pool):
    stopping = EarlyStoppingSplit(0.15, 42)
    make = pool.stage1_engineer(stopping=stopping)
    base = _designs(pool, pool.y_fit, make)
    d = base[0]
    eng = make().fit(pool.X_fit.iloc[d.train], pool.y_fit.iloc[d.train])
    assert np.array_equal(d.stopping, eng.stopping_rows_)
    ref = eng.serving_builder.reference_
    train_ids = pool.X_fit.index[d.train]
    assert not ref.contains(train_ids[eng.stopping_rows_]).any()
    assert ref.contains(train_ids[eng.gradient_rows_]).all() and ref.contains(pool.X_history.index).all()
    F = eng.transform(pool.X_fit.iloc[d.train])
    mean = F.iloc[eng.scaler_rows_].mean().to_numpy()
    np.testing.assert_allclose(d.X_train[eng.gradient_rows_].mean(axis=0), 0, atol=1e-10)
    assert not np.allclose(F.mean().to_numpy(), mean)          # the scaler did not see the stopping rows


def test_the_learners_stopping_rows_are_checked_against_the_designs(pool):
    from blackbox_pipeline.models.mlp.estimator import Stage1MLPClassifier
    from shared.stage1.oof_calibration import _fit_on
    make = pool.stage1_engineer(stopping=EarlyStoppingSplit(0.15, 42))
    d = _designs(pool, pool.y_fit, make)[0]
    ok = _fit_on(Stage1MLPClassifier(hidden_layer_sizes=(4,), max_epochs=2, patience=1), d)
    assert np.array_equal(ok.stopping_rows_, d.stopping)
    with pytest.raises(AssertionError, match="early-stopping rows"):
        _fit_on(Stage1MLPClassifier(hidden_layer_sizes=(4,), max_epochs=2, patience=1, split_seed=7), d)


# 6. router bins and provider ---------------------------------------------------------------------------
def test_router_bins_follow_the_ordered_contract_and_the_provider_excludes_each_fold(pool):
    X, y = pool.X_fit, pool.y_fit
    bins, _ = pool.router_engineer()(X, X.iloc[:0], y)
    assert tuple(bins.columns) == tuple(STAGE2_ROUTER_SCHEMA["bins"])
    provider = pool.router_inner_features()(X, y)
    pd.testing.assert_frame_equal(provider.base_bins, bins)
    plan = np.arange(len(y)) % 3
    frames = provider(bins, y, plan)
    assert sorted(frames) == [0, 1, 2]
    prov = provider.provenance(plan)
    assert prov["pathway"] == AsOfFoldLabelExcludedBins.PATHWAY and len(prov["inner_folds"]) == 3
    # flipping fold 0's labels leaves fold 0's frame unchanged
    rows = y.index[plan == 0]
    other = pool.router_inner_features()(X, _flip(y, rows))
    again = other(other.base_bins, _flip(y, rows), plan)
    pd.testing.assert_frame_equal(again[0], frames[0])
    with pytest.raises(AssertionError, match="not this provider's bins"):
        provider(bins[list(bins.columns[::-1])], y, plan)


def test_the_provider_reuses_the_routers_own_engineer_only_for_the_same_context(pool):
    X, y = pool.X_fit, pool.y_fit
    router = pool.router_engineer()
    eng = router.fit(X, y)
    same = pool.router_inner_features(router)(X, y)
    assert same.engineer is eng                                   # one context, one state
    sub = X.iloc[: len(X) // 2]
    other = pool.router_inner_features(router)(sub, y.loc[sub.index])
    assert other.engineer is not eng                              # other rows: its own context
    flipped = _flip(y, y.index[:3])
    assert pool.router_inner_features(router)(X, flipped).engineer is not eng   # other labels: its own
    with pytest.raises(AsOfError, match="not fitted on this context"):
        AsOfFoldLabelExcludedBins(sub, y.loc[sub.index], pool.X_history, pool.y_history, engineer=eng)
