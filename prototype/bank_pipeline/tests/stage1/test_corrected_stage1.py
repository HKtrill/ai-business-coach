"""
PR 47 Step 2B: the corrected Stage 1 contract through the ordinary trainers
(``CalibratedLRStage``, ``CalibratedStage1MLP``) on a bounded fixture pool.

* both stages fit on the pool's eligible rows with the as-of builder in every
  fold, inner fold and full fit, keep the fitted feature state and serve raw
  rows through it;
* the MLP's encoder and scaler exclude its own early-stopping rows at every
  level, and the record names its epoch, seeds and populations;
* the LR's conditional SAGA guard stays inactive on a converged fit, activates
  only at the cap, and every warning is attributed to the fit that emitted it;
* corrected artifacts (v4.0) reload through ordinary inference, are refused if
  their reference is altered, and are never read as historical artifacts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shared.features.fitting import HistoryBoundEngineer
from shared.features.schemas import STAGE1_CONTRACT, Stage1AsOfEngineer
from tests.support import corrected_world as W


@pytest.fixture(scope="module")
def outer():
    return W.split_pool(0)


@pytest.fixture(scope="module")
def lr(outer):
    from corrected_cascade import stage1
    pool, _, _ = outer
    return stage1.fit_lr(pool, W.LR)


@pytest.fixture(scope="module")
def mlp(outer):
    from corrected_cascade import stage1
    pool, _, _ = outer
    return stage1.fit_mlp(pool, W.MLP)


def test_lr_fits_the_corrected_contract_through_the_ordinary_trainer(lr, outer):
    pool, held, _ = outer
    assert lr.feature_names == list(STAGE1_CONTRACT["features"])
    assert isinstance(lr.feature_state_, HistoryBoundEngineer)
    assert isinstance(lr.feature_state_.serving_builder, Stage1AsOfEngineer)
    ref = lr.feature_state_.serving_builder.reference_
    assert ref.n_rows == pool.identity()["rows"]                  # history-only + fitting rows
    assert lr.oof_preprocessing_["feature_contract"] == "stage1-features/3.0.0"
    assert lr.best_params == W.LR["params"] and lr.tuning_trials is None
    assert lr.proba_train_oof.index.equals(pool.y_fit.index)
    cfg = lr.config_dict()
    assert cfg["fixed_params"] == W.LR["params"] and cfg["feature_state"]["history_rows"] == len(pool.X_history)
    np.testing.assert_array_equal(lr.predict_proba_rows(held), lr.predict_proba(lr.transform_rows(held)))


def test_lr_saga_guard_is_inactive_on_a_converged_fit_and_records_attributed_warnings(lr):
    assert lr.saga_full_fit_ == {"iterations": lr.model.n_iter_.max(), "cap": 5000, "activated": False}
    assert lr.full_fit_warnings_ == [] and isinstance(lr.calibration_fit_warnings_, list)
    assert set(lr.config_dict()["fit_warnings"]) == {"full_fits", "calibration_fits"}


def test_lr_saga_guard_activates_only_at_the_cap_and_names_the_warning_fit():
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from glass_pipeline.lr import CalibratedLRStage
    X = StandardScaler().fit_transform(np.random.default_rng(42).normal(size=(600, 3)))
    y = np.zeros(600, dtype=int)
    y[:12] = 1
    stage = CalibratedLRStage(stabilize_balanced_saga=True)
    model = LogisticRegression(solver="saga", class_weight="balanced", random_state=42, max_iter=60)
    with pytest.warns(ConvergenceWarning, match="LR full fit"):
        fitted = stage._fit_standardized_full_model(model, X, y)
    assert stage.saga_full_fit_["activated"] and fitted.class_weight is None
    assert [w["fit"] for w in stage.full_fit_warnings_] == ["full"]
    assert stage.full_fit_warnings_[0]["category"] == "ConvergenceWarning"
    assert stage.full_fit_warnings_[0]["iterations"] == 60


def test_calibration_fold_warnings_are_attributed_to_their_fit(outer):
    from sklearn.linear_model import LogisticRegression
    from shared.stage1.crossfit import build_fold_designs
    from shared.stage1.oof_calibration import calibrate_oof
    pool, _, _ = outer
    make = pool.stage1_engineer()
    X = make().fit(pool.X_fit, pool.y_fit).transform(pool.X_fit)
    designs = build_fold_designs(X, pool.y_fit, cv_folds=2, random_state=42, X_raw=pool.X_fit, make_engineer=make)
    base = LogisticRegression(C=50.0, solver="saga", class_weight="balanced", max_iter=1, random_state=42)
    with pytest.warns(Warning, match="Stage 1 calibration fit"):
        cal = calibrate_oof(base, designs, X, pool.y_fit, cv_folds=2, random_state=42, method="sigmoid",
                            X_raw=pool.X_fit, make_engineer=make, n_jobs=1)
    where = {(w["outer"], w["inner"]) for w in cal.fit_warnings}
    assert where == {(0, None), (1, None), (0, 0), (0, 1), (1, 0), (1, 1)}
    assert all(w["iterations"] == 1 == w["max_iter"] for w in cal.fit_warnings)


def test_mlp_isolates_stopping_from_encoder_and_scaler_and_records_the_fit(mlp, outer):
    pool, held, _ = outer
    rec = mlp.corrected_fit_record()
    idx = pool.y_fit.index
    ref = mlp.feature_state_.serving_builder.reference_
    assert not ref.contains(idx[mlp.model.stopping_rows_]).any()
    assert ref.contains(idx[mlp.model.gradient_rows_]).all() and ref.contains(pool.X_history.index).all()
    np.testing.assert_allclose(mlp.scaler.mean_, mlp.transform_rows(pool.X_fit).iloc[mlp.model.gradient_rows_]
                               .mean().to_numpy(), rtol=0, atol=1e-12)
    assert rec["best_epoch"] == mlp.model.best_epoch_ and rec["seeds"] == {"random_state": 42, "split_seed": 42}
    assert rec["feature_state"]["stopping"]["stopping_rows"] == len(mlp.model.stopping_rows_)
    assert mlp.oof_preprocessing_["scaler_fit_scope"] == "per_fold_gradient_rows"
    assert mlp.best_cv_roc_auc is None and mlp.best_params == W.MLP["params"]
    pd.testing.assert_series_equal(mlp.predict_proba_rows(held), mlp.predict_proba(mlp.transform_rows(held)))


def test_corrected_lr_artifact_reloads_through_ordinary_inference_and_is_never_historical(lr, outer, tmp_path):
    import joblib
    from glass_pipeline.lr.artifacts import load_artifact
    from shared.stage1.feature_engineering import artifact_feature_contract
    pool, held, y_held = outer
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        lr.evaluate(lr.transform_rows(held), y_held)
        path = lr.save(str(tmp_path))["path"]
    art = load_artifact(path)
    assert art["artifact_version"] == "4.0" and art["feature_contract"]["version"] == "3.0.0"
    feats = art["feature_state"].transform(held)[art["feature_names"]]
    p = art["calibrated_model"].predict_proba(art["scaler"].transform(feats))[:, 1]
    np.testing.assert_array_equal(p, lr.predict_proba_rows(held))
    with pytest.raises(ValueError):
        artifact_feature_contract(art)                       # never read as historical state
    # scoring boundary: new rows after reload; inconsistent contact days refused on every path
    from shared.features.asof import AsOfError
    fresh = W.new_rows(held)
    fresh_feats = art["feature_state"].transform(fresh)[art["feature_names"]]
    np.testing.assert_array_equal(
        art["calibrated_model"].predict_proba(art["scaler"].transform(fresh_feats))[:, 1], p)
    np.testing.assert_array_equal(lr.predict_proba_new_rows(fresh), p)
    with pytest.raises(AsOfError, match="canonical timeline"):
        lr.predict_proba_rows(W.shifted(held.iloc[:5]))
    with pytest.raises(AsOfError, match="canonical timeline"):
        lr.predict_proba_rows(fresh.iloc[:5])
    with pytest.raises(AsOfError, match="canonical timeline"):
        lr.predict_proba_new_rows(W.shifted(held.iloc[:5]))
    with pytest.raises(AsOfError):
        art["feature_state"].transform(W.shifted(pool.X_fit.iloc[:5]))          # reference rows, after reload
    bad = dict(art)
    bad["feature_state"] = Stage1AsOfEngineer().fit(pool.X_fit, pool.y_fit)   # another reference
    joblib.dump(bad, tmp_path / "bad.joblib")
    with pytest.raises(ValueError, match="persisted reference"):
        load_artifact(str(tmp_path / "bad.joblib"))


def test_corrected_mlp_artifact_reloads_and_is_refused_as_historical(mlp, outer, tmp_path):
    from blackbox_pipeline.models.mlp.artifacts import load_stage1_mlp, save_stage1_mlp
    from shared.stage1.feature_engineering import artifact_feature_contract
    _, held, _ = outer
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        path = save_stage1_mlp(mlp, tmp_path)
    art = load_stage1_mlp(path)
    assert art["artifact_version"] == "4.0" and art["corrected_fit"]["best_epoch"] == mlp.model.best_epoch_
    feats = art["feature_state"].transform(held)[art["feature_names"]]
    p = art["calibrated_model"].predict_proba(art["scaler"].transform(feats))[:, 1]
    np.testing.assert_array_equal(p, mlp.predict_proba_rows(held).to_numpy())
    np.testing.assert_array_equal(mlp.predict_proba_new_rows(W.new_rows(held)).to_numpy(), p)
    with pytest.raises(ValueError):
        artifact_feature_contract(art)
