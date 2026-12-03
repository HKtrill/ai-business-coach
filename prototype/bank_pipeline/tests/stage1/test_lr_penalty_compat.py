"""
LogisticRegression penalty spelling (glass_pipeline.lr.penalty).

Contract: ``penalty_kwargs`` selects exactly the model the legacy
``penalty=`` spelling selected - identical coefficients, intercepts and
iteration counts - on the installed scikit-learn, without its 1.8+
deprecation warnings; on scikit-learn < 1.8 it keeps the legacy spelling,
which is the only correct one there.
"""

from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import glass_pipeline.lr.penalty as penalty_mod
from glass_pipeline.lr.lr_stage import LRStage
from glass_pipeline.lr.penalty import SKLEARN_PENALTY_DEPRECATED, penalty_kwargs
from tests.stage1.conftest import LABEL_FREE_FEATURES, fit_glass_stage1
from tests.support.synthetic_bank import make_bank_frame

LEGACY = {
    "l2": {"penalty": "l2"},
    "l1": {"penalty": "l1"},
    "elasticnet": {"penalty": "elasticnet", "l1_ratio": 0.37},
}


@pytest.fixture(scope="module")
def data():
    df = make_bank_frame(n=600)
    return StandardScaler().fit_transform(df[LABEL_FREE_FEATURES]), df["y"].astype(int)


def _fit(kwargs, X, y, solver="saga"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = LogisticRegression(C=0.3, solver=solver, max_iter=5000, random_state=42,
                                   class_weight="balanced", **kwargs).fit(X, y)
    return model, [w for w in caught if "_logistic" in w.filename]


@pytest.mark.parametrize("penalty, solver", [("l2", "saga"), ("l1", "saga"),
                                             ("elasticnet", "saga"), ("l2", "liblinear")])
def test_new_spelling_fits_the_same_model_without_warnings(data, penalty, solver):
    X, y = data
    legacy, _ = _fit(LEGACY[penalty], X, y, solver)
    new, caught = _fit(penalty_kwargs(penalty, LEGACY[penalty].get("l1_ratio")), X, y, solver)
    np.testing.assert_array_equal(new.coef_, legacy.coef_)
    np.testing.assert_array_equal(new.intercept_, legacy.intercept_)
    np.testing.assert_array_equal(new.n_iter_, legacy.n_iter_)
    assert caught == []


def test_legacy_spelling_is_kept_before_scikit_learn_1_8(monkeypatch):
    monkeypatch.setattr(penalty_mod, "SKLEARN_PENALTY_DEPRECATED", False)
    assert penalty_mod.penalty_kwargs("l1") == {"penalty": "l1"}
    assert penalty_mod.penalty_kwargs("elasticnet", 0.4) == {"penalty": "elasticnet", "l1_ratio": 0.4}
    monkeypatch.setattr(penalty_mod, "SKLEARN_PENALTY_DEPRECATED", True)
    assert penalty_mod.penalty_kwargs("l1") == {"l1_ratio": 1.0}
    assert penalty_mod.penalty_kwargs("l2") == {"l1_ratio": 0.0}
    assert penalty_mod.penalty_kwargs("elasticnet", 0.4) == {"l1_ratio": 0.4}


def test_unmapped_penalties_pass_through_and_elasticnet_needs_a_ratio():
    assert penalty_kwargs(None) == {"penalty": None}            # its 1.8+ form also changes C
    with pytest.raises(ValueError, match="l1_ratio"):
        penalty_kwargs("elasticnet")


def test_version_flag_matches_the_installed_scikit_learn():
    import sklearn
    major, minor = (int(p) for p in sklearn.__version__.split(".")[:2])
    assert SKLEARN_PENALTY_DEPRECATED == ((major, minor) >= (1, 8))


def test_stages_fit_without_penalty_warnings():
    """The tuned GLASS stage (l1 / l2 / elasticnet trials) and the baseline stage."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run = fit_glass_stage1(tune_hyperparameters=True, n_trials=4, tune_cv_folds=3, cv_folds=3)
        df = make_bank_frame(n=300)
        with contextlib.redirect_stdout(io.StringIO()):
            LRStage().fit(df[LABEL_FREE_FEATURES], df["y"])
    assert run.stage.tuning_trials["penalty"].nunique() >= 2      # several spellings exercised
    assert [w for w in caught if "_logistic" in w.filename] == []


@pytest.mark.parametrize("cap, expected", [(60, "activated"), (1, "unstable"), (60, "probability drift")])
def test_production_full_fit_requires_matched_stability(cap, expected, monkeypatch):
    from sklearn.exceptions import ConvergenceWarning
    from glass_pipeline.lr import CalibratedLRStage

    X = StandardScaler().fit_transform(np.random.default_rng(42).normal(size=(600, 3)))
    y = np.zeros(600, dtype=int)
    y[:12] = 1
    model = LogisticRegression(solver="saga", class_weight="balanced", random_state=42, max_iter=cap)
    stage = CalibratedLRStage(stabilize_balanced_saga=True)
    if expected == "probability drift":
        import glass_pipeline.lr.lr_stage_calibrated as production

        fit_corrected = production.fit_balanced_saga

        def shift_double_cap(estimator, matrix, labels):
            fitted = fit_corrected(estimator, matrix, labels)
            if estimator.max_iter == 2 * cap:
                fitted.intercept_ += 0.1
            return fitted

        monkeypatch.setattr(production, "fit_balanced_saga", shift_double_cap)
    with pytest.warns(ConvergenceWarning):
        if expected != "activated":
            with pytest.raises(ValueError, match="stability check"):
                stage._fit_standardized_full_model(model, X, y)
        else:
            fitted = stage._fit_standardized_full_model(model, X, y)
            assert fitted.class_weight is None and model.class_weight == "balanced"
            assert stage.saga_full_fit_["activated"]
            assert stage.saga_full_fit_["max_probability_change"] <= 0.001


def test_opt_in_preserves_converged_full_and_oof_scores():
    ordinary = fit_glass_stage1(cv_folds=3)
    requested = fit_glass_stage1(cv_folds=3, stabilize_balanced_saga=True)
    assert "stabilize_balanced_saga" not in ordinary.stage.config_dict()
    assert requested.stage.config_dict()["saga_full_fit"]["activated"] is False
    np.testing.assert_array_equal(requested.stage.model.coef_, ordinary.stage.model.coef_)
    np.testing.assert_array_equal(requested.stage.proba_train_oof, ordinary.stage.proba_train_oof)


@pytest.mark.realdata
def test_pinned_production_lr_full_fit_nonactivation():
    """Authoritative local check. Read the pinned fitted model, without scoring test rows."""
    from feature_research.frozen_references import BANK_ROOT, PINS_FILE
    from glass_pipeline.lr.artifacts import load_artifact
    from shared.pinned_artifacts import pinned_path

    artifact = load_artifact(str(pinned_path("stage1.lr", pins_file=BANK_ROOT / PINS_FILE)))
    model = artifact["base_model"]
    assert isinstance(artifact["scaler"], StandardScaler)
    assert artifact["scaler"].with_mean and artifact["scaler"].with_std
    assert model.solver == "saga" and model.class_weight == "balanced"
    assert not artifact["config"].get("stabilize_balanced_saga", False)
    assert 0 < model.n_iter_.max() < model.max_iter == 5000
    print(f"Pinned full LR converged at {model.n_iter_.max()} of {model.max_iter} iterations")


def test_activated_full_fit_keeps_original_outer_and_inner_lr(monkeypatch):
    import pandas as pd
    import glass_pipeline.lr.lr_stage_calibrated as production
    from shared.stage1 import oof_calibration
    from sklearn.exceptions import ConvergenceWarning

    X = pd.DataFrame(np.random.default_rng(42).normal(size=(600, 3)),
                     columns=["a", "b", "c"])
    y = pd.Series(np.arange(len(X)) < 12, index=X.index, name="y").astype(int)

    def capped_lr(**kwargs):
        return LogisticRegression(**{**kwargs, "max_iter": 60})

    # Fit real clones in one process so every outer and inner fit is observed.
    fit_on = oof_calibration._fit_on
    fold_sizes = []

    def observe_fit(base, design):
        fitted = fit_on(base, design)
        assert fitted.C == 1.0 and fitted.class_weight == "balanced"
        fold_sizes.append(len(design.y_train))
        return fitted

    calibrate = production.calibrate_oof

    def serial_calibration(*args, **kwargs):
        return calibrate(*args, **{**kwargs, "n_jobs": 1})

    monkeypatch.setattr(production, "LogisticRegression", capped_lr)
    monkeypatch.setattr(production, "calibrate_oof", serial_calibration)
    monkeypatch.setattr(oof_calibration, "_fit_on", observe_fit)
    stage = production.CalibratedLRStage(tune_hyperparameters=False, cv_folds=2,
                                         stabilize_balanced_saga=True)
    with pytest.warns(ConvergenceWarning):
        stage.fit(X, y)

    assert stage.saga_full_fit_["activated"] is True
    assert stage.model.C == 25.0 and stage.model.class_weight is None
    assert sorted(fold_sizes) == [150] * 4 + [300] * 2
