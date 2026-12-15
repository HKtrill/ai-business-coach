"""
blackbox_pipeline.models.mlp.stage

Stage 1 orchestration — the calibrated MLP stage.

Mirrors the GLASS ``CalibratedLRStage`` protocol step for step:

0. ``StandardScaler`` fitted on the full training split.
1. Optuna tuning, objective = mean CV ROC-AUC. Training only.
2. Final MLP fitted on the full training split with the best parameters.
3. Probability calibration via ``shared.stage1.oof_calibration`` (shared with GLASS).
4. Decision threshold from OUT-OF-FOLD calibrated probabilities, F2 sweep over
   the same grid GLASS uses.
5. Reporting via ``shared.metrics`` (``compute_metrics`` / ``metrics_table``),
   the same implementation GLASS uses.

Notes
-----
This module composes; it does not compute. Every numerical step lives in
:mod:`~.estimator`, :mod:`~.tuning`, :mod:`~.calibration`, :mod:`~.thresholds`
or :mod:`~.evaluation`.

Train/test protocol: ``fit`` takes the training split and nothing else. The
scaler, the hyperparameters, the calibrator and the threshold are all derived
from it. The only method that accepts test data is ``to_stage_output``, which
scores it and fits nothing.

PR 33: ``fit`` now also records ``train_fold_id`` and ``y_train_``, and
``to_stage_output`` emits the shared ``StageOutput`` contract — the same object
GLASS emits, so Stage 4 joins the arms on the index rather than on position.

PR 36 (audit F3/F4): the tuning folds and the out-of-fold probabilities refit
the target encodings (given ``X_train_raw``) and the scaler on each fold's
training rows, through ``shared.stage1.crossfit`` — the same folds and the
same code as GLASS. Step 0's full-train scaler is unchanged and still serves
the final model, the calibrator and test scoring.

PR 36 (audit F16/F19): steps 3-4 run through ``shared.stage1.oof_calibration``,
the routine GLASS uses — nested out-of-fold family selection by Brier (per
outer fold for the out-of-fold output, over all rows for the final model),
per-fold preprocessing inside every calibration fold, and a final calibrator
fitted on out-of-fold scores and applied to the full-train MLP.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from shared.features.fitting import rows_sha256
from shared.features.schemas import STAGE1_CONTRACT, check_frame
from shared.stage1.crossfit import build_fold_designs, preprocessing_record
from shared.stage1.oof_calibration import (STAGE1_CALIBRATION_FAMILY, Stage1CalibratedModel,
                                           calibrate_oof)
from shared.stage_io import (
    THRESHOLD_SOURCES,
    StageOutput,
    fold_assignment,
)

from .config import Stage1MLPConfig
from .estimator import Stage1MLPClassifier
from .features import STAGE1_FEATURES, check_labels, select_features
from .evaluation.metrics import metrics_table as _metrics_table
from .thresholds import optimize_threshold_cv
from .tuning import params_to_kwargs, tune_stage1_mlp_auc

__all__ = ["CalibratedStage1MLP"]


class CalibratedStage1MLP:
    """
    Optuna (ROC-AUC) → final fit → calibration → CV F2 threshold.

    Parameters
    ----------
    calibration_method : {'sigmoid', 'isotonic', 'auto'}, default 'sigmoid'
        The shared Stage 1 family by default (PR 39, Step 2A); ``'auto'`` is
        for diagnostics only.
        See :class:`~.config.Stage1MLPConfig`.
    cv_folds : int, default 10
        Folds for tuning, calibration and the out-of-fold probabilities.
    n_trials : int, default 100
        Optuna trials.
    random_state : int, default 42
        Seed for Optuna, every split and every fit.
    max_epochs : int, default 200
        Epoch ceiling for a single MLP fit.
    patience : int, default 15
        Early-stopping patience.
    n_jobs : int, default -1
        Parallelism for ``cross_val_predict``.
    config : Stage1MLPConfig, optional
        A ready-made config. When given it wins outright: every loose keyword
        above and every ``config_overrides`` entry is ignored, silently and
        without error. Pass one or the other, not both.
    **config_overrides
        Any other ``Stage1MLPConfig`` field (``val_fraction``,
        ``threshold_beta``, ``threshold_grid``, ``verbose``, ``strict_oof``).
        An unknown name raises ``TypeError`` from the dataclass.

    Attributes
    ----------
    scaler : sklearn.preprocessing.StandardScaler or None
        Fitted on the training split.
    model : Stage1MLPClassifier or None
        The final MLP.
    calibrated_model : estimator or None
        The calibrator wrapping ``model``.
    best_params : dict
        Winning Optuna parameters.
    best_cv_roc_auc : float or None
        Mean CV ROC-AUC of the winning trial.
    tuning_trials : pandas.DataFrame or None
        One row per Optuna trial.
    calibration_method : str
        The method actually used — GLASS's pick when ``'auto'`` was requested.
        ``self.config.calibration_method`` still holds the REQUEST, so after a
        fit with ``'auto'`` the two disagree on purpose. Report this one.
    calibration_metrics : dict
        GLASS's calibration diagnostics.
    optimal_threshold : float
        Operating point from the in-stage F2 sweep. 0.5 until fitted.
    cv_f2 : float or None
        F2 at that threshold, on out-of-fold probabilities.
    threshold_sweep : pandas.DataFrame or None
        The full in-stage sweep.
    proba_train_oof : pandas.Series or None
        Training out-of-fold calibrated ``P(y = 1)``.
    oof_provenance_ : str or None
        What the leakage guard found. See :mod:`~.calibration`.
    feature_names_ : list of str
        ``STAGE1_FEATURES``.
    fitted : bool
        Whether ``fit`` has completed.

    Notes
    -----
    Constructor arguments are kept as loose keywords, matching the original
    class, so existing notebook cells run unchanged. The config fields are also
    mirrored onto the instance for the same reason — cells read
    ``stage1.cv_folds`` and ``stage1.calibration_method`` directly.

    Examples
    --------
    >>> stage = CalibratedStage1MLP(cv_folds=10, n_trials=100).fit(
    ...     X_train, y_train, X_train_raw=X_train_raw)   # raw rows X_train was engineered from
    >>> proba = stage.predict_proba(X_test)
    >>> pred = stage.predict(X_test)          # at stage.optimal_threshold
    """

    def __init__(
        self,
        calibration_method: str = STAGE1_CALIBRATION_FAMILY,   # the shared Stage 1 policy
        cv_folds: int = 10,
        n_trials: int = 100,
        random_state: int = 42,
        max_epochs: int = 200,
        patience: int = 15,
        n_jobs: int = -1,
        *,
        config: Optional[Stage1MLPConfig] = None,
        **config_overrides,
    ) -> None:
        if config is not None:
            self.config = config
        else:
            self.config = Stage1MLPConfig(
                calibration_method=calibration_method,
                cv_folds=cv_folds,
                n_trials=n_trials,
                random_state=random_state,
                max_epochs=max_epochs,
                patience=patience,
                n_jobs=n_jobs,
                **config_overrides,
            )

        # Mirrored onto the instance for backward compatibility: existing cells
        # read stage1.cv_folds, stage1.calibration_method and so on directly.
        self.calibration_method = self.config.calibration_method
        self.cv_folds = self.config.cv_folds
        self.n_trials = self.config.n_trials
        self.random_state = self.config.random_state
        self.max_epochs = self.config.max_epochs
        self.patience = self.config.patience
        self.n_jobs = self.config.n_jobs

        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[Stage1MLPClassifier] = None
        self.calibrated_model = None
        self.best_params: Dict = {}
        self.best_cv_roc_auc: Optional[float] = None
        self.tuning_trials: Optional[pd.DataFrame] = None
        self.calibration_metrics: Dict = {}
        self.optimal_threshold: float = 0.5
        self.cv_f2: Optional[float] = None
        self.threshold_sweep: Optional[pd.DataFrame] = None
        self.proba_train_oof: Optional[pd.Series] = None
        self.train_fold_id: Optional[pd.Series] = None
        self.y_train_: Optional[pd.Series] = None
        self.oof_provenance_: Optional[str] = None
        self.oof_preprocessing_: Optional[Dict] = None
        self.calibration_oof_: Optional[Dict] = None      # family -> OOF Series
        self.calibration_fold_family_: Optional[Dict] = None  # outer fold -> family
        # The whole OOFCalibration, in memory only (never saved): the PR 39
        # Step 2A evidence reads its base scores and per-fold inner Briers.
        self.calibration_result_ = None
        self.feature_names_ = list(STAGE1_FEATURES)
        # PR 47 Step 2B: corrected (as-of) fits only.
        self.feature_state_ = None
        self.fixed_params_: Optional[Dict] = None
        self.calibration_fit_warnings_: Optional[list] = None
        self.fitted = False

    #: How ``optimal_threshold`` was chosen after a plain ``fit``.
    THRESHOLD_SOURCE = "in_stage_f2_cv"

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        *,
        X_train_raw: Optional[pd.DataFrame] = None,
        make_engineer=None,
        fixed_params: Optional[Dict] = None,
    ) -> "CalibratedStage1MLP":
        """
        Run the five-step protocol on the training split.

        Parameters
        ----------
        X_train : pandas.DataFrame
            Exactly the ``STAGE1_FEATURES`` columns. Unscaled — the scaler is
            fitted here.
        y_train : pandas.Series
            Binary labels, indexed identically to ``X_train``.
        X_train_raw : pandas.DataFrame, optional
            The raw training rows ``X_train`` was engineered from. Required
            for the target-encoded features, which every cross-validation
            refits per fold from these rows (audit F3).
        make_engineer : callable, optional
            PR 47 Step 2B. The per-fold feature engineer. A corrected pool's
            ``FittingPool.stage1_engineer(stopping=EarlyStoppingSplit(...))``
            builds every fold's, inner fold's and the full fit's as-of
            features from the pool's history-only rows plus that fit's
            GRADIENT rows, and its scaler from the gradient rows: the
            learner's early-stopping labels reach neither (encoder-isolated
            stopping, PR 44 R2). ``X_train`` must then hold the corrected
            ``stage1-features`` 3.0.0 columns.
        fixed_params : dict, optional
            PR 47 Step 2B. The registered Optuna-space parameters; no search.

        Returns
        -------
        CalibratedStage1MLP
            ``self``, fitted.

        Raises
        ------
        ValueError
            If the features are not exactly ``STAGE1_FEATURES``, if ``X`` and
            ``y`` differ in length or index, if ``y`` is not binary 0/1, or if
            target-encoded features arrive without ``X_train_raw``.
        CalibrationLeakageError
            If the calibrator is prefit and ``strict_oof`` is True.
        """
        cfg = self.config
        corrected = getattr(make_engineer, "builder", None) is not None
        if corrected:
            X = check_frame(X_train, STAGE1_CONTRACT)
            self.feature_names_ = list(STAGE1_CONTRACT["features"])
        else:
            X = select_features(X_train)

        y_train = check_labels(X, y_train)

        # Folds with per-fold encoders and scaler, shared by tuning and OOF.
        designs = build_fold_designs(
            X, y_train, cv_folds=cfg.cv_folds, random_state=cfg.random_state,
            X_raw=X_train_raw, make_engineer=make_engineer,
        )
        self.oof_preprocessing_ = preprocessing_record(X_train_raw, make_engineer)

        # 0. Scaler — training split only (final model, calibrator, test). With
        #    encoder-isolated stopping: the full fit's gradient rows only.
        scaler_rows = None
        if corrected:
            self.feature_state_ = make_engineer().fit(X_train_raw, y_train)
            scaler_rows = self.feature_state_.scaler_rows_
        self.scaler = StandardScaler().fit(X if scaler_rows is None else X.iloc[scaler_rows])
        X_scaled = self.scaler.transform(X)

        cv = StratifiedKFold(
            n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state
        )

        # 1. Hyperparameter tuning (none for registered settings, PR 47).
        if fixed_params is not None:
            self.fixed_params_ = dict(fixed_params)
            self.best_params, self.best_cv_roc_auc, self.tuning_trials = dict(fixed_params), None, None
        else:
            if cfg.verbose:
                print("🧠 Tuning MLP — Optuna (ROC-AUC)")
            self.best_params, self.best_cv_roc_auc, self.tuning_trials = (
                tune_stage1_mlp_auc(
                    X_scaled, y_train, cv, cfg.n_trials,
                    cfg.estimator_fixed_kwargs, cfg.random_state,
                    verbose=cfg.verbose, folds=designs,
                )
            )
            if cfg.verbose:
                print(f"   best CV ROC-AUC: {self.best_cv_roc_auc:.4f}")

        # 2. Final model on the full training split.
        self.model = Stage1MLPClassifier(
            **params_to_kwargs(self.best_params, **cfg.estimator_fixed_kwargs)
        )
        self.model.fit(X_scaled, y_train)
        stopping = getattr(self.feature_state_, "stopping_rows_", None)
        if corrected and stopping is not None and not np.array_equal(self.model.stopping_rows_, stopping):
            raise AssertionError("the full MLP fit's early-stopping rows are not the rows its encoder and "
                                 "scaler excluded")

        # 3-4. Calibration (shared with GLASS): nested out-of-fold family
        #      selection, per-fold preprocessing in every calibration fold, and
        #      the out-of-fold calibrated probabilities.
        if cfg.verbose:
            print("🔧 Calibrating (nested out-of-fold)")
        calibration = calibrate_oof(
            self.model, designs, X, y_train,
            cv_folds=cfg.cv_folds, random_state=cfg.random_state,
            method=cfg.calibration_method, X_raw=X_train_raw,
            n_jobs=cfg.n_jobs, strict=cfg.strict_oof, make_engineer=make_engineer,
        )
        self.calibration_fit_warnings_ = list(calibration.fit_warnings)
        self.calibration_method = calibration.method
        self.calibration_metrics = calibration.metrics
        self.calibration_oof_ = dict(calibration.calibrated_oof)
        self.calibration_fold_family_ = dict(calibration.fold_family)
        self.calibration_result_ = calibration
        self.calibrated_model = Stage1CalibratedModel(
            self.model, calibration.calibrator, calibration.method)
        self.oof_provenance_ = calibration.provenance

        # 4. Threshold from out-of-fold calibrated probabilities.
        if cfg.verbose:
            print("🎯 Optimizing threshold on the OOF probabilities")
        self.proba_train_oof = calibration.proba_oof.rename("stage1_proba_oof")
        self.train_fold_id = fold_assignment(
            y_train, cv_folds=cfg.cv_folds, random_state=cfg.random_state,
            index=X_train.index,
        )
        self.y_train_ = y_train.copy()
        self.optimal_threshold, self.cv_f2, self.threshold_sweep = (
            optimize_threshold_cv(
                y_train, self.proba_train_oof,
                beta=cfg.threshold_beta, grid_spec=cfg.threshold_grid,
            )
        )
        if cfg.verbose:
            print(f"   Optimal threshold (CV): {self.optimal_threshold:.4f}")
            print(f"   CV F2-score:            {self.cv_f2:.4f}")
            print(f"   OOF provenance:         {self.oof_provenance_}")

        self.fitted = True
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------
    def predict_proba(self, X: pd.DataFrame) -> pd.Series:
        """
        Calibrated ``P(y = 1)``.

        Parameters
        ----------
        X : pandas.DataFrame
            Exactly the ``STAGE1_FEATURES`` columns, unscaled.

        Returns
        -------
        pandas.Series
            Named ``stage1_proba``, indexed like ``X``.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        """
        self._check_fitted()
        X_sel = self._select(X)
        proba = self.calibrated_model.predict_proba(self.scaler.transform(X_sel))[:, 1]
        return pd.Series(proba, index=X.index, name="stage1_proba")

    def predict(self, X: pd.DataFrame, threshold: Optional[float] = None) -> pd.Series:
        """
        Hard labels at the tuned threshold.

        Parameters
        ----------
        X : pandas.DataFrame
            Exactly the ``STAGE1_FEATURES`` columns, unscaled.
        threshold : float, optional
            Override the operating point. Defaults to ``optimal_threshold``.

        Returns
        -------
        pandas.Series of int8
            Named ``stage1_pred``, indexed like ``X``.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        """
        t = self.optimal_threshold if threshold is None else threshold
        return (self.predict_proba(X) >= t).astype("int8").rename("stage1_pred")

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def metrics_table(self, y_true, proba, label: str) -> pd.DataFrame:
        """
        Metrics at 0.50 and at the CV threshold.

        Parameters
        ----------
        y_true : array-like
            Binary labels.
        proba : array-like
            Predicted ``P(y = 1)``.
        label : str
            Row-label prefix, e.g. ``"test"``.

        Returns
        -------
        pandas.DataFrame
            Two rows, labelled ``"{label} @ 0.50"`` and
            ``"{label} @ {optimal_threshold:.2f}"``.

        Raises
        ------
        RuntimeError
            If called before ``fit``.

        Notes
        -----
        The in-stage grid stops at 0.49, so the two thresholds never share a
        two-decimal row label.
        """
        self._check_fitted()
        return _metrics_table(
            y_true, proba, label,
            thresholds=(0.5, self.optimal_threshold),
            calibration_method=self.calibration_method,
        )

    def describe(self) -> Dict:
        """
        One-line summary of the fitted stage, for the notebook and write-up.

        Returns
        -------
        dict
            Architecture (``layers``, ``trainable_params``, ``best_epoch``), the
            winning Optuna parameters, ``best_cv_roc_auc``,
            ``calibration_method``, ``optimal_threshold``, ``cv_f2`` and
            ``oof_provenance``.

        Raises
        ------
        RuntimeError
            If called before ``fit``.
        """
        self._check_fitted()
        sizes = [len(STAGE1_FEATURES), *self.model.hidden_layer_sizes, 1]
        return {
            "layers": " → ".join(map(str, sizes)),
            "trainable_params": self.model.n_trainable_params_,
            **self.best_params,
            "best_epoch": self.model.best_epoch_,
            "best_cv_roc_auc": round(self.best_cv_roc_auc, 4),
            "calibration_method": self.calibration_method,
            "optimal_threshold": self.optimal_threshold,
            "cv_f2": round(self.cv_f2, 4),
            "oof_provenance": self.oof_provenance_,
        }

    # ------------------------------------------------------------------
    # Stage 4 handoff
    # ------------------------------------------------------------------
    def to_stage_output(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        *,
        threshold: Optional[float] = None,
        threshold_source: Optional[str] = None,
        metrics_test: Optional[Dict] = None,
    ) -> StageOutput:
        """
        Emit the shared cascade contract for Stage 4.

        Parameters
        ----------
        X_test : pandas.DataFrame
            Test split, exactly ``STAGE1_FEATURES``. Scored here, never fitted.
        y_test : pandas.Series
            Test labels, indexed like ``X_test``.
        threshold : float, optional
            Operating point to record. Defaults to ``optimal_threshold``.
        threshold_source : str, optional
            A key of ``THRESHOLD_SOURCES``. Required when ``threshold`` differs
            from ``optimal_threshold``. The contract will not let an
            overridden threshold be passed off as the in-stage one, nor any
            threshold of this stage be declared cross-fitted (audit F33).
        metrics_test : dict, optional
            Held-out metrics to carry along.

        Returns
        -------
        StageOutput

        Raises
        ------
        ValueError
            If ``threshold`` differs from ``optimal_threshold`` without a
            ``threshold_source``, or with the in-stage source; or if
            ``threshold_source`` is a cross-fitted source (audit F33).

        Notes
        -----
        This is the only method on the stage that accepts test data, and it
        uses it for scoring alone.

        PR 36 (audit F33): ``threshold_source`` was recorded as given. The
        in-stage threshold, chosen on all training labels, could be declared
        ``'nested_per_fold'``, which lets ``StageOutput.train_decisions_oof``
        release contaminated train-side decisions without the opt-in; and an
        overridden threshold could be labelled ``'in_stage_f2_cv'``. This stage
        selects one threshold on all training labels and has no per-fold
        thresholds, so a cross-fitted source is refused outright.
        """
        self._check_fitted()
        t = self.optimal_threshold if threshold is None else float(threshold)
        overridden = abs(t - self.optimal_threshold) > 1e-12
        if threshold_source is None:
            if overridden:
                raise ValueError(
                    f"threshold={t} differs from optimal_threshold="
                    f"{self.optimal_threshold}; say how it was chosen via "
                    f"threshold_source (one of {sorted(THRESHOLD_SOURCES)})."
                )
            threshold_source = self.THRESHOLD_SOURCE
        elif threshold_source == self.THRESHOLD_SOURCE and overridden:
            raise ValueError(
                f"threshold_source={threshold_source!r} names the in-stage F2 "
                f"sweep, which chose optimal_threshold={self.optimal_threshold}; "
                f"threshold={t} was chosen another way. Name that source "
                "instead (audit F33)."
            )
        elif THRESHOLD_SOURCES.get(threshold_source):
            raise ValueError(
                f"threshold_source={threshold_source!r} declares the threshold "
                "cross-fitted with respect to the training rows, but this stage "
                "selects one threshold on all training labels and has no per-fold "
                "thresholds. Build Stage 4 features from train_proba_oof, or opt "
                "in with train_decisions_oof(allow_contaminated=True) (audit F33)."
            )

        y_test = check_labels(self._select(X_test), y_test)

        return StageOutput(
            stage="stage1",
            arm="blackbox",
            model="calibrated_mlp",
            feature_names=list(self.feature_names_),
            train_proba_oof=self.proba_train_oof,
            test_proba=self.predict_proba(X_test),
            y_train=self.y_train_,
            y_test=y_test,
            train_fold_id=self.train_fold_id,
            threshold=t,
            threshold_source=threshold_source,
            calibration_method=self.calibration_method,
            calibration_requested=self.config.calibration_method,
            oof_provenance=self.oof_provenance_ or "unknown",
            best_params=dict(self.best_params),
            best_cv_score=self.best_cv_roc_auc,
            cv_f2=self.cv_f2,
            threshold_sweep=self.threshold_sweep,
            calibration_metrics=dict(self.calibration_metrics),
            metrics_test=dict(metrics_test or {}),
            config={**self.config.to_dict(), "oof_preprocessing": self.oof_preprocessing_},
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    def _select(self, X: pd.DataFrame) -> pd.DataFrame:
        """The fitted contract's columns: corrected (exact order, finite) or historical."""
        if self.feature_state_ is not None:
            return check_frame(X, STAGE1_CONTRACT)
        return select_features(X)

    def transform_rows(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """
        PR 47 Step 2B: corrected features of raw training-population rows from
        the stage's feature state (contact days authenticated, ineligible rows refused).
        """
        if self.feature_state_ is None:
            raise ValueError("historical MLP stage: no corrected feature state")
        return self.feature_state_.transform(X_raw)

    def predict_proba_rows(self, X_raw: pd.DataFrame) -> pd.Series:
        """Calibrated probabilities of raw training-population rows (contact days authenticated)."""
        return self.predict_proba(self.transform_rows(X_raw))

    def transform_new_rows(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """New rows: the fitted serving builder (the state a v4.0 artifact persists)."""
        if self.feature_state_ is None:
            raise ValueError("historical MLP stage: no corrected feature state")
        return self.feature_state_.serve(X_raw)

    def predict_proba_new_rows(self, X_raw: pd.DataFrame) -> pd.Series:
        return self.predict_proba(self.transform_new_rows(X_raw))

    def corrected_fit_record(self) -> Dict:
        """Selected epoch, seeds, populations and feature-state identity of a corrected fit."""
        self._check_fitted()
        if self.feature_state_ is None:
            raise ValueError("historical MLP stage: no corrected fit record")
        state, m = self.feature_state_, self.model
        idx = self.y_train_.index
        out = {"fixed_params": self.fixed_params_, "best_epoch": int(m.best_epoch_),
               "best_val_roc_auc": float(m.best_val_roc_auc_), "epochs_run": int(len(m.history_)),
               "seeds": {"random_state": int(m.random_state),
                         "split_seed": int(m.random_state if m.split_seed is None else m.split_seed)},
               "fitting_rows": int(len(idx)), "fitting_rows_sha256": rows_sha256(np.sort(np.asarray(idx))),
               "feature_state": state.identity(), "oof_preprocessing": self.oof_preprocessing_,
               "calibration_fit_warnings": self.calibration_fit_warnings_}
        if state.stopping is not None:
            out.update(gradient_rows_sha256=rows_sha256(np.sort(np.asarray(idx[m.gradient_rows_]))),
                       stopping_rows_sha256=rows_sha256(np.sort(np.asarray(idx[m.stopping_rows_]))))
        return out

    def _check_fitted(self) -> None:
        """Raise ``RuntimeError`` if ``fit`` has not run."""
        if not self.fitted:
            raise RuntimeError("Call fit() first.")

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        state = "fitted" if self.fitted else "not fitted"
        auc = f", cv_auc={self.best_cv_roc_auc:.4f}" if self.fitted else ""
        return (
            f"CalibratedStage1MLP({state}, "
            f"calibration='{self.calibration_method}', "
            f"threshold={self.optimal_threshold:.3f}{auc})"
        )
