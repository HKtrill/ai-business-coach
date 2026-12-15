"""
lr.lr_stage_calibrated
======================
Production LR stage — Optuna tuning → calibration → CV threshold optimisation.

Extends BaseLRStage; only defines what is genuinely different:
  - calibrated_model, best_params, calibration_metrics, optimal_threshold
  - fit()  — Optuna search + CalibratedClassifierCV + CV threshold sweep
  - predict_proba() override — routes through calibrated_model, not base model
  - predict() override — uses optimal_threshold instead of 0.5
  - evaluate() override — richer metrics + 2x2 plot + caches X/y for save()
  - save() — full calibrated artifact via artifacts.save_artifact

PR 33 changes
-------------
* ``proba_train_oof`` is now KEPT. It was already being computed inside the
  threshold sweep and thrown away; what got persisted as ``train_predictions``
  was ``predict_proba(X_train)``, which routes through a calibrator fitted on
  all of X_train, so every training row scored itself. Stage 4 would have seen
  a GLASS column that is sharper on train than it can ever be at test, next to
  an honestly-degraded MLP column, and concluded LR was the more reliable arm.
* ``tuning_trials``, ``best_cv_roc_auc``, ``cv_f2`` and ``threshold_sweep`` are
  kept rather than printed and dropped.
* ``calibration_requested`` preserves the request, which used to be destroyed
  by writing the winner back over ``self.calibration_method``.
* Tuning now matches the MLP arm exactly: 10 folds, MedianPruner(5, 2)
  (previously 5 folds, MedianPruner(10, 1)). Same folds, same pruner, same
  100-trial budget, so ``best_cv_roc_auc`` is comparable across arms. The
  settings are explicit arguments (``tune_cv_folds``,
  ``pruner_startup_trials``, ``pruner_warmup_steps``) and recorded in the
  artifact config. Pass 5 / 10 / 1 to reproduce pre-PR-33 runs.
* ``to_stage_output()`` emits the shared cascade contract.

PR 36 changes (audit F3 / F4 / F18)
-----------------------------------
* Every cross-validation inside ``fit`` — the Optuna folds and the OOF
  probabilities — now refits the learned preprocessing on each fold's
  training rows (``shared.stage1.crossfit``): the ``LRFeatureEngineer`` target
  encodings when ``X_train_raw`` is passed (F3), and the ``StandardScaler``
  always (F4). Previously both were fitted once on the whole training split,
  so a held-out row's own label reached its OOF score through
  the two target encodings (now ``subscribe_rate_by_euribor_bin`` /
  ``subscribe_rate_by_dow_month``).
* ``fit`` refuses target-encoded inputs without ``X_train_raw``.
* The full-train fit (features, scaler, model, calibrator) is unchanged and
  still scores the test split.
* Labels are validated with the MLP's ``check_labels`` (binary 0/1, aligned).
* The penalty goes through ``lr.penalty.penalty_kwargs`` (same model, no
  scikit-learn 1.8+ deprecation warnings).

PR 36 calibration (audit F16 / F19)
-----------------------------------
* Calibration now runs through ``shared.stage1.oof_calibration`` (both arms):
  sigmoid vs isotonic is chosen by Brier on NESTED out-of-fold probabilities
  (F16; previously in-sample) — per outer fold, from that fold's training rows
  only, for the out-of-fold output; over all training rows for the final
  model. Every calibration fold refits the encoders and scaler on its own
  training rows (F19), and the final calibrator is fitted on out-of-fold base
  scores and applied to the full-train model.
* ``calibrated_model`` is a ``Stage1CalibratedModel`` (full-train LR + one
  calibrator) instead of a 10-member ``CalibratedClassifierCV`` ensemble;
  ``predict_proba`` takes the same scaled features.
* ``calibration_metrics`` keep their keys, now measured out of fold, plus
  ``brier_oof_sigmoid`` / ``brier_oof_isotonic``, ``selection`` (final
  model), ``oof_selection`` and ``oof_family_by_fold`` (out-of-fold output).
  ``calibration_method`` is the final model's family.
"""

import numpy as np
import pandas as pd
import warnings
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from typing import Dict, Optional, Tuple

from .base_stage  import BaseLRStage
from .penalty     import fit_balanced_saga, penalty_kwargs
from .tuning      import run_optuna_tuning
from .evaluation  import compute_metrics, plot_evaluation
from .artifacts   import save_artifact

from shared.stage_io import StageOutput, fold_assignment
from shared.thresholds import optimize_threshold_cv
from shared.stage1.crossfit import build_fold_designs, preprocessing_record
from shared.stage1.oof_calibration import (STAGE1_CALIBRATION_FAMILY, Stage1CalibratedModel,
                                           calibrate_oof)
from shared.stage1.labels import check_labels
from shared.metrics import metrics_table as _metrics_table


class CalibratedLRStage(BaseLRStage):
    """
    Production LR stage: Optuna tuning + probability calibration + CV threshold.

    predict_proba() routes through calibrated_model.
    predict() uses optimal_threshold (CV-optimised for F2), not 0.5.
    save() writes the full calibrated artifact consumed by the GLASS Arbiter loader.

    Attributes
    ----------
    proba_train_oof : pandas.Series or None
        Training OUT-OF-FOLD calibrated P(y=1). This — not
        ``predict_proba(X_train)`` — is what Stage 4 must consume.
    train_fold_id : pandas.Series or None
        Which fold each training row was held out in.
    calibration_method : str
        The family actually selected.
    calibration_requested : str
        What was asked for, preserved across the fit.
    """

    #: How ``optimal_threshold`` was chosen. See shared.stage_io.THRESHOLD_SOURCES.
    THRESHOLD_SOURCE = "in_stage_f2_cv"

    def __init__(
        self,
        tune_hyperparameters: bool = True,
        calibration_method: str = STAGE1_CALIBRATION_FAMILY,   # the shared Stage 1 policy
        optimize_threshold: bool = True,
        cv_folds: int = 10,
        n_trials: int = 100,
        random_state: int = 42,
        tune_cv_folds: int = 10,          # matches Stage1MLPConfig.cv_folds
        pruner_startup_trials: int = 5,   # matches MLP MedianPruner(5, 2)
        pruner_warmup_steps: int = 2,
        threshold_beta: float = 2.0,
        threshold_grid: Tuple[float, float, float] = (0.05, 0.50, 0.01),
        stabilize_balanced_saga: bool = False,
    ) -> None:
        super().__init__(random_state=random_state)

        # Config
        self.tune_hyperparameters  = tune_hyperparameters
        self.calibration_requested = calibration_method
        self.calibration_method    = calibration_method   # mutated to winner in fit()
        self.optimize_threshold    = optimize_threshold
        self.cv_folds              = cv_folds
        self.n_trials              = n_trials
        self.tune_cv_folds         = tune_cv_folds
        self.pruner_startup_trials = pruner_startup_trials
        self.pruner_warmup_steps   = pruner_warmup_steps
        self.threshold_beta        = threshold_beta
        self.threshold_grid        = threshold_grid
        self.stabilize_balanced_saga = stabilize_balanced_saga
        self.saga_full_fit_ = None

        # PR 47 Step 2B: a corrected (as-of) fit records its fixed settings, its
        # feature contract and the fitted feature state that serves new rows.
        self.fixed_params_: Optional[Dict] = None
        self.feature_state_ = None
        self.calibration_fit_warnings_: Optional[list] = None
        self.full_fit_warnings_: Optional[list] = None

        # Fitted state unique to this stage
        self.calibrated_model    = None
        self.best_params: Dict   = {}
        self.calibration_metrics: Dict = {}
        self.optimal_threshold   = 0.5

        # Kept for Stage 4 and the write-up (previously computed and dropped)
        self.proba_train_oof: Optional[pd.Series]     = None
        self.train_fold_id:   Optional[pd.Series]     = None
        self.threshold_sweep: Optional[pd.DataFrame]  = None
        self.tuning_trials:   Optional[pd.DataFrame]  = None
        self.best_cv_roc_auc: Optional[float]         = None
        self.cv_f2:           Optional[float]         = None
        self.oof_provenance_: Optional[str]           = None
        self.oof_preprocessing_: Optional[Dict]       = None
        self.calibration_oof_: Optional[Dict]         = None   # family -> OOF Series
        self.calibration_fold_family_: Optional[Dict] = None   # outer fold -> family
        # The whole OOFCalibration, in memory only (never saved): the PR 39
        # Step 2A evidence reads its base scores and per-fold inner Briers.
        self.calibration_result_ = None

        # Cached splits for save() — populated in fit() / evaluate()
        self._X_train_full = None
        self._y_train_full = None
        self._X_test_full  = None
        self._y_test_full  = None

    def config_dict(self) -> Dict:
        """Everything needed to reproduce this fit."""
        return {
            "tune_hyperparameters":  self.tune_hyperparameters,
            "calibration_requested": self.calibration_requested,
            "optimize_threshold":    self.optimize_threshold,
            "cv_folds":              self.cv_folds,
            "tune_cv_folds":         self.tune_cv_folds,
            "n_trials":              self.n_trials,
            "pruner_startup_trials": self.pruner_startup_trials,
            "pruner_warmup_steps":   self.pruner_warmup_steps,
            "threshold_beta":        self.threshold_beta,
            "threshold_grid":        tuple(self.threshold_grid),
            "random_state":          self.random_state,
            **({"stabilize_balanced_saga": True, "saga_full_fit": self.saga_full_fit_}
               if self.stabilize_balanced_saga else {}),
            "oof_preprocessing":     self.oof_preprocessing_,
            # PR 47: present only for fixed-settings / corrected fits (historical configs unchanged)
            **({"fixed_params": dict(self.fixed_params_)} if self.fixed_params_ is not None else {}),
            **({"feature_state": self.feature_state_.identity()} if self.feature_state_ is not None else {}),
            **({"fit_warnings": {"full_fits": self.full_fit_warnings_,
                                 "calibration_fits": self.calibration_fit_warnings_}}
               if self.fixed_params_ is not None else {}),
        }

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        *,
        X_train_raw: Optional[pd.DataFrame] = None,
        make_engineer=None,
        fixed_params: Optional[Dict] = None,
    ) -> "CalibratedLRStage":
        """
        Fit on the training split.

        Parameters
        ----------
        X_train : pandas.DataFrame
            The LR features (``engineer_features`` output), unscaled.
        y_train : pandas.Series
            Binary 0/1 labels indexed like ``X_train``.
        X_train_raw : pandas.DataFrame, optional
            The raw training rows ``X_train`` was engineered from. Required
            when ``X_train`` holds target encodings: every cross-validation
            refits them per fold from these rows (audit F3).
        make_engineer : callable, optional
            PR 47 Step 2B. The per-fold feature engineer (``shared.stage1
            .crossfit``); a corrected pool's ``FittingPool.stage1_engineer()``
            makes every fold, inner fold and the full fit use the as-of
            builder with the pool's history-only rows. Its full fit is kept as
            ``feature_state_`` (the state that serves new rows).
        fixed_params : dict, optional
            PR 47 Step 2B. Registered settings (``C``, ``penalty``,
            ``l1_ratio``): no Optuna search is run.
        """
        print("\n" + "=" * 80)
        print("🔧 CALIBRATED LR STAGE: Optuna Tuning (balanced) + Calibration")
        print("=" * 80)

        y_train = check_labels(X_train, y_train)

        # Folds with per-fold encoders and scaler, shared by tuning and OOF.
        designs = build_fold_designs(
            X_train, y_train, cv_folds=self.cv_folds,
            random_state=self.random_state, X_raw=X_train_raw, make_engineer=make_engineer,
        )
        self.oof_preprocessing_ = preprocessing_record(X_train_raw, make_engineer)
        if getattr(make_engineer, "builder", None) is not None:
            self.feature_state_ = make_engineer().fit(X_train_raw, y_train)

        self._X_train_full = X_train.copy()
        self._y_train_full = y_train.copy()
        self.feature_names = list(X_train.columns)

        X_scaled = self._scale_fit_transform(X_train)

        # 1. Hyperparameter tuning
        if fixed_params is not None:
            self.fixed_params_ = dict(fixed_params)
            self.best_params = dict(fixed_params)
            lr_kwargs = dict(
                C=fixed_params["C"], solver="saga",
                max_iter=5000, random_state=self.random_state,
                class_weight="balanced",
                **penalty_kwargs(fixed_params["penalty"], fixed_params.get("l1_ratio")),
            )
            print("\n✅ Registered settings — no hyperparameter search")
        elif self.tune_hyperparameters:
            print("\n" + "=" * 60)
            print("🧠 HYPERPARAMETER TUNING — Optuna (ROC-AUC, balanced)")
            print("=" * 60)
            tune_designs = designs if self.tune_cv_folds == self.cv_folds else (
                build_fold_designs(
                    X_train, y_train, cv_folds=self.tune_cv_folds,
                    random_state=self.random_state, X_raw=X_train_raw, make_engineer=make_engineer,
                )
            )
            params, study, _ = run_optuna_tuning(
                X_scaled, y_train, self.n_trials, self.random_state,
                cv_folds=self.tune_cv_folds,
                pruner_startup_trials=self.pruner_startup_trials,
                pruner_warmup_steps=self.pruner_warmup_steps,
                folds=tune_designs,
            )
            self.best_params     = params
            self.best_cv_roc_auc = float(study.best_value)
            trials = study.trials_dataframe(
                attrs=("number", "value", "params", "state")
            )
            trials.columns = [c.replace("params_", "") for c in trials.columns]
            self.tuning_trials = trials

            lr_kwargs = dict(
                C=params["C"], solver="saga",
                max_iter=5000, random_state=self.random_state,
                class_weight="balanced",
                **penalty_kwargs(params["penalty"], params.get("l1_ratio")),
            )
        else:
            lr_kwargs = dict(
                C=1.0, solver="saga", max_iter=5000,
                random_state=self.random_state, class_weight="balanced",
                **penalty_kwargs("l2"),
            )
            self.best_params = {"C": 1.0, "penalty": "l2", "class_weight": "balanced"}
            print("\n✅ Skipping tuning — using default parameters")

        fold_template = LogisticRegression(**lr_kwargs)
        self.model = self._fit_standardized_full_model(fold_template, X_scaled, y_train)

        # 2. Calibration: nested out-of-fold family selection (F16), per-fold
        #    preprocessing in every calibration fold (F19).
        print("\n" + "=" * 60)
        print("🔧 PROBABILITY CALIBRATION (nested out-of-fold)")
        print("=" * 60)
        calibration = calibrate_oof(
            fold_template, designs, X_train, y_train,
            cv_folds=self.cv_folds, random_state=self.random_state,
            method=self.calibration_requested, X_raw=X_train_raw, make_engineer=make_engineer, n_jobs=-1,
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
        print("   OOF Brier: " + ", ".join(
            f"{f} {b:.6f}" for f, b in calibration.brier_oof.items())
            + f"  ->  final model: {calibration.method}; OOF folds: "
            + calibration.metrics["oof_family_by_fold"])

        # 3. OOF probabilities + threshold optimisation (F2)
        #    The OOF probabilities are KEPT — they are the Stage 4 train feed.
        print("\n🎯 Optimizing threshold on the OOF probabilities...")
        self._fit_threshold_cv(designs, calibration.proba_oof, y_train, X_train.index)

        self.fitted = True
        return self

    def _fit_standardized_full_model(self, model, X_scaled, y):
        """
        The selected full refit. Calibration clones the original fold template.

        With ``stabilize_balanced_saga`` every warning is attributed to the fit
        that emitted it (``full_fit_warnings_``: ``full``, ``corrected`` or
        ``double_cap``) and shown again with that label (PR 47 Step 2B).
        """
        log = self.full_fit_warnings_ = []

        def fit(label, call):
            if not self.stabilize_balanced_saga:
                return call()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                out = call()
            for w in caught:
                log.append({"fit": label, "category": w.category.__name__, "message": str(w.message),
                            "iterations": int(out.n_iter_.max())})
                warnings.warn(f"LR {label} fit: {w.message}", w.category, stacklevel=3)
            return out

        with warnings.catch_warnings():
            warnings.simplefilter("always", ConvergenceWarning)
            warnings.simplefilter("always", RuntimeWarning)
            fit("full", lambda: model.fit(X_scaled, y))
            if not self.stabilize_balanced_saga:
                return model
            iterations = int(model.n_iter_.max())
            self.saga_full_fit_ = {"iterations": iterations, "cap": model.max_iter,
                                   "activated": False}
            if iterations < model.max_iter:
                return model
            # The scaler and all verification rows belong to this fitting population.
            corrected = fit("corrected", lambda: fit_balanced_saga(model, X_scaled, y))
            double = fit("double_cap", lambda: fit_balanced_saga(
                clone(model).set_params(max_iter=2 * model.max_iter), X_scaled, y))
            delta = float(np.max(np.abs(corrected.predict_proba(X_scaled)[:, 1]
                                        - double.predict_proba(X_scaled)[:, 1])))
            if (corrected.n_iter_.max() >= model.max_iter or double.n_iter_.max() >= double.max_iter
                    or not delta <= 0.001):
                raise ValueError("Balanced SAGA full-fit correction failed its stability check")
            self.saga_full_fit_.update(activated=True, corrected_iterations=int(corrected.n_iter_.max()),
                                       double_iterations=int(double.n_iter_.max()), max_probability_change=delta)
            return corrected

    def _fit_threshold_cv(self, designs, proba_oof: pd.Series, y: pd.Series,
                          index: pd.Index) -> None:
        """
        Store the out-of-fold calibrated probabilities, then sweep F2.

        Notes
        -----
        ``proba_oof`` comes from ``shared.stage1.oof_calibration``: each fold
        scored by a base model, preprocessing and calibrator fitted on that
        fold's training rows only.

        The probabilities produced here are out-of-fold. The THRESHOLD chosen
        from them is not: it is one scalar selected by argmax over the grid
        using every training label, then applied back to those same rows. That
        distinction is carried forward in ``THRESHOLD_SOURCE`` rather than
        left implicit — see ``shared.stage_io.StageOutput.train_decisions_oof``.
        """
        if len(proba_oof) != len(index) or not proba_oof.index.equals(index):
            raise AssertionError(
                f"the out-of-fold pass returned {len(proba_oof)} rows for "
                f"{len(index)} training rows — fold assignment and index are "
                "misaligned."
            )

        self.proba_train_oof = proba_oof.rename("stage1_proba_oof")
        self.train_fold_id = fold_assignment(
            y, cv_folds=self.cv_folds, random_state=self.random_state, index=index
        )
        used = np.empty(len(index), dtype=int)
        for d in designs:
            used[d.val] = d.fold
        if not np.array_equal(used, self.train_fold_id.to_numpy()):
            raise AssertionError("OOF folds differ from fold_assignment's reconstruction")

        if not self.optimize_threshold:
            print("   Threshold optimisation disabled — keeping 0.5")
            return

        self.optimal_threshold, self.cv_f2, self.threshold_sweep = (
            optimize_threshold_cv(
                y, self.proba_train_oof,
                beta=self.threshold_beta, grid_spec=self.threshold_grid,
            )
        )
        print(f"   Optimal threshold (CV): {self.optimal_threshold:.4f}")
        print(f"   CV F2-score:            {self.cv_f2:.4f}")
        print(f"   OOF provenance:         {self.oof_provenance_}")

    # ── Predict overrides ─────────────────────────────────────────────────────

    def transform_rows(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """
        PR 47 Step 2B: the corrected Stage 1 features of raw training-population
        rows (e.g. held-out outer rows) from the stage's own feature state;
        contact days are authenticated and ineligible rows refused.
        """
        if self.feature_state_ is None:
            raise ValueError("historical LR stage: features come from the historical engineer, not a feature state")
        return self.feature_state_.transform(X_raw)[self.feature_names]

    def predict_proba_rows(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Calibrated probabilities of raw training-population rows through the corrected feature state."""
        return self.predict_proba(self.transform_rows(X_raw))

    def transform_new_rows(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """
        PR 47 Step 2B: corrected features of new rows from the fitted serving
        builder (the state a v4.0 artifact persists); reference rows must carry
        their recorded contact day, ineligible rows are refused.
        """
        if self.feature_state_ is None:
            raise ValueError("historical LR stage: features come from the historical engineer, not a feature state")
        return self.feature_state_.serve(X_raw)[self.feature_names]

    def predict_proba_new_rows(self, X_raw: pd.DataFrame) -> np.ndarray:
        """Calibrated probabilities of new rows through the fitted serving builder."""
        return self.predict_proba(self.transform_new_rows(X_raw))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Calibrated probabilities — routes through calibrated_model.

        Warnings
        --------
        On the TRAINING split this is in-sample: the calibrator was fitted on
        those rows. Use ``proba_train_oof`` for anything downstream.
        """
        self._check_fitted()
        return self.calibrated_model.predict_proba(
            self.scaler.transform(X)
        )[:, 1]

    def predict(
        self, X: pd.DataFrame, threshold: Optional[float] = None
    ) -> np.ndarray:
        """Hard predictions using optimal_threshold (override base default of 0.5)."""
        t = threshold if threshold is not None else self.optimal_threshold
        return (self.predict_proba(X) >= t).astype(int)

    # ── Evaluate override ─────────────────────────────────────────────────────

    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        plot: bool = True,
    ) -> Dict:
        """
        Evaluate with richer metrics (F2, Brier, ECE, PR-AUC) + 2x2 plot.
        Also caches X_test / y_test so save() can call predict_proba().
        """
        self._check_fitted()

        self._X_test_full = X_test.copy()
        self._y_test_full = y_test.copy()

        print("\n" + "=" * 80)
        print(f"📈 EVALUATING CALIBRATED LR (threshold={self.optimal_threshold:.4f})")
        print("=" * 80)

        y_pred  = self.predict(X_test)
        y_proba = self.predict_proba(X_test)

        self.metrics = compute_metrics(
            y_test, y_pred, y_proba,
            self.optimal_threshold, self.calibration_method,
        )

        print("\n📊 Test Performance:")
        for k, v in self.metrics.items():
            if k not in ("threshold", "calibration"):
                print(f"   {k.upper()}: {v:.4f}")

        cm = confusion_matrix(y_test, y_pred)
        print(f"\n📊 Confusion Matrix:")
        print(f"   TN: {cm[0, 0]}, FP: {cm[0, 1]}")
        print(f"   FN: {cm[1, 0]}, TP: {cm[1, 1]}")

        if plot:
            plot_evaluation(
                y_test, y_proba, y_pred,
                self.metrics, self.optimal_threshold, self.calibration_method,
            )

        return self.metrics

    def metrics_table(self, y_true, proba, label: str) -> pd.DataFrame:
        """
        Metrics at 0.50 and at the CV threshold, via the shared helper.

        Use with ``stage.proba_train_oof`` for the train row — never with
        ``predict_proba(X_train)``, which is in-sample.
        """
        self._check_fitted()
        return _metrics_table(
            y_true, proba, label,
            thresholds=(0.5, self.optimal_threshold),
            calibration_method=self.calibration_method,
        )

    # ── Stage 4 handoff ───────────────────────────────────────────────────────

    def to_stage_output(self) -> StageOutput:
        """
        Emit the shared cascade contract for Stage 4.

        Raises
        ------
        ValueError
            If ``evaluate()`` has not run — the test probabilities come from it.
        """
        self._check_fitted()
        if self._X_test_full is None:
            raise ValueError(
                "No cached test split — call evaluate() before to_stage_output()."
            )
        if self.proba_train_oof is None:
            raise ValueError("No OOF probabilities — refit with this version.")

        test_proba = pd.Series(
            self.predict_proba(self._X_test_full),
            index=self._X_test_full.index,
            name="stage1_proba",
        )

        return StageOutput(
            stage="stage1",
            arm="glass",
            model="calibrated_lr",
            feature_names=list(self.feature_names),
            train_proba_oof=self.proba_train_oof,
            test_proba=test_proba,
            y_train=self._y_train_full,
            y_test=self._y_test_full,
            train_fold_id=self.train_fold_id,
            threshold=float(self.optimal_threshold),
            threshold_source=self.THRESHOLD_SOURCE,
            calibration_method=self.calibration_method,
            calibration_requested=self.calibration_requested,
            oof_provenance=self.oof_provenance_ or "unknown",
            best_params=dict(self.best_params),
            best_cv_score=self.best_cv_roc_auc,
            cv_f2=self.cv_f2,
            threshold_sweep=self.threshold_sweep,
            calibration_metrics=dict(self.calibration_metrics),
            metrics_test=dict(self.metrics),
            config=self.config_dict(),
        )

    # ── Save ──────────────────────────────────────────────────────────────────

    def save(self, output_dir: str = "./models/lr") -> dict:
        """Persist the full calibrated artifact via artifacts.save_artifact."""
        self._check_fitted()
        if self._X_train_full is None or self._X_test_full is None:
            raise ValueError(
                "No cached data — call fit() then evaluate() before save()."
            )
        return save_artifact(self, output_dir)


# ── Public entry point ────────────────────────────────────────────────────────

def train_lr_stage(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    save: bool = True,
    output_dir: str = "./models/lr",
    X_train_raw: Optional[pd.DataFrame] = None,
    calibration_method: str = STAGE1_CALIBRATION_FAMILY,
    stabilize_balanced_saga: bool = False,
) -> Tuple["CalibratedLRStage", Dict]:
    """
    Train the production calibrated LR stage on GLOBAL_SPLIT data.

    No internal train/test splitting — receives the global splits directly.
    ``X_train_raw``: the raw training rows ``X_train`` was engineered from;
    required for the target-encoded LR features (refit per fold, audit F3).
    ``calibration_method``: the shared Stage 1 family by default (PR 39,
    Step 2A); ``"auto"`` is for diagnostics only.
    ``stabilize_balanced_saga``: verify the correction only for a capped,
    standardized final full fit. Tuning and OOF fits retain their own weights.

    Returns
    -------
    stage         : fitted CalibratedLRStage
    artifact_path : path to saved calibrated LR artifact, or None if save=False
    """
    print("\n" + "=" * 80)
    print("🚀 TRAINING LR STAGE (FULL GLOBAL_SPLIT, NO INTERNAL SPLIT)")
    print("=" * 80)
    print(f"   X_train: {X_train.shape}")
    print(f"   X_test:  {X_test.shape}")

    stage = CalibratedLRStage(
        tune_hyperparameters=True,
        calibration_method=calibration_method,
        optimize_threshold=True,
        stabilize_balanced_saga=stabilize_balanced_saga,
        cv_folds=10,
    )
    stage.fit(X_train, y_train, X_train_raw=X_train_raw)
    metrics = stage.evaluate(X_test, y_test, plot=True)

    print("\n📊 Feature Importance (Top 10):")
    print(stage.get_feature_importance().head(10).to_string(index=False))

    artifact_path = None
    if save:
        artifact_path = stage.save(output_dir)["path"]

    print("\n🎯 LR Stage complete")
    return stage, artifact_path


# Backward-compatibility alias (notebooks using old name still work)
train_calibrated_lr_stage = train_lr_stage
