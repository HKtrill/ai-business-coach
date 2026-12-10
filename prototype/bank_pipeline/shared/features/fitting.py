"""
shared.features.fitting
=======================
The corrected (as-of) feature contracts inside the ordinary training
procedures (PR 47 Commit 2, Step 2B).

Populations
-----------
``FittingPool(X, y, timeline=T)`` is one permitted fitting context P: rows of
the training population whose labels may serve as history (an outer fitting
pool, a three-block producer pool or the full training population). Under the
reference of P every row is either

* eligible (E): a **model-fitting row**. Every learner, calibration map,
  router selection and cut is fitted and scored on E rows only; or
* history-only (H): cold start or insufficient history. H rows are never
  fitted, calibrated, selected on or scored, but their contacts and labels are
  **permitted history** for every later contact.

For a fixed reference, eligibility can only switch on as the contact day
grows (cold start is a day bound, the history floors count earlier rows), so
H is a contact-day prefix of P: every H row precedes the first eligible day
``d0`` (checked on construction). Consequently a feature state fitted on
``H ∪ S`` for ANY subset S of E keeps every E row eligible, because its
history at ``d0`` is exactly the history of P at ``d0``. That is what lets the
existing nested fold machinery run unchanged on E rows:

``HistoryBoundEngineer``
    The ``make_engineer`` object of ``shared.stage1.crossfit`` (and the Stage 3
    ``pipeline_factory``): ``fit(X_S, y_S)`` holds ``H ∪ S`` as the permitted
    context, ``transform`` refuses ineligible rows. Inner, outer, calibration
    and threshold folds therefore exclude their held-out labels exactly as
    before, while the pool's history-only labels stay available.
    With ``stopping`` (the MLP's ``EarlyStoppingSplit``) the context is
    ``H ∪ S[gradient]``: the stopping rows' labels never enter the encoder the
    gradient learner or its stopping evaluation is fitted on, and the scaler
    is fitted on the gradient rows only (``scaler_rows_``).
``RouterEngineer``
    The ``engineer(X_tr, X_va, y_tr)`` both router cross-fits take.
``AsOfFoldLabelExcludedBins``
    The corrected counterpart of ``stage2_crossfit.inner_features
    .FoldLabelExcludedFeatures``: for an inner fold plan, every row's bins from
    the context ``H ∪ (fit rows outside fold j)``, so no inner fold's labels
    reach its own eligibility steps through a feature.

Scoring boundary
----------------
Two entry points, at every stage:

* training-population rows (held-out outer blocks, fitting rows):
  ``HistoryBoundEngineer.transform`` -- every row must be on the canonical
  training timeline with its canonical ``contact_day`` (``check_contact_days``);
  the same check runs whenever training rows enter a fit;
* new rows (legitimate inference): ``HistoryBoundEngineer.serve``, i.e. the
  fitted ``serving_builder`` -- the Step 2A builder contract, which refuses
  ineligible rows, non-finite inputs and any reference row whose
  ``contact_day`` differs from the day its reference recorded. Where a timeline
  is attached, rows whose id is on it must also carry their canonical day
  (``check_known_contact_days``); other ids are new contacts, whose
  ``contact_day`` the caller supplies (Step 2A). A persisted serving builder
  carries no timeline, so after reload the reference rows' days are what is
  checked; held-out training rows are scored through the authenticated path.

Artifact identity
-----------------
``stage1_artifact_contract`` / ``check_stage1_artifact_contract`` record and
verify the corrected Stage 1 contract (3.0.0) in a new artifact version, so a
corrected stage can never be read as a historical one (2.0.0 / 1.0.0) or the
reverse.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Dict, Mapping, Optional, Tuple, Type

import numpy as np
import pandas as pd

from .asof import (ASOF_KEY, QUERY_COLUMNS, RULE, AsOfError, AsOfReference,
                   check_contact_days, construction_digest, encode, timeline_identity)
from .schemas import (STAGE1_CONTRACT, STAGE2_ROUTER_SCHEMA, Stage1AsOfEngineer,
                      Stage2AsOfEngineer, Stage3AsOfPipeline, _AsOfBuilder, _record, corrected_contract)

__all__ = ["FittingPool", "HistoryBoundEngineer", "RouterEngineer", "AsOfFoldLabelExcludedBins",
           "rows_sha256", "labels_sha256", "check_known_contact_days", "stage1_artifact_contract", "check_stage1_artifact_contract",
           "CORRECTED_STAGE1_ARTIFACT_VERSION"]

#: Stage 1 artifacts written with the corrected contract (LR and MLP). Historical
#: readers accept 2.0 / 3.0 only, and this reader accepts 4.0 only.
CORRECTED_STAGE1_ARTIFACT_VERSION = "4.0"


def rows_sha256(index) -> str:
    """SHA-256 of row ids (int64, in the given order)."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(index, dtype=np.int64)).tobytes()).hexdigest()


def check_known_contact_days(X: pd.DataFrame, timeline: Optional[pd.DataFrame]) -> None:
    """New-row inference: rows whose id is on the canonical timeline must carry its day; others are new."""
    if timeline is None:
        return
    on = X.index.isin(timeline.index)
    if on.any():
        check_contact_days(X.loc[on], timeline)


def labels_sha256(index, y) -> str:
    h = hashlib.sha256(np.ascontiguousarray(np.asarray(index, dtype=np.int64)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(y, dtype=np.int8)).tobytes())
    return h.hexdigest()


def _context(history_X: pd.DataFrame, history_y: pd.Series, X: pd.DataFrame, y) -> Tuple[pd.DataFrame, pd.Series]:
    """``H ∪ S`` as the as-of reference needs it (query columns and labels only)."""
    if X.index.has_duplicates or np.isin(np.asarray(X.index), np.asarray(history_X.index)).any():
        raise AsOfError("fitting rows must be unique and disjoint from the pool's history-only rows")
    yv = pd.Series(np.asarray(y).astype(int), index=X.index)
    ctx = pd.concat([history_X[list(QUERY_COLUMNS)], X[list(QUERY_COLUMNS)]])
    return ctx, pd.concat([history_y.astype(int), yv])


class HistoryBoundEngineer:
    """
    One fitted as-of builder whose context is the pool's history-only rows plus
    the rows it is fitted on (module docstring). ``fit`` / ``transform`` follow
    the ``make_engineer`` protocol of ``shared.stage1.crossfit`` and the
    ``fit_transform`` / ``transform`` protocol of a Stage 3 pipeline.
    """

    def __init__(self, builder: Type[_AsOfBuilder], history_X: pd.DataFrame, history_y: pd.Series, *,
                 timeline: Optional[pd.DataFrame] = None, stopping=None):
        self.builder = builder
        self.history_X, self.history_y = history_X, history_y
        self.timeline = timeline
        self.stopping = stopping
        self.builder_: Optional[_AsOfBuilder] = None
        self.fit_rows_sha256_: Optional[str] = None
        self.gradient_rows_ = self.stopping_rows_ = self.scaler_rows_ = None

    @property
    def features(self) -> list:
        return list(self.builder.contract["features"])

    def _authenticate(self, X: pd.DataFrame) -> None:
        if self.timeline is not None:
            check_contact_days(X, self.timeline)

    def fit(self, X: pd.DataFrame, y=None):
        if y is None:
            raise AsOfError("a history-bound engineer needs the fitting rows' labels")
        self._authenticate(X)
        rows = np.arange(len(X))
        if self.stopping is not None:
            gradient, stop = self.stopping.split(np.asarray(y).astype(int))
            self.gradient_rows_, self.stopping_rows_ = gradient, stop
            self.scaler_rows_ = gradient                       # read by shared.stage1.crossfit
            rows = gradient
        ctx, cy = _context(self.history_X, self.history_y, X.iloc[rows], np.asarray(y)[rows])
        self.builder_ = self.builder().fit(ctx, cy)
        self.fit_rows_sha256_ = rows_sha256(X.index)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Training-population rows: canonical contact days authenticated, then the fitted builder."""
        if self.builder_ is None:
            raise AsOfError("HistoryBoundEngineer: call fit() first")
        self._authenticate(X)
        return self.builder_.transform(X)

    def serve(self, X: pd.DataFrame) -> pd.DataFrame:
        """New rows: the fitted serving builder (rows on the attached timeline must carry their day)."""
        check_known_contact_days(X, self.timeline)
        return self.serving_builder.transform(X)

    def fit_transform(self, X: pd.DataFrame, y=None) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    @property
    def serving_builder(self) -> _AsOfBuilder:
        """The fitted builder: what an artifact persists and new-row inference calls."""
        if self.builder_ is None:
            raise AsOfError("HistoryBoundEngineer: call fit() first")
        return self.builder_

    def identity(self) -> Dict[str, Any]:
        out = {**self.serving_builder.identity(), "history_rows": int(len(self.history_X)),
               "history_rows_sha256": rows_sha256(np.sort(np.asarray(self.history_X.index))),
               "fit_rows_sha256": self.fit_rows_sha256_}
        if self.stopping is not None:
            out["stopping"] = {**self.stopping.record(), "gradient_rows": int(len(self.gradient_rows_)),
                               "stopping_rows": int(len(self.stopping_rows_)),
                               "encoder_context": "history-only rows + gradient rows",
                               "scaler_rows": "gradient rows only"}
        return out


class RouterEngineer:
    """``engineer(X_tr, X_va, y_tr) -> (bins_tr, bins_va)`` from the context ``H ∪ X_tr`` (29 ordered bins)."""

    def __init__(self, history_X: pd.DataFrame, history_y: pd.Series, *, timeline: Optional[pd.DataFrame] = None):
        self.history_X, self.history_y, self.timeline = history_X, history_y, timeline
        self.fitted_: list = []                 # (fit rows sha256, reference sha256) per call, for evidence
        self.last_: Optional[Stage2AsOfEngineer] = None   # the latest fitted engineer (serves a full fit)
        self.last_key_: Optional[Tuple[str, str]] = None  # its fit rows and labels (provider reuse)

    def fit(self, X_tr: pd.DataFrame, y_tr) -> Stage2AsOfEngineer:
        if self.timeline is not None:
            check_contact_days(X_tr, self.timeline)
        ctx, cy = _context(self.history_X, self.history_y, X_tr, y_tr)
        eng = Stage2AsOfEngineer().fit(ctx, cy)
        self.fitted_.append((rows_sha256(X_tr.index), eng.reference_.digest()))
        self.last_ = eng
        self.last_key_ = (rows_sha256(X_tr.index), labels_sha256(X_tr.index, np.asarray(y_tr)))
        return eng

    def __call__(self, X_tr: pd.DataFrame, X_va: pd.DataFrame, y_tr) -> Tuple[pd.DataFrame, pd.DataFrame]:
        eng = self.fit(X_tr, y_tr)
        if self.timeline is not None and len(X_va):
            check_contact_days(X_va, self.timeline)
        return eng.transform(X_tr), (eng.transform(X_va) if len(X_va) else _empty_bins(X_va))


def _empty_bins(X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({b: pd.Series(dtype="int64") for b in STAGE2_ROUTER_SCHEMA["bins"]}, index=X.index[:0])


def _frame_fingerprint(frame: pd.DataFrame) -> str:
    """As ``stage2_crossfit.inner_features.frame_fingerprint`` (index labels, columns, int64 values)."""
    h = hashlib.sha256()
    h.update("|".join(map(str, frame.index)).encode("utf-8"))
    h.update("|".join(map(str, frame.columns)).encode("utf-8"))
    h.update(np.ascontiguousarray(frame.to_numpy(dtype=np.int64)).tobytes())
    return h.hexdigest()[:16]


class AsOfFoldLabelExcludedBins:
    """
    The corrected inner-fold feature provider both routers accept
    (``GlassRouterPipeline.fit`` / ``RFRouter.fit``, ``inner_features=``).

    ``base_bins`` are the bins of the fit rows from the context ``H ∪ fit
    rows``; the router must be fitted on exactly those. For a fold plan,
    ``self(bins, y, plan)`` returns ``{j: bins of every fit row from the
    context H ∪ (fit rows outside fold j)}``: fold j's labels (and contacts)
    are removed from the history, every other permitted label stays.
    """

    PATHWAY = "asof_fold_label_excluded"

    def __init__(self, X_raw: pd.DataFrame, y, history_X: pd.DataFrame, history_y: pd.Series, *,
                 timeline: Optional[pd.DataFrame] = None, engineer: Optional[Stage2AsOfEngineer] = None):
        if timeline is not None:
            check_contact_days(X_raw, timeline)
        self._X = X_raw
        self._y = np.asarray(y).astype(int)
        self._hX, self._hy = history_X, history_y
        ctx, cy = _context(history_X, history_y, X_raw, self._y)
        if engineer is None:
            engineer = Stage2AsOfEngineer().fit(ctx, cy)
        elif engineer.reference_ is None or engineer.reference_.digest() != AsOfReference(ctx, cy).digest():
            raise AsOfError("inner features: the router's engineer was not fitted on this context")
        # The router's own fitted engineer is reused when it is the same context (one state, one fit).
        self.engineer = engineer
        self.base_bins = self.engineer.transform(X_raw)
        self._frames: Dict[bytes, Dict[int, pd.DataFrame]] = {}
        self._prov: Dict[bytes, Dict[str, Any]] = {}

    def _check(self, X: pd.DataFrame, y) -> None:
        if not (X.index.equals(self._X.index) and list(X.columns) == list(self.base_bins.columns)
                and X.astype("int64").equals(self.base_bins.astype("int64"))):
            raise AssertionError("inner features: the router's bins are not this provider's bins")
        if not np.array_equal(np.asarray(y).astype(int), self._y):
            raise AssertionError("inner features: the router's labels are not this provider's")

    def __call__(self, X: pd.DataFrame, y, fold_id) -> Dict[int, pd.DataFrame]:
        self._check(X, y)
        plan = np.asarray(fold_id).astype(int)
        if plan.shape != (len(self._y),):
            raise AssertionError("inner features: the fold plan must give one fold per fit row")
        key = plan.tobytes()
        if key not in self._frames:
            dtypes = X.dtypes.to_dict()
            frames, folds = {}, []
            for j in np.unique(plan[plan >= 0]):
                keep = plan != j
                ctx, cy = _context(self._hX, self._hy, self._X.iloc[keep], self._y[keep])
                eng = Stage2AsOfEngineer().fit(ctx, cy)
                frames[int(j)] = eng.transform(self._X)[list(X.columns)].astype(dtypes)
                folds.append({"fold": int(j), "labels_excluded": int((~keep).sum()),
                              "reference_sha256": eng.reference_.digest(),
                              "bins_fingerprint": _frame_fingerprint(frames[int(j)])})
            self._frames[key] = frames
            self._prov[key] = {"pathway": self.PATHWAY, "router_schema": _record(STAGE2_ROUTER_SCHEMA)["id"],
                               "router_schema_version": STAGE2_ROUTER_SCHEMA["version"],
                               "plan_fingerprint": hashlib.sha256(plan.astype(np.int64).tobytes()).hexdigest()[:16],
                               "fit_rows": int(len(self._y)), "fit_positives": int(self._y.sum()),
                               "fit_label_sha256": labels_sha256(self._X.index, self._y),
                               "history_rows": int(len(self._hX)),
                               "base_reference_sha256": self.engineer.reference_.digest(),
                               "base_bins_fingerprint": _frame_fingerprint(self.base_bins),
                               "inner_folds": folds}
        return self._frames[key]

    def provenance(self, fold_id) -> Dict[str, Any]:
        key = np.asarray(fold_id).astype(int).tobytes()
        if key not in self._prov:
            raise AssertionError("inner features: no frames were built for this fold plan")
        return dict(self._prov[key])


class FittingPool:
    """
    One permitted fitting context, split into model-fitting rows (E) and
    history-only rows (H) under its own reference (module docstring).

    Parameters
    ----------
    X : pandas.DataFrame
        Raw rows with ``contact_day``, indexed by source position.
    y : pandas.Series
        Their 0/1 labels, indexed like ``X``.
    timeline : pandas.DataFrame
        ``contact_day_index`` of the whole training population. Every row's
        ``contact_day`` must be its canonical day (``check_contact_days``).
    """

    def __init__(self, X: pd.DataFrame, y: pd.Series, *, timeline: pd.DataFrame, label: Optional[str] = None):
        if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series) or not X.index.equals(y.index):
            raise AsOfError("FittingPool needs a DataFrame and a Series with the same index")
        check_contact_days(X, timeline)
        self.timeline = timeline
        self.label = label
        self.reference = AsOfReference(X[list(QUERY_COLUMNS)], y, label=label)
        enc = encode(self.reference, X)
        eligible = enc.eligible
        if not eligible.any():
            raise AsOfError("FittingPool: no row of the pool is eligible under its own reference")
        day = X[ASOF_KEY].to_numpy(dtype=np.int64)
        d0 = int(day[eligible].min())
        if (day[~eligible] >= d0).any() or not (day[eligible] >= d0).all():
            raise AsOfError("FittingPool: history-only rows are not a contact-day prefix of the pool")
        self.first_eligible_day = d0
        self.availability = enc.counts()
        self.X_fit, self.y_fit = X.loc[eligible], y.loc[eligible].astype(int)
        self.X_history, self.y_history = X.loc[~eligible], y.loc[~eligible].astype(int)

    # -- feature builders ---------------------------------------------------------------------------
    def engineer(self, builder: Type[_AsOfBuilder], *, stopping=None) -> Callable[[], HistoryBoundEngineer]:
        """A factory of unfitted history-bound engineers (``make_engineer`` / ``pipeline_factory``)."""
        def make() -> HistoryBoundEngineer:
            return HistoryBoundEngineer(builder, self.X_history, self.y_history, timeline=self.timeline,
                                        stopping=stopping)
        make.builder = builder
        make.stopping = stopping
        return make

    def stage1_engineer(self, *, stopping=None) -> Callable[[], HistoryBoundEngineer]:
        return self.engineer(Stage1AsOfEngineer, stopping=stopping)

    def stage3_pipeline(self) -> Callable[[], HistoryBoundEngineer]:
        return self.engineer(Stage3AsOfPipeline)

    def router_engineer(self) -> RouterEngineer:
        return RouterEngineer(self.X_history, self.y_history, timeline=self.timeline)

    def router_inner_features(self, router: Optional[RouterEngineer] = None
                              ) -> Callable[[pd.DataFrame, Any], AsOfFoldLabelExcludedBins]:
        """
        The ``inner_features`` factory ``(X_raw, y) -> provider`` the router
        cross-fits take. With ``router`` (the ``RouterEngineer`` of the same
        fits), the provider reuses that fit's engineer when it was fitted on the
        same rows and labels, instead of rebuilding the identical context.
        """
        def factory(X_raw: pd.DataFrame, y) -> AsOfFoldLabelExcludedBins:
            same = (router is not None and router.last_ is not None and router.last_key_ ==
                    (rows_sha256(X_raw.index), labels_sha256(X_raw.index, np.asarray(y))))
            return AsOfFoldLabelExcludedBins(X_raw, y, self.X_history, self.y_history, timeline=self.timeline,
                                             engineer=router.last_ if same else None)
        return factory

    # -- identity -------------------------------------------------------------------------------------
    def identity(self) -> Dict[str, Any]:
        return {"rule": RULE, "construction_sha256": construction_digest(),
                "rows": int(len(self.X_fit) + len(self.X_history)),
                "positives": int(self.y_fit.sum() + self.y_history.sum()),
                "fitting_rows": int(len(self.X_fit)), "fitting_positives": int(self.y_fit.sum()),
                "history_only_rows": int(len(self.X_history)), "history_only_positives": int(self.y_history.sum()),
                "first_eligible_day": self.first_eligible_day, "availability": dict(self.availability),
                "pool_rows_sha256": rows_sha256(np.sort(np.r_[np.asarray(self.X_fit.index),
                                                              np.asarray(self.X_history.index)])),
                "fitting_rows_sha256": rows_sha256(np.sort(np.asarray(self.X_fit.index))),
                "history_rows_sha256": rows_sha256(np.sort(np.asarray(self.X_history.index))),
                "fitting_label_sha256": labels_sha256(self.X_fit.index, self.y_fit),
                "reference_sha256": self.reference.digest(),
                "timeline": timeline_identity(pd.concat([self.X_fit, self.X_history])[[ASOF_KEY]])}


# ---------------------------------------------------------------------------------------------------
# Stage 1 artifact contract (the pinned shared.stage1.feature_engineering knows 2.0.0 and 1.0.0 only)
# ---------------------------------------------------------------------------------------------------
def stage1_artifact_contract(feature_names, feature_state: _AsOfBuilder) -> Dict[str, Any]:
    """The record a corrected Stage 1 artifact stores: contract 3.0.0 and its served reference."""
    if corrected_contract(feature_names) is not STAGE1_CONTRACT:
        raise ValueError(f"a corrected Stage 1 artifact must carry {list(STAGE1_CONTRACT['features'])} "
                         f"(stage1-features {STAGE1_CONTRACT['version']}), got {list(feature_names)}")
    if not isinstance(feature_state, Stage1AsOfEngineer) or feature_state.reference_ is None:
        raise ValueError("a corrected Stage 1 artifact must persist its fitted Stage1AsOfEngineer")
    return {**_record(STAGE1_CONTRACT), "reference": feature_state.reference_.identity(),
            "construction_sha256": construction_digest()}


def check_stage1_artifact_contract(artifact: Mapping[str, Any]) -> Mapping[str, Any]:
    """Refuse a corrected artifact whose names, contract record or persisted reference disagree."""
    if artifact.get("artifact_version") != CORRECTED_STAGE1_ARTIFACT_VERSION:
        raise ValueError("not a corrected Stage 1 artifact")
    record = artifact.get("feature_contract") or {}
    state = artifact.get("feature_state")
    if (corrected_contract(artifact.get("feature_names")) is not STAGE1_CONTRACT
            or record.get("id") != STAGE1_CONTRACT["id"] or record.get("version") != STAGE1_CONTRACT["version"]
            or record.get("fingerprint") != STAGE1_CONTRACT["fingerprint"]
            or record.get("construction_sha256") != construction_digest()):
        raise ValueError("corrected Stage 1 artifact: feature contract record disagrees with its names")
    if not isinstance(state, Stage1AsOfEngineer) or state.reference_ is None \
            or state.reference_.identity() != record.get("reference"):
        raise ValueError("corrected Stage 1 artifact: the persisted reference is not the recorded one")
    return STAGE1_CONTRACT
