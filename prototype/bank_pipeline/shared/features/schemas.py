"""
shared.features.schemas
=======================
The versioned feature schemas of the corrected cascades and the builders that
produce them, for ordinary training and serving alike (PR 47 Commit 2,
Step 2A).

Schemas
-------
``stage1-features`` 3.0.0
    ``cellular_downturn``, ``subscribe_rate_by_euribor_bin_past``,
    ``subscribe_rate_by_dow_month_past``: the PR 42 ``3.0.0-candidate`` names
    (fingerprint ``1d48dea8b294ff74``), now executable.
``stage2-sources`` 2.0.0 and ``stage2-router-bins`` 2.0.0
    The eight router sources with their three label-derived members as-of, and
    the same 29 ordered bins and locked thresholds (binning identity
    ``9cdd79af…`` unchanged), so both routers keep one ordered bin definition.
``stage3-features`` 2.0.0
    The ordered 13-column ``jed_alone`` block shared by the EBM and XGBoost:
    ``decay_x_density`` replaced by ``joint_economic_decay`` (PR 42 Step 5A
    order), with ``economic_curvature_intensity`` and ``dow_month_encoded`` as
    their as-of versions. Neighbourhood density no longer enters Stage 3.

Every label-derived column has a distinct ``_past`` name, so corrected state
can never be read as historical state: the historical contracts
(``stage1_feature_contract``, ``Stage3FeatureContract``) do not recognise
these names, and these contracts do not recognise the historical ones.

Builders
--------
``Stage1AsOfEngineer``, ``Stage2AsOfEngineer``, ``Stage3AsOfPipeline`` share
one protocol: ``fit(X, y)`` takes the permitted fitting context, ``encode(X)``
returns availability for every row, ``transform(X)`` returns the stage frame
and refuses ineligible rows. ``use_reference`` shares a fitted context by
digest. ``frame_from`` reuses a precomputed encoding only if it is bound to the
builder's reference and to the rows' current as-of inputs. The label-free
columns are computed by the production Stage 2 functions
(``shared.stage2.feature_engineering``), unchanged; every raw input they read
and every assembled column must be finite, so a non-finite value never reaches
``FeatureCleaner`` or the router bins.

Integration boundary
--------------------
The ordinary per-fold hooks (``shared.stage1.crossfit`` ``make_engineer``,
``shared.stage3.data.Stage3Block`` ``pipeline_factory``, the router
``engineer`` callables) fit and transform the same rows. Under this contract a
context's earliest rows are always ineligible, so those hooks refuse these
builders instead of letting ``FeatureCleaner`` impute them. Step 2B separates
each fit's permitted history from its eligible fitting rows; the serving path
(``Stage3ServingModel``) already scores eligible new rows through
``transform``.
"""

from __future__ import annotations

import hashlib
import json
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared.stage2.binning import RF_FEATURES_BINARY, _FEATURE_GROUPS, binning_identity
from shared.stage2.feature_engineering import (
    RF_SOURCE_FEATURES,
    _add_crisis_features,
    _add_decay_features,
    _add_overlap_features,
    _add_prior_features,
    _add_sigmoid_features,
    _apply_binning_thresholds,
    _economic_stress_integral,
)

from .asof import (
    ASOF_KEY, CONSTRUCTION, DOW_MONTH, DOW_MONTH_RATE, ECI, EURIBOR_RATE, NSD,
    AsOfEncoding, AsOfError, AsOfReference, _require, construction_digest, encode,
)

__all__ = [
    "RAW_COLUMNS", "RENAMES", "STAGE1_FEATURES", "STAGE2_SOURCES", "STAGE2_BINS", "STAGE3_FEATURES",
    "JED_ALONE_HISTORICAL", "STAGE1_CONTRACT", "STAGE2_SOURCE_CONTRACT", "STAGE2_ROUTER_SCHEMA",
    "STAGE3_CONTRACT", "CONTRACTS", "names_sha256", "corrected_contract", "check_frame", "schema_record",
    "label_free_frame", "Stage1AsOfEngineer", "Stage2AsOfEngineer", "Stage3AsOfPipeline",
]

#: Raw preprocessed columns the builders read (with ``ASOF_KEY``); nothing else is read.
RAW_COLUMNS: Tuple[str, ...] = ("age", "default", "contact", "month", "day_of_week", "campaign", "previous",
                                "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed")

#: Historical (look-ahead) name -> corrected as-of name, for every label-derived column.
RENAMES = MappingProxyType({
    "subscribe_rate_by_euribor_bin": EURIBOR_RATE,
    "subscribe_rate_by_dow_month": DOW_MONTH_RATE,
    "neighborhood_subscription_density": NSD,
    "economic_curvature_intensity": ECI,
    "dow_month_encoded": DOW_MONTH,
})

STAGE1_FEATURES: Tuple[str, ...] = ("cellular_downturn", EURIBOR_RATE, DOW_MONTH_RATE)
STAGE2_SOURCES: Tuple[str, ...] = tuple(RENAMES.get(f, f) for f in RF_SOURCE_FEATURES)
STAGE2_BINS: Tuple[str, ...] = tuple(RF_FEATURES_BINARY)
#: The accepted PR 42 Step 5A ``jed_alone`` order (record ``c5_20261124_002645``).
JED_ALONE_HISTORICAL: Tuple[str, ...] = (
    "joint_economic_decay", "euribor3m_sigmoid_slope", "economic_curvature_intensity", "cons.conf.idx", "age",
    "dow_month_encoded", "default", "prior_x_stress", "campaign", "overlap_default_clean", "cpi_high_cellular",
    "behavioral_favorability", "emp_var_rate_sigmoid_slope")
STAGE3_FEATURES: Tuple[str, ...] = tuple(RENAMES.get(f, f) for f in JED_ALONE_HISTORICAL)


def names_sha256(names: Sequence[str]) -> str:
    """The repository's ordered-names digest (``frozen_references.names_sha256``)."""
    return hashlib.sha256(json.dumps([str(x) for x in names]).encode("utf-8")).hexdigest()


def _construction_ref() -> Dict[str, str]:
    return {"id": CONSTRUCTION["id"], "version": CONSTRUCTION["version"], "sha256": construction_digest()}


def _contract(cid: str, version: str, features: Sequence[str], **extra) -> Mapping[str, Any]:
    names = tuple(str(f) for f in features)
    return MappingProxyType({"id": cid, "version": version, "features": names,
                             "fingerprint": names_sha256(names)[:16], "ordered_names_sha256": names_sha256(names),
                             "construction": _construction_ref(), **extra})


STAGE1_CONTRACT = _contract(
    "stage1-features", "3.0.0", STAGE1_FEATURES,
    supersedes={"id": "stage1-features", "version": "2.0.0", "fingerprint": "d0d8b07f2ca5e81d",
                "status": "historical (look-ahead encodings); PR 39-46 artifacts keep it"},
    pr42_candidate={"version": "3.0.0-candidate", "fingerprint": "1d48dea8b294ff74",
                    "definition_fingerprint": "fe5d54e195b7a604",
                    "relation": ("same names; the definition adds context isolation, exact quantile edges and "
                                 "the persisted reference (CONSTRUCTION)")})
STAGE2_SOURCE_CONTRACT = _contract(
    "stage2-sources", "2.0.0", STAGE2_SOURCES,
    supersedes={"features": list(RF_SOURCE_FEATURES), "ordered_names_sha256": names_sha256(RF_SOURCE_FEATURES),
                "version": "1.0.0 (implicit)", "status": "historical (look-ahead NSD, ECI, day x month)"})
STAGE2_ROUTER_SCHEMA = MappingProxyType({
    "id": "stage2-router-bins", "version": "2.0.0", "bins": STAGE2_BINS,
    "ordered_bins_sha256": names_sha256(STAGE2_BINS), "binning": dict(binning_identity()),
    "sources": {"id": STAGE2_SOURCE_CONTRACT["id"], "version": STAGE2_SOURCE_CONTRACT["version"],
                "fingerprint": STAGE2_SOURCE_CONTRACT["fingerprint"]},
    "construction": _construction_ref(),
    "note": ("bin names, order and locked thresholds are the historical ones (binning identity unchanged); "
             "router artifacts must record this schema, because historical and corrected bins share names"),
})
STAGE3_CONTRACT = _contract(
    "stage3-features", "2.0.0", STAGE3_FEATURES,
    supersedes={"features_sha256": "8f1df13bf14ca472", "version": "1.0.0 (implicit)",
                "status": "historical 13 features with decay_x_density (PR 39-46 artifacts)"},
    jed_alone={"record": "research_logs/pr42/c5_20261124_002645/stage3_simplification.json",
               "features": list(JED_ALONE_HISTORICAL), "ordered_names_sha256": names_sha256(JED_ALONE_HISTORICAL),
               "relation": "same order; label-derived columns renamed because their definition changed"})
CONTRACTS = MappingProxyType({"stage1": STAGE1_CONTRACT, "stage2_sources": STAGE2_SOURCE_CONTRACT,
                              "stage3": STAGE3_CONTRACT})


def _record(contract: Mapping[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(dict(contract), default=list))


def schema_record() -> Dict[str, Any]:
    """Every corrected schema as plain JSON (stored by artifacts and records)."""
    return {"construction": _construction_ref(), "stage1": _record(STAGE1_CONTRACT),
            "stage2_sources": _record(STAGE2_SOURCE_CONTRACT), "stage2_router_bins": _record(STAGE2_ROUTER_SCHEMA),
            "stage3": _record(STAGE3_CONTRACT)}


def corrected_contract(feature_names) -> Optional[Mapping[str, Any]]:
    """The corrected contract whose ordered names these are, or ``None`` (historical names never match)."""
    if feature_names is None:
        return None
    names = tuple(str(f) for f in feature_names)
    for c in CONTRACTS.values():
        if names == c["features"]:
            return c
    return None


def check_frame(frame: pd.DataFrame, contract: Mapping[str, Any]) -> pd.DataFrame:
    """Refuse a frame whose columns are not exactly the contract's, in order, or that holds a non-finite value."""
    if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != tuple(contract["features"]):
        got = list(frame.columns) if isinstance(frame, pd.DataFrame) else type(frame).__name__
        raise AsOfError(f"{contract['id']} {contract['version']} expects {list(contract['features'])}, got {got}")
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad = [c for c, ok in zip(frame.columns, np.isfinite(values).all(axis=0)) if not ok]
        raise AsOfError(f"{contract['id']} {contract['version']}: non-finite values in {bad} are refused, "
                        "never imputed")
    return frame


# ----------------------------------------------------------------------
# label-free columns (production Stage 2 functions, unchanged)
# ----------------------------------------------------------------------
def label_free_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Every label-free column the three schemas read, row by row from finite raw columns."""
    _require(X, RAW_COLUMNS)
    df = _add_crisis_features(X[list(RAW_COLUMNS)].copy())
    df["economic_stress_integral"] = _economic_stress_integral(df)
    df = _add_prior_features(df)
    _add_sigmoid_features(df)
    _add_decay_features(df)
    df["joint_economic_decay"] = df["euribor_decay"] * df["emp_var_decay"] * df["nr_employed_decay"]
    df = _add_overlap_features(df)
    df["cellular_downturn"] = df["cellular_crisis"].astype(int)
    return df


def _bins(sources: pd.DataFrame) -> pd.DataFrame:
    """The locked 29 bins of corrected sources, through the production threshold function."""
    historical = sources.rename(columns={v: k for k, v in RENAMES.items()})[list(RF_SOURCE_FEATURES)]
    bins = _apply_binning_thresholds(historical, list(STAGE2_BINS))
    for group, cols in _FEATURE_GROUPS.items():
        if not (bins[cols].sum(axis=1) == 1).all():
            raise AsOfError(f"router bins: group {group} is not one-hot on every row")
    return bins


# ----------------------------------------------------------------------
# builders
# ----------------------------------------------------------------------
class _AsOfBuilder:
    """``fit(context)`` -> reference; ``encode`` for availability; strict ``transform``."""

    contract: Mapping[str, Any]

    def __init__(self) -> None:
        self.reference_: Optional[AsOfReference] = None

    @property
    def features(self) -> list:
        return list(self.contract["features"])

    def fit(self, X: pd.DataFrame, y, *, label: Optional[str] = None):
        """Hold ``(X, y)`` as the permitted fitting context: every row's label may be history."""
        self.reference_ = AsOfReference(X, y, label=label)
        return self

    def use_reference(self, reference: AsOfReference):
        """Share an already fitted context (identical parents are shared by digest)."""
        if not isinstance(reference, AsOfReference):
            raise AsOfError("use_reference needs an AsOfReference")
        self.reference_ = reference
        return self

    def _ref(self) -> AsOfReference:
        if self.reference_ is None:
            raise AsOfError(f"{type(self).__name__}: call fit() or use_reference() first")
        return self.reference_

    def encode(self, X: pd.DataFrame) -> AsOfEncoding:
        """As-of values and availability of every row (ineligible rows NaN). Reads no label."""
        return encode(self._ref(), X)

    def frame_from(self, X: pd.DataFrame, encoding: AsOfEncoding) -> pd.DataFrame:
        """
        The stage frame of rows whose ``encoding`` is already computed: it must be bound to this builder's
        reference and to the rows' current as-of inputs, and every row must be eligible.
        """
        if not isinstance(encoding, AsOfEncoding):
            raise AsOfError("frame_from needs an AsOfEncoding")
        encoding.check_binding(self._ref(), X)
        encoding.require_eligible()
        frame = self._assemble(X, encoding.features)
        check_frame(frame, self.contract)
        frame.attrs["feature_contract"] = {"id": self.contract["id"], "version": self.contract["version"],
                                           "fingerprint": self.contract["fingerprint"],
                                           "reference_sha256": encoding.reference_sha256,
                                           "query_sha256": encoding.query_sha256()}
        return frame

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """The stage frame; ineligible rows are refused (``IneligibleRowsError``), never imputed."""
        return self.frame_from(X, self.encode(X))

    def fit_transform(self, X: pd.DataFrame, y) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def identity(self) -> Dict[str, Any]:
        return {"contract": _record(self.contract), "reference": self._ref().identity()}

    def _assemble(self, X: pd.DataFrame, asof: pd.DataFrame) -> pd.DataFrame:   # pragma: no cover
        raise NotImplementedError


class Stage1AsOfEngineer(_AsOfBuilder):
    """``stage1-features`` 3.0.0 for both Stage 1 arms (LR and MLP)."""

    contract = STAGE1_CONTRACT

    def _assemble(self, X, asof):
        lf = label_free_frame(X)
        return pd.DataFrame({"cellular_downturn": lf["cellular_downturn"].to_numpy(),
                             EURIBOR_RATE: asof[EURIBOR_RATE].to_numpy(),
                             DOW_MONTH_RATE: asof[DOW_MONTH_RATE].to_numpy()}, index=X.index)


class Stage2AsOfEngineer(_AsOfBuilder):
    """``stage2-sources`` 2.0.0 and the ``stage2-router-bins`` 2.0.0 frame for both routers."""

    contract = STAGE2_SOURCE_CONTRACT
    router_schema = STAGE2_ROUTER_SCHEMA

    def _assemble(self, X, asof):
        lf = label_free_frame(X)
        cols = {f: (asof[f].to_numpy() if f in asof.columns else lf[f].to_numpy()) for f in STAGE2_SOURCES}
        return pd.DataFrame(cols, index=X.index)[list(STAGE2_SOURCES)]

    def transform_sources(self, X: pd.DataFrame) -> pd.DataFrame:
        """The eight corrected sources (strict)."""
        return super().transform(X)

    def bins_from(self, X: pd.DataFrame, encoding: AsOfEncoding) -> pd.DataFrame:
        frame = _bins(self.frame_from(X, encoding))
        frame.attrs["router_schema"] = {"id": STAGE2_ROUTER_SCHEMA["id"],
                                        "version": STAGE2_ROUTER_SCHEMA["version"],
                                        "reference_sha256": self._ref().digest()}
        return frame

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """The 29 router bins, in the locked order (strict)."""
        return self.bins_from(X, self.encode(X))


class Stage3AsOfPipeline(_AsOfBuilder):
    """
    ``stage3-features`` 2.0.0 for the EBM and XGBoost. Usable wherever a Stage 3
    feature pipeline is stored or called (``Stage3ServingModel.pipeline``).
    """

    contract = STAGE3_CONTRACT

    def _assemble(self, X, asof):
        lf = label_free_frame(X)
        cols = {f: (asof[f].to_numpy() if f in asof.columns else lf[f].to_numpy()) for f in STAGE3_FEATURES}
        return pd.DataFrame(cols, index=X.index)[list(STAGE3_FEATURES)]
