"""
shared.features.asof
====================
The executable as-of feature construction (PR 47 Commit 2, Step 2A).

Every target-derived feature of the corrected cascades is computed *as of* the
contact it describes, from the labels of earlier contacts of the permitted
fitting context only. Fitting a model on a partition does not make the rows
inside it temporally valid: a fitting row is encoded by exactly the same rule
as a held-out or new row.

Terms
-----
contact day   The PR 42 time unit: a maximal run of training rows, in source
              order, sharing year, month, weekday and euribor3m
              (``contact_day_index``). It is carried as the input column
              ``contact_day`` (``ASOF_KEY``) and is never a model feature.
context       The permitted fitting rows of one fit (covariates, contact days,
              labels), held by an immutable ``AsOfReference``. Evaluation rows
              and rows of excluded partitions are never part of it.
state         The quantities fitted on the context rows contacted before an
              as-of day ``t`` (lag ``LAG_CONTACT_DAYS``): quantile edges, bin
              rates, the median fallback, smoothed weekday x month rates, the
              global rate, curvature maps and the density scaler. A row's own
              label, same-day labels and later labels never enter its state.
eligibility   A row is encoded only if ``contact_day - lag >= COLD_START_DAYS``
              and its state holds at least ``MIN_HISTORY_ROWS`` rows and
              ``MIN_HISTORY_POSITIVES`` positives. Ineligible rows get no value
              and no fallback; they stay in availability accounting.

Families (one state, four encoders)
-----------------------------------
euribor bin rate      ``subscribe_rate_by_euribor_bin_past``; unseen or empty
                      bin -> median of the state's observed bin rates.
weekday x month rate  ``subscribe_rate_by_dow_month_past`` (Stage 1) and
                      ``dow_month_encoded_past`` (Stages 2-3), one function;
                      unseen cell -> the state's global rate.
neighbourhood density ``neighborhood_subscription_density_past``: Gaussian
                      kernel average of the state's labels in coordinates
                      standardized on the state's rows; every history row is in
                      the reference (grown, never subsampled); kernel mass below
                      ``NSD_MIN_KERNEL_MASS`` -> the state's global rate.
curvature intensity   ``economic_curvature_intensity_past``: mean over three
                      macro variables of |second difference| of the state's bin
                      rates; a value outside the bins or in an empty bin -> 0.0.

Numerical conventions (``CONSTRUCTION["numerical_conventions"]``): exact
quantile edges, never pandas' rounded interval labels; a quantile cut that
cannot form two distinct edges falls back to the equal-width cut; non-finite
inputs or outputs raise; the density is evaluated one (state, macro key) at a
time so that batch composition cannot change its reduction.

Nothing here reads a label at transform time, so scoring a batch can never
update a reference with that batch's outcomes.

Contact-day authority
---------------------
A reference authenticates the contact day of every row it holds: a context row
queried with any other day is refused, so no row can be moved after its own
outcome. It cannot know the day of a row it does not hold. Whoever supplies
held-out or new rows takes their ``contact_day`` from the canonical training
timeline (``contact_day_index`` of the 32,950 training rows; its identity is
recorded by the Step 2A diagnostic) and can authenticate them with
``check_contact_days``.

Provenance
----------
An ``AsOfEncoding`` is bound to the digest of the reference that produced it
and to the as-of inputs of the rows it encodes (``ASOF_KEY`` and
``HISTORY_COLUMNS``); ``subset`` keeps the binding. A builder refuses an
encoding from another reference, for other rows or order, or for inputs that
have changed since it was computed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

__all__ = [
    "ASOF_KEY", "RULE", "LAG_CONTACT_DAYS", "COLD_START_DAYS", "MIN_HISTORY_ROWS",
    "MIN_HISTORY_POSITIVES", "N_BINS", "SMOOTHING", "KDE_FEATURES", "KDE_BANDWIDTH",
    "CURVATURE_FEATURES", "CURVATURE_FALLBACK", "NSD_MIN_KERNEL_MASS", "FIRST_PERIOD", "HISTORY_COLUMNS",
    "EURIBOR_RATE", "DOW_MONTH_RATE", "DOW_MONTH", "NSD", "ECI", "ASOF_FEATURES",
    "STATUS", "CONSTRUCTION", "construction_digest", "AsOfError", "IneligibleRowsError",
    "contact_day_index", "attach_contact_day", "timeline_identity", "check_contact_days", "QUERY_COLUMNS",
    "AsOfReference", "AsOfState", "AsOfEncoding", "encode",
]

# ----------------------------------------------------------------------
# registered constants (PR 42 Step 3B rule past_daily_lag0, Step 5A density)
# ----------------------------------------------------------------------
ASOF_KEY = "contact_day"
RULE = "past_daily_lag0"
LAG_CONTACT_DAYS = 0
COLD_START_DAYS = 3
MIN_HISTORY_ROWS = 500
MIN_HISTORY_POSITIVES = 10
N_BINS = 20
SMOOTHING = 100
KDE_FEATURES: Tuple[str, ...] = ("euribor3m", "nr.employed", "emp.var.rate")
KDE_BANDWIDTH = 1.0
KDE_REGULARIZER = 1e-10
#: Below this kernel mass the production regularizer distorts the kernel average by more than one part per
#: million, so the density has no usable local support and takes the state's global rate.
NSD_MIN_KERNEL_MASS = KDE_REGULARIZER * 1e6
CURVATURE_FEATURES: Tuple[str, ...] = ("euribor3m", "nr.employed", "emp.var.rate")
CURVATURE_FALLBACK = 0.0
FIRST_PERIOD = "2008-05"

#: Raw columns a context must carry (besides ``ASOF_KEY``) for its states.
HISTORY_COLUMNS: Tuple[str, ...] = ("euribor3m", "nr.employed", "emp.var.rate", "day_of_week", "month")

EURIBOR_RATE = "subscribe_rate_by_euribor_bin_past"
DOW_MONTH_RATE = "subscribe_rate_by_dow_month_past"
DOW_MONTH = "dow_month_encoded_past"
NSD = "neighborhood_subscription_density_past"
ECI = "economic_curvature_intensity_past"
ASOF_FEATURES: Tuple[str, ...] = (EURIBOR_RATE, DOW_MONTH_RATE, DOW_MONTH, NSD, ECI)

#: Availability status of a queried row.
STATUS = MappingProxyType({
    "eligible": "encoded from its state",
    "cold_start": f"as-of day - lag < {COLD_START_DAYS}: no state exists",
    "insufficient_history": (f"its state holds fewer than {MIN_HISTORY_ROWS} rows or "
                             f"{MIN_HISTORY_POSITIVES} positives"),
})

CONSTRUCTION: Mapping[str, Any] = MappingProxyType({
    "id": "asof-feature-construction",
    "version": "1.0.0",
    "time_unit": ("PR 42 contact day (encoding_audit.build_time_index; ported as "
                  "shared.features.asof.contact_day_index): a maximal run of training rows, in source "
                  "order, sharing year, month, day_of_week and euribor3m. Numbered once on the training "
                  f"population and carried as the input column '{ASOF_KEY}'; never a model feature"),
    "rule": {"name": RULE, "cadence": "daily", "lag_contact_days": LAG_CONTACT_DAYS,
             "outcome_availability": ("assumed: a contact's outcome is known from the next contact day "
                                      "(lag 0, an optimistic bound; outcome times are not recorded)"),
             "history_of_day_t": "context rows with contact_day < t - lag",
             "excluded": ["the queried contact's own label", "same-day labels", "later labels",
                          "labels outside the permitted fitting context (evaluation rows, excluded "
                          "partitions)"]},
    "eligibility": {"cold_start_contact_days": COLD_START_DAYS, "min_history_rows": MIN_HISTORY_ROWS,
                    "min_history_positives": MIN_HISTORY_POSITIVES,
                    "scope": "per (row, context): recomputed inside every fitting context",
                    "ineligible_rows": ("no feature value, no fallback, no score and no automatic action; "
                                        "their labels remain history for later rows of the same context")},
    "families": {
        EURIBOR_RATE: {"fit": f"exact qcut({N_BINS}) edges of the state's euribor3m; mean label per bin",
                       "fallback": "value outside the edges or in an empty bin -> median of observed bin rates"},
        DOW_MONTH_RATE: {"fit": (f"(n*mean + {SMOOTHING}*g)/(n + {SMOOTHING}) per (day_of_week, month) cell, "
                                 "g = state global rate"),
                         "fallback": "unseen cell -> g", "same_function_as": DOW_MONTH},
        NSD: {"fit": (f"StandardScaler on the state's {list(KDE_FEATURES)}; every state row in the reference "
                      "(grown, never subsampled)"),
              "value": (f"sum_j y_j w_j / (sum_j w_j + {KDE_REGULARIZER}), "
                        f"w_j = exp(-||z - z_j||^2 / (2*{KDE_BANDWIDTH}^2))"),
              "fallback": (f"kernel mass sum_j w_j < {NSD_MIN_KERNEL_MASS:g} (the regularizer would distort the "
                           "average by more than 1e-6 relative; a new macro regime far from a short history) "
                           "-> the state's global rate g. Past-only, like the unseen-cell fallback; the mass "
                           "is reported per row"),
              "cold_start": "no value: ineligible (never a fit-row median, unlike PR 42's past_density)"},
        ECI: {"fit": (f"per variable in {list(CURVATURE_FEATURES)}: exact qcut({N_BINS}) edges, bin rates, "
                      "|second difference| over the observed bins (zeros below 3 bins)"),
              "value": "((c_euribor3m + c_nr.employed) + c_emp.var.rate) / 3",
              "fallback": f"value outside the edges or in an empty bin -> {CURVATURE_FALLBACK}"},
    },
    "numerical_conventions": {
        "quantile_edges": "exact numeric edges from pd.qcut(retbins=True); never rounded interval labels",
        "bin_lookup": "pd.cut(edges, include_lowest=True): right-closed bins, first bin closed on the left",
        "degenerate_quantiles": ("a qcut that cannot form two distinct edges (one distinct history value) "
                                 f"falls back to the equal-width cut (pd.cut, {N_BINS} bins)"),
        "non_finite": "raised on input and output; never imputed",
        "density_reduction": ("evaluated one (state, macro key) at a time with a fixed (1 x n_history) "
                              "operation, so batch composition cannot change the reduction (PR 46 traced "
                              "batch-dependent last bits to the vectorized kernel)"),
        "context_order": ("a context is sorted by (contact_day, row id), so the order in which its rows are "
                          "supplied does not change any state"),
    },
    "reference_state": ("the context rows' row ids, contact days, the three macro variables, day_of_week, "
                        "month and labels, read-only, with a content digest; states are refitted from it "
                        "on demand, so a reloaded reference reproduces every value"),
    "inference": ("a new row supplies its contact_day on the training timeline; it is encoded from the "
                  "context rows contacted before that day (all of them for a day after the timeline). "
                  "Transforms take no labels and never change a reference"),
})


def _sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, default=str).encode("ascii")).hexdigest()


def construction_digest() -> str:
    """SHA-256 of the canonical ``CONSTRUCTION`` definition."""
    return _sha256_json(_plain(CONSTRUCTION))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


class AsOfError(ValueError):
    """An input violates the as-of contract (missing key, wrong type, non-finite value)."""


class IneligibleRowsError(AsOfError):
    """Rows without a state were passed to a strict transform; they are refused, never imputed."""

    def __init__(self, counts: Mapping[str, int]):
        self.counts = dict(counts)
        super().__init__(
            "as-of contract: rows without an eligible state cannot be encoded "
            f"({', '.join(f'{k}: {v}' for k, v in self.counts.items())}); use encode() for "
            "availability accounting, and fit or score eligible rows only")


# ----------------------------------------------------------------------
# the contact-day time index
# ----------------------------------------------------------------------
def contact_day_index(X: pd.DataFrame, *, first_period: str = FIRST_PERIOD) -> pd.DataFrame:
    """
    The PR 42 time index of the training population, in ``X``'s row order.

    ``X.index`` must be the source line positions (the training side keeps
    them). Returns ``position``, ``year``, ``month``, ``period``,
    ``period_index``, ``day`` (the contact day) and ``day_of_week``. A port of
    ``feature_research.encoding_audit.build_time_index`` (verified equal), so
    production never imports the research package. Number the whole training
    population once; a subset renumbered on its own would shift its days.
    """
    if not isinstance(X, pd.DataFrame) or X.index.has_duplicates:
        raise AsOfError("contact_day_index needs a DataFrame with unique source positions as index")
    pos = np.asarray(X.index).astype(np.int64)
    order = np.argsort(pos, kind="stable")
    s = X.iloc[order]
    month = s["month"].to_numpy().astype(int)
    year = int(first_period[:4]) + np.r_[0, np.cumsum(np.diff(month) < 0)]
    dow = s["day_of_week"].to_numpy().astype(int)
    key = np.c_[year, month, dow, s["euribor3m"].to_numpy(dtype=float)]
    day = np.r_[0, np.cumsum((key[1:] != key[:-1]).any(axis=1))].astype(np.int64)
    _, period_index = np.unique(year * 12 + month, return_inverse=True)
    T = pd.DataFrame({"position": pos[order], "year": year, "month": month,
                      "period": [f"{a}-{b:02d}" for a, b in zip(year, month)],
                      "period_index": np.asarray(period_index).ravel().astype(np.int64), "day": day,
                      "day_of_week": dow}, index=X.index[order])
    return T.loc[X.index]


def attach_contact_day(X: pd.DataFrame, T: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """A copy of ``X`` with ``ASOF_KEY`` from ``T`` (default ``contact_day_index(X)``), aligned by index."""
    T = contact_day_index(X) if T is None else T
    if not T.index.equals(X.index) and not set(X.index) <= set(T.index):
        raise AsOfError("the time index does not cover every row")
    return X.assign(**{ASOF_KEY: T.loc[X.index, "day"].to_numpy(dtype=np.int64)})


def timeline_identity(X: pd.DataFrame) -> Dict[str, Any]:
    """Rows, days, periods and a SHA-256 over (row id, contact day) in row-id order."""
    day = _days(X)
    ids = np.asarray(X.index).astype(np.int64)
    order = np.argsort(ids, kind="stable")
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(ids[order]).tobytes())
    h.update(np.ascontiguousarray(day[order]).tobytes())
    return {"rows": int(len(day)), "contact_days": int(len(np.unique(day))),
            "first_day": int(day.min()) if len(day) else None, "last_day": int(day.max()) if len(day) else None,
            "sha256": h.hexdigest()}


def check_contact_days(X: pd.DataFrame, T: pd.DataFrame) -> None:
    """
    Refuse rows whose ``ASOF_KEY`` is not their day on the canonical timeline
    ``T`` (``contact_day_index`` of the training population), or that are not on it.
    """
    days = _days(X)
    on = X.index.isin(T.index)
    if not on.all():
        raise AsOfError(f"as-of contract: {int((~on).sum())} rows are not on the canonical timeline")
    wrong = days != T.loc[X.index, "day"].to_numpy(dtype=np.int64)
    if wrong.any():
        raise AsOfError(f"as-of contract: {int(wrong.sum())} rows carry a contact day other than the canonical "
                        f"timeline's (e.g. row {X.index[wrong][0]!r})")


def _digest_named(seed: str, named) -> str:
    """SHA-256 of a seed and named arrays (each prefixed by its name and byte length)."""
    h = hashlib.sha256(seed.encode("ascii"))
    for name, a in named:
        a = np.asarray(a)
        data = (np.ascontiguousarray(a).tobytes() if a.dtype != object
                else "\x1f".join(map(str, a)).encode("utf-8"))
        h.update(name.encode("ascii") + len(data).to_bytes(8, "little") + data)
    return h.hexdigest()


#: The query inputs an encoding depends on, besides the row ids.
QUERY_COLUMNS: Tuple[str, ...] = (ASOF_KEY,) + HISTORY_COLUMNS


def _query_digest(inputs: pd.DataFrame) -> str:
    return _digest_named(construction_digest() + "|query",
                         [("row_ids", np.asarray(inputs.index))] + [(c, inputs[c].to_numpy()) for c in QUERY_COLUMNS])


# ----------------------------------------------------------------------
# input checks
# ----------------------------------------------------------------------
def _days(X: pd.DataFrame) -> np.ndarray:
    if not isinstance(X, pd.DataFrame):
        raise AsOfError("a DataFrame of raw rows is required")
    if ASOF_KEY not in X.columns:
        raise AsOfError(f"as-of contract: column '{ASOF_KEY}' (the PR 42 contact day) is required")
    col = X[ASOF_KEY]
    if not pd.api.types.is_integer_dtype(col):
        raise AsOfError(f"'{ASOF_KEY}' must be an integer column, got {col.dtype}")
    return col.to_numpy().astype(np.int64)


def _require(X: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in X.columns]
    if missing:
        raise AsOfError(f"as-of contract: missing raw columns {missing}")
    if X.index.has_duplicates:
        raise AsOfError("as-of contract: duplicated row index")
    for c in ("day_of_week", "month"):
        if c in columns and not pd.api.types.is_integer_dtype(X[c]):
            raise AsOfError(f"'{c}' must be integer-encoded, got {X[c].dtype}")
    numeric = X[[c for c in columns if c not in ("day_of_week", "month")]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise AsOfError("as-of contract: non-finite raw values are refused, never imputed")


def _labels(y, X: pd.DataFrame) -> np.ndarray:
    if isinstance(y, pd.Series):
        if not y.index.equals(X.index):
            raise AsOfError("labels must be indexed like the context rows (order included)")
        y = y.to_numpy()
    v = np.asarray(y)
    if v.shape != (len(X),) or not np.isin(v, (0, 1)).all():
        raise AsOfError("labels must be one 0/1 value per context row")
    return v.astype(float)


def _row_key(ids: np.ndarray) -> np.ndarray:
    try:
        return ids.astype(np.int64)
    except (TypeError, ValueError):
        return np.asarray([str(v) for v in ids], dtype=object)


# ----------------------------------------------------------------------
# bin statistics (ported from feature_research.feature_engineering.derivatives)
# ----------------------------------------------------------------------
def _fit_bin_rates(x: np.ndarray, y: np.ndarray, n_bins: int) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Exact quantile edges of ``x``, the mean label per bin (NaN for an empty
    bin) and whether the equal-width fallback was used: a qcut that fails or
    cannot form two distinct edges falls back to the equal-width cut
    (``CONSTRUCTION['numerical_conventions']``).
    """
    xs = pd.Series(np.asarray(x, dtype=float))
    fallback = False
    try:
        codes, edges = pd.qcut(xs, q=n_bins, labels=False, retbins=True, duplicates="drop")
        if len(edges) < 2:
            raise ValueError("fewer than two distinct quantile edges")
    except ValueError:
        fallback = True
        codes, edges = pd.cut(xs, bins=n_bins, labels=False, retbins=True, duplicates="drop")
    observed = pd.Series(np.asarray(y, dtype=float)).groupby(codes).mean()
    rates = np.full(len(edges) - 1, np.nan)
    rates[observed.index.astype(int)] = observed.to_numpy()
    return np.asarray(edges, dtype=float), rates, fallback


def _abs_curvature(rates: np.ndarray) -> np.ndarray:
    """|discrete second difference| over the observed bins; NaN for empty bins, zeros below 3 bins."""
    out = np.full_like(rates, np.nan)
    obs = ~np.isnan(rates)
    r = rates[obs]
    out[obs] = np.abs(np.gradient(np.gradient(r))) if len(r) >= 3 else np.zeros_like(r)
    return out


def _lookup(x: np.ndarray, edges: np.ndarray, values: np.ndarray) -> np.ndarray:
    """``values[bin]`` of each value under the exact edges; NaN outside the edges or in an empty bin."""
    codes = pd.cut(pd.Series(np.asarray(x, dtype=float)), bins=edges, labels=False, include_lowest=True)
    valid = codes.notna().to_numpy()
    out = np.full(len(x), np.nan)
    out[valid] = values[codes.to_numpy()[valid].astype(int)]
    return out


def _kernel_average(z: np.ndarray, ref: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """The production density kernel (``shared.stage2.feature_engineering._apply_kde``) for one key."""
    dists = cdist(z.reshape(1, -1), ref, metric="euclidean")
    weights = np.exp(-(dists ** 2) / (2 * KDE_BANDWIDTH ** 2))
    mass = weights.sum(axis=1, keepdims=True)
    weights /= mass + KDE_REGULARIZER
    return float((weights @ y)[0]), float(mass[0, 0])


# ----------------------------------------------------------------------
# reference and states
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class AsOfState:
    """One state: everything fitted on the first ``rows`` context rows (those before its day)."""

    rows: int
    positives: int
    global_rate: float
    euribor_edges: np.ndarray
    euribor_rates: np.ndarray
    euribor_median: float
    cell_keys: np.ndarray
    cell_rates: np.ndarray
    curvature: Mapping[str, Tuple[np.ndarray, np.ndarray]]
    scaler: StandardScaler
    #: Binned variables whose quantile cut fell back to the equal-width cut (one distinct value).
    degenerate: Tuple[str, ...] = ()

    def bins(self) -> Dict[str, int]:
        """Observed bins per binned variable (the history behind each encoder)."""
        out = {"euribor3m_rate": int(np.isfinite(self.euribor_rates).sum())}
        out.update({f"{v}_curvature": int(np.isfinite(c).sum()) for v, (_, c) in self.curvature.items()})
        return out


class AsOfReference:
    """
    The immutable dated history of one permitted fitting context.

    ``X`` holds the context rows (raw columns with ``ASOF_KEY``) and ``y`` their
    labels; nothing else is ever added. Rows are kept sorted by (contact day,
    row id), so the supplied order does not matter. States are fitted on demand
    and cached by history size; the cache is not pickled.
    """

    def __init__(self, X: pd.DataFrame, y, *, label: Optional[str] = None):
        day = _days(X)
        _require(X, HISTORY_COLUMNS)
        yv = _labels(y, X)
        ids = np.asarray(X.index)
        order = np.lexsort((_row_key(ids), day))
        self.row_ids = ids[order]
        self.day = day[order]
        self.macro = X[list(KDE_FEATURES)].to_numpy(dtype=float)[order]
        self.dow = X["day_of_week"].to_numpy().astype(np.int64)[order]
        self.month = X["month"].to_numpy().astype(np.int64)[order]
        self.y = yv[order]
        self.cum_positives = np.r_[0.0, np.cumsum(self.y)].astype(np.int64)
        self.label = label
        self._freeze()
        self._reset_caches()

    def _reset_caches(self) -> None:
        self._states: Dict[int, AsOfState] = {}
        self._digest: Optional[str] = None
        self._by_id: Optional[Tuple[np.ndarray, np.ndarray]] = None

    # -- immutability and persistence -----------------------------------
    _ARRAYS = ("row_ids", "day", "macro", "dow", "month", "y", "cum_positives")

    def _freeze(self) -> None:
        for name in self._ARRAYS:
            getattr(self, name).setflags(write=False)

    def __getstate__(self):
        state = self.__dict__.copy()
        for cache in ("_states", "_digest", "_by_id"):
            state.pop(cache, None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        for name in self._ARRAYS:
            setattr(self, name, np.array(getattr(self, name), copy=True))
        self._freeze()
        self._reset_caches()

    @property
    def n_rows(self) -> int:
        return int(len(self.day))

    def digest(self) -> str:
        """SHA-256 over the construction digest and every reference array (cached; recomputed after reload)."""
        if self._digest is None:
            self._digest = _digest_named(construction_digest(), [(name, getattr(self, name)) for name in
                                                                 ("row_ids", "day", "macro", "dow", "month", "y")])
        return self._digest

    def identity(self) -> Dict[str, Any]:
        return {"construction": CONSTRUCTION["id"], "construction_version": CONSTRUCTION["version"],
                "construction_sha256": construction_digest(), "label": self.label,
                "rows": self.n_rows, "positives": int(self.cum_positives[-1]),
                "first_day": int(self.day[0]) if self.n_rows else None,
                "last_day": int(self.day[-1]) if self.n_rows else None, "sha256": self.digest()}

    def contains(self, row_ids) -> np.ndarray:
        """Which of ``row_ids`` are context rows (to prove evaluation rows are not)."""
        return np.isin(np.asarray(row_ids), self.row_ids)

    def recorded_days(self, row_ids) -> Tuple[np.ndarray, np.ndarray]:
        """For each id: whether it is a context row, and its recorded contact day (-1 if it is not)."""
        query = _row_key(np.asarray(row_ids))
        if self._by_id is None:
            keys = _row_key(self.row_ids)
            order = np.argsort(keys, kind="stable")
            self._by_id = (keys[order], self.day[order])
        keys, days = self._by_id
        if keys.dtype != query.dtype:
            keys, query = keys.astype(str).astype(object), query.astype(str).astype(object)
            order = np.argsort(keys, kind="stable")
            keys, days = keys[order], days[order]
        if len(keys) == 0:
            return np.zeros(len(query), bool), np.full(len(query), -1, dtype=np.int64)
        pos = np.clip(np.searchsorted(keys, query), 0, len(keys) - 1)
        known = keys[pos] == query
        return known, np.where(known, days[pos], -1).astype(np.int64)

    # -- states ---------------------------------------------------------
    def history_size(self, t) -> np.ndarray:
        """Context rows contacted before as-of day ``t`` (vectorised)."""
        return np.searchsorted(self.day, np.asarray(t), side="left")

    def state_of_size(self, n: int) -> AsOfState:
        n = int(n)
        if n < 1 or n > self.n_rows:
            raise AsOfError(f"no state holds {n} rows")
        if n not in self._states:
            self._states[n] = _fit_state(self, n)
        return self._states[n]

    def state(self, t: int) -> Optional[AsOfState]:
        n = int(self.history_size(t))
        return None if n == 0 else self.state_of_size(n)


def _fit_state(ref: AsOfReference, n: int) -> AsOfState:
    macro, yv = ref.macro[:n], ref.y[:n]
    g = float(np.mean(yv))
    e_edges, e_rates, e_fallback = _fit_bin_rates(macro[:, 0], yv, N_BINS)
    degenerate = ["euribor3m_rate"] if e_fallback else []
    key = ref.dow[:n] * 100 + ref.month[:n]
    keys, inv = np.unique(key, return_inverse=True)
    inv = np.asarray(inv).ravel()
    cnt = np.bincount(inv, minlength=len(keys)).astype(float)
    pos = np.bincount(inv, weights=yv, minlength=len(keys))
    mean = pos / cnt
    rates = (cnt * mean + SMOOTHING * g) / (cnt + SMOOTHING)
    curvature = {}
    for j, var in enumerate(KDE_FEATURES):
        if var not in CURVATURE_FEATURES:
            continue
        edges, r, fell_back = _fit_bin_rates(macro[:, j], yv, N_BINS)
        curvature[var] = (edges, _abs_curvature(r))
        if fell_back:
            degenerate.append(f"{var}_curvature")
    # Column-major, as the production engineer's DataFrame of the three macro columns: numpy's axis-0
    # sums follow memory layout, so a row-major copy would move the scaler's last bits.
    scaler = StandardScaler().fit(np.asfortranarray(macro))
    return AsOfState(rows=n, positives=int(ref.cum_positives[n]), global_rate=g,
                     euribor_edges=e_edges, euribor_rates=e_rates,
                     euribor_median=float(np.nanmedian(e_rates)), cell_keys=keys, cell_rates=rates,
                     curvature=MappingProxyType(curvature), scaler=scaler, degenerate=tuple(degenerate))


# ----------------------------------------------------------------------
# encoding
# ----------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class AsOfEncoding:
    """
    The as-of values of some rows (NaN where ineligible) and their availability, both indexed like them,
    bound to the digest of the reference that produced them and to the rows' as-of inputs
    (``QUERY_COLUMNS``).
    """

    features: pd.DataFrame
    availability: pd.DataFrame
    reference_sha256: str
    inputs: pd.DataFrame

    def __post_init__(self):
        idx = self.features.index
        if not (self.availability.index.equals(idx) and self.inputs.index.equals(idx)):
            raise AsOfError("an encoding's values, availability and inputs must share one row index")
        if tuple(self.inputs.columns) != QUERY_COLUMNS:
            raise AsOfError(f"an encoding's inputs must be {list(QUERY_COLUMNS)}")

    def subset(self, rows) -> "AsOfEncoding":
        """The encoding of some of its rows (a boolean mask in row order, or row labels), still bound."""
        arr = np.asarray(rows)
        if arr.dtype == bool:
            if arr.shape != (len(self.features),):
                raise AsOfError("a subset mask must have one entry per encoded row")
            pick = lambda f: f.iloc[np.flatnonzero(arr)]
        else:
            pick = lambda f: f.loc[rows]
        return AsOfEncoding(pick(self.features), pick(self.availability), self.reference_sha256,
                            pick(self.inputs))

    def query_sha256(self) -> str:
        """Digest of the encoded rows' ids and as-of inputs."""
        return _query_digest(self.inputs)

    def check_binding(self, reference: "AsOfReference", X: pd.DataFrame) -> None:
        """Refuse reuse under another reference, for other rows or order, or after the inputs changed."""
        if self.reference_sha256 != reference.digest():
            raise AsOfError("as-of contract: the encoding was computed under another reference (fitting context)")
        if not isinstance(X, pd.DataFrame) or not X.index.equals(self.inputs.index):
            raise AsOfError("as-of contract: the encoding was computed for other rows or another row order")
        missing = [c for c in QUERY_COLUMNS if c not in X.columns]
        if missing:
            raise AsOfError(f"as-of contract: missing raw columns {missing}")
        changed = [c for c in QUERY_COLUMNS if not np.array_equal(X[c].to_numpy(), self.inputs[c].to_numpy())]
        if changed:
            raise AsOfError(f"as-of contract: stale encoding, the inputs {changed} changed since it was computed")

    @property
    def eligible(self) -> np.ndarray:
        return self.availability["eligible"].to_numpy()

    def counts(self) -> Dict[str, int]:
        return {s: int((self.availability["status"] == s).sum()) for s in STATUS}

    def require_eligible(self) -> "AsOfEncoding":
        if not self.eligible.all():
            raise IneligibleRowsError({k: v for k, v in self.counts().items() if k != "eligible" and v})
        return self


def encode(reference: AsOfReference, X: pd.DataFrame) -> AsOfEncoding:
    """
    The as-of encodings of the rows of ``X`` under ``reference``.

    Each row uses the state of its own contact day (minus the lag); rows of the
    context itself are encoded by the same rule. Ineligible rows get NaN
    values, never a fallback. No label is read.
    """
    days = _days(X)
    _require(X, HISTORY_COLUMNS)
    known, recorded = reference.recorded_days(X.index)
    moved = known & (recorded != days)
    if moved.any():
        i = int(np.flatnonzero(moved)[0])
        raise AsOfError(
            f"as-of contract: {int(moved.sum())} context row(s) queried with a contact day other than the "
            f"reference's (row {X.index[i]!r}: {int(days[i])} vs {int(recorded[i])}); a context row is encoded "
            "only at its own day, so its own label can never reach it")
    t = days - LAG_CONTACT_DAYS
    n_hist = reference.history_size(t)
    pos_hist = reference.cum_positives[n_hist]
    cold = t < COLD_START_DAYS
    enough = (n_hist >= MIN_HISTORY_ROWS) & (pos_hist >= MIN_HISTORY_POSITIVES)
    eligible = ~cold & enough
    status = np.where(cold, "cold_start", np.where(eligible, "eligible", "insufficient_history"))

    n = len(X)
    out = {f: np.full(n, np.nan) for f in ASOF_FEATURES}
    flags = {"euribor_fallback": np.zeros(n, bool), "cell_unseen": np.zeros(n, bool),
             **{f"curvature_fallback_{v}": np.zeros(n, bool) for v in CURVATURE_FEATURES},
             "nsd_low_support": np.zeros(n, bool), "degenerate_bins": np.zeros(n, bool)}
    mass = np.full(n, np.nan)
    bins = np.zeros(n, dtype=np.int64)

    macro = X[list(KDE_FEATURES)].to_numpy(dtype=float)
    cell = X["day_of_week"].to_numpy().astype(np.int64) * 100 + X["month"].to_numpy().astype(np.int64)
    for size in np.unique(n_hist[eligible]):
        rows = np.flatnonzero(eligible & (n_hist == size))
        st = reference.state_of_size(int(size))
        e = _lookup(macro[rows, 0], st.euribor_edges, st.euribor_rates)
        flags["euribor_fallback"][rows] = np.isnan(e)
        out[EURIBOR_RATE][rows] = np.where(np.isnan(e), st.euribor_median, e)
        p = np.searchsorted(st.cell_keys, cell[rows])
        seen = (p < len(st.cell_keys)) & (st.cell_keys[np.clip(p, 0, len(st.cell_keys) - 1)] == cell[rows])
        d = np.full(len(rows), st.global_rate)
        d[seen] = st.cell_rates[p[seen]]
        flags["cell_unseen"][rows] = ~seen
        out[DOW_MONTH_RATE][rows] = d
        out[DOW_MONTH][rows] = d
        c = []
        for j, var in enumerate(KDE_FEATURES):
            edges, curv = st.curvature[var]
            v = _lookup(macro[rows, j], edges, curv)
            flags[f"curvature_fallback_{var}"][rows] = np.isnan(v)
            c.append(np.where(np.isnan(v), CURVATURE_FALLBACK, v))
        out[ECI][rows] = ((c[0] + c[1]) + c[2]) / 3.0
        flags["degenerate_bins"][rows] = bool(st.degenerate)
        bins[rows] = int(np.isfinite(st.euribor_rates).sum())
        ref_z = st.scaler.transform(reference.macro[:size])
        keys, inv = np.unique(macro[rows], axis=0, return_inverse=True)
        inv = np.asarray(inv).ravel()
        zk = st.scaler.transform(keys)
        vals, masses = np.empty(len(keys)), np.empty(len(keys))
        for i in range(len(keys)):                       # one key at a time (density_reduction)
            vals[i], masses[i] = _kernel_average(zk[i], ref_z, reference.y[:size])
        low = masses < NSD_MIN_KERNEL_MASS
        vals[low] = st.global_rate
        out[NSD][rows] = vals[inv]
        mass[rows] = masses[inv]
        flags["nsd_low_support"][rows] = low[inv]

    features = pd.DataFrame(out, index=X.index)[list(ASOF_FEATURES)]
    done = features.to_numpy()[eligible]
    if not np.isfinite(done).all():
        raise AsOfError("as-of contract: a non-finite encoded value was produced")
    availability = pd.DataFrame({
        "status": status, "eligible": eligible, "as_of_day": t, "history_rows": n_hist,
        "history_positives": pos_hist, "euribor_bins": bins, **flags, "nsd_kernel_mass": mass,
    }, index=X.index)
    return AsOfEncoding(features, availability, reference.digest(), X[list(QUERY_COLUMNS)].copy())
