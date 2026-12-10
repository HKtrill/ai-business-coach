"""
corrected_cascade.stage3
========================
Stage 3 on the shared corrected ``jed_alone`` block (``stage3-features``
2.0.0, 13 ordered columns) for both the EBM and XGBoost.

The block
    ``make_block``: ``Stage3Block.build`` on the pool's fitting rows with the
    history-bound ``Stage3AsOfPipeline`` as the pipeline factory, the R5 plan
    (three tuning folds, three inner folds each, seed 42) and fitting-local
    class-balanced weights computed from each fit's own labels (R5
    ``make_block``). ``clean_inf`` and ``impute_missing`` are off: the as-of
    pipeline refuses ineligible rows, and the cleaner can impute nothing.
EBM interaction lock (``ebm_interaction_lock``)
    R6 on the compact candidates ``zero`` and ``campaign`` (``campaign x
    emp_var_rate_sigmoid_slope``) against the corrected fixed-two design
    (adding ``euribor3m_sigmoid_slope x economic_curvature_intensity_past``) as
    the fitting-local reference: ``r6.evaluate`` guards, the net floor
    recomputed from the reference's own Stage 2 abstention decisions, the
    loss3 margin and the complexity tie-break (``r6.select``). If neither
    candidate qualifies, the fixed-two design is the experimental fallback and
    the failed simplification gate is recorded.
XGBoost training lock (``xgb_training_lock``)
    PR 44 weighting on identical inner partitions: class-balanced versus unit
    weights (``stage3_weighting.compare``: raw F2 at 0.5, log-loss and AP;
    calibrated deferred log-loss benefit, all-row and deferred safeguards,
    the loss3 margin, the 20% matched-time tie rule, the balanced fallback).
Producers (``fit_producer``)
    The locked design refitted on every fitting row of the pool; the PR 44
    pool-level gate (three-fold inner-OOF ECE above 0.05 activates isotonic,
    otherwise identity; one map fit when it opens) and raw F2 cut on the same
    fitting-local OOF scores (``stage3_optimization.mapping`` / ``selector``).
    The producer takes the lock itself: its decision fixes design and
    weighting, and the OOF stream is authenticated (``stream_identity``)
    against the block's rows, order, labels, plan and reference. Served
    through the ordinary ``Stage3ServingModel`` on the fitted serving builder:
    ``scores_rows`` authenticates training-population rows against the
    canonical timeline, ``scores_new_rows`` / ``artifact_scores`` serve new
    rows. Raw rankings, calibrated probabilities, flags and the cut are kept
    apart; saturated probabilities are retained and reported
    (``saturation_report``).

The fitting-local upstream streams the gates read (Stage 1 flags, Stage 2
abstentions) are inputs: Commit 3 produces them inside each bundle;
``selection_rows`` accepts them only as binary, unique and indexed by exactly
the block's fitting rows.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from shared.features.fitting import FittingPool, check_known_contact_days, labels_sha256, rows_sha256
from shared.features.schemas import STAGE3_CONTRACT

#: The corrected PR 42 fixed-two design (ECI is the corrected as-of column).
FIXED_TWO = (("campaign", "emp_var_rate_sigmoid_slope"),
             ("euribor3m_sigmoid_slope", "economic_curvature_intensity_past"))
REFERENCE = "fixed_two"
CANDIDATES = ("zero", "campaign")
TRACE_TOLERANCE = 1e-9
INF = float("inf")


def _research():
    """The registered PR 44 procedures (imported on use: research modules stay out of import time)."""
    from feature_research import stage3_optimization as opt
    from feature_research import stage3_r5 as r5
    from feature_research import stage3_r6 as r6
    from feature_research import stage3_simplification as simp
    from feature_research import stage3_weighting as wt
    return r5, r6, wt, opt, simp


def features() -> list:
    return list(STAGE3_CONTRACT["features"])


def shared_contract() -> Dict[str, Any]:
    return {"features": features(), "pairs": [list(p) for p in FIXED_TWO],
            "version": f"{STAGE3_CONTRACT['id']}/{STAGE3_CONTRACT['version']}"}


def designs() -> Dict[str, Dict[str, Any]]:
    """The three EBM designs through R6's own ``design``."""
    _, r6, *_ = _research()
    return {o: r6.design(shared_contract(), o) for o in (REFERENCE, *CANDIDATES)}


def xgb_contract() -> Dict[str, Any]:
    return {"features": features(), "pairs": [],
            "version": f"{STAGE3_CONTRACT['id']}/{STAGE3_CONTRACT['version']}"}


# ---------------------------------------------------------------------------------------------------
# block and selection rows
# ---------------------------------------------------------------------------------------------------
def make_block(pool: FittingPool, *, n_folds: int = 3, random_state: int = 42):
    """The shared corrected Stage 3 block of a pool (identical for both arms)."""
    from shared.stage3.data import BalancedWeights, Stage3Block
    names = features()
    block = Stage3Block.build(pool.X_fit, pool.y_fit, pool.X_fit.iloc[:1], pool.y_fit.iloc[:1],
                              pool.stage3_pipeline(), n_tune_folds=n_folds, n_eval_folds=n_folds,
                              random_state=random_state, clean_inf=False, impute_missing=False,
                              expected_features=names, build_reporting_frames=False, verbose=False)
    if list(block.X_train.columns) != names:
        raise ValueError("Stage 3 block columns are not the corrected jed_alone order")
    # Fitting-local class weights from each fit's own labels (R5 make_block).
    for frames in [block.tune_folds, *block.require_inner_folds()]:
        for frame in frames:
            frame.w_tr = BalancedWeights.balanced(frame.y_tr).vector
    return block


def _binary_stream(name: str, s, idx: pd.Index) -> np.ndarray:
    """A 0/1 stream indexed by exactly the block's fitting rows, in block order."""
    if not isinstance(s, pd.Series):
        raise ValueError(f"{name} must be a pandas Series indexed by row id")
    if s.index.has_duplicates:
        raise ValueError(f"{name}: duplicate row ids")
    if len(s) != len(idx) or not s.index.isin(idx).all() or not idx.isin(s.index).all():
        raise ValueError(f"{name}: its row ids are not exactly the block's fitting rows")
    v = s.loc[idx]
    if v.isna().any():
        raise ValueError(f"{name}: missing values")
    if v.dtype != bool and not v.isin([0, 1]).all():
        raise ValueError(f"{name}: values must be binary (bool or 0/1)")
    return v.to_numpy().astype(bool)


def selection_rows(block, upstream: pd.Series, deferred: pd.Series) -> pd.DataFrame:
    """
    The fitting-local rows every gate reads, positional like the block's streams:
    label, tuning fold, Stage 2 abstention and Stage 1 flag (``lr_flag`` and
    ``upstream`` name the same column for R6 and the weighting procedure).
    Both streams must be binary, unique and indexed by exactly the fitting rows.
    """
    idx = block.y_train.index
    if idx.has_duplicates or len(block.tune_plan.fold_id) != len(idx):
        raise ValueError("Stage 3 block rows and tuning plan disagree")
    flag = _binary_stream("upstream", upstream, idx)
    return pd.DataFrame({"y": block.y_train.to_numpy().astype(int), "fold": block.tune_plan.fold_id,
                         "deferred": _binary_stream("deferred", deferred, idx), "lr_flag": flag, "upstream": flag})


def stream_identity(block, arm: str, contract: Mapping[str, Any], weighting: str, raw) -> Dict[str, Any]:
    """
    What links a pool OOF raw stream to the producer that may use it: the block's
    fitting rows in order, their labels, the tuning plan, the pool reference, the
    design and weighting that produced it, and the scores themselves.
    """
    idx = block.y_train.index
    plan = np.asarray(block.tune_plan.fold_id, dtype=np.int64)
    return {"arm": arm, "features": list(contract["features"]), "pairs": [list(p) for p in contract["pairs"]],
            "weighting": weighting, "rows_sha256": rows_sha256(idx), "labels_sha256": labels_sha256(idx, block.y_train),
            "plan_sha256": hashlib.sha256(np.ascontiguousarray(plan).tobytes()).hexdigest(),
            "reference_sha256": block.pipeline.serving_builder.reference_.digest(),
            "raw_sha256": hashlib.sha256(np.ascontiguousarray(np.asarray(raw, dtype=np.float64)).tobytes()).hexdigest()}


def support(rows: pd.DataFrame) -> Dict[str, Any]:
    """
    R5's support table: Stage 2 abstentions by inner fold and class. Below 20 in
    any cell the gates are inconclusive (``r5.compare``); with no abstention at
    all (full Stage 2 coverage, a valid operating result) the registered metric
    code cannot run, so the same inconclusive outcome is recorded directly.
    """
    sub = rows.loc[rows.deferred]
    sizes = pd.crosstab(sub.fold, sub.y).reindex(index=range(3), columns=[0, 1], fill_value=0)
    return {"abstentions": int(len(sub)), "table": sizes.to_numpy().tolist(),
            "sufficient": bool(sizes.to_numpy().min() >= 20)}


INCONCLUSIVE = "inconclusive support: no Stage 2 abstentions"


def _fit(block, arm, contract, settings, ledger, context):
    r5, *_ = _research()
    current = []
    try:
        return r5.fit_option(block, arm, contract, settings, current, INF, context)
    finally:
        ledger.extend(current)


# ---------------------------------------------------------------------------------------------------
# EBM interaction lock
# ---------------------------------------------------------------------------------------------------
def net_floor(rows: pd.DataFrame, reference: Mapping[str, np.ndarray]) -> float:
    """R5's floor on Stage 2 abstentions, recomputed from the fitting-local reference decisions."""
    *_, simp = _research()
    dec = np.asarray(reference["raw"]) >= np.asarray(reference["cut"])
    comp = simp.complementarity(rows.y, rows.lr_flag, rows.deferred, {"baseline": dec, "candidate": dec})
    r = comp["against_reference"].set_index("population").loc["Stage 2 abstentions"]
    return float(r.reference_net + simp.TOL["net_abstain_share"] * r.rows)


def ebm_interaction_lock(block, rows: pd.DataFrame, settings: Mapping[str, Any], policy: Mapping[str, Any],
                         *, margin: float, ledger: Optional[list] = None, context: Optional[dict] = None):
    """Fit the reference and both candidates on identical partitions; apply R6's rule to the candidates."""
    _, r6, *_ = _research()
    ledger = [] if ledger is None else ledger
    streams, metadata = {}, {}
    for option, contract in designs().items():
        streams[option], metadata[option] = _fit(block, "EBM", contract, settings, ledger,
                                                 dict(context or {}, arm="EBM", option=option))
    reference = streams[REFERENCE]
    floor = net_floor(rows, reference)
    held = support(rows)
    if held["abstentions"] == 0:
        results = {o: {"eligible": False, "status": INCONCLUSIVE, "support": held["table"], "floor": floor}
                   for o in CANDIDATES}
    else:
        results = {o: r6.evaluate(rows, reference, streams[o], reference, floor, policy) for o in CANDIDATES}
    choice = r6.select({k: results.get(k, {"eligible": False}) for k in r6.OPTIONS}, margin)
    if choice is not None and choice not in CANDIDATES:
        raise AssertionError("R6 selected outside the registered compact candidates")
    return {"arm": "EBM", "lock": choice or REFERENCE, "choice": choice,
            "status": "qualified simplification" if choice else
                      "simplification gate failed: fixed-two experimental fallback",
            "floor": floor, "support": held, "results": results, "streams": streams, "metadata": metadata,
            "designs": designs(),
            "identities": {o: stream_identity(block, "EBM", c, "balanced", streams[o]["raw"])
                           for o, c in designs().items()}}


def ebm_diagnostics(block, clock: pd.DataFrame, contract: Mapping[str, Any], scores: Mapping[str, Any]):
    """R6 ``describe``: main-effect shapes, supported pair cells, term ablations and raw-link fidelity."""
    _, r6, *_ = _research()
    return r6.describe(block, clock.loc[block.X_train.index], contract, scores)


# ---------------------------------------------------------------------------------------------------
# XGBoost training lock
# ---------------------------------------------------------------------------------------------------
def xgb_training_lock(block, rows: pd.DataFrame, settings: Mapping[str, Any], policy: Mapping[str, Any],
                      *, ledger: Optional[list] = None, context: Optional[dict] = None,
                      fit_times: Optional[Mapping[str, float]] = None):
    """Balanced versus unit weights on identical inner partitions; the PR 44 weighting rule."""
    _, _, wt, *_ = _research()
    ledger = [] if ledger is None else ledger
    streams, metadata, parts = {}, {}, {}
    for mode, use in (("balanced", block), ("unweighted", wt.unit_weight_block(block))):
        start = len(ledger)
        streams[mode], metadata[mode] = _fit(use, "XGB", xgb_contract(), settings, ledger,
                                             dict(context or {}, arm="XGB", weighting=mode))
        parts[mode] = ledger[start:]
    if any(a["ids"] != b["ids"] or a["rows"] != b["rows"]
           for a, b in zip(parts["balanced"], parts["unweighted"], strict=True)):
        raise ValueError("Balanced and unweighted producer rows differ")
    timing = dict(fit_times) if fit_times is not None else \
        {m: sum(e["seconds"] for e in parts[m]) for m in parts}
    held = support(rows)
    if held["abstentions"] == 0:
        choice, reason = wt.select({}, None, policy["rules"]["loss3"]["margin"], timing)   # balanced fallback
        result = {"choice": choice, "reason": f"{reason} ({INCONCLUSIVE})", "loss_benefit": None,
                  "evidence": {"status": "inconclusive", "support": held["table"]}, "rankings": None,
                  "decisions": None, "matched_fit_seconds": timing}
    else:
        result = wt.compare("XGB", rows, streams["balanced"], streams["unweighted"], policy, fit_times=timing)
    return {"arm": "XGB", "lock": result["choice"], "reason": result["reason"], "result": result,
            "support": held, "streams": streams, "metadata": metadata, "matched_fit_seconds": timing,
            "identities": {m: stream_identity(block, "XGB", xgb_contract(), m, streams[m]["raw"])
                           for m in streams}}


# ---------------------------------------------------------------------------------------------------
# producers
# ---------------------------------------------------------------------------------------------------
def calibration_gate(cfg: Mapping[str, Any], oof_raw: np.ndarray, y) -> tuple:
    """
    The PR 44 pool-level gate and map (``stage3_optimization.mapping``, step for
    step, keeping the fitted mapper so the producer can serve it): ``(mapper or
    None, gate)``. One map fit when the gate opens, none otherwise. Equality
    with ``mapping`` is a test (``tests/stage3/test_corrected_stage3.py``).
    """
    r5, *_ = _research()
    cal = r5.Stage3Calibrator(cfg["calibration_method"], cfg["ece_threshold"], cfg["ece_bins"],
                              cfg["force_calibration"], cfg["random_state"])
    s, y = np.asarray(oof_raw, dtype=float), np.asarray(y).astype(int)
    gate = bool(cal.force or r5.calculate_ece(y, s, cal.ece_bins) > cal.ece_threshold)
    mapper = cal._fit_mapper(s, y) if gate else None
    mapped = cal._apply(mapper, s) if gate else s
    if not np.isfinite(mapped).all() or (mapped < 0).any() or (mapped > 1).any():
        raise ValueError("Invalid calibrated probability")
    return mapper, gate


def raw_cut(cfg: Mapping[str, Any], oof_raw: np.ndarray, y) -> float:
    _, _, _, opt, _ = _research()
    return float(opt.selector(cfg).select(pd.Series(np.asarray(y).astype(int)), np.asarray(oof_raw, dtype=float),
                                          keep_sweep=False).threshold)


def additive_trace_error(model, X: pd.DataFrame) -> float:
    """Max |sum of EBM terms + intercept - decision function| on the same input."""
    terms = model.eval_terms(X)
    total = terms.sum(axis=1) + float(np.asarray(model.intercept_).item())
    return float(np.max(np.abs(total - model.decision_function(X))))


def _scores(serving, cut: float, X_raw: pd.DataFrame) -> pd.DataFrame:
    """Raw ranking score, calibrated probability, flag and margin: four separate outputs."""
    raw = serving.predict_proba_raw(X_raw)
    cal = serving.predict_proba_calibrated(X_raw)
    return pd.DataFrame({"raw": raw, "calibrated": cal, "flag": raw >= cut, "margin": raw - cut}, index=X_raw.index)


@dataclass
class Stage3Producer:
    """
    A locked Stage 3 producer of one pool: model, map and cut. ``serving`` is an
    ordinary ``Stage3ServingModel`` on the fitted serving builder (what
    ``artifact()`` persists); ``engineer`` is the pool's history-bound engineer,
    kept in session only to authenticate training-population rows.
    """

    arm: str
    contract: Dict[str, Any]
    weighting: str
    serving: Any                     # shared.stage3.estimator.Stage3ServingModel (serving builder)
    cut: float
    calibration_gate: bool
    identity: Dict[str, Any] = field(default_factory=dict)
    engineer: Any = None             # HistoryBoundEngineer (timeline, history rows); never persisted

    def scores_rows(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Training-population rows: every row on the canonical timeline with its canonical day."""
        self.engineer._authenticate(X_raw)
        return _scores(self.serving, self.cut, X_raw)

    def scores_new_rows(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """New rows through the serving builder (rows on the timeline must carry their day)."""
        check_known_contact_days(X_raw, self.engineer.timeline if self.engineer is not None else None)
        return _scores(self.serving, self.cut, X_raw)

    def artifact(self) -> Dict[str, Any]:
        """What serves new rows after reload: no timeline, no history rows, no training frames."""
        return {"arm": self.arm, "contract": dict(self.contract), "weighting": self.weighting,
                "serving": self.serving, "cut": self.cut, "calibration_gate": self.calibration_gate,
                "identity": dict(self.identity)}


def artifact_scores(artifact: Mapping[str, Any], X_raw: pd.DataFrame) -> pd.DataFrame:
    """New-row scoring from a reloaded producer artifact."""
    return _scores(artifact["serving"], artifact["cut"], X_raw)


def _producer_source(block, lock: Mapping[str, Any]):
    """The locked design, weighting and OOF stream of ``lock``, authenticated against ``block``."""
    arm, choice = lock["arm"], lock["lock"]
    if arm == "EBM":
        if choice != (lock["choice"] or REFERENCE) or choice not in designs():
            raise ValueError("EBM lock: the locked design is not the recorded decision")
        contract, weighting = designs()[choice], "balanced"
    elif arm == "XGB":
        if choice != lock["result"]["choice"] or choice not in ("balanced", "unweighted"):
            raise ValueError("XGBoost lock: the locked weighting is not the recorded decision")
        contract, weighting = xgb_contract(), choice
    else:
        raise ValueError(f"unknown Stage 3 arm {arm!r}")
    raw = np.asarray(lock["streams"][choice]["raw"], dtype=float)
    want = stream_identity(block, arm, contract, weighting, raw)
    got = lock["identities"][choice]
    bad = sorted(k for k in want if got.get(k) != want[k])
    if bad:
        raise ValueError(f"the {arm} OOF stream does not belong to this producer: {', '.join(bad)} differ")
    return arm, contract, weighting, raw, want


def fit_producer(block, lock: Mapping[str, Any], settings: Mapping[str, Any], *, ledger: Optional[list] = None,
                 context: Optional[dict] = None):
    """
    The locked design on every fitting row of the block's pool. ``lock`` is the
    output of ``ebm_interaction_lock`` or ``xgb_training_lock`` on THIS block:
    its decision fixes the design and weighting, and its pool three-fold OOF raw
    stream of that design and weighting (authenticated by ``stream_identity``:
    rows and order, labels, plan, pool reference, design, weighting, scores) is
    the gate, map and cut source.
    """
    from glass_pipeline.ebm.estimator import EBMFactory
    from blackbox_pipeline.models.xgb.shared_protocol import XGBEstimator
    from shared.stage3.data import BalancedWeights
    from shared.stage3.estimator import Stage3ServingModel
    r5, *_ = _research()
    arm, contract, weighting, oof_raw, source = _producer_source(block, lock)
    cfg, params = settings["config"], settings["params"]
    fixed = dict(random_state=cfg["random_state"], n_jobs=cfg["n_jobs"])
    factory = EBMFactory(interactions=contract["pairs"], **fixed) if arm == "EBM" else XGBEstimator(**fixed)
    current = []                     # the Meter's own ledger (it caps a ledger at 120 entries)
    meter = r5.Meter(factory, dict(contract), current, INF, dict(context or {}, arm=arm, phase="producer"))
    X, y = block.X_train[list(contract["features"])], block.y_train
    weights = None if weighting == "unweighted" else BalancedWeights.balanced(y).vector
    try:
        model = meter.fit(params, X, y, weights)
    finally:
        if ledger is not None:
            ledger.extend(current)
    mapper, gate = calibration_gate(cfg, oof_raw, y)
    cut = raw_cut(cfg, oof_raw, y)
    trace = additive_trace_error(model, X) if arm == "EBM" else None
    if trace is not None and not trace <= TRACE_TOLERANCE:
        raise ValueError(f"EBM additive reconstruction error {trace} exceeds {TRACE_TOLERANCE}")
    serving = Stage3ServingModel(block.pipeline.serving_builder, block.cleaner, model, mapper, factory.as_array,
                                 list(contract["features"]))
    identity = {"arm": arm, "contract": dict(contract), "weighting": weighting, "calibration_gate": gate,
                "calibration": cfg["calibration_method"] if gate else "identity", "cut": cut,
                "fitting_rows": int(len(y)), "calibration_source": source,
                "feature_state": block.pipeline.identity(), "additive_trace_error": trace,
                "terms": list(model.term_names_) if arm == "EBM" else None}
    return Stage3Producer(arm, dict(contract), weighting, serving, cut, gate, identity, block.pipeline)


# ---------------------------------------------------------------------------------------------------
# saturated probabilities
# ---------------------------------------------------------------------------------------------------
def saturation_report(y, p) -> Dict[str, Any]:
    """
    Exact zeros and ones by true class (``f10_registration.saturation``) and their
    contributions to the log-loss under the registered machine-epsilon clipping.
    Every row stays in the evaluation.
    """
    from feature_research.f10_registration import saturation
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    eps = np.finfo(float).eps
    q = np.clip(p, eps, 1 - eps)
    loss = -np.where(y == 1, np.log(q), np.log1p(-q))
    out = dict(saturation(y, p))
    total = float(loss.sum())
    for name, mask in (("exact_zero", p == 0), ("exact_one", p == 1)):
        for cls in (0, 1):
            m = mask & (y == cls)
            out[f"{name}_class{cls}"] = int(m.sum())
            out[f"{name}_class{cls}_log_loss_sum"] = float(loss[m].sum())
    out.update(rows=int(len(y)), log_loss=total / max(len(y), 1), log_loss_sum=total,
               convention="clip(p, eps, 1 - eps), eps = float64 machine epsilon")
    return out
