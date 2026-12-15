"""
corrected_cascade.streams
=========================
PR 47 Commit 3, Step 3B: authenticate, report and seal the producer outputs
of a Step 3B run, and read them back for Step 4A
(``pr47-step3b-producer-execution`` 1.0.0, ``streams`` and ``reports``).

What is sealed (one write-once ``step3b_streams`` record and its archive
``step3b_streams.npz``, every array bound by its digest)
    * every scoring request's stream (the Stage 4 fitting and outer-scoring
      streams): Stage 1 calibrated probability and flag, the router's route,
      prediction and confidence with its training base rate and the route
      transform, Stage 3 raw ranking score, calibrated probability, flag and
      margin, and the refused (ineligible) rows;
    * every bundle's fitting-side OOF streams: Stage 1 nested-OOF probability
      and flag, both routers' out-of-fit routes (and the GLASS cross-fit
      folds), on the pool's fitting rows;
    * the full-training producers' replay of a registered raw-input fixture
      through ordinary training-row inference after reload, twice.
    No label is read or stored: Step 4A attaches labels by row id from the
    authenticated training population (``fitting_labels``), and outer labels
    stay sealed until its locks are fixed.

Authentication (per stream; a failed check makes that stream unusable)
    schema and dtypes; rows: the target block in source order, scored rows
    eligible under the producers' pool and refused rows not, together exactly
    the block; the request's and its producers' receipts against the plan's
    contract digests; cuts and flags against the reloaded producers; route
    tokens, predictions, zero confidence on abstentions and the route transform
    at the router's training base rate (``TRANSFORM_ATOL``); raw versus
    calibrated semantics; temporal reference identities (each router's
    reference equals its pool's; each Stage 3 producer's feature state equals
    its block's); reload fidelity: the reloaded producers rescore a registered
    sample of every stream through the ordinary training-row paths within
    ``TOLERANCE`` (routes and predictions exactly, flags exactly away from the
    cut), and two independent reloads score identically.
Failure isolation
    A failed, blocked or unusable dependency makes only the streams and Stage 4
    sites that depend on it unusable; everything else is sealed. The record says
    which sites of which arm are usable and why the others are not.
Reports (label-free)
    convergence (LR iterations at the cap, MLP epochs, convergence warnings),
    exact 0 / 1 probabilities per stream, Stage 3 calibration gates and lock
    fallbacks, route counts and empty routes, GLASS solver states (time-limited
    incumbents, gaps, M3 repeats), deadlines hit, realized fits against the
    ledger, node and session seconds. A valid producer with worse component
    metrics is not a failure: no metric is a gate here.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import graph as G

RECORD = "step3b_streams"
ARCHIVE = "step3b_streams.npz"
FORMAT = "pr47.step3b.streams/1"
#: Request stream columns as the executor writes them (``execution.run_request``): dtype and meaning.
REQUEST_COLUMNS = {
    "rows": ("<i8", "target-block row ids in source order, eligible under the producers' pool"),
    "refused_rows": ("<i8", "target-block row ids before the pool's first eligible day: refused, never scored"),
    "stage1_proba": ("<f8", "Stage 1 calibrated probability (sigmoid map)"),
    "stage1_flag": ("|b1", "stage1_proba >= the Stage 1 F2 cut"),
    "stage2_pred": ("<i8", "0 Pass 1 (not subscribe) / 1 Pass 2 (subscribe) / -1 uncertain"),
    "stage2_confidence": ("<f8", "router confidence in [0, 1]; 0 on uncertain"),
    "stage2_decision": ("<U9", "pass1 / pass2 / uncertain"),
    "stage3_raw": ("<f8", "Stage 3 raw ranking score (uncalibrated model output)"),
    "stage3_calibrated": ("<f8", "Stage 3 calibrated probability (the pool gate's isotonic map, or identity)"),
    "stage3_flag": ("|b1", "stage3_raw >= the raw F2 cut"),
    "stage3_margin": ("<f8", "stage3_raw - the raw F2 cut"),
}
#: Columns the seal derives (also sealed): the router's training base rate and the route transform.
DERIVED = {"router_base_rate": "the producing router's training base rate b (its pool's fitting-row rate)",
           "router_score": "route transform: pass1 b(1 - c), pass2 b + (1 - b)c, uncertain b"}
#: Fitting-side OOF streams per node kind: arrays the executor writes.
OOF_COLUMNS = {
    "lr": ("rows", "oof_proba", "oof_flag"), "mlp": ("rows", "oof_proba", "oof_flag"),
    "glass_crossfit": ("rows", "pred", "confidence", "decision", "deferred", "fold"),
    "rf_crossfit": ("rows", "pred", "confidence", "decision", "deferred"),
}
#: Stage 3 fitting-side OOF evidence (already persisted in each bundle's selection lock, never refitted): the
#: lock's SELECTED design / weighting pool three-fold OOF raw stream, its rows and the block's tuning folds. It is
#: the producer's calibration-gate, map and raw-cut source; it is internal evidence, not a Stage 4 training stream
#: (Stage 4 trains on the excluded-block request streams of its sites).
STAGE3_OOF = {"ebm_lock": "ebm_producer", "xgb_lock": "xgb_producer"}
STAGE3_OOF_COLUMNS = ("rows", "raw", "tune_fold")
ROLES = {"stage1": "fitting-side evidence: Stage 1 nested-OOF probability and flag on the pool's fitting rows",
         "router": "fitting-side evidence: the router's out-of-fit routes on the pool's fitting rows",
         "stage3": ("internal fitting-side evidence: the Stage 3 selection lock's selected pool three-fold OOF raw "
                    "stream (the producer's calibration and cut source); not a Stage 4 training stream")}
#: Reload fidelity: rows rescored per request (evenly spaced in source order, first and last included), the
#: absolute tolerance for scores (batch composition; the Step 2A same-input reconstruction tolerance), and rows
#: per block of the full-training replay fixture.
SAMPLE_ROWS = 200
TOLERANCE = 1e-9
REPLAY_ROWS_PER_BLOCK = 32
#: Historical (PR 43-46) upstream table names of the columns a Stage 4 consumer reads.
HISTORICAL = {"stage1_proba": "stage1_proba", "route": "stage2_decision", "router_confidence": "stage2_confidence",
              "router_score": "router_score", "router_base_rate": "router_base_rate", "stage3_raw": "stage3_raw",
              "stage3_proba": "stage3_calibrated"}
SITES = tuple(f"fold{k}" for k in range(G.BLOCKS)) + ("final",)
#: The Stage 4 slots of each arm's upstream (``shared.stage4.upstream.UPSTREAM``): per stage the arbiters' slot
#: name, the stream's model label, the identity notes ``upstream_checks`` requires, the sealed column consumed
#: and its probability space.
STAGE4 = {
    "glass": {"upstream": "glass",
              "stage1": ("lr", "GLASS LR", {"arm": "glass"}, "stage1_proba", "calibrated (sigmoid map)"),
              "stage2": ("glass", "GLASS Router", {"model_family": "glass_router"}, "router_score",
                         "route transform at the router's training base rate (defined on routed rows)"),
              "stage3": ("ebm", "GLASS EBM", {"model_family": "ebm", "arm": "glass"}, "stage3_calibrated",
                         "calibrated (the pool gate's isotonic map, or identity)")},
    "opaque": {"upstream": "blackbox",
               "stage1": ("mlp", "MLP", {"arm": "blackbox"}, "stage1_proba", "calibrated (sigmoid map)"),
               "stage2": ("rf_router", "RF Router (two-pass)", {"model_family": "rf_router"}, "router_score",
                          "route transform at the router's training base rate (defined on routed rows)"),
               "stage3": ("xgb", "XGBoost", {"model_family": "xgboost", "arm": "blackbox"}, "stage3_calibrated",
                          "calibrated (the pool gate's isotonic map, or identity)")},
}


class StreamError(RuntimeError):
    """A sealed stream record or archive does not authenticate."""


def array_digest(a) -> str:
    from .store import array_digest as d
    return d(np.asarray(a))


def route_transform(decision, confidence, base_rate) -> np.ndarray:
    """The routers' score transform (``shared.stage2.diagnostics.boundary`` route check)."""
    dec = np.asarray(decision).astype(str)
    c = np.asarray(confidence, dtype=float)
    b = np.broadcast_to(np.asarray(base_rate, dtype=float), c.shape)
    return np.where(dec == "pass1", b * (1.0 - c), np.where(dec == "pass2", b + (1.0 - b) * c, b))


def sample_positions(n: int, k: int = SAMPLE_ROWS) -> np.ndarray:
    """Up to ``k`` evenly spaced positions of ``n`` rows, first and last included."""
    if n <= 0:
        return np.zeros(0, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, min(n, k)).round().astype(np.int64))


# ---------------------------------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------------------------------
class Checks:
    def __init__(self):
        self.items: List[Dict[str, Any]] = []

    def __call__(self, name: str, ok: Any, detail: Any = None) -> bool:
        from .execution import jsonable
        self.items.append({"check": name, "passed": bool(ok), "detail": jsonable(detail)})
        return bool(ok)

    @property
    def failing(self) -> List[str]:
        return [c["check"] for c in self.items if not c["passed"]]


def check_request(name: str, req, a: Mapping[str, np.ndarray], pop, *, first_day: int, stage1_cut: float,
                  stage3_cut: float, base_rate: float, receipt_record: Mapping[str, Any]) -> Tuple[Checks, Dict]:
    """Schema, rows, eligibility, cuts, flags, route semantics, transform and raw/calibrated semantics."""
    from shared.stage2.diagnostics.boundary import TRANSFORM_ATOL
    from shared.stage2.diagnostics.schema import SOURCE_DECISIONS
    chk = Checks()
    keys_ok = chk("schema: exactly the registered request columns", set(a) == set(REQUEST_COLUMNS), sorted(a))
    if not keys_ok:
        return chk, {}
    chk("schema: registered dtypes", all(np.asarray(a[k]).dtype.str == REQUEST_COLUMNS[k][0] for k in a),
        {k: np.asarray(a[k]).dtype.str for k in a})
    rows = np.asarray(a["rows"], dtype=np.int64)
    n = len(rows)
    chk("schema: every scored column has one value per scored row",
        all(len(a[k]) == n for k in REQUEST_COLUMNS if k not in ("refused_rows",)))
    pos = pd.Index(pop.X.index)
    block = pop.X.index[np.asarray(pop.fold) == req.target]
    ids = np.concatenate([rows, np.asarray(a["refused_rows"], dtype=np.int64)])
    chk("rows: scored and refused rows are disjoint and together exactly the target block",
        len(set(rows) & set(a["refused_rows"])) == 0 and np.array_equal(np.sort(ids), np.sort(np.asarray(block))))
    where = pos.get_indexer(rows)
    chk("rows: scored rows in source order", n == 0 or (where.min() >= 0 and bool(np.all(np.diff(where) > 0))))
    day = pop.X["contact_day"].to_numpy(dtype=np.int64)
    d_rows = day[pos.get_indexer(rows)] if n else np.zeros(0)
    d_ref = day[pos.get_indexer(np.asarray(a["refused_rows"]))] if len(a["refused_rows"]) else np.zeros(0)
    chk("eligibility: scored rows on or after the pool's first eligible day, refused rows before it",
        bool((d_rows >= first_day).all()) and bool((d_ref < first_day).all()), int(first_day))
    chk("accounting: scored and refused counts equal the receipt",
        receipt_record.get("scored") == n and receipt_record.get("refused") == len(a["refused_rows"])
        and receipt_record.get("target_block") == req.target and receipt_record.get("first_eligible_day") == first_day)
    p1 = np.asarray(a["stage1_proba"], dtype=float)
    chk("stage 1: calibrated probability finite in [0, 1]", bool(np.isfinite(p1).all() and ((p1 >= 0) & (p1 <= 1)).all()))
    chk("stage 1: flag = probability >= the stage's cut", np.array_equal(a["stage1_flag"], p1 >= stage1_cut), stage1_cut)
    dec = np.asarray(a["stage2_decision"]).astype(str)
    tokens = chk("stage 2: decisions are exactly pass1 / pass2 / uncertain", set(np.unique(dec)) <= set(SOURCE_DECISIONS),
                 sorted(set(np.unique(dec))))
    if tokens:
        want = np.array([SOURCE_DECISIONS[v][1] for v in dec], dtype=np.int64)
        chk("stage 2: prediction 0 / 1 / -1 for pass1 / pass2 / uncertain", np.array_equal(a["stage2_pred"], want))
    conf = np.asarray(a["stage2_confidence"], dtype=float)
    chk("stage 2: confidence finite in [0, 1], exactly 0 on uncertain",
        bool(np.isfinite(conf).all() and ((conf >= 0) & (conf <= 1)).all() and (conf[dec == "uncertain"] == 0).all()))
    chk("stage 2: router training base rate strictly between 0 and 1", 0.0 < base_rate < 1.0, base_rate)
    score = route_transform(dec, conf, base_rate)
    chk("stage 2: route transform finite in [0, 1]", bool(np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all()),
        TRANSFORM_ATOL)
    raw = np.asarray(a["stage3_raw"], dtype=float)
    cal = np.asarray(a["stage3_calibrated"], dtype=float)
    chk("stage 3: raw ranking score finite", bool(np.isfinite(raw).all()))
    chk("stage 3: calibrated probability finite in [0, 1]", bool(np.isfinite(cal).all() and ((cal >= 0) & (cal <= 1)).all()))
    chk("stage 3: flag = raw >= the raw cut", np.array_equal(a["stage3_flag"], raw >= stage3_cut), stage3_cut)
    chk("stage 3: margin = raw - the raw cut", np.array_equal(a["stage3_margin"], raw - stage3_cut))
    return chk, {"router_base_rate": np.full(n, float(base_rate)), "router_score": score}


def _rescore(stage, router, producer, arm: str, X: pd.DataFrame) -> Dict[str, np.ndarray]:
    """The ordinary training-row paths of ``execution.run_request`` on ``X``."""
    from .execution import _quiet, _route_arrays
    with _quiet():
        p1 = np.asarray(stage.predict_proba_rows(X), dtype=float)
        p1 = p1[:, 1] if p1.ndim == 2 else p1
        pred, conf, dec = _route_arrays(arm, router.route_rows(X))
        s3 = producer.scores_rows(X)
    return {"stage1_proba": p1, "stage1_flag": p1 >= float(stage.optimal_threshold),
            "stage2_pred": np.asarray(pred, dtype=np.int64), "stage2_confidence": np.asarray(conf, dtype=float),
            "stage2_decision": np.asarray(dec).astype(str).astype("<U9"),
            "stage3_raw": s3["raw"].to_numpy(dtype=float), "stage3_calibrated": s3["calibrated"].to_numpy(dtype=float),
            "stage3_flag": s3["flag"].to_numpy(dtype=bool), "stage3_margin": s3["margin"].to_numpy(dtype=float)}


def fidelity(stored: Mapping[str, np.ndarray], again: Mapping[str, np.ndarray], cuts: Mapping[str, float],
             positions: np.ndarray) -> Dict[str, Any]:
    """Stored stream rows at ``positions`` against their rescoring after reload."""
    out: Dict[str, Any] = {"rows": int(len(positions)), "max_abs_diff": {}, "mismatches": {}}
    ok = True
    for col in ("stage1_proba", "stage2_confidence", "stage3_raw", "stage3_calibrated", "stage3_margin"):
        d = np.abs(np.asarray(stored[col])[positions] - np.asarray(again[col]))
        m = float(d.max()) if len(d) else 0.0
        out["max_abs_diff"][col] = m
        ok &= m <= TOLERANCE
    for col in ("stage2_decision", "stage2_pred"):
        bad = int((np.asarray(stored[col])[positions] != np.asarray(again[col])).sum())
        out["mismatches"][col] = bad
        ok &= bad == 0
    for col, score in (("stage1_flag", "stage1_proba"), ("stage3_flag", "stage3_raw")):
        diff = np.asarray(stored[col])[positions] != np.asarray(again[col])
        near = np.abs(np.asarray(again[score]) - cuts[col]) <= TOLERANCE
        out["mismatches"][col] = int(diff.sum())
        out["mismatches"][col + "_at_cut"] = int((diff & near).sum())
        ok &= not (diff & ~near).any()
    out["passed"] = bool(ok)
    return out


def _same(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> bool:
    return set(a) == set(b) and all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in a)


# ---------------------------------------------------------------------------------------------------
# reports (label-free)
# ---------------------------------------------------------------------------------------------------
def saturation(p) -> Dict[str, int]:
    p = np.asarray(p, dtype=float)
    return {"exact_zero": int((p == 0).sum()), "exact_one": int((p == 1).sum()), "rows": int(len(p))}


def routes(decision) -> Dict[str, int]:
    dec = np.asarray(decision).astype(str)
    return {t: int((dec == t).sum()) for t in ("pass1", "pass2", "uncertain")}


def _ledger_outside(kind: str, receipt: Mapping[str, Any], meter: Mapping[str, Any]):
    """The registered reconciliation; a recovered receipt adds back the phases its R2 proofs omitted."""
    from . import step3b
    if receipt.get("provenance") == "recovered":
        from . import recovery
        return recovery.ledger(kind, receipt.get("record") or {})["outside"]
    return G.reconcile(kind, meter, step3b.LEDGER_SHAPE, scripted_search=step3b.SCRIPTED_SEARCH)


def node_report(name: str, kind: str, receipt: Mapping[str, Any], deadline: Optional[float]) -> Dict[str, Any]:
    from . import step3b
    from .execution import jsonable
    rec = receipt.get("record") or {}
    meter = rec.get("meter") or {}
    det = meter.get("details") or {}
    out = {"kind": kind, "seconds": rec.get("seconds"), "cpu_seconds": rec.get("cpu_seconds"),
           "peak_memory_bytes": rec.get("peak_memory_bytes"), "attempt": receipt.get("attempt"),
           "deadline_seconds": deadline,
           "deadline_share": (round(float(rec["seconds"]) / deadline, 4) if deadline and rec.get("seconds") else None),
           "warnings": (rec.get("warnings") or {}).get("count"),
           "warnings_distinct": ((rec.get("warnings") or {}).get("distinct") or [])[:8],
           "ledger_outside": jsonable(_ledger_outside(kind, receipt, meter)) if meter else None}
    if kind == "lr":
        its = det.get("lr_iterations") or []
        out["convergence"] = {"fits": len(its), "at_cap": sum(1 for i, cap in its if cap > 0 and i >= cap),
                              "max_iterations": max([i for i, _ in its] or [0]),
                              "convergence_warnings": sum("ConvergenceWarning" in w for w in out["warnings_distinct"])}
    elif kind == "mlp":
        ep = det.get("mlp_epochs") or []
        fr = rec.get("fit_record") or {}
        out["convergence"] = {"fits": len(ep), "max_epochs_run": max([e for e, _ in ep] or [0]),
                              "best_epoch": fr.get("best_epoch"), "epochs_run": fr.get("epochs_run"),
                              "calibration_fit_warnings": len(fr.get("calibration_fit_warnings") or [])}
    elif kind in ("glass_router", "glass_crossfit"):
        cbc = det.get("cbc") or []
        states: Dict[str, int] = {}
        for c in cbc:
            states[str(c.get("state"))] = states.get(str(c.get("state")), 0) + 1
        gaps = [c.get("gap_rel") for c in cbc if isinstance(c.get("gap_rel"), (int, float))]
        evs = rec.get("evidence")
        evs = evs if isinstance(evs, list) else [evs] if evs else []
        m3 = [e.get("m3") for e in evs if isinstance(e, Mapping) and e.get("m3")]
        out["solver"] = {"cbc_phases": len(cbc), "states": states, "max_gap_rel": max(gaps) if gaps else None,
                         "glass_fits": int((meter.get("calls") or {}).get("glass_fits", 0)),
                         "m3": jsonable(m3), "statuses": rec.get("statuses") or (rec.get("status") or {}).get("status")}
    elif kind in ("rf_router", "rf_crossfit"):
        out["statuses"] = rec.get("statuses") or (rec.get("status") or {}).get("status")
    elif kind in ("ebm_lock", "xgb_lock"):
        out["lock"] = {k: jsonable(rec.get(k)) for k in ("lock", "choice", "status", "reason", "floor", "support")}
    elif kind in ("ebm_producer", "xgb_producer"):
        ident = rec.get("identity") or {}
        out["calibration"] = {k: ident.get(k) for k in ("calibration", "calibration_gate", "cut", "weighting",
                                                         "fitting_rows", "additive_trace_error")}
    return out


# ---------------------------------------------------------------------------------------------------
# the seal
# ---------------------------------------------------------------------------------------------------
def _receipt(store, name: str, digest: str) -> Tuple[str, Dict[str, Any]]:
    """``("completed", receipt)`` after full verification, else the state and detail (never raises)."""
    from .store import StateError
    try:
        status, detail = store.status(name, digest)
    except StateError as exc:
        return "corrupted", {"error": str(exc)}
    return status, detail


def stage3_oof(store, digests, receipts, obj, ctx: str, kind: str, arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    One bundle's persisted Stage 3 selection-lock OOF stream, authenticated without refitting: the lock's
    selected design or weighting and its OOF raw scores through ``stage3._producer_source`` (rows and order,
    labels, tuning plan, pool reference, design, weighting and scores against the block); rows = the pool's
    fitting rows in order; tuning folds = the block's persisted plan; and, when the producer completed, its
    recorded calibration source is exactly this stream (producer provenance).
    """
    from . import stage3
    from .execution import _ids
    name, blk, pool_n = f"{ctx}.{kind}", f"{ctx}.stage3_block", f"{ctx}.pool"
    prod = f"{ctx}.{STAGE3_OOF[kind]}"
    chk, rep, a = Checks(), {}, {}
    try:
        lock, block = obj(name, "lock"), obj(blk, "block")
        arm, contract, weighting, raw, ident = stage3._producer_source(block, lock)
        chk("selection lock: the selected stream authenticates against the block (stage3._producer_source)", True)
        fit_rows = store.load_arrays(pool_n, digests[pool_n])["fit_rows"]
        ba = store.load_arrays(blk, digests[blk])
        rows = _ids(block.y_train.index)
        tune = np.asarray(block.tune_plan.fold_id, dtype=np.int64)
        chk("rows: the block's rows are the pool's fitting rows, in order",
            np.array_equal(rows, fit_rows) and np.array_equal(ba["rows"], fit_rows))
        chk("tuning folds: the block's persisted plan", np.array_equal(ba["tune_fold"], tune)
            and set(np.unique(tune)) == set(range(int(tune.max()) + 1 if len(tune) else 0)))
        chk("scores: one finite raw score per fitting row", len(raw) == len(rows) and bool(np.isfinite(raw).all()))
        rec = receipts[name]["record"]
        chk("selection lock: the receipt records the selected design or weighting", rec.get("lock") == lock["lock"],
            {"receipt": rec.get("lock"), "lock": lock["lock"]})
        producer = None
        if prod in receipts:
            p = obj(prod, "producer")
            chk("producer provenance: its calibration source is this stream",
                p.identity.get("calibration_source") == ident)
            chk("producer provenance: the selected design and weighting",
                (p.weighting, dict(p.contract)) == (weighting, dict(contract)))
            producer = {"node": prod, "receipt_sha256": receipts[prod]["content_sha256"],
                        "calibration": p.identity.get("calibration"), "calibration_gate": p.identity.get("calibration_gate"),
                        "raw_cut": p.identity.get("cut")}
        a = {"rows": rows, "raw": np.asarray(raw, dtype=np.float64), "tune_fold": tune}
        rep = {"arm": arm, "selected": lock["lock"], "weighting": weighting, "features": list(contract["features"]),
               "pairs": [list(x) for x in contract["pairs"]],
               "status": lock.get("status") or lock.get("reason"), "stream_identity": ident, "producer": producer,
               "block_receipt_sha256": receipts[blk]["content_sha256"], "saturation": saturation(raw)}
    except Exception as exc:
        chk("readable and authenticated", False, f"{type(exc).__name__}: {exc}"[:400])
    ok = not chk.failing
    if ok:
        for col in STAGE3_OOF_COLUMNS:
            arrays[f"oof/{name}/{col}"] = np.asarray(a[col])
    return {"usable": ok, "role": ROLES["stage3"], "checks": chk.items, "failing": chk.failing, "report": rep,
            "rows": int(len(a.get("rows", [])))}


# ---------------------------------------------------------------------------------------------------
# Stage 4 tables and the Stage 4 contract (shared.stage4): used by the seal and by the reader
# ---------------------------------------------------------------------------------------------------
def request_table(arrays: Mapping[str, np.ndarray], srec: Mapping[str, Any], name: str) -> pd.DataFrame:
    """One request stream: scored rows (index), the registered columns and the derived router columns."""
    cols = [c for c in REQUEST_COLUMNS if c not in ("rows", "refused_rows")] + list(DERIVED)
    df = pd.DataFrame({c: arrays[f"request/{name}/{c}"] for c in cols},
                      index=pd.Index(arrays[f"request/{name}/rows"], name="row"))
    df.insert(0, "block", srec["block"])
    df.insert(1, "producers", srec["context"])
    return df


def site_tables(arrays: Mapping[str, np.ndarray], streams: Mapping[str, Any], srec: Mapping[str, Any]
                ) -> Dict[str, pd.DataFrame]:
    """``{"fit": ..., "outer": ...}`` (fold sites) or ``{"fit": ...}`` (final), fit rows in block order."""
    out = {"fit": pd.concat([request_table(arrays, streams[r], r)
                             for r in sorted(srec["fit"], key=lambda r: streams[r]["block"])])}
    if "outer" in srec:
        out["outer"] = request_table(arrays, streams[srec["outer"]], srec["outer"])
    return out


def stage4_streams(arm: str, site: str, fit: pd.DataFrame, outer: Optional[pd.DataFrame] = None
                   ) -> Tuple[List[Any], "Checks"]:
    """
    A site as the existing Stage 4 contract's streams (``shared.stage4.contract.StageStream``, one per stage in
    the arm's upstream slots of ``shared.stage4.upstream``): train = the site's fitting rows (fold ids = their
    outer blocks renumbered 0..k-1), test = the outer block's rows (none for the final site). Router decisions
    are normalised by ``shared.stage4.adapters.normalize_router_decisions``. Label-free: ``y_train`` and
    ``y_test`` stay unset (Step 4A attaches fitting labels by row id and outer labels after its locks, then
    runs ``build_stage4_inputs``). The checks are the contract's label-free ones: probabilities finite in
    [0, 1] where defined, router tokens, unique and disjoint rows, the fold partition, no aliased streams and
    the upstream arm's identity (``upstream_checks``).
    """
    from shared.stage4.adapters import normalize_router_decisions
    from shared.stage4.contract import Stage4InputError, StageStream, check_proba, fold_partition, not_identical
    from shared.stage4.upstream import upstream_checks
    outer = outer if outer is not None else fit.iloc[0:0]
    chk = Checks()
    blocks = sorted(int(b) for b in np.unique(fit["block"]))
    fold_id = np.searchsorted(blocks, fit["block"].to_numpy()).astype(np.int64)
    spec = STAGE4[arm]
    out: List[Any] = []
    for stage in ("stage1", "stage2", "stage3"):
        slot, label, notes, col, space = spec[stage]
        kw: Dict[str, Any] = {}
        if stage == "stage2":
            try:
                td = normalize_router_decisions(fit["stage2_decision"], f"{slot} train")
                ed = normalize_router_decisions(outer["stage2_decision"], f"{slot} test")
                chk(f"stage 4 contract: {slot} decisions normalise (pass1 / pass2 / abstain)", True)
            except Stage4InputError as exc:
                chk(f"stage 4 contract: {slot} decisions normalise (pass1 / pass2 / abstain)", False, str(exc))
                continue
            kw = {"train_decisions": td, "test_decisions": ed, "decision_source": "stage2_decision",
                  "train_defined": td != "abstain", "test_defined": ed != "abstain"}
        out.append(StageStream(
            name=slot, stage=stage, model=label, train_proba=fit[col].to_numpy(dtype=float),
            test_proba=outer[col].to_numpy(dtype=float), probability_space=space,
            train_source=f"step3b request streams {col}: the site's fitting rows (excluded-block producers)",
            test_source=(f"step3b request stream {col}: outer block (outer-context producers)" if len(outer)
                         else "none: the final site has no outer block"),
            split_fingerprint=None, train_fold_id=fold_id,
            fold_source=f"outer blocks {blocks} of the fitting rows, renumbered 0..{len(blocks) - 1}",
            train_index=fit.index, test_index=outer.index, index_source="training-population row ids",
            notes={**notes, "site": f"{arm}.{site}", "corrected_cascade": FORMAT}, **kw))
    for st in out:
        for side in ("train", "test"):
            try:
                ok, detail = True, check_proba(getattr(st, f"{side}_proba"), f"{st.name} {side}",
                                               getattr(st, f"{side}_defined"))
            except Stage4InputError as exc:
                ok, detail = False, str(exc)
            chk(f"stage 4 contract: {st.name} {side} probabilities finite in [0, 1] where defined", ok, detail)
    chk("stage 4 contract: fitting and outer rows unique and disjoint",
        fit.index.is_unique and outer.index.is_unique and not set(fit.index) & set(outer.index))
    try:
        k = fold_partition(fold_id, f"{arm}.{site} fitting rows")
        chk("stage 4 contract: the fitting rows' fold ids partition 0..k-1 by block", k == len(blocks), k)
    except Stage4InputError as exc:
        chk("stage 4 contract: the fitting rows' fold ids partition 0..k-1 by block", False, str(exc))
    chk("stage 4 contract: no two stages hand over the same vector",
        all(not_identical(a.train_proba, b.train_proba) for i, a in enumerate(out) for b in out[i + 1:]))
    for section, stage, name, fn, detail in upstream_checks(out, spec["upstream"]):
        chk(f"stage 4 upstream: {name}", fn(), detail)
    return out, chk


def seal(root: Optional[Path], run_id: str, *, current: Optional[Mapping[str, Any]] = None,
         code: Optional[Mapping[str, Any]] = None, design_rec: Optional[Mapping[str, Any]] = None,
         source_check: bool = True) -> Dict[str, Any]:
    """Authenticate every output of the run and write the stream seal once (complete or partial)."""
    from feature_research import research_records as records
    from . import design, execution as EX, step3b
    from .store import NodeStore
    t0 = perf_counter()
    root = Path(root or step3b.default_root())
    step3b.registration()
    from . import recovery
    rplan = recovery.read_plan(root, run_id)            # the registered recovery, when the run was recovered
    code = dict(code or design.code_reconciliation())
    if rplan is None:
        store = NodeStore(root, run_id)
        plan = store.reopen()                           # an ordinary run: the strict reopening
    else:
        # a recovered run: authenticated historical reopening (executed tree restored field by field), recovered
        # nodes read from their own namespace, records written by the recovery carry the recovery identity
        store = recovery.RecoveryStore(root, run_id, rplan["authorized"])
        plan = store.reopen(code=code)
        recovery._same_reopening(store, rplan)
    step3b._require("step3b" in plan, f"{run_id} is not a Step 3B run")
    step3b._require(not step3b.sealed(root, run_id), f"{run_id} already has a stream seal")
    rec = dict(design_rec or design.read(root, current=current, code=code))
    step3b._bound(plan, rec, code)
    hb = step3b._heartbeat(root, run_id)
    step3b._require(not (hb and not hb.get("final") and step3b.pid_alive(hb.get("pid"))), "a session is running")
    if rplan is None:
        nxt = step3b.next_step(step3b.snapshot(root, run_id, plan, used_before=step3b.used_seconds(
            step3b.journal(root, run_id))), running=False)
    else:
        nxt = recovery.progress(root, run_id)["next"]
    step3b._require(nxt["action"] in ("seal", "review"), f"the run is not settled: {nxt['reason']}; resume it first "
                                                         "(a seal is final)")
    graph = G.build(plan["design"])
    if rplan is not None:
        # original contracts under the executed code, recovery contracts under the recovery code, and the
        # original files byte for byte; recovered nodes are read from their own namespace
        _, settings, pop, derived = recovery.authenticate(root, run_id, plan, rplan, code)
        digests = derived["effective"]
    else:
        if source_check:
            EX.authenticate_dependencies(graph, plan)       # every contract re-derived under this code
        settings = EX.load_callable(plan["settings"]["provider"])()   # noqa: F841 (installs the provider's classes)
        pop = EX.load_callable(plan["source"])()
        digests = plan["contracts"]
    step3b._require(pop.identity == plan["population"], "the population is not the planned one")
    recovered = set(rplan["authorized"]) if rplan else set()
    deadlines = plan["limits"]["deadline_seconds"]

    # -- every node: verified state ----------------------------------------------------------------------
    state, receipts = {}, {}
    for name in graph.order():
        st, detail = _receipt(store, name, digests[name])
        state[name] = st
        if st == "completed":
            receipts[name] = detail
    roots = {n for n, s in state.items() if s in ("failed", "corrupted", "interrupted")}
    blocked = {n: sorted(set(G.ancestors(graph, n)) & roots) for n, s in state.items() if s != "completed"}
    nodes = {}
    for name in graph.order():
        kind = graph.nodes[name].kind if name in graph.nodes else "request"
        if name in receipts:
            nodes[name] = {"state": "completed", "receipt_sha256": receipts[name]["content_sha256"],
                           **node_report(name, kind, receipts[name], deadlines.get(kind))}
            if name in recovered:
                r = receipts[name]["record"]
                nodes[name].update(provenance="recovered", contract_sha256=digests[name],
                                   original_contract_sha256=plan["contracts"][name],
                                   original_state="failed" if name in rplan["failed"] else "blocked",
                                   supplement=r.get("supplement"),
                                   statuses=r.get("statuses") or (r["status"].get("status") if isinstance(
                                       r.get("status"), Mapping) else r.get("status")))
            else:
                nodes[name]["provenance"] = "original"
        else:
            last = store._attempts(name)
            fail = {}
            if last:
                p = store.node_dir(name) / f"attempt_{last[-1]}.failed.json"
                if p.is_file():
                    f = json.loads(p.read_text(encoding="utf-8"))
                    fail = {"cause": f.get("cause"), "error": str(f.get("error", ""))[:600]}
            st = state[name] if name in roots else ("blocked" if blocked[name] else "not_run")
            nodes[name] = {"state": st, "kind": kind, **fail, "blocked_by": blocked[name]}

    # -- bundle by bundle: every object is loaded once (digest-checked) and released with its bundle, so the
    #    seal holds one bundle's pool, stages, routers, block, locks and producers at a time ------------------
    cache: Dict[Tuple[str, str], Any] = {}
    loads: Dict[str, int] = {}
    peak = {"objects": 0}

    def obj(name, key):
        if (name, key) not in cache:
            cache[(name, key)] = store.load_object(name, key, digests[name])
            loads[f"{name}/{key}"] = loads.get(f"{name}/{key}", 0) + 1
            peak["objects"] = max(peak["objects"], len(cache))
        return cache[(name, key)]

    arrays: Dict[str, np.ndarray] = {}
    streams: Dict[str, Dict[str, Any]] = {}
    bundles: Dict[str, Dict[str, Any]] = {}
    oof: Dict[str, Dict[str, Any]] = {}
    full: Dict[str, Any] = {}
    for ctx in graph.contexts:
        cache.clear()
        gc.collect()
        # the bundle's identities
        b: Dict[str, Any] = {}
        pool_n = f"{ctx}.pool"
        if pool_n in receipts:
            b["pool"] = receipts[pool_n]["record"]["identity"]
        for kind in ("glass_router", "rf_router"):
            n = f"{ctx}.{kind}"
            if n in receipts and "pool" in b:
                ref = receipts[n]["record"].get("reference_sha256")
                b[kind] = {"reference_sha256": ref, "reference_equals_pool": ref == b["pool"]["reference_sha256"],
                           "status": (receipts[n]["record"].get("status") or {}).get("status")}
        blk = f"{ctx}.stage3_block"
        for kind in ("ebm_producer", "xgb_producer"):
            n = f"{ctx}.{kind}"
            if n in receipts and blk in receipts:
                fs = (receipts[n]["record"].get("identity") or {}).get("feature_state")
                b[kind] = {"feature_state_equals_block": fs == receipts[blk]["record"].get("feature_state")}
        bundles[ctx] = b


        # fitting-side OOF streams (Stage 1 nested OOF, router out-of-fit routes)
        for name, node in graph.nodes.items():
            if node.context != ctx or node.kind not in OOF_COLUMNS or name not in receipts:
                continue
            chk = Checks()
            pool_n = f"{node.context}.pool"
            try:
                a = store.load_arrays(name, digests[name])
                fit_rows = store.load_arrays(pool_n, digests[pool_n])["fit_rows"]
                chk("schema: the registered OOF arrays", set(a) == set(OOF_COLUMNS[node.kind]), sorted(a))
                chk("rows: exactly the pool's fitting rows, in order", np.array_equal(a["rows"], fit_rows))
                if node.kind in ("lr", "mlp"):
                    p = np.asarray(a["oof_proba"], dtype=float)
                    cut = float(receipts[name]["record"]["threshold"])
                    chk("probability finite in [0, 1]", bool(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()))
                    chk("flag = probability >= the stage's cut", np.array_equal(a["oof_flag"], p >= cut), cut)
                    rep = {"saturation": saturation(p), "cut": cut}
                else:
                    from shared.stage2.diagnostics.schema import SOURCE_DECISIONS
                    dec = np.asarray(a["decision"]).astype(str)
                    ok = chk("decisions are pass1 / pass2 / uncertain", set(np.unique(dec)) <= set(SOURCE_DECISIONS))
                    if ok:
                        chk("prediction 0 / 1 / -1", np.array_equal(a["pred"], [SOURCE_DECISIONS[v][1] for v in dec]))
                    c = np.asarray(a["confidence"], dtype=float)
                    chk("confidence in [0, 1], 0 on uncertain",
                        bool(np.isfinite(c).all() and ((c >= 0) & (c <= 1)).all() and (c[dec == "uncertain"] == 0).all()))
                    chk("deferred = uncertain", np.array_equal(a["deferred"], dec == "uncertain"))
                    if "fold" in a:
                        from . import stage2
                        plan_folds = np.full(len(fit_rows), -1, dtype=np.int64)
                        for k, (_, va) in enumerate(stage2.folds(obj(pool_n, "pool"))):
                            plan_folds[va] = k
                        chk("cross-fit folds = the routers' plan over the pool's fitting rows",
                            np.array_equal(a["fold"], plan_folds))
                    rep = {"routes": routes(dec)}
            except Exception as exc:
                chk("readable", False, f"{type(exc).__name__}: {exc}")
                rep, a = {}, {}
            ok = not chk.failing
            oof[name] = {"usable": ok, "role": ROLES["stage1" if node.kind in ("lr", "mlp") else "router"],
                         "checks": chk.items, "failing": chk.failing, "report": rep,
                         "rows": int(len(a.get("rows", [])))}
            if ok:
                for col, v in a.items():
                    arrays[f"oof/{name}/{col}"] = np.asarray(v)


        # Stage 3: the selection lock's selected pool OOF stream (internal evidence, not a Stage 4 stream)
        for kind in STAGE3_OOF:
            name = f"{ctx}.{kind}"
            if name in receipts and f"{ctx}.stage3_block" in receipts and f"{ctx}.pool" in receipts:
                oof[name] = stage3_oof(store, digests, receipts, obj, ctx, kind, arrays)

        # request streams scored by this bundle's producers
        for rname, req in graph.requests.items():
            if req.context != ctx:
                continue
            parents = [f"{req.context}.{k}" for k in ("pool", *G.REQUEST_PRODUCERS[req.arm])]
            missing = [p for p in [rname, *parents] if p not in receipts]
            if missing:
                streams[rname] = {"usable": False, "reason": "dependency not completed", "missing": missing,
                                  "blocked_by": nodes[rname].get("blocked_by")}
                continue
            try:
                a = store.load_arrays(rname, digests[rname])
                pool = obj(parents[0], "pool")
                s1, s2, s3 = (obj(parents[1], "stage"), obj(parents[2], "router"), obj(parents[3], "producer"))
                stored_contract = store.stored_contract(rname)
                body_ = None if stored_contract is None else stored_contract["contract"]
                if body_ is not None and rname in recovered:     # a recovery contract wraps the request contract
                    body_ = body_["contract"] if body_.get("original_contract_sha256") == plan["contracts"][rname] else None
                parents_ok = (body_ is not None and body_["producers"] == {p: digests[p] for p in req.parents})
                chk, derived = check_request(rname, req, a, pop, first_day=int(pool.first_eligible_day),
                                             stage1_cut=float(s1.optimal_threshold), stage3_cut=float(s3.cut),
                                             base_rate=float(s2.router.training_base_rate),
                                             receipt_record=receipts[rname]["record"])
                chk("parents: the request's contract names the planned producers", parents_ok)
                chk("parents: Stage 1 cut equals its receipt", float(s1.optimal_threshold)
                    == float(receipts[parents[1]]["record"]["threshold"]))
                b = bundles[req.context]
                rk = G.REQUEST_PRODUCERS[req.arm][1]
                chk("temporal state: the router's reference is its pool's", (b.get(rk) or {}).get("reference_equals_pool"))
                pk = G.REQUEST_PRODUCERS[req.arm][2]
                chk("temporal state: the Stage 3 producer's feature state is its block's",
                    (b.get(pk) or {}).get("feature_state_equals_block"))
                chk("temporal state: the router's base rate is its pool's fitting-row rate",
                    np.isclose(float(s2.router.training_base_rate),
                               b["pool"]["fitting_positives"] / b["pool"]["fitting_rows"], rtol=0, atol=1e-12))
                # reload fidelity
                rows = np.asarray(a["rows"], dtype=np.int64)
                pos = sample_positions(len(rows))
                fid: Dict[str, Any] = {"rows": 0, "passed": True}
                if len(pos):
                    X = pop.X.loc[rows[pos]]
                    again = _rescore(s1, s2, s3, req.arm, X)
                    fid = fidelity(a, again, {"stage1_flag": float(s1.optimal_threshold), "stage3_flag": float(s3.cut)}, pos)
                    if req.arm == "glass":
                        from shared.stage2.diagnostics.boundary import TRANSFORM_ATOL
                        try:
                            from .execution import _quiet
                            with _quiet():
                                own = np.asarray(s2.router.predict_proba(s2.bins_for_rows(X))[:, 1], dtype=float)
                            t = route_transform(again["stage2_decision"], again["stage2_confidence"],
                                                s2.router.training_base_rate)
                            fid["router_probability_vs_transform"] = float(np.max(np.abs(own - t)))
                        except Exception as exc:
                            fid["router_probability_vs_transform"] = f"{type(exc).__name__}: {exc}"[:300]
                        chk("stage 2: the GLASS router's own probability equals the route transform",
                            isinstance(fid["router_probability_vs_transform"], float)
                            and fid["router_probability_vs_transform"] <= TRANSFORM_ATOL,
                            fid["router_probability_vs_transform"])
                chk(f"reload fidelity: {fid['rows']} rows rescored after reload within {TOLERANCE:g}", fid["passed"], fid)
                ok = not chk.failing
                streams[rname] = {"usable": ok, "arm": req.arm, "context": req.context, "block": req.target,
                                  "purpose": req.purpose, "receipt_sha256": receipts[rname]["content_sha256"],
                                  "producers": {p: receipts[p]["content_sha256"] for p in parents},
                                  "rows": int(len(rows)), "refused": int(len(a["refused_rows"])),
                                  "first_eligible_day": int(pool.first_eligible_day),
                                  "cuts": {"stage1": float(s1.optimal_threshold), "stage3": float(s3.cut)},
                                  "router_base_rate": float(s2.router.training_base_rate),
                                  "stage3_calibration": s3.identity.get("calibration"),
                                  "report": {"saturation": {"stage1_proba": saturation(a["stage1_proba"]),
                                                            "stage3_calibrated": saturation(a["stage3_calibrated"])},
                                             "routes": routes(a["stage2_decision"]),
                                             "flags": {"stage1": int(np.sum(a["stage1_flag"])),
                                                       "stage3": int(np.sum(a["stage3_flag"]))}},
                                  "fidelity": fid, "checks": chk.items, "failing": chk.failing}
                if ok:
                    for col, v in a.items():
                        arrays[f"request/{rname}/{col}"] = np.asarray(v)
                    for col, v in derived.items():
                        arrays[f"request/{rname}/{col}"] = np.asarray(v)
            except Exception as exc:
                streams[rname] = {"usable": False, "reason": f"unusable artifact: {type(exc).__name__}: {exc}"[:600]}


        # full-training producers: reload and replay a registered fixture, twice
        if ctx == "full":
            for arm in G.ARMS:
                names = [f"full.{k}" for k in ("pool", *G.REQUEST_PRODUCERS[arm])]
                if not all(n in receipts for n in names):
                    full[arm] = {"usable": False, "missing": [n for n in names if n not in receipts]}
                    continue
                try:
                    pool = obj(names[0], "pool")
                    day = pop.X["contact_day"].to_numpy(dtype=np.int64)
                    ids = []
                    for blk in range(G.BLOCKS):
                        m = (np.asarray(pop.fold) == blk) & (day >= int(pool.first_eligible_day))
                        ids.extend(pop.X.index[m][:REPLAY_ROWS_PER_BLOCK])
                    X = pop.X.loc[ids]
                    one = _rescore(obj(names[1], "stage"), obj(names[2], "router"), obj(names[3], "producer"), arm, X)
                    two = _rescore(*(store.load_object(n, k, digests[n]) for n, k in
                                     zip(names[1:], ("stage", "router", "producer"))), arm, X)
                    chk = Checks()
                    chk("two independent reloads score the fixture identically", _same(one, two))
                    s1, s2, s3 = obj(names[1], "stage"), obj(names[2], "router"), obj(names[3], "producer")
                    fake = {**one, "rows": np.asarray(ids, dtype=np.int64), "refused_rows": np.zeros(0, dtype=np.int64)}
                    for c, ok_ in (("stage 1 flag", np.array_equal(one["stage1_flag"], one["stage1_proba"] >= s1.optimal_threshold)),
                                   ("stage 3 flag", np.array_equal(one["stage3_flag"], one["stage3_raw"] >= s3.cut)),
                                   ("probabilities in [0, 1]", all(((fake[c2] >= 0) & (fake[c2] <= 1)).all()
                                                                   for c2 in ("stage1_proba", "stage3_calibrated", "stage2_confidence")))):
                        chk(f"replay semantics: {c}", ok_)
                    full[arm] = {"usable": not chk.failing, "rows": len(ids), "checks": chk.items, "failing": chk.failing,
                                 "receipts": {n: receipts[n]["content_sha256"] for n in names},
                                 "router_status": (receipts[names[2]]["record"].get("status") or {}).get("status"),
                                 "cuts": {"stage1": float(s1.optimal_threshold), "stage3": float(s3.cut)},
                                 "router_base_rate": float(s2.router.training_base_rate),
                                 "stage3_calibration": s3.identity.get("calibration"),
                                 "boundary": "training-row scoring (canonical contact days authenticated); new-row serving is "
                                             "not exercised here (Commit 4B)"}
                    if not chk.failing:
                        arrays[f"full/{arm}/rows"] = np.asarray(ids, dtype=np.int64)
                        for col, v in one.items():
                            arrays[f"full/{arm}/{col}"] = np.asarray(v)
                except Exception as exc:
                    full[arm] = {"usable": False, "reason": f"{type(exc).__name__}: {exc}"[:600]}


    cache.clear()
    gc.collect()
    memory = {"scope": "one bundle at a time", "peak_cached_objects": peak["objects"],
              "object_loads": sum(loads.values()), "objects": len(loads),
              "repeated_loads": sorted(k for k, v in loads.items() if v > 1),
              "independent_replay_reloads": 3 * sum(1 for v in full.values() if "rows" in v)}

    # -- Stage 4 sites ---------------------------------------------------------------------------------------
    sites = {}
    for arm in G.ARMS:
        for k, f in graph.stage4["folds"].items():
            fit, outer = f["fit"][arm], f["outer"][arm]
            bad = [r for r in [*fit, outer] if not streams[r]["usable"]]
            sites[f"{arm}.fold{k}"] = {"usable": not bad, "fit": fit, "outer": outer, "unusable_streams": bad,
                                       "fitting_blocks": f["fitting_blocks"],
                                       "fit_rows": sum(streams[r].get("rows", 0) for r in fit),
                                       "fit_refused": sum(streams[r].get("refused", 0) for r in fit),
                                       "outer_rows": streams[outer].get("rows", 0),
                                       "outer_refused": streams[outer].get("refused", 0)}
        fin = graph.stage4["final"]["fit"][arm]
        bad = [r for r in fin if not streams[r]["usable"]]
        sites[f"{arm}.final"] = {"usable": not bad, "fit": fin, "unusable_streams": bad,
                                 "fit_rows": sum(streams[r].get("rows", 0) for r in fin),
                                 "fit_refused": sum(streams[r].get("refused", 0) for r in fin),
                                 "deployment": graph.stage4["final"]["deployment"][arm]}

    for key, v in sites.items():                       # the existing Stage 4 contract on every usable site
        if not v["usable"]:
            continue
        arm_, site_ = key.split(".")
        try:
            t = site_tables(arrays, streams, v)
            _, chk = stage4_streams(arm_, site_, t["fit"], t.get("outer"))
            v["stage4"] = {"checks": chk.items, "failing": chk.failing}
        except Exception as exc:
            v["stage4"] = {"checks": [], "failing": [f"{type(exc).__name__}: {exc}"[:400]]}
        if v["stage4"]["failing"]:
            v["usable"], v["unusable_reason"] = False, "the Stage 4 contract checks fail"

    if recovered:                                      # provenance of every stream, OOF stream and site
        for coll in (streams, oof):
            for n, v in coll.items():
                v["provenance"] = "recovered" if n in recovered else "original"
        for v in sites.values():
            v["recovered_streams"] = sorted(r for r in [*v["fit"], v.get("outer", "")] if r in recovered)

    # -- reports, acceptance, archive and record ----------------------------------------------------------
    sessions = step3b.journal(root, run_id)
    complete = all(s == "completed" for s in state.values())
    usable = (all(v["usable"] for v in streams.values()) and all(v["usable"] for v in oof.values())
              and all(v["usable"] for v in full.values()))
    ledger = step3b.realized(root, run_id, plan)
    acceptance = {
        "all_nodes_completed": complete,
        "all_streams_authenticated": usable,
        "all_sites_usable": all(v["usable"] for v in sites.values()),
        "ledger_within_bounds": not ledger["outside_ledger"],
        "no_deadline_failure": not any(v.get("cause") == "deadline" for v in nodes.values()),
    }
    disposition = "complete" if all(acceptance.values()) else ("partial" if any(v["usable"] for v in sites.values())
                                                               else "unusable")
    # The archive is written to a private partial file and moved into place; an archive or partial file without a
    # record is the leftover of an interrupted attempt, belongs to no seal and is replaced. Producer outputs are
    # never touched: a new attempt re-reads the same authenticated receipts.
    archive = Path(root, run_id, ARCHIVE)
    leftovers = sorted(q.name for q in Path(root, run_id).glob(f"{ARCHIVE}*"))
    for q in Path(root, run_id).glob(f"{ARCHIVE}.*.partial"):
        q.unlink(missing_ok=True)
    tmp = archive.with_name(f"{ARCHIVE}.{os.getpid()}.partial")
    with open(tmp, "xb") as fh:
        np.savez_compressed(fh, **arrays)
        fh.flush()
        os.fsync(fh.fileno())
    step3b._require(not step3b.sealed(root, run_id), f"{run_id} was sealed by another process")
    os.replace(tmp, archive)
    file_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    body = {
        "stream_format": FORMAT, "procedure": step3b.PROCEDURE, "registration": step3b.registration_pin(),
        "design": design.pin(rec), "plan": {"run_id": run_id, "design": plan["design"],
                                           "contracts_sha256": G.digest({"digests": plan["contracts"]}),
                                           "code_sha256": plan["code_sha256"], "population": plan["population"]},
        "identities": rec["identities"], "disposition": disposition, "acceptance": acceptance,
        "schema": {"request": {k: list(v) for k, v in REQUEST_COLUMNS.items()}, "derived": DERIVED,
                   "oof": {k: list(v) for k, v in OOF_COLUMNS.items()},
                   "stage3_oof": {k: list(STAGE3_OOF_COLUMNS) for k in STAGE3_OOF}, "roles": ROLES,
                   "historical_names": HISTORICAL,
                   "sample_rows": SAMPLE_ROWS, "tolerance": TOLERANCE, "replay_rows_per_block": REPLAY_ROWS_PER_BLOCK},
        "archive": {"file": ARCHIVE, "sha256": file_sha, "bytes": archive.stat().st_size,
                    "arrays": {k: {"sha256": array_digest(v), "shape": list(np.shape(v)), "dtype": np.asarray(v).dtype.str}
                               for k, v in sorted(arrays.items())}},
        "nodes": nodes, "bundles": bundles, "streams": streams, "oof": oof, "sites": sites, "full": full,
        "reports": {"ledger": ledger, "sessions": [{k: e.get(k) for k in ("session", "outcome", "wall_seconds", "error")}
                                                   for e in sessions],
                    "session_wall_seconds": step3b.used_seconds(sessions), "memory": memory,
                    "replaced_leftovers": leftovers,
                    "projection": rec["projection"], "deadlines_hit": sorted(n for n, v in nodes.items()
                                                                             if v.get("cause") == "deadline")},
        "labels": "none read or stored: Step 4A attaches labels by row id (fitting_labels); outer labels stay sealed",
        "seconds": round(perf_counter() - t0, 1),
    }
    if rplan is not None:
        rj = recovery.journal(root, run_id)
        body["recovery"] = {
            "supplement": recovery.registration_pin(), "plan_content_sha256": rplan["content_sha256"],
            "authorized": rplan["authorized"], "failed_originally": rplan["failed"],
            "original_failures_kept": {n: f"nodes/{n.replace('.', '__')}/attempt_1.failed.json" for n in rplan["failed"]},
            "original_files_unchanged": len(rplan["original"]["files"]),
            "code": rplan["code_identity"], "contracts": rplan["contracts"],
            "sessions": [{k: e.get(k) for k in ("session", "outcome", "wall_seconds", "error")} for e in rj],
            "session_wall_seconds": recovery.used_seconds(root, run_id),
            "ledger": recovery.seal_ledger(root, run_id, rplan, ledger),
            "allocation": recovery.allocation(root, run_id, plan)}
    from .execution import jsonable
    try:
        records.write_run_record(store._run, RECORD, jsonable(body))
    except BaseException:
        archive.unlink(missing_ok=True)                 # no record: the archive is not part of any seal
        raise
    saved = records.read_run_record(run_id, RECORD, root=root)
    return {"run_id": run_id, "disposition": disposition, "acceptance": acceptance,
            "content_sha256": saved["content_sha256"], "archive_sha256": file_sha, "seconds": body["seconds"],
            "unusable_sites": sorted(s for s, v in sites.items() if not v["usable"]),
            "failed_nodes": {n: v.get("cause") or v["state"] for n, v in nodes.items()
                             if v["state"] in ("failed", "corrupted", "interrupted")},
            "blocked": sorted(n for n, v in nodes.items() if v["state"] == "blocked"),
            "not_run": sorted(n for n, v in nodes.items() if v["state"] == "not_run")}


# ---------------------------------------------------------------------------------------------------
# the Step 4A reader
# ---------------------------------------------------------------------------------------------------
class Streams:
    """A sealed stream record and its archive, authenticated on open (every array against its digest)."""

    def __init__(self, root: Optional[Path], run_id: str):
        from feature_research import research_records as records
        from . import step3b
        self.root = Path(root or step3b.default_root())
        self.run_id = run_id
        self.record = records.read_run_record(run_id, RECORD, root=self.root)
        if self.record.get("stream_format") != FORMAT or self.record.get("registration") != step3b.registration_pin():
            raise StreamError("not a stream seal of the registered Step 3B procedure")
        a = self.record["archive"]
        path = self.root / run_id / a["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != a["sha256"]:
            raise StreamError(f"{a['file']} does not match its recorded SHA-256")
        with np.load(path, allow_pickle=False) as z:
            self.arrays = {k: z[k] for k in z.files}
        got = {k: array_digest(v) for k, v in self.arrays.items()}
        if got != {k: v["sha256"] for k, v in a["arrays"].items()}:
            raise StreamError("archive arrays do not match their recorded digests")

    def usable(self, site: str) -> bool:
        return bool(self.record["sites"][site]["usable"])

    def request(self, name: str) -> pd.DataFrame:
        """One request stream: scored rows (index), the registered columns and the derived router columns."""
        s = self.record["streams"][name]
        if not s["usable"]:
            raise StreamError(f"{name} is not usable: {s.get('reason') or s.get('failing')}")
        return request_table(self.arrays, s, name)

    def refused(self, name: str) -> np.ndarray:
        return self.arrays[f"request/{name}/refused_rows"]

    def site(self, arm: str, site: str) -> Dict[str, pd.DataFrame]:
        """``{"fit": ..., "outer": ...}`` (``site`` fold0..fold4) or ``{"fit": ...}`` (final), rows in block order."""
        key = f"{arm}.{site}"
        s = self.record["sites"][key]
        if not s["usable"]:
            raise StreamError(f"{key} is not usable: {s.get('unusable_reason') or s['unusable_streams']}")
        return site_tables(self.arrays, self.record["streams"], s)

    def fitting_labels(self, arm: str, site: str, pop) -> pd.Series:
        """The site's fitting labels: blocks from the seal (never the caller), rows authenticated against ``pop``."""
        if getattr(pop, "identity", None) != self.record["plan"]["population"]:
            raise StreamError("the population is not the one the run was planned on")
        s = self.record["sites"][f"{arm}.{site}"]
        blocks = s.get("fitting_blocks", list(range(G.BLOCKS)))
        return fitting_labels(self.site(arm, site)["fit"], pop, fitting_blocks=blocks)

    def stage4_streams(self, arm: str, site: str) -> Tuple[List[Any], "Checks"]:
        """The site as ``shared.stage4.contract.StageStream`` objects in the arm's slots, with the contract's
        label-free checks (``stage4_streams``); Step 4A adds labels and runs ``build_stage4_inputs``."""
        t = self.site(arm, site)
        return stage4_streams(arm, site, t["fit"], t.get("outer"))

    def historical_view(self, table: pd.DataFrame) -> pd.DataFrame:
        """The PR 43-46 upstream table names of the columns a Stage 4 consumer reads (no labels, no folds)."""
        return pd.DataFrame({new: table[old] for new, old in HISTORICAL.items()}, index=table.index)

    def oof(self, node: str) -> Dict[str, np.ndarray]:
        """A fitting-side OOF stream (``record["oof"][node]["role"]`` says which kind; never a Stage 4 site)."""
        if not self.record["oof"][node]["usable"]:
            raise StreamError(f"{node} is not usable")
        kind = node.split(".", 1)[1]
        cols = STAGE3_OOF_COLUMNS if kind in STAGE3_OOF else OOF_COLUMNS[kind]
        return {c: self.arrays[f"oof/{node}/{c}"] for c in cols}

    def stage3_oof(self, context: str, arm: str) -> Dict[str, Any]:
        """The bundle's selected Stage 3 selection-lock OOF stream with its provenance (internal evidence)."""
        node = f"{context}.{'ebm_lock' if arm == 'glass' else 'xgb_lock'}"
        out = self.oof(node)
        return {**out, "provenance": self.record["oof"][node]["report"], "role": self.record["oof"][node]["role"]}

    def full_replay(self, arm: str) -> Dict[str, np.ndarray]:
        if not self.record["full"][arm]["usable"]:
            raise StreamError(f"full-training {arm} producers are not usable")
        return {k.split("/", 2)[2]: v for k, v in self.arrays.items() if k.startswith(f"full/{arm}/")}


def fitting_labels(table: pd.DataFrame, pop, *, fitting_blocks: Sequence[int]) -> pd.Series:
    """
    Labels of a Stage 4 FITTING table, with row membership authenticated against the training population: every
    row id known and unique, the table's ``block`` equal to the canonical outer block (``pop.fold``) of that row,
    and every canonical block among ``fitting_blocks``. The caller's block metadata is never the only boundary.
    """
    idx = pd.Index(table.index)
    allowed = {int(b) for b in fitting_blocks}
    if not allowed <= set(range(G.BLOCKS)):
        raise StreamError(f"fitting blocks {sorted(allowed)} are not outer blocks 0..{G.BLOCKS - 1}")
    if idx.has_duplicates:
        raise StreamError(f"{int(idx.duplicated().sum())} duplicate row ids")
    known = pd.Index(pop.X.index)
    if known.has_duplicates:
        raise StreamError("the training population has duplicate row ids")
    pos = known.get_indexer(idx)
    if (pos < 0).any():
        raise StreamError(f"{int((pos < 0).sum())} row ids are not training-population rows")
    fold = np.asarray(pop.fold).astype(np.int64)
    if len(fold) != len(known):
        raise StreamError("the population's outer blocks do not cover its rows")
    canon = fold[pos]
    if "block" not in table.columns:
        raise StreamError("the table carries no block column")
    claimed = np.asarray(table["block"]).astype(np.int64)
    if not np.array_equal(claimed, canon):
        raise StreamError(f"{int((claimed != canon).sum())} rows carry block metadata that is not their outer block")
    outside = sorted(set(np.unique(canon).tolist()) - allowed)
    if outside:
        raise StreamError(f"rows of blocks {outside} are not fitting rows of this site")
    return pd.Series(np.asarray(pop.y)[pos].astype(int), index=idx, name="y")
