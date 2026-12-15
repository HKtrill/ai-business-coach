"""
corrected_cascade.execution
===========================
PR 47 Commit 3, Step 3A: the machinery Step 3B runs the partition graph with.
Validated on fixtures only; nothing here runs the corrected graph on the
training rows (``__main__`` has no command that does).

Node runners (``RUNNERS``)
    Each node calls its Step 2B procedure unchanged (``corrected_cascade.stage1``,
    ``stage2``, ``stage3``) on its bundle's ``FittingPool``. Router fits follow
    the frozen PR 38 protocol: every fold's evidence and fit status
    (``stage2_crossfit.evidence``), the M3 documentation repeat of a fit with an
    unproven ILP incumbent (``runner.document_unproven``) and the M4 stop: a fit
    whose status is not accepted is never scored and its node fails
    (``NotAccepted``). A scoring request loads its bundle's pool and producers
    from the store and scores one block through the ordinary training-row paths
    (canonical contact days authenticated); rows before the pool's first
    eligible day are refused and counted, never scored.

Workers
    One spawned process per node (``worker``), started with ``WORKER_ENV``:
    one BLAS/OpenMP thread, ``LOKY_MAX_CPU_COUNT=1`` (so ``n_jobs=-1`` inside a
    procedure runs serially instead of oversubscribing the machine) and
    ``PYTHONHASHSEED=0``. A worker re-derives its node's contract from the
    data, settings, code and environment it actually loaded and refuses to run
    unless it equals the planned contract. ``inline`` runs the same function in
    this process (the serial reference).

Scheduling (``run_graph``; the lane rule ``admit`` is shared with ``profiling.simulate``)
    Parents first; at most ``workers`` nodes at a time; ``solver`` nodes (GLASS
    fits: time-limited CBC) at most ``solver_workers`` at a time and only beside
    other solver nodes (solver-only concurrency: the workload the profile's P3
    established; GLASS beside other work would need prospectively registered
    mixed-workload evidence); ``exclusive`` nodes (the XGBoost weighting lock,
    whose registered tie-break reads its own fitting seconds) start only when
    nothing else runs, and nothing starts beside them. A failed node blocks its
    descendants only; independent nodes continue.

Recovery
    Every session first re-derives every planned contract from the data,
    settings, code and environment it would run with and refuses to start
    unless they equal the plan (``authenticate_dependencies``). Completed
    nodes are then verified cache hits and never re-executed. An
    interrupted attempt (no receipt, no failure record) or a worker that died
    (``crash``) is re-executed as a new attempt on resume; its partial outputs
    are kept aside. Every other failure (``exception``, ``not_accepted``,
    ``deadline``, ``lineage``) is terminal for the run: its dependents stay
    blocked and recovery needs a new run or a registered continuation.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import subprocess
import sys
import time
import traceback
import warnings
from dataclasses import dataclass, field, replace
from functools import wraps
from pathlib import Path
from time import perf_counter, process_time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import graph as G
from .store import NodeStore, StateError, slug

WORKER_ENV = {**G.THREAD_CAPS, "PYTHONHASHSEED": "0"}
PRODUCTION_SOURCE = "corrected_cascade.execution:training_population"
PRODUCTION_SETTINGS = "corrected_cascade.execution:registered_settings"
RETRIABLE = ("crash", "interrupted")
TERMINAL = ("exception", "not_accepted", "deadline", "lineage")


class NotAccepted(RuntimeError):
    """A router fit whose PR 38 fit status is not accepted (M4): never scored."""

    def __init__(self, message: str, evidence: Any = None):
        super().__init__(message)
        self.evidence = evidence


def load_callable(spec: str) -> Callable:
    module, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module), attr)


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def jsonable(obj: Any, depth: int = 0) -> Any:
    """A JSON-safe copy (numpy scalars and arrays, pandas objects, tuples); other objects by type name."""
    if depth > 12:
        return "<depth>"
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else str(v)
    if isinstance(obj, Mapping):
        return {str(k): jsonable(v, depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v, depth + 1) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist(), depth + 1) if obj.size <= 64 else f"<array {obj.dtype.str} {obj.shape}>"
    if isinstance(obj, (pd.Index, pd.Series)):
        return f"<{type(obj).__name__} {len(obj)}>"
    return f"<{type(obj).__name__}>"


# ---------------------------------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------------------------------
@dataclass
class Settings:
    """Everything a node runner reads besides data and parents; ``describe`` enters the contracts."""

    provider: str
    describe: Dict[str, Any]
    lr: Mapping[str, Any]
    mlp: Mapping[str, Any]
    stage2: Any                       # stage2_crossfit.runner.ArmSettings
    ebm: Mapping[str, Any]
    xgb: Mapping[str, Any]
    policy: Mapping[str, Any]
    margin: float
    crossfit_random_state: int = 42   # crossfit_stage2's default, passed to every GLASS fold fit


def describe(common: Mapping[str, Any], *, lr, mlp, stage2, ebm, xgb, block, policy_sha256, margin) -> Dict[str, Any]:
    """The per-kind settings sections of the node contracts."""
    router = {"stage2": stage2, "protocol": "PR 38 frozen evidence, fit_status, M3 document_unproven, M4 stop",
              "crossfit_plan": "make_folds(y_fit, 5, 42) over the pool's fitting rows"}
    s3 = {"block": block, "policy_sha256": policy_sha256, "margin": margin}
    return {"provider": common["provider"],
            "pool": {**common, "rule": "FittingPool(X, y, timeline)"},
            "stage3_block": {**common, **s3},
            "lr": {**common, "lr": lr}, "mlp": {**common, "mlp": mlp},
            "glass_crossfit": {**common, **router}, "glass_router": {**common, **router},
            "rf_crossfit": {**common, **router}, "rf_router": {**common, **router},
            "ebm_lock": {**common, **s3, "EBM": ebm}, "ebm_producer": {**common, **s3, "EBM": ebm},
            "xgb_lock": {**common, **s3, "XGB": xgb, "timing": "exclusive lane"},
            "xgb_producer": {**common, **s3, "XGB": xgb}}


def registered_settings() -> Settings:
    """The Step 2B registration (pinned canonical digest): production settings."""
    from feature_research.research_records import content_digest
    from . import registration as R, stage2
    reg = R.load()
    p = R.procedures(reg)
    policy = R.registered_policy(reg)
    common = {"provider": PRODUCTION_SETTINGS, "registration": {"id": reg["id"], "version": reg["version"],
                                                                "canonical_sha256": R.SHA256}}
    s3 = p["stage3"]
    desc = describe(common, lr=p["stage1"]["lr"], mlp=p["stage1"]["mlp"], stage2=p["stage2"],
                    ebm={"params": s3["EBM"]["params"], "config": s3["EBM"]["config"],
                         "interactions": s3["ebm_interactions"]},
                    xgb={"params": s3["XGB"]["params"], "config": s3["XGB"]["config"],
                         "objective": s3["XGB"]["objective"], "weighting": s3["xgb_weighting"]},
                    block=s3["block"], policy_sha256=content_digest({"policy": policy}), margin=s3["margin"])
    return Settings(PRODUCTION_SETTINGS, desc, p["stage1"]["lr"], p["stage1"]["mlp"], stage2.settings(),
                    {"params": s3["EBM"]["params"], "config": s3["EBM"]["config"]},
                    {"params": s3["XGB"]["params"], "config": s3["XGB"]["config"]}, policy, float(s3["margin"]))


# ---------------------------------------------------------------------------------------------------
# population
# ---------------------------------------------------------------------------------------------------
@dataclass
class Population:
    X: pd.DataFrame                   # raw rows with contact_day, source order
    y: pd.Series
    fold: np.ndarray                  # outer block of every row
    timeline: pd.DataFrame            # canonical contact days of the training population
    identity: Dict[str, Any] = field(default_factory=dict)


def population_identity(X: pd.DataFrame, y: pd.Series, fold: np.ndarray) -> Dict[str, Any]:
    from shared.features.asof import timeline_identity
    from shared.features.fitting import labels_sha256, rows_sha256
    return {"rows": int(len(y)), "positives": int(np.asarray(y).sum()), "rows_sha256": rows_sha256(X.index),
            "labels_sha256": labels_sha256(X.index, np.asarray(y)), "blocks_fingerprint": G.fold_fingerprint(fold),
            "block_rows": [int((fold == b).sum()) for b in range(G.BLOCKS)],
            "timeline_sha256": timeline_identity(X[["contact_day"]])["sha256"], "inputs_sha256": G.inputs_sha256(X)}


def make_population(X: pd.DataFrame, y: pd.Series, timeline: pd.DataFrame) -> Population:
    fold = G.outer_blocks(y)
    return Population(X, y.astype(int), fold, timeline, population_identity(X, y, fold))


def training_population() -> Population:
    """The 32,950 training rows (indices only: the test split is never loaded), as Step 2A reads them."""
    from feature_research import pr47_asof_features as D
    from shared.features.asof import contact_day_index
    X, y, fold, _ = D.population(D.registration())
    pop = make_population(X, y, contact_day_index(X.drop(columns=["contact_day"])))
    if not np.array_equal(pop.fold, fold) or pop.identity["blocks_fingerprint"] != G.FOLD_FINGERPRINT:
        raise StateError("the outer blocks are not the registered five-fold assignment")
    return pop


# ---------------------------------------------------------------------------------------------------
# meter: actual trainer calls, by category (inclusive seconds)
# ---------------------------------------------------------------------------------------------------
_RS = "glass_pipeline.glass_router.ilp_rule_selector"
METERED: Tuple[Tuple[str, str, str, Tuple[str, ...]], ...] = (
    ("as_of_references", "shared.features.asof", "AsOfReference.__init__", ()),
    ("feature_state_computations", "shared.features.asof", "_fit_state", ()),
    ("scalers", "sklearn.preprocessing", "StandardScaler.fit", ()),
    ("lr_fits", "sklearn.linear_model", "LogisticRegression.fit", ()),
    ("mlp_fits", "blackbox_pipeline.models.mlp.estimator", "Stage1MLPClassifier.fit", ()),
    ("glass_fits", "glass_pipeline.glass_router.pipeline.glass_router_pipeline", "GlassRouterPipeline.fit", ()),
    ("candidate_generations", "glass_pipeline.glass_router.rule_generator.rule_generator",
     "RuleGenerator.generate_candidates", ()),
    ("rule_evaluations", "glass_pipeline.glass_router.rule_evaluator.rule_evaluator",
     "RuleEvaluator.evaluate_candidates", ()),
    ("rule_selections", f"{_RS}.ilp_rule_selector", "ILPRuleSelector.select_rules", ()),
    ("ilp_construction", f"{_RS}.ilp_builder", "ILPBuilder.add_union_coverage", ()),
    ("ilp_construction", f"{_RS}.ilp_builder", "ILPBuilder.add_union_leakage_cap", ()),
    ("ilp_construction", f"{_RS}.ilp_builder", "ILPBuilder.add_union_set_obligations", ()),
    ("ilp_construction", f"{_RS}.ilp_builder", "ILPBuilder.add_cardinality_constraints", ()),
    ("ilp_construction", f"{_RS}.ilp_builder", "ILPBuilder.build_objective", ()),
    ("cbc_phases", f"{_RS}.ilp_rule_selector", "ILPRuleSelector._solve_phase", ()),
    ("cbc_solves", f"{_RS}.ilp_builder", "ILPBuilder.solve", ()),
    ("forests", "sklearn.ensemble", "RandomForestClassifier.fit", ()),
    ("ebm_fits", "interpret.glassbox", "ExplainableBoostingClassifier.fit", ()),
    ("xgb_fits", "xgboost", "XGBClassifier.fit", ()),
    ("calibration_maps", "shared.stage1.oof_calibration", "PlattCalibrator.fit", ()),
    ("calibration_maps", "sklearn.isotonic", "IsotonicRegression.fit", ()),
    ("cuts", "shared.thresholds", "optimize_threshold_cv",
     ("glass_pipeline.lr.lr_stage_calibrated", "blackbox_pipeline.models.mlp.thresholds",
      "blackbox_pipeline.models.mlp.stage")),
    ("cuts", "feature_research.stage3_r5", "F2ThresholdSelector.select", ()),
)


#: A call of the first category inside one of the second is counted under the third.
NESTED = {("scalers", "feature_state_computations"): "state_scalers"}


class Meter:
    """
    Counts and times the registered trainer entry points while active and restores them on exit.
    Seconds are inclusive (a CBC phase inside a rule selection counts in both). ``feature_states``
    counts as-of references whose states were computed (the ledger's contexts); constructing a
    reference only to compare digests is ``as_of_references``.
    """

    def __init__(self, targets=METERED, listener: Optional[Callable[["Meter", str], None]] = None):
        self.targets = targets
        #: Called after every metered call (profiling streams its progress through it); never changes a call.
        self.listener = listener
        self.calls: Dict[str, int] = {}
        self.seconds: Dict[str, float] = {}
        self.details: Dict[str, List[Any]] = {"mlp_epochs": [], "lr_iterations": [], "cbc": [], "glass_rules": [],
                                              "glass_selections": []}
        self._restore: List[Tuple[Any, str, Any]] = []
        self._active: List[str] = []

    def _before(self, category: str, args: tuple) -> None:
        if category == "feature_state_computations" and args and not getattr(args[0], "_states", None):
            self.calls["feature_states"] = self.calls.get("feature_states", 0) + 1

    def _hook(self, category: str, obj: Any, value: Any, seconds: float) -> None:
        if category == "mlp_fits":
            self.details["mlp_epochs"].append([int(len(getattr(obj, "history_", []))),
                                               int(getattr(obj, "best_epoch_", -1))])
        elif category == "lr_fits":
            it = np.asarray(getattr(obj, "n_iter_", [0]))
            self.details["lr_iterations"].append([int(it.max()), int(getattr(obj, "max_iter", -1))])
        elif category == "cbc_phases":
            state, _, info = value
            log = (info or {}).get("solver_log") or {}
            self.details["cbc"].append({"state": state, "seconds": round(seconds, 3), "gap_rel": log.get("gap_rel"),
                                        "sol_status": (info or {}).get("sol_status")})
        elif category == "glass_fits":
            from feature_research.research_records import content_digest
            reports = obj.selection_reports()
            ids = {k: (v or {}).get("selected_rule_ids") for k, v in reports.items() if k != "inner_pass1"}
            ids["inner_pass1"] = [(v or {}).get("selected_rule_ids") for v in reports.get("inner_pass1", [])]
            self.details["glass_rules"].append(content_digest({"rules": jsonable(ids)}))
            self.details["glass_selections"].append(sum(v is not None for k, v in reports.items() if k != "inner_pass1")
                                                    + sum(v is not None for v in reports.get("inner_pass1", [])))

    def _wrap(self, category: str, original: Callable, method: bool) -> Callable:
        meter = self

        @wraps(original)
        def measured(*args, **kwargs):
            cat = next((v for (c, outer), v in NESTED.items() if c == category and outer in meter._active), category)
            meter.calls[cat] = meter.calls.get(cat, 0) + 1
            try:
                meter._before(cat, args)
            except Exception:
                pass
            meter._active.append(cat)
            t = perf_counter()
            try:
                value = original(*args, **kwargs)
            finally:
                dt = perf_counter() - t
                meter._active.pop()
                meter.seconds[cat] = meter.seconds.get(cat, 0.0) + dt
            try:
                meter._hook(cat, args[0] if method and args else None, value, dt)
            except Exception:                       # a detail never changes the procedure
                pass
            if meter.listener is not None:
                try:
                    meter.listener(meter, cat)
                except Exception:
                    pass
            return value
        return measured

    def __enter__(self) -> "Meter":
        # Import every module first: a module imported after a function is wrapped would bind the
        # wrapper by name and keep it after this meter exits.
        for _, module, _, importers in self.targets:
            for name in (module, *importers):
                importlib.import_module(name)
        for category, module, qual, importers in self.targets:
            mod = importlib.import_module(module)
            if "." in qual:
                cls_name, attr = qual.split(".", 1)
                owner = getattr(mod, cls_name)
                original = owner.__dict__.get(attr, getattr(owner, attr))
                self._restore.append((owner, attr, owner.__dict__.get(attr, _MISSING)))
                setattr(owner, attr, self._wrap(category, getattr(owner, attr), True))
            else:
                original = getattr(mod, qual)
                wrapped = self._wrap(category, original, False)
                for name in (module, *importers):
                    m = importlib.import_module(name)
                    if getattr(m, qual, None) is original:
                        self._restore.append((m, qual, original))
                        setattr(m, qual, wrapped)
        return self

    def __exit__(self, *exc) -> None:
        for owner, attr, original in reversed(self._restore):
            if original is _MISSING:
                delattr(owner, attr)
            else:
                setattr(owner, attr, original)
        self._restore.clear()

    def summary(self) -> Dict[str, Any]:
        return {"calls": dict(sorted(self.calls.items())),
                "seconds": {k: round(v, 3) for k, v in sorted(self.seconds.items())},
                "details": self.details}


_MISSING = object()


def peak_memory_bytes() -> Optional[int]:
    """Peak resident memory of this process (CBC child processes excluded), where measurable."""
    try:
        import psutil
        peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
        if peak:
            return int(peak)
    except Exception:
        pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return int(pmc.PeakWorkingSetSize)
        except Exception:
            return None
        return None
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if sys.platform == "darwin" else 1024)
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------
# node runners
# ---------------------------------------------------------------------------------------------------
@dataclass
class Job:
    name: str
    node: Any                          # graph.Node or graph.Request
    pop: Population
    settings: Settings
    store: Optional[NodeStore]
    digests: Mapping[str, str]         # planned contract digest of every node
    loaded: Dict[str, Any] = field(default_factory=dict)

    def context_rows(self) -> Tuple[pd.DataFrame, pd.Series]:
        ctx = G.contexts_for(self.node.context)
        m = ctx.mask(self.pop.fold)
        return self.pop.X.loc[m], self.pop.y.loc[m]

    def parent(self, kind: str, key: Optional[str] = None):
        name = f"{self.node.context}.{kind}"
        k = key or next(iter(G.KINDS[kind]["outputs"]))
        if (name, k) not in self.loaded:
            self.loaded[(name, k)] = self.store.load_object(name, k, self.digests[name])
        return self.loaded[(name, k)]

    def parent_arrays(self, kind: str) -> Dict[str, np.ndarray]:
        name = f"{self.node.context}.{kind}"
        return self.store.load_arrays(name, self.digests[name])


Result = Tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, Any]]


def _ids(index) -> np.ndarray:
    return np.asarray(index, dtype=np.int64)


def run_pool(job: Job) -> Result:
    from shared.features.fitting import FittingPool
    X, y = job.context_rows()
    pool = FittingPool(X, y, timeline=job.pop.timeline, label=job.node.context)
    return ({"pool": pool}, {"fit_rows": _ids(pool.X_fit.index), "history_rows": _ids(pool.X_history.index)},
            {"identity": pool.identity()})


def run_block(job: Job) -> Result:
    from . import stage3
    from feature_research.research_records import content_digest
    pool = job.parent("pool")
    with _quiet():
        block = stage3.make_block(pool, n_folds=int(job.settings.describe["stage3_block"]["block"]["n_tune_folds"]),
                                  random_state=int(job.settings.describe["stage3_block"]["block"]["random_state"]))
    if not block.y_train.index.equals(pool.y_fit.index):
        raise StateError("the Stage 3 block's rows are not the pool's fitting rows")
    return ({"block": block}, {"rows": _ids(block.y_train.index), "tune_fold": np.asarray(block.tune_plan.fold_id)},
            {"feature_state": jsonable(block.pipeline.identity()), "rows": int(len(block.y_train)),
             "plan_sha256": content_digest({"plan": np.asarray(block.tune_plan.fold_id).tolist()})})


def run_stage1(job: Job) -> Result:
    from . import stage1
    pool = job.parent("pool")
    kind = job.node.kind
    stage = stage1.fit_lr(pool, job.settings.lr) if kind == "lr" else stage1.fit_mlp(pool, job.settings.mlp)
    oof = stage.proba_train_oof
    proba = np.asarray(oof, dtype=float)
    index = getattr(oof, "index", None)
    if index is None or not pd.Index(index).equals(pool.y_fit.index):
        raise StateError(f"{kind}: the OOF stream is not indexed by the pool's fitting rows")
    cut = float(stage.optimal_threshold)
    record = {"threshold": cut, "rows": int(len(proba)), "positives": int(pool.y_fit.sum()),
              "provenance": jsonable(getattr(stage, "oof_provenance_", None)),
              "warnings": jsonable(getattr(stage, "fit_warnings_", None))}
    if kind == "mlp":
        record["fit_record"] = jsonable(stage.corrected_fit_record())
    return ({"stage": stage}, {"rows": _ids(index), "oof_proba": proba, "oof_flag": proba >= cut}, record)


def _glass_refit_fold(pool, s: Settings, plan, k: int):
    """PR 38 M3: the identical fold fit (same rows, configuration, seed, feature contract)."""
    from glass_pipeline.glass_router.pipeline.crossfit import fit_glass_fold
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    tr, va = plan[k]
    a = s.stage2
    eng = pool.router_engineer()
    with _quiet():
        return fit_glass_fold(pool.X_fit.iloc[tr], pool.y_fit.iloc[tr], pool.X_fit.iloc[va], a.glass_config, a.rf_params,
                              random_state=s.crossfit_random_state, glass_rf_model=a.ranker["glass_rf_model"],
                              rule_logger=RuleLogger(enabled=False), inner_features=pool.router_inner_features(eng),
                              engineer=eng).glass


def _routes_arrays(index, pred, conf, dec) -> Dict[str, np.ndarray]:
    dec = np.asarray(dec).astype(str)
    return {"rows": _ids(index), "pred": np.asarray(pred, dtype=np.int64), "confidence": np.asarray(conf, dtype=float),
            "decision": dec.astype("<U9"), "deferred": dec == "uncertain"}


def run_glass_crossfit(job: Job) -> Result:
    from . import stage2
    from stage2_crossfit import evidence as E, runner
    pool, s = job.parent("pool"), job.settings
    plan = stage2.folds(pool)
    evs: List[Dict[str, Any]] = []

    def callback(k, fit, tr, va):
        ev = E.glass_fold_evidence(fit.glass, fit.X_tr_eng, fit.y_tr, fold=k,
                                   heldout_index=pool.X_fit.index[va], inner_features=fit.inner_features)
        ev = runner.document_unproven(ev, lambda: _glass_refit_fold(pool, s, plan, k))
        ev["fit_status"] = runner.fit_status(ev, s.stage2)
        evs.append(ev)
        if not ev["fit_status"]["accepted"]:
            raise runner.FoldNotAccepted(f"GLASS fold {k}: fit status {ev['fit_status']['status']!r} (M4)")
        return ev
    try:
        res = stage2.crossfit_glass(pool, s.stage2, plan=plan, fold_callback=callback)
    except runner.FoldNotAccepted as exc:
        raise NotAccepted(str(exc), jsonable(evs)) from None
    except Exception as exc:
        partial = getattr(exc, "partial_fold_fit", None)
        evs.append(E.stop_evidence(E.ARM_GLASS, len(evs), exc,
                                   None if partial is None else partial.glass.selection_reports()))
        raise NotAccepted(f"GLASS fold {len(evs) - 1} stopped: {type(exc).__name__}: {exc}", jsonable(evs)) from None
    if not res.index.equals(pool.y_fit.index):
        raise StateError("the GLASS cross-fit is not indexed like the pool's fitting rows")
    arrays = _routes_arrays(res.index, res.glass_pred, res.glass_confidence, res.glass_decisions)
    arrays["fold"] = np.asarray(res.fold_id, dtype=np.int64)
    return {}, arrays, {"evidence": jsonable(evs), "statuses": [e["fit_status"]["status"] for e in evs],
                        "protocol": jsonable(res.protocol)}


def run_rf_crossfit(job: Job) -> Result:
    from . import stage2
    from stage2_crossfit import evidence as E, runner
    pool, s = job.parent("pool"), job.settings
    plan = stage2.folds(pool)
    providers: List[Any] = []
    factory = pool.router_inner_features

    def capturing(router=None):                     # records each fold's provider for its evidence
        inner = factory(router)

        def make(X_raw, y):
            providers.append(inner(X_raw, y))
            return providers[-1]
        return make
    pool.router_inner_features = capturing          # this node's own copy of the pool
    evs: List[Dict[str, Any]] = []

    def callback(k, router, X_tr_eng, y_tr):
        ev = E.rf_fold_evidence(router, X_tr_eng, y_tr, fold=k, heldout_index=pool.X_fit.index[plan[k][1]],
                                inner_features=providers[-1] if providers else None)
        ev["fit_status"] = E.fold_status(ev, s.stage2.contract, s.stage2.protocol)
        evs.append(ev)
        if not ev["fit_status"]["accepted"]:
            raise runner.FoldNotAccepted(f"RF fold {k}: fit status {ev['fit_status']['status']!r} (M4)")
        return ev
    try:
        res = stage2.crossfit_rf(pool, s.stage2, plan=plan, fold_callback=callback)
    except runner.FoldNotAccepted as exc:
        raise NotAccepted(str(exc), jsonable(evs)) from None
    except Exception as exc:
        evs.append(E.stop_evidence(E.ARM_RF, len(evs), exc))
        raise NotAccepted(f"RF fold {len(evs) - 1} stopped: {type(exc).__name__}: {exc}", jsonable(evs)) from None
    oof = res.oof
    arrays = _routes_arrays(pool.y_fit.index, oof["pred"], oof["confidence"], oof["decisions"])
    return {}, arrays, {"evidence": jsonable(evs), "statuses": [e["fit_status"]["status"] for e in evs]}


#: Fit-time machinery of a fitted GLASS router that prediction never reads (closures, selectors,
#: generators, rankers, the disabled rejection logger): dropped from the persisted serving copy.
GLASS_FIT_ONLY = ("feature_ranker_factory", "rule_logger", "rule_generator", "rule_evaluator", "ilp_selector",
                  "inner_rankers_", "rf_model", "inner_pass1_selectors_", "pass2_ilp_selector_")


def glass_serving_copy(router, bins: pd.DataFrame):
    """
    The fitted GLASS router without its fit-time machinery (``GLASS_FIT_ONLY``). ``predict`` reads
    the selected rules, their precisions and the training base rate only; the copy must route the
    fitting rows identically (checked here) and is what the store persists and requests reload.
    """
    import copy
    served = copy.copy(router)
    for attr in GLASS_FIT_ONLY:
        if hasattr(served, attr):
            setattr(served, attr, None)
    a, b = router.predict(bins), served.predict(bins)
    if not all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b)):
        raise StateError("the GLASS serving copy does not route the fitting rows identically")
    return served


def run_router(job: Job) -> Result:
    from . import stage2
    from stage2_crossfit import evidence as E, runner
    pool, s = job.parent("pool"), job.settings
    glass = job.node.kind == "glass_router"
    try:
        fit = stage2.fit_glass(pool, s.stage2) if glass else stage2.fit_rf(pool, s.stage2)
    except Exception as exc:
        ev = E.stop_evidence(E.ARM_GLASS if glass else E.ARM_RF, "pool", exc)
        raise NotAccepted(f"router stopped: {type(exc).__name__}: {exc}", jsonable([ev])) from None
    ev, status = fit.evidence, fit.status
    if glass:
        ev = runner.document_unproven(ev, lambda: stage2.fit_glass(pool, s.stage2).router)
        status = runner.fit_status(ev, s.stage2)
    if not status["accepted"]:
        raise NotAccepted(f"router fit status {status['status']!r} is not accepted (M4)", jsonable([ev]))
    router = glass_serving_copy(fit.router, fit.bins) if glass else fit.router
    kept = replace(fit, router=router, provider=None, evidence=ev, status=status)   # provider frames not persisted
    return {"router": kept}, {}, {"evidence": jsonable(ev), "status": jsonable(status),
                                  "serving_copy": "fit-time machinery dropped; fitting rows routed identically"
                                  if glass else None, "reference_sha256": fit.engineer.reference_.digest()}


def _selection_rows(job: Job, stage1_kind: str, crossfit_kind: str):
    from . import stage3
    block = job.parent("stage3_block")
    a, b = job.parent_arrays(stage1_kind), job.parent_arrays(crossfit_kind)
    flags = pd.Series(a["oof_flag"].astype(bool), index=pd.Index(a["rows"]))
    deferred = pd.Series(b["deferred"].astype(bool), index=pd.Index(b["rows"]))
    return block, stage3.selection_rows(block, flags, deferred)


def _lock_record(lock: Mapping[str, Any], ledger: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    keep = ("arm", "lock", "choice", "status", "reason", "floor", "support", "identities", "matched_fit_seconds")
    return {**{k: jsonable(lock[k]) for k in keep if k in lock},
            "ledger": {"fits": len(ledger), "seconds": round(sum(float(e.get("seconds", 0)) for e in ledger), 3)}}


def run_lock(job: Job) -> Result:
    from . import stage3
    s = job.settings
    ledger: List[Dict[str, Any]] = []
    with _quiet():
        if job.node.kind == "ebm_lock":
            block, rows = _selection_rows(job, "lr", "glass_crossfit")
            lock = stage3.ebm_interaction_lock(block, rows, s.ebm, s.policy, margin=s.margin, ledger=ledger)
        else:
            block, rows = _selection_rows(job, "mlp", "rf_crossfit")
            lock = stage3.xgb_training_lock(block, rows, s.xgb, s.policy, ledger=ledger)
    return {"lock": lock}, {}, _lock_record(lock, ledger)


def run_producer(job: Job) -> Result:
    from . import stage3
    s = job.settings
    block = job.parent("stage3_block")
    lock = job.parent("ebm_lock" if job.node.kind == "ebm_producer" else "xgb_lock")
    ledger: List[Dict[str, Any]] = []
    with _quiet():
        prod = stage3.fit_producer(block, lock, s.ebm if job.node.kind == "ebm_producer" else s.xgb, ledger=ledger)
    return {"producer": prod}, {}, {"identity": jsonable(prod.identity), "ledger": {"fits": len(ledger)}}


def _route_arrays(arm: str, out) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if arm == "glass":
        return out["pred"], out["confidence"], out["decisions"]
    pred, conf, dec, _ = out
    return pred, conf, dec


def run_request(job: Job) -> Result:
    """Score one block with the bundle's producers (ordinary training-row paths; ineligible rows refused)."""
    req = job.node
    pool = job.parent("pool")
    s1_kind, s2_kind, s3_kind = G.REQUEST_PRODUCERS[req.arm]
    stage, router, producer = job.parent(s1_kind), job.parent(s2_kind), job.parent(s3_kind)
    X = job.pop.X.loc[job.pop.fold == req.target]
    if req.target in G.contexts_for(req.context).blocks:
        raise StateError(f"{job.name}: the target block was in the producers' fitting context")
    ok = X["contact_day"].to_numpy(dtype=np.int64) >= pool.first_eligible_day
    Xs = X.loc[ok]
    with _quiet():
        p1 = np.asarray(stage.predict_proba_rows(Xs), dtype=float)
        p1 = p1[:, 1] if p1.ndim == 2 else p1
        pred, conf, dec = _route_arrays(req.arm, router.route_rows(Xs))
        s3 = producer.scores_rows(Xs)
    if not s3.index.equals(Xs.index) or len(p1) != len(Xs) or len(pred) != len(Xs):
        raise StateError(f"{job.name}: stage outputs are not aligned with the scored rows")
    arrays = {"rows": _ids(Xs.index), "refused_rows": _ids(X.index[~ok]), "stage1_proba": p1,
              "stage1_flag": p1 >= float(stage.optimal_threshold), "stage2_pred": np.asarray(pred, dtype=np.int64),
              "stage2_confidence": np.asarray(conf, dtype=float), "stage2_decision": np.asarray(dec).astype(str).astype("<U9"),
              "stage3_raw": s3["raw"].to_numpy(dtype=float), "stage3_calibrated": s3["calibrated"].to_numpy(dtype=float),
              "stage3_flag": s3["flag"].to_numpy(dtype=bool), "stage3_margin": s3["margin"].to_numpy(dtype=float)}
    return {}, arrays, {"target_block": req.target, "purpose": req.purpose, "scored": int(ok.sum()),
                        "refused": int((~ok).sum()), "first_eligible_day": int(pool.first_eligible_day)}


RUNNERS: Dict[str, Callable[[Job], Result]] = {
    "pool": run_pool, "stage3_block": run_block, "lr": run_stage1, "mlp": run_stage1,
    "glass_crossfit": run_glass_crossfit, "rf_crossfit": run_rf_crossfit,
    "glass_router": run_router, "rf_router": run_router,
    "ebm_lock": run_lock, "xgb_lock": run_lock, "ebm_producer": run_producer, "xgb_producer": run_producer,
}


# ---------------------------------------------------------------------------------------------------
# contracts of a run
# ---------------------------------------------------------------------------------------------------
def plan_contracts(graph: G.Graph, pop: Population, settings: Settings) -> Dict[str, Dict[str, Any]]:
    return G.contracts(graph, pop.X, pop.y, pop.fold, settings.describe)


def _check_env() -> Dict[str, Any]:
    wrong = {k: os.environ.get(k) for k, v in WORKER_ENV.items() if k != "PYTHONHASHSEED" and os.environ.get(k) != v}
    if wrong:
        raise StateError(f"worker environment differs from the registered caps: {wrong}")
    return {"pythonhashseed": os.environ.get("PYTHONHASHSEED"), "hash_randomization": int(sys.flags.hash_randomization)}


@contextlib.contextmanager
def worker_environment():
    """The registered worker environment inside this process (the inline serial reference)."""
    from threadpoolctl import threadpool_limits
    saved = {k: os.environ.get(k) for k in WORKER_ENV}
    os.environ.update({k: v for k, v in WORKER_ENV.items() if k != "PYTHONHASHSEED"})
    try:
        with threadpool_limits(1):
            yield
    finally:
        for k, v in saved.items():
            if k == "PYTHONHASHSEED":
                continue
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def execute_node(root: str, run_id: str, name: str, worker: str = "inline") -> int:
    """Run one node of a planned run (the worker body; also the inline serial reference). Exit code."""
    from threadpoolctl import threadpool_limits
    store = NodeStore(Path(root), run_id)
    attempt = None
    try:
        envinfo = _check_env()
        plan = store.reopen()
        settings = load_callable(plan["settings"]["provider"])()
        pop = load_callable(plan["source"])()
        if pop.identity != plan["population"]:
            raise StateError("the loaded population is not the planned one")
        if G.digest(settings.describe) != plan["settings"]["describe_sha256"]:
            raise StateError("the loaded settings are not the planned ones")
        graph = G.build(plan["design"])
        node = graph.nodes.get(name) or graph.requests[name]
        digests = plan["contracts"]
        code, env = G.code_sha256(), G.environment()
        if isinstance(node, G.Node):
            contract = G.node_contract(node, G.context_identity(graph.contexts[node.context], pop.X, pop.y, pop.fold),
                                       settings.describe, {p: digests[p] for p in node.parents}, code=code, env=env)
        else:
            contract = G.request_contract(node, G.target_identity(pop.X, pop.fold, node.target),
                                          {p: digests[p] for p in node.parents}, code=code, env=env)
        digest = G.digest(contract)
        if digest != digests[name]:
            raise StateError(f"{name}: the contract re-derived in the worker is not the planned contract")
        attempt = store.begin(name, contract, digest, worker=worker)
    except StateError as exc:
        if attempt is not None:
            store.fail(name, attempt, cause="lineage", error=str(exc))
        print(f"{name}: {exc}", file=sys.stderr)
        return 4
    kind = node.kind if isinstance(node, G.Node) else "request"
    job = Job(name, node, pop, settings, store, digests)
    t0, c0 = perf_counter(), process_time()
    try:
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(1), Meter() as meter:
            warnings.simplefilter("always")
            objects, arrays, record = (run_request if kind == "request" else RUNNERS[kind])(job)
        record = {**record, "kind": kind, "seconds": round(perf_counter() - t0, 3),
                  "cpu_seconds": round(process_time() - c0, 3), "peak_memory_bytes": peak_memory_bytes(),
                  "meter": meter.summary(), "worker": {"name": worker, "pid": os.getpid(), **envinfo},
                  "warnings": {"count": len(caught),
                               "distinct": sorted({f"{w.category.__name__}: {w.message}" for w in caught})[:40]}}
        store.complete(name, attempt, digest, objects=objects, arrays=arrays, record=jsonable(record))
        return 0
    except NotAccepted as exc:
        store.fail(name, attempt, cause="not_accepted", error=str(exc), record={"evidence": exc.evidence})
        return 3
    except StateError as exc:
        store.fail(name, attempt, cause="lineage", error=str(exc))
        return 4
    except Exception as exc:
        store.fail(name, attempt, cause="exception", error=f"{type(exc).__name__}: {exc}",
                   record={"traceback": traceback.format_exc()[-6000:]})
        return 2


def own_process_group() -> None:
    """
    POSIX: make this spawned worker the leader of its own process group, so ``terminate`` stops it together
    with every process it started (CBC). Windows needs nothing: ``taskkill /T`` follows the process tree.
    """
    if os.name != "nt" and hasattr(os, "setpgrp"):
        try:
            os.setpgrp()
        except OSError:
            pass


def worker(root: str, run_id: str, name: str, worker_name: str) -> None:
    """Spawned process entry (exit code = ``execute_node``)."""
    own_process_group()
    sys.exit(execute_node(root, run_id, name, worker_name))


# ---------------------------------------------------------------------------------------------------
# scheduling
# ---------------------------------------------------------------------------------------------------
def terminate(job, *, windows: Optional[bool] = None, run: Callable = subprocess.run) -> None:
    """
    Stop a worker and every process it started, its CBC child included. Windows: ``taskkill /PID <pid> /T /F``
    ends the whole process tree (``feature_research.router_outer.terminate``). POSIX: the worker leads its own
    process group (``own_process_group``), which is killed as a whole; a worker that has not formed its group
    yet has started nothing and is terminated alone.
    """
    windows = (os.name == "nt") if windows is None else windows
    if windows:
        killed = run(["taskkill", "/PID", str(job.pid), "/T", "/F"], check=False,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if killed.returncode and job.is_alive():
            killed.check_returncode()
    else:
        import signal
        try:
            if os.getpgid(job.pid) == job.pid:
                os.killpg(job.pid, signal.SIGKILL)
            else:
                job.terminate()
        except OSError:                                   # already gone
            job.terminate()
    job.join()


def admit(lane: str, running: Sequence[str], others_ready: Sequence[str], *, workers: int,
          solver_workers: int) -> str:
    """
    The registered lane rule, shared by the executor (``run_graph``) and the projection
    (``profiling.simulate``): ``"start"`` the node, ``"skip"`` it for now, or ``"stop"`` starting anything
    more now. ``running``: the lanes of the running nodes; ``others_ready``: the lanes of the other ready nodes.
    Solver nodes run only beside other solver nodes, at most ``solver_workers`` of them (solver-only
    concurrency); nothing else starts beside a solver node; exclusive nodes run alone.
    """
    running = list(running)
    if "exclusive" in running or (workers > 0 and len(running) >= workers):
        return "stop"
    if lane == "exclusive":
        return "skip" if running or any(l != "exclusive" for l in others_ready) else "start"
    if lane == "solver":
        return "start" if running.count("solver") < solver_workers and all(l == "solver" for l in running) else "skip"
    return "skip" if "solver" in running else "start"


@dataclass
class Limits:
    workers: int = 1                  # concurrent nodes (0: inline, this process)
    solver_workers: Optional[int] = None                              # concurrent GLASS fits (solver-only)
    deadline_seconds: Dict[str, float] = field(default_factory=dict)   # per kind ("request" for requests)
    allocation_seconds: Optional[float] = None                        # this session's wall-time allocation

    def record(self) -> Dict[str, Any]:
        return {"workers": self.workers, "solver_workers": self.solver_workers, "solver_only_concurrency": True,
                "deadline_seconds": dict(self.deadline_seconds), "allocation_seconds": self.allocation_seconds}


def _kind(graph: G.Graph, name: str) -> str:
    return graph.nodes[name].kind if name in graph.nodes else "request"


def _lane(graph: G.Graph, name: str) -> str:
    return graph.nodes[name].lane if name in graph.nodes else "parallel"


def plan_run(graph: G.Graph, *, root: Path, run_id: str, source: str = PRODUCTION_SOURCE,
             settings: str = PRODUCTION_SETTINGS, limits: Limits = Limits(),
             extra: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Write the plan record of a new run: graph, population, settings, every contract digest, limits."""
    s = load_callable(settings)()
    pop = load_callable(source)()
    contracts = plan_contracts(graph, pop, s)
    body = {"design": graph.design, "source": source,
            "settings": {"provider": settings, "describe_sha256": G.digest(s.describe)},
            "population": pop.identity, "nodes": list(graph.nodes), "requests": list(graph.requests),
            "contracts": {n: G.digest(c) for n, c in contracts.items()}, "limits": limits.record(),
            "worker_env": WORKER_ENV, "code_sha256": G.code_sha256(), **dict(extra or {})}
    NodeStore(root, run_id).start(seeds={"outer_blocks": G.OUTER_SEED}, plan=body,
                                  code_files=("corrected_cascade/graph.py", "corrected_cascade/execution.py",
                                              "corrected_cascade/store.py"))
    return body


def authenticate_dependencies(graph: G.Graph, plan: Mapping[str, Any]) -> None:
    """
    Every session, first or resumed, re-derives every planned contract from the population (rows, labels,
    contact days, blocks and raw inputs), settings, code and environment it would run with, and refuses to
    start unless all equal the plan: a completed node is never reused after any of its dependencies changed.
    """
    settings = load_callable(plan["settings"]["provider"])()
    pop = load_callable(plan["source"])()
    if pop.identity != plan["population"]:
        changed = sorted(k for k in set(pop.identity) | set(plan["population"])
                         if pop.identity.get(k) != plan["population"].get(k))
        raise StateError(f"the population differs from the planned one ({', '.join(changed)}): start a new run")
    if G.digest(settings.describe) != plan["settings"]["describe_sha256"]:
        raise StateError("the settings differ from the planned ones: start a new run")
    current = {n: G.digest(c) for n, c in plan_contracts(graph, pop, settings).items()}
    changed = sorted(n for n, d in plan["contracts"].items() if current.get(n) != d)
    if changed:
        raise StateError(f"{len(changed)} contracts differ from the plan (first: {changed[0]}): start a new run")


def statuses(graph: G.Graph, store: NodeStore, plan: Mapping[str, Any]) -> Dict[str, Tuple[str, Dict]]:
    """The status of every planned node (raises ``StateError`` on stale or corrupted state)."""
    return {name: store.status(name, plan["contracts"][name]) for name in graph.order()}


def run_graph(graph: G.Graph, *, root: Path, run_id: str, limits: Optional[Limits] = None,
              poll: float = 0.2, names: Optional[Sequence[str]] = None,
              stop_after: Optional[int] = None) -> Dict[str, Any]:
    """
    Execute (or resume) a planned run. ``names`` restricts the session to those nodes and their
    ancestors; ``stop_after`` ends the session after that many node completions (tests: an
    interruption). Returns the session summary, also written as ``session_<k>``.
    """
    store = NodeStore(root, run_id)
    plan = store.reopen()
    limits = limits or Limits(**{k: v for k, v in plan["limits"].items() if k in Limits.__dataclass_fields__})
    if graph.design != plan["design"] or list(graph.nodes) != plan["nodes"] or list(graph.requests) != plan["requests"]:
        raise StateError("the graph differs from the planned graph")
    authenticate_dependencies(graph, plan)
    work = graph.subgraph(names) if names else graph
    order = work.order()
    status = statuses(work, store, plan)
    done = {n for n, (s, _) in status.items() if s == "completed"}
    hits = sorted(done)
    failed = {n: d for n, (s, d) in status.items() if s == "failed" and d.get("cause") not in RETRIABLE}
    retried = sorted(n for n, (s, d) in status.items()
                     if s == "interrupted" or (s == "failed" and d.get("cause") in RETRIABLE))
    blocked = set()
    for n in failed:
        blocked |= set(work.descendants(n))
    pending = [n for n in order if n not in done and n not in failed and n not in blocked]
    running: Dict[str, Tuple[Any, float]] = {}
    started = perf_counter()
    completions, exits = 0, {}
    solver_cap = limits.solver_workers if limits.solver_workers is not None else max(limits.workers, 1)
    env_saved = {k: os.environ.get(k) for k in WORKER_ENV}
    os.environ.update(WORKER_ENV)                            # inherited by spawned workers
    try:
        while pending or running:
            if stop_after is not None and completions >= stop_after and not running:
                break
            ready = [n for n in pending if all(p in done for p in work.parents(n))]
            out_of_time = (limits.allocation_seconds is not None
                           and perf_counter() - started >= limits.allocation_seconds)
            launched = False
            for n in ready:
                if out_of_time or (stop_after is not None and completions + len(running) >= stop_after):
                    break
                verdict = admit(_lane(work, n), [_lane(work, r) for r in running],
                                [_lane(work, r) for r in ready if r != n], workers=limits.workers,
                                solver_workers=solver_cap)
                if verdict == "stop":
                    break
                if verdict == "skip":
                    continue
                pending.remove(n)
                if limits.workers == 0:
                    with worker_environment():
                        code = execute_node(str(root), run_id, n, "inline")
                    exits[n] = code
                    completions += _settle(store, plan, n, code, done, failed, blocked, pending, work)
                    launched = True
                    break
                from multiprocessing import get_context
                proc = get_context("spawn").Process(target=worker, args=(str(root), run_id, n, f"w{len(running)}"),
                                                    name=slug(n))
                proc.start()
                running[n] = (proc, perf_counter())
                launched = True
            if limits.workers == 0:
                if not launched and not ready:
                    break
                continue
            if not running and not launched:
                break
            time.sleep(poll)
            for n, (proc, t0) in list(running.items()):
                deadline = limits.deadline_seconds.get(_kind(work, n))
                if proc.is_alive() and deadline is not None and perf_counter() - t0 > deadline:
                    terminate(proc)
                    _fail_latest(store, n, "deadline", f"exceeded {deadline} s")
                if not proc.is_alive():
                    proc.join()
                    running.pop(n)
                    exits[n] = proc.exitcode
                    completions += _settle(store, plan, n, proc.exitcode, done, failed, blocked, pending, work)
    except BaseException:
        # A session that stops abnormally stops its workers: an orphan must never finish beside a resumed attempt.
        for n, (proc, _) in running.items():
            if proc.is_alive():
                terminate(proc)
                _fail_latest(store, n, "interrupted", "the session stopped while this node ran")
        raise
    finally:
        for k, v in env_saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    receipts = {n: store.verify(n, plan["contracts"][n])["content_sha256"] for n in sorted(done)}
    summary = {"design": plan["design"], "session_seconds": round(perf_counter() - started, 3),
               "limits": limits.record(), "cache_hits": hits, "retried": retried, "receipts": receipts,
               "completed": sorted(done - set(hits)), "failed": {n: failed[n].get("cause") for n in sorted(failed)},
               "blocked": sorted(blocked), "not_run": sorted(set(pending)), "exit_codes": exits,
               "complete": not pending and not failed and not blocked}
    _write_session(store, summary)
    return summary


def _fail_latest(store: NodeStore, name: str, cause: str, error: str) -> None:
    attempts = store._attempts(name)
    if attempts:
        store.fail(name, attempts[-1], cause=cause, error=error)


def _settle(store, plan, n, code, done, failed, blocked, pending, work) -> int:
    """Classify a finished node: completed (verified receipt) or failed (blocks its descendants)."""
    status, detail = store.status(n, plan["contracts"][n])
    if status == "completed":
        done.add(n)
        return 1
    if status != "failed":
        _fail_latest(store, n, "crash", f"worker exited with code {code} without a receipt")
        detail = {"cause": "crash"}
    failed[n] = detail
    for d in work.descendants(n):
        blocked.add(d)
        if d in pending:
            pending.remove(d)
    return 0


def _write_session(store: NodeStore, summary: Mapping[str, Any]) -> None:
    from feature_research import research_records as records
    k = 1 + len(list(store.folder.glob("session_*.json")))
    records.write_run_record(store._run, f"session_{k}", jsonable(dict(summary)))
