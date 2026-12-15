"""
corrected_cascade.graph
=======================
PR 47 Commit 3, Step 3A: the partition graph of both corrected cascades.
Fit-free: structure, identities, the fit ledger and the Stage 4 dependency
plan. Nothing here reads an evaluation outcome.

Blocks
    The five existing outer assignments ``make_folds(y, 5, 42)`` over the
    32,950 training rows in source order (fingerprint ``8aea082fcaf371b7``).

Designs (registered in ``research_logs/pr47/step3a_execution_v1.json``)
    ``excluded_block``
        For outer fold k, Stage 4 is fitted on the four other blocks; block j's
        upstream stream comes from the bundle fitted on the three blocks
        outside {k, j} (``pair_i_j``, one bundle per unordered pair, scoring
        both omitted blocks); block k is scored by ``outer_k`` (the four other
        blocks). Final Stage 4 is fitted on the five ``outer_k`` streams; the
        deployment producers are the ``full`` bundle. 16 bundles per arm.
    ``economical`` (the roadmap's disjoint upstream-fit / stack-fit split)
        For outer fold k the four fitting blocks are split once, by position:
        stack-fit S_k = {k+1, k+2} and upstream-fit U_k = {k+3, k+4} (mod 5).
        ``upstream_k`` (fitted on U_k) scores both blocks of S_k for fold k's
        Stage 4. Outer scoring (``outer_k``), the final Stage 4 rule and the
        deployment producers are those of ``excluded_block``. 11 bundles per arm.

Bundles and nodes
    One bundle per context. Each bundle holds the Step 2B procedures as nodes
    (``KINDS``): the pool and the shared Stage 3 block (both arms), and per arm
    the Stage 1 learner, the router cross-fit (fitting-local abstentions), the
    router full fit, the Stage 3 lock and the Stage 3 producer. Scoring
    requests (``Request``) are separate: a producer is identified by what it
    was fitted on, a request by the producer and the rows it scores, so a pair
    bundle serves both directions without refitting.

Identities
    ``node_contract`` / ``request_contract`` hold the complete execution
    contract. A producer's contract holds its context's ordered rows, labels,
    canonical contact days and raw inputs (``inputs_sha256``: every column of
    every fitting and history-only row) -- never a row it scores. A request
    holds the target rows, their canonical days and raw inputs -- never their
    labels.

Stage 4 (``STAGE4_*``, ``stage4_preliminary``)
    The dependency plan and a preliminary conservative fit expansion that
    sizes the Stage 4 reserve from historical Windows timings; Step 4A
    registers the exact tree. Nothing here fits Stage 4.
"""

from __future__ import annotations

import hashlib
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

BLOCKS = 5
OUTER_SEED = 42
FOLD_FINGERPRINT = "8aea082fcaf371b7"
DESIGNS = ("excluded_block", "economical")
ARMS = ("glass", "opaque")
NODE_FORMAT, REQUEST_FORMAT = "pr47.step3a.node/1", "pr47.step3a.request/1"

#: Node kinds of one bundle. ``arm`` None: shared by both arms (one node, debited once).
#: ``lane``: ``parallel`` (default), ``solver`` (time-limited CBC selections) or
#: ``exclusive`` (a registered decision reads its own fitting times: nothing else runs).
KINDS: Dict[str, Dict[str, Any]] = {
    "pool": dict(arm=None, entry="shared.features.fitting.FittingPool", parents=(), lane="parallel",
                 outputs={"pool": "FittingPool: eligible fitting rows E, history-only rows H, the pool reference"}),
    "stage3_block": dict(arm=None, entry="corrected_cascade.stage3.make_block", parents=("pool",), lane="parallel",
                         outputs={"block": "Stage3Block of E: 13 ordered stage3-features 2.0.0 columns, R5 plan "
                                           "(3 tuning x 3 inner folds, seed 42), fitting-local balanced weights"}),
    "lr": dict(arm="glass", entry="corrected_cascade.stage1.fit_lr", parents=("pool",), lane="parallel",
               outputs={"stage": "CalibratedLRStage: feature state, model, sigmoid map, F2 cut",
                        "oof": "E rows: nested-OOF calibrated probability and flag (probability >= cut)"}),
    "glass_crossfit": dict(arm="glass", entry="corrected_cascade.stage2.crossfit_glass", parents=("pool",),
                           lane="solver",
                           outputs={"oof": "E rows: out-of-fit GLASS route (pred, confidence, decision); "
                                           "deferred = decision 'uncertain'",
                                    "evidence": "per-fold fit evidence, PR 38 M3 record, fit status"}),
    "glass_router": dict(arm="glass", entry="corrected_cascade.stage2.fit_glass", parents=("pool",), lane="solver",
                         outputs={"router": "RouterFit: GLASS router, served Stage2AsOfEngineer, evidence, status"}),
    "ebm_lock": dict(arm="glass", entry="corrected_cascade.stage3.ebm_interaction_lock",
                     parents=("stage3_block", "lr", "glass_crossfit"), lane="parallel",
                     outputs={"lock": "R6 compact interaction lock: decision, pool OOF streams, stream identities"}),
    "ebm_producer": dict(arm="glass", entry="corrected_cascade.stage3.fit_producer",
                         parents=("stage3_block", "ebm_lock"), lane="parallel",
                         outputs={"producer": "Stage3Producer: EBM, pool gate map, raw F2 cut"}),
    "mlp": dict(arm="opaque", entry="corrected_cascade.stage1.fit_mlp", parents=("pool",), lane="parallel",
                outputs={"stage": "CalibratedStage1MLP: feature state, model, sigmoid map, F2 cut",
                         "oof": "E rows: nested-OOF calibrated probability and flag (probability >= cut)"}),
    "rf_crossfit": dict(arm="opaque", entry="corrected_cascade.stage2.crossfit_rf", parents=("pool",),
                        lane="parallel",
                        outputs={"oof": "E rows: out-of-fit RF route (pred, confidence, decision); "
                                        "deferred = decision 'uncertain'",
                                 "evidence": "per-fold fit evidence and fit status"}),
    "rf_router": dict(arm="opaque", entry="corrected_cascade.stage2.fit_rf", parents=("pool",), lane="parallel",
                      outputs={"router": "RouterFit: RF router, served Stage2AsOfEngineer, evidence, status"}),
    "xgb_lock": dict(arm="opaque", entry="corrected_cascade.stage3.xgb_training_lock",
                     parents=("stage3_block", "mlp", "rf_crossfit"), lane="exclusive",
                     outputs={"lock": "PR 44 weighting lock: decision, pool OOF streams, matched fitting seconds"}),
    "xgb_producer": dict(arm="opaque", entry="corrected_cascade.stage3.fit_producer",
                         parents=("stage3_block", "xgb_lock"), lane="parallel",
                         outputs={"producer": "Stage3Producer: XGBoost, pool gate map, raw F2 cut"}),
}
#: The producers a scoring request of each arm reads (Stage 1, Stage 2, Stage 3).
REQUEST_PRODUCERS = {"glass": ("lr", "glass_router", "ebm_producer"),
                     "opaque": ("mlp", "rf_router", "xgb_producer")}
REQUEST_OUTPUTS = {
    "stage1": "calibrated probability and flag (probability >= the stage's cut)",
    "stage2": "route: pred, confidence, decision (pass1 / pass2 / uncertain)",
    "stage3": "raw score, calibrated probability, flag (raw >= cut), margin (raw - cut)",
    "rows": "target row ids in source order; ineligible rows refused and counted, never scored",
}
#: Production code whose change invalidates every node (tests and notebooks excluded).
CODE_ROOTS = ("shared", "data", "glass_pipeline", "blackbox_pipeline", "feature_research", "stage2_crossfit",
              "stage2_binning", "corrected_cascade")
#: Execution environment of every worker (set before a worker starts; checked inside it).
THREAD_CAPS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
               "VECLIB_MAXIMUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "LOKY_MAX_CPU_COUNT": "1"}
PACKAGES = ("numpy", "pandas", "scikit-learn", "scipy", "interpret", "xgboost", "pulp", "joblib")


class GraphError(ValueError):
    pass


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise GraphError(message)


# ---------------------------------------------------------------------------------------------------
# blocks and contexts
# ---------------------------------------------------------------------------------------------------
def outer_blocks(y) -> np.ndarray:
    """The block (outer fold) of every row: ``make_folds(y, 5, 42)``."""
    from glass_pipeline.glass_router.pipeline.crossfit import make_folds
    fold = np.full(len(y), -1, dtype=np.int64)
    for k, (_, va) in enumerate(make_folds(y, BLOCKS, OUTER_SEED)):
        fold[va] = k
    _require(bool((fold >= 0).all()), "every row needs an outer block")
    return fold


def fold_fingerprint(fold: np.ndarray) -> str:
    from glass_pipeline.glass_router.pipeline.crossfit import fold_fingerprint as fp
    return fp(np.asarray(fold, dtype=np.int64))


def stack_split(k: int) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """The economical design's (stack-fit S_k, upstream-fit U_k) blocks of outer fold k."""
    return (tuple(sorted(((k + 1) % BLOCKS, (k + 2) % BLOCKS))),
            tuple(sorted(((k + 3) % BLOCKS, (k + 4) % BLOCKS))))


@dataclass(frozen=True)
class Context:
    """A permitted fitting context: the rows of every block not in ``excluded``."""

    name: str
    role: str                         # full | outer | pair | upstream
    excluded: Tuple[int, ...]

    @property
    def blocks(self) -> Tuple[int, ...]:
        return tuple(b for b in range(BLOCKS) if b not in self.excluded)

    def mask(self, fold: np.ndarray) -> np.ndarray:
        return ~np.isin(np.asarray(fold), list(self.excluded))


def contexts(design: str) -> Dict[str, Context]:
    """The bundles' contexts of a design, in a fixed order (full, outer, then pair or upstream)."""
    _require(design in DESIGNS, f"unknown design {design!r}")
    out = {"full": Context("full", "full", ())}
    out.update({f"outer_{k}": Context(f"outer_{k}", "outer", (k,)) for k in range(BLOCKS)})
    if design == "excluded_block":
        out.update({f"pair_{i}_{j}": Context(f"pair_{i}_{j}", "pair", (i, j))
                    for i in range(BLOCKS) for j in range(i + 1, BLOCKS)})
    else:
        for k in range(BLOCKS):
            stack, _ = stack_split(k)
            out[f"upstream_{k}"] = Context(f"upstream_{k}", "upstream", tuple(sorted((k, *stack))))
    return out


def contexts_for(name: str) -> Context:
    """The context of a bundle name in either design."""
    for design in DESIGNS:
        ctx = contexts(design).get(name)
        if ctx is not None:
            return ctx
    raise GraphError(f"unknown context {name!r}")


# ---------------------------------------------------------------------------------------------------
# nodes, requests, graph
# ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Node:
    name: str                          # "<context>.<kind>"
    context: str
    kind: str

    @property
    def arm(self) -> Optional[str]:
        return KINDS[self.kind]["arm"]

    @property
    def lane(self) -> str:
        return KINDS[self.kind]["lane"]

    @property
    def parents(self) -> Tuple[str, ...]:
        return tuple(f"{self.context}.{p}" for p in KINDS[self.kind]["parents"])


@dataclass(frozen=True)
class Request:
    name: str                          # "<context>.<arm>.score_b<target>"
    context: str
    arm: str
    target: int                        # the block it scores
    purpose: str                       # stage4_fit | outer

    @property
    def parents(self) -> Tuple[str, ...]:
        """The bundle's pool (eligibility of the target rows) and the arm's three producers."""
        return tuple(f"{self.context}.{k}" for k in ("pool", *REQUEST_PRODUCERS[self.arm]))


@dataclass
class Graph:
    design: str
    contexts: Dict[str, Context]
    nodes: Dict[str, Node]
    requests: Dict[str, Request]
    stage4: Dict[str, Any] = field(default_factory=dict)

    def order(self) -> List[str]:
        """Producer nodes then requests, parents first (deterministic)."""
        return [*self.nodes, *self.requests]

    def parents(self, name: str) -> Tuple[str, ...]:
        return (self.nodes.get(name) or self.requests[name]).parents

    def descendants(self, name: str) -> List[str]:
        out, frontier = [], {name}
        for n in self.order():
            if set(self.parents(n)) & frontier:
                out.append(n)
                frontier.add(n)
        return out

    def subgraph(self, names: Iterable[str]) -> "Graph":
        """The named nodes and requests with every ancestor (a valid, closed subgraph)."""
        keep: set = set()
        stack = list(names)
        while stack:
            n = stack.pop()
            if n not in keep:
                keep.add(n)
                stack.extend(self.parents(n))
        return Graph(self.design, {c: v for c, v in self.contexts.items()
                                   if any(n.startswith(c + ".") for n in keep)},
                     {n: v for n, v in self.nodes.items() if n in keep},
                     {n: v for n, v in self.requests.items() if n in keep}, dict(self.stage4))


def _request(context: str, arm: str, target: int, purpose: str) -> Request:
    return Request(f"{context}.{arm}.score_b{target}", context, arm, target, purpose)


def build(design: str = "excluded_block") -> Graph:
    """The full graph of a design: every bundle's nodes, the scoring requests and the Stage 4 plan."""
    ctxs = contexts(design)
    nodes = {}
    for c in ctxs:
        for kind in KINDS:
            n = Node(f"{c}.{kind}", c, kind)
            nodes[n.name] = n
    reqs: Dict[str, Request] = {}
    fits: Dict[int, Dict[str, List[str]]] = {k: {a: [] for a in ARMS} for k in range(BLOCKS)}
    outer: Dict[int, Dict[str, str]] = {k: {} for k in range(BLOCKS)}
    for arm in ARMS:
        for k in range(BLOCKS):
            r = _request(f"outer_{k}", arm, k, "outer")
            reqs[r.name] = r
            outer[k][arm] = r.name
            if design == "excluded_block":
                for j in range(BLOCKS):
                    if j != k:
                        r = _request(f"pair_{min(k, j)}_{max(k, j)}", arm, j, "stage4_fit")
                        reqs[r.name] = r
                        fits[k][arm].append(r.name)
            else:
                stack, _ = stack_split(k)
                for j in stack:
                    r = _request(f"upstream_{k}", arm, j, "stage4_fit")
                    reqs[r.name] = r
                    fits[k][arm].append(r.name)
    stage4 = {"folds": {k: {"fit": fits[k], "outer": outer[k],
                            "fitting_blocks": [b for b in range(BLOCKS) if b != k] if design == "excluded_block"
                            else list(stack_split(k)[0])} for k in range(BLOCKS)},
              "final": {"fit": {a: [outer[k][a] for k in range(BLOCKS)] for a in ARMS},
                        "deployment": {a: [f"full.{p}" for p in REQUEST_PRODUCERS[a]] for a in ARMS}}}
    g = Graph(design, ctxs, nodes, dict(sorted(reqs.items(), key=lambda kv: (kv[1].arm, kv[0]))), stage4)
    return g


# ---------------------------------------------------------------------------------------------------
# structural verification (isolation, uniqueness, directions)
# ---------------------------------------------------------------------------------------------------
def _check(name: str, passed: bool, detail: Any = None) -> Dict[str, Any]:
    return {"check": name, "passed": bool(passed), "detail": detail}


def ancestors(graph: Graph, name: str) -> List[str]:
    out, stack, seen = [], list(graph.parents(name)), set()
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            out.append(n)
            stack.extend(graph.parents(n))
    return out


def label_blocks(graph: Graph, name: str) -> set:
    """Blocks whose labels can reach ``name``: the contexts of the node and of every ancestor."""
    names = [name, *ancestors(graph, name)]
    ctx = {(graph.nodes.get(n) or graph.requests[n]).context for n in names}
    return set().union(*(set(graph.contexts[c].blocks) for c in ctx))


def verify(graph: Graph) -> List[Dict[str, Any]]:
    """Structural checks of a graph: counts, acyclicity, directions and outer-label isolation."""
    out = []
    roles = [c.role for c in graph.contexts.values()]
    want = ({"full": 1, "outer": 5, "pair": 10} if graph.design == "excluded_block"
            else {"full": 1, "outer": 5, "upstream": 5})
    out.append(_check("bundle contexts per design", {r: roles.count(r) for r in set(roles)} == want,
                      {r: roles.count(r) for r in sorted(set(roles))}))
    excl = [frozenset(c.excluded) for c in graph.contexts.values()]
    out.append(_check("one bundle per excluded block set", len(set(excl)) == len(excl)))
    three = [c for c in graph.contexts.values() if len(c.blocks) == 3]
    out.append(_check("at most ten three-block producer bundles",
                      len(three) <= 10 and len({frozenset(c.excluded) for c in three}) == len(three), len(three)))
    seen, cyclic = set(), False
    for n in graph.order():
        cyclic |= any(p not in seen for p in graph.parents(n))
        seen.add(n)
    out.append(_check("parents precede children (acyclic, closed)", not cyclic))
    out.append(_check("node parents lie in the node's own bundle",
                      all(p.startswith(v.context + ".") for v in graph.nodes.values() for p in v.parents)))
    leak = [r.name for r in graph.requests.values() if r.target in graph.contexts[r.context].blocks]
    out.append(_check("no request scores a block its producers were fitted on", not leak, leak))
    used = [r for f in graph.stage4["folds"].values() for a in ARMS for r in f["fit"][a]]
    out.append(_check("every fitting-stream request serves exactly one fold and direction",
                      len(used) == len(set(used)) == sum(r.purpose == "stage4_fit" for r in graph.requests.values())))
    iso, direct = [], []
    for k, f in graph.stage4["folds"].items():
        for a in ARMS:
            for r in f["fit"][a]:
                if k in label_blocks(graph, r):
                    iso.append((k, r))
                if graph.requests[r].target in label_blocks(graph, r):
                    direct.append(r)
            o = graph.requests[f["outer"][a]]
            if o.target != k or k in label_blocks(graph, o.name):
                iso.append((k, o.name))
        blocks = sorted(graph.requests[r].target for r in f["fit"]["glass"])
        if blocks != sorted(f["fitting_blocks"]) or k in blocks:
            iso.append((k, "fitting blocks"))
    out.append(_check("outer block k reaches no fitting dependency of fold k (all layers)", not iso, iso))
    out.append(_check("a fitting block's own labels never reach its upstream stream", not direct, direct))
    fin = graph.stage4["final"]["fit"]
    out.append(_check("final Stage 4 reads the five outer streams, one per block",
                      all(sorted(graph.requests[r].target for r in fin[a]) == list(range(BLOCKS)) for a in ARMS)))
    if graph.design == "excluded_block":
        served = {c.name: {a: sorted(r.target for r in graph.requests.values() if r.context == c.name and r.arm == a)
                           for a in ARMS} for c in graph.contexts.values() if c.role == "pair"}
        out.append(_check("each pair bundle scores exactly its two omitted blocks, for both arms",
                          all(v[a] == sorted(graph.contexts[c].excluded) for c, v in served.items() for a in ARMS),
                          served))
    else:
        disjoint = all(set(stack_split(k)[0]).isdisjoint(stack_split(k)[1]) and
                       set(stack_split(k)[0]) | set(stack_split(k)[1]) == set(range(BLOCKS)) - {k}
                       for k in range(BLOCKS))
        out.append(_check("stack-fit and upstream-fit blocks are disjoint and cover the outer pool", disjoint))
    return out


# ---------------------------------------------------------------------------------------------------
# fit ledger: actual trainer calls per node (Step 2B accounting, parameterised by the settings)
# ---------------------------------------------------------------------------------------------------
#: Categories counted separately (registration ``ledger.categories``).
#: ``feature_states``: as-of contexts whose states a fit computes (the dominant feature cost);
#: ``scoring_states``: the producers' persisted references recomputing states for the rows a request scores.
CATEGORIES = ("feature_states", "scoring_states", "scalers", "lr_fits", "mlp_fits", "mlp_stopping_evaluations",
              "glass_fits", "candidate_generations", "rule_selections", "cbc_phases", "ranker_forests", "rf_forests",
              "ebm_fits", "xgb_fits", "calibration_maps", "cuts")


@dataclass(frozen=True)
class Shape:
    """The settings that fix the call counts (registered values by default)."""

    cv_folds: int = 10               # Stage 1 nested OOF (K)
    pass1_oof_folds: int = 5         # GLASS inner Pass 1 folds
    crossfit_folds: int = 5          # router cross-fit plan within a pool
    rf_oof_folds: int = 5            # RF Pass 1 OOF folds
    rf_eligibility_folds: int = 5    # RF nested t1 folds
    tune_folds: int = 3              # Stage 3 tuning folds
    inner_folds: int = 3             # Stage 3 inner folds per tuning fold
    ebm_designs: int = 3             # fixed-two reference + zero + campaign
    xgb_modes: int = 2               # balanced + unweighted


def _glass_fit(s: Shape) -> Dict[str, int]:
    sel = 1 + s.pass1_oof_folds + 1
    return {"glass_fits": 1, "candidate_generations": sel, "rule_selections": sel, "cbc_phases": 2 * sel,
            "ranker_forests": 1 + s.pass1_oof_folds, "feature_states": 1 + s.pass1_oof_folds}


def _rf_fit(s: Shape) -> Dict[str, int]:
    return {"rf_forests": s.rf_oof_folds + s.rf_eligibility_folds * s.rf_oof_folds + s.rf_oof_folds + 2,
            "feature_states": 1 + s.rf_oof_folds}


def _times(d: Mapping[str, int], n: int) -> Dict[str, int]:
    return {k: v * n for k, v in d.items()}


def expand(kind: str, s: Shape = Shape()) -> Dict[str, Dict[str, int]]:
    """``{"fixed": counts, "conditional_max": counts}`` of one node of ``kind``."""
    K = s.cv_folds
    fits_per_lock = s.tune_folds * (s.inner_folds + 1)
    fixed: Dict[str, int]
    cond: Dict[str, int] = {}
    if kind == "pool":
        fixed = {"feature_states": 1}
    elif kind == "stage3_block":
        fixed = {"feature_states": 1 + s.tune_folds + s.tune_folds * s.inner_folds}
    elif kind == "lr":
        # 3 + K + K^2 references are built (features, rebuild check, served state, folds); the served
        # state computes its states only when it scores, so a fit computes 2 + K + K^2 contexts.
        fixed = {"lr_fits": 1 + K + K * K, "feature_states": 2 + K + K * K, "scalers": 1 + K + K * K,
                 "calibration_maps": K + 1, "cuts": 1}
        cond = {"lr_fits": 2}                                     # SAGA guard: corrected + double cap
    elif kind == "mlp":
        fixed = {"mlp_fits": 1 + K + K * K, "mlp_stopping_evaluations": 1 + K + K * K,
                 "feature_states": 2 + K + K * K, "scalers": 1 + K + K * K, "calibration_maps": K + 1, "cuts": 1}
    elif kind == "glass_router":
        fixed, cond = _glass_fit(s), _glass_fit(s)                # PR 38 M3: one identical repeat if unproven
    elif kind == "glass_crossfit":
        fixed, cond = _times(_glass_fit(s), s.crossfit_folds), _times(_glass_fit(s), s.crossfit_folds)
    elif kind == "rf_router":
        fixed = _rf_fit(s)
    elif kind == "rf_crossfit":
        fixed = _times(_rf_fit(s), s.crossfit_folds)
    elif kind == "ebm_lock":
        fixed = {"ebm_fits": s.ebm_designs * fits_per_lock, "cuts": s.ebm_designs * s.tune_folds}
        cond = {"calibration_maps": s.ebm_designs * s.tune_folds}
    elif kind == "xgb_lock":
        fixed = {"xgb_fits": s.xgb_modes * fits_per_lock, "cuts": s.xgb_modes * s.tune_folds}
        cond = {"calibration_maps": s.xgb_modes * s.tune_folds}
    elif kind == "ebm_producer":
        fixed, cond = {"ebm_fits": 1, "cuts": 1}, {"calibration_maps": 1}
    elif kind == "xgb_producer":
        fixed, cond = {"xgb_fits": 1, "cuts": 1}, {"calibration_maps": 1}
    elif kind == "request":
        fixed = {"scoring_states": 3}
    else:
        raise GraphError(f"unknown kind {kind!r}")
    return {"fixed": {c: int(fixed.get(c, 0)) for c in CATEGORIES},
            "conditional_max": {c: int(cond.get(c, 0)) for c in CATEGORIES}}


def _add(a: Dict[str, int], b: Mapping[str, int]) -> Dict[str, int]:
    return {c: a.get(c, 0) + b.get(c, 0) for c in CATEGORIES}


def ledger(graph: Graph, s: Shape = Shape()) -> Dict[str, Any]:
    """Per-node, per-bundle, per-arm and total trainer calls (fixed and conditional maxima)."""
    zero = {c: 0 for c in CATEGORIES}
    per_node, bundles = {}, {}
    total = {"fixed": dict(zero), "conditional_max": dict(zero)}
    arms = {a: {"fixed": dict(zero), "conditional_max": dict(zero)} for a in (*ARMS, "shared")}
    for name in graph.order():
        v = graph.nodes.get(name) or graph.requests[name]
        e = expand(v.kind if isinstance(v, Node) else "request", s)
        per_node[name] = e
        b = bundles.setdefault(v.context, {"fixed": dict(zero), "conditional_max": dict(zero)})
        arm = (v.arm or "shared") if isinstance(v, Node) else v.arm
        for part in ("fixed", "conditional_max"):
            b[part] = _add(b[part], e[part])
            total[part] = _add(total[part], e[part])
            arms[arm][part] = _add(arms[arm][part], e[part])
    return {"design": graph.design, "shape": s.__dict__, "nodes": len(graph.nodes), "requests": len(graph.requests),
            "bundles": len(graph.contexts), "per_node": per_node, "per_bundle": bundles, "per_arm": arms,
            "total": total,
            "cbc_theoretical_ceiling_hours": {"fixed": total["fixed"]["cbc_phases"] * 300 / 3600,
                                              "with_m3": (total["fixed"]["cbc_phases"]
                                                          + total["conditional_max"]["cbc_phases"]) * 300 / 3600}}


def measured(kind: str, meter: Mapping[str, Any]) -> Dict[str, int]:
    """A node's metered calls (``execution.Meter.summary``) in the ledger's categories."""
    calls = dict(meter.get("calls", {}))
    details = meter.get("details", {})
    out = {c: int(calls.get(c, 0)) for c in CATEGORIES}
    if kind == "request":
        out["scoring_states"], out["feature_states"] = int(calls.get("feature_states", 0)), 0
    out["mlp_stopping_evaluations"] = int(calls.get("mlp_fits", 0))
    forests = int(calls.get("forests", 0))
    out["ranker_forests"] = forests if kind in ("glass_crossfit", "glass_router") else 0
    out["rf_forests"] = forests if kind in ("rf_crossfit", "rf_router") else 0
    if "rule_selections" not in calls and details.get("glass_selections"):
        out["rule_selections"] = int(sum(details["glass_selections"]))      # from the fits' selection reports
    return out


def reconcile(kind: str, meter: Mapping[str, Any], s: Shape = Shape(), *,
              scripted_search: bool = False) -> Dict[str, Tuple[int, int, int]]:
    """
    Categories whose measured count lies outside ``[fixed, fixed + conditional_max]``:
    ``{category: (fixed, maximum, measured)}``. ``scripted_search`` (fixtures): the GLASS rule
    search is scripted, so candidate generation and CBC phases are not observed.
    """
    e = expand(kind, s)
    got = measured(kind, meter)
    out = {}
    for c in CATEGORIES:
        if scripted_search and c in ("candidate_generations", "cbc_phases"):
            continue
        lo, hi = e["fixed"][c], e["fixed"][c] + e["conditional_max"][c]
        if not lo <= got[c] <= hi:
            out[c] = (lo, hi, got[c])
    return out


# ---------------------------------------------------------------------------------------------------
# identities (complete execution contracts; no evaluation label enters a producer or a request)
# ---------------------------------------------------------------------------------------------------
def digest(contract: Mapping[str, Any]) -> str:
    """Canonical SHA-256 of a contract (``research_records.content_digest``)."""
    from feature_research.research_records import content_digest
    return content_digest({"contract": dict(contract)})


def code_sha256(root: Optional[Path] = None, roots: Sequence[str] = CODE_ROOTS) -> str:
    """One LF-normalised SHA-256 over the production code (the ``code_identity`` scheme, tests excluded)."""
    from upstream_regeneration.records import BANK_ROOT, file_sha256_lf
    root = Path(root or BANK_ROOT)
    files = sorted({p for top in roots for p in (root / top).rglob("*.py") if "__pycache__" not in p.parts})
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(bytes.fromhex(file_sha256_lf(p)))
    return h.hexdigest()


def cbc_sha256() -> Optional[str]:
    from glass_pipeline.glass_router.ilp_rule_selector import ilp_builder
    path = Path(getattr(ilp_builder, "_BUNDLED_CBC", "") or "")
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def environment() -> Dict[str, Any]:
    """The execution environment a node identity requires (no machine-specific paths)."""
    from upstream_regeneration.records import environment as env
    e = env()
    return {"python": e["python"], "os": e["os"], "machine": platform.machine(),
            "packages": {p: e["packages"].get(p) for p in PACKAGES}, "threads": dict(THREAD_CAPS),
            "cbc_sha256": cbc_sha256()}


#: Seed of ``inputs_sha256`` (a new scheme gets a new seed).
INPUTS_SCHEME = "pr47-step3a raw inputs v1"


def inputs_sha256(frame) -> str:
    """
    SHA-256 of raw input rows: their ids in the given order and every column (name, dtype and values in
    row order), through the as-of construction's named-array digest (``shared.features.asof._digest_named``).
    A changed predictor value, column, dtype, row or order changes it.
    """
    from shared.features.asof import _digest_named
    return _digest_named(INPUTS_SCHEME, [("row_ids", np.asarray(frame.index, dtype=np.int64))]
                         + [(f"{c}|{frame[c].dtype}", frame[c].to_numpy()) for c in frame.columns])


def context_identity(ctx: Context, X, y, fold: np.ndarray) -> Dict[str, Any]:
    """
    The context's ordered rows, their labels, canonical days and raw inputs (every column of every fitting
    and history-only row the pool is built from), and the block assignment. Nothing of an excluded block.
    """
    from shared.features.asof import timeline_identity
    from shared.features.fitting import labels_sha256, rows_sha256
    m = ctx.mask(fold)
    ids = X.index[m]
    return {"name": ctx.name, "role": ctx.role, "excluded_blocks": list(ctx.excluded),
            "blocks_fingerprint": fold_fingerprint(fold), "rows": int(m.sum()), "positives": int(np.asarray(y)[m].sum()),
            "rows_sha256": rows_sha256(ids), "labels_sha256": labels_sha256(ids, np.asarray(y)[m]),
            "timeline_sha256": timeline_identity(X.loc[ids, ["contact_day"]])["sha256"],
            "inputs_sha256": inputs_sha256(X.loc[m])}


def target_identity(X, fold: np.ndarray, block: int) -> Dict[str, Any]:
    """The rows a request scores, in source order, their canonical days and raw inputs. No label."""
    from shared.features.asof import timeline_identity
    from shared.features.fitting import rows_sha256
    m = np.asarray(fold) == block
    ids = X.index[m]
    return {"block": int(block), "rows": int(len(ids)), "rows_sha256": rows_sha256(ids),
            "timeline_sha256": timeline_identity(X.loc[ids, ["contact_day"]])["sha256"],
            "inputs_sha256": inputs_sha256(X.loc[m])}


def node_contract(node: Node, ctx_identity: Mapping[str, Any], settings: Mapping[str, Any],
                  parents: Mapping[str, str], *, code: str, env: Mapping[str, Any]) -> Dict[str, Any]:
    """A producer's complete execution contract (fitting side only)."""
    from shared.features.asof import construction_digest
    from shared.features.schemas import schema_record
    from feature_research.research_records import content_digest
    _require(set(parents) == set(node.parents), f"{node.name}: parents {sorted(parents)} != {sorted(node.parents)}")
    schemas = schema_record()
    return {"format": NODE_FORMAT, "kind": node.kind, "arm": node.arm, "entry": KINDS[node.kind]["entry"],
            "lane": node.lane, "context": dict(ctx_identity),
            "features": {"construction_sha256": construction_digest(),
                         "schemas": {k: schemas[k].get("fingerprint") or schemas[k].get("ordered_bins_sha256")
                                     for k in ("stage1", "stage2_sources", "stage2_router_bins", "stage3")}},
            "settings": {"provider": settings["provider"], "sha256": content_digest({"settings": settings[node.kind]})},
            "parents": {p: parents[p] for p in node.parents}, "code_sha256": code,
            "environment": {k: v for k, v in env.items() if k != "cbc_sha256" or node.lane == "solver"},
            "outputs": KINDS[node.kind]["outputs"]}


def request_contract(req: Request, target: Mapping[str, Any], producers: Mapping[str, str], *,
                     code: str, env: Mapping[str, Any]) -> Dict[str, Any]:
    """A scoring request: the producers' identities and the target rows (never their labels)."""
    _require(set(producers) == set(req.parents), f"{req.name}: producers differ")
    _require(target.get("block") == req.target and "labels_sha256" not in target, f"{req.name}: invalid target")
    return {"format": REQUEST_FORMAT, "arm": req.arm, "purpose": req.purpose, "target": dict(target),
            "producers": {p: producers[p] for p in req.parents}, "code_sha256": code,
            "environment": {k: v for k, v in env.items() if k != "cbc_sha256"}, "outputs": REQUEST_OUTPUTS}


def contracts(graph: Graph, X, y, fold: np.ndarray, settings: Mapping[str, Any], *,
              code: Optional[str] = None, env: Optional[Mapping[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
    """Every node's and request's contract, parents first (Merkle: a parent's digest enters its children)."""
    code = code or code_sha256()
    env = env or environment()
    ctx_ids = {c: context_identity(v, X, y, fold) for c, v in graph.contexts.items()}
    out: Dict[str, Dict[str, Any]] = {}
    digests: Dict[str, str] = {}
    for name in graph.order():
        if name in graph.nodes:
            n = graph.nodes[name]
            c = node_contract(n, ctx_ids[n.context], settings, {p: digests[p] for p in n.parents}, code=code, env=env)
        else:
            r = graph.requests[name]
            c = request_contract(r, target_identity(X, fold, r.target), {p: digests[p] for p in r.parents},
                                 code=code, env=env)
        out[name] = c
        digests[name] = digest(c)
    return out


# ---------------------------------------------------------------------------------------------------
# Stage 4 dependency plan (populations only; nothing is fitted)
# ---------------------------------------------------------------------------------------------------
STAGE4_CONSUMERS = {
    "glass": ["PR 45 interpretable formula (refit on corrected parents)", "raw EBM B simplification control",
              "PR 46 anchored fusion challenger and its score-only ablation", "issued-class error-probability control",
              "router-state offset model (regions)", "operating-policy and review evaluation"],
    "opaque": ["native Meta-XGBoost (refit on corrected parents)", "Stage 3 XGBoost ranking control",
               "PR 46 anchored fusion challenger and its score-only ablation", "issued-class error-probability control",
               "conditional issued-class x router-state offset challenger (gated by the H3 screen)",
               "operating-policy and review evaluation"],
}


#: Stage 4 nesting (stage4_plan.nesting): the PR 45 inner plan, and the registered disjoint fallback.
STAGE4_INNER = {"n_splits": 3, "random_state": 42}
STAGE4_SUBSETS = {"n_splits": 4, "random_state": 42, "classifier": (0, 1), "risk": (2,), "policy": (3,)}

#: Preliminary conservative Stage 4 expansion (ledger.downstream.stage4): upper bounds per arm and Stage 4
#: site (the five outer folds and the final fit) under the preferred recursive plan, taken from the
#: historical registered caps. Step 4A registers the exact tree; nothing here is a measured count.
STAGE4_SITES = BLOCKS + 1
STAGE4_PER_SITE = {
    "classifier_selection": 118,   # PR 45 predictive plan, per partition: formula 4, Meta trees 42, linear ridge 62, sigmoid 10
    "classifier_subfits": 9,       # PR 46 lineage.subfits: 3 single-fold and 6 half-fold refits of the selected classifier
    "fusion": 30,                  # PR 46 Step 3B: cap 150 per arm over five partitions (challenger, score-only ablation)
    "reliability": 60,             # PR 46 Step 4B: cap 300 per arm over five partitions (controls, regions, offsets, H3 challenger)
}
#: Conditional: replay refits of recorded subfits, only where Step 4A registers a replay gate (PR 46 Step 4B: 15 per arm).
STAGE4_CONDITIONAL_PER_ARM = {"replay_refits": 15}
#: Measured Windows basis (seconds): the largest single Stage 4-type fit (PR 46 Step 4B, an OPAQUE Meta refit) and the
#: evaluation-side steps (PR 46 Step 3B evaluation 114.9, Step 4B evaluation 29.8 and authentication 15.6; PR 45 policy 6.1).
STAGE4_MEASURED = {"largest_fit": 0.923, "evaluation_authentication_policy": 166.4}
#: Estimate factors: seconds per fit (at least the largest measured), corrected rows per site (up to 32,033 against
#: about 26,000 historically) and safety; the evaluation allowance's safety factor.
STAGE4_FACTORS = {"fit_seconds": 1.0, "rows": 1.25, "safety": 2.0, "evaluation_safety": 6.0}


def stage4_preliminary() -> Dict[str, Any]:
    """The preliminary conservative Stage 4 expansion and its serial-hours estimate (sizes the Stage 4 reserve)."""
    per_arm = {k: v * STAGE4_SITES for k, v in STAGE4_PER_SITE.items()}
    fits = sum(per_arm.values()) * len(ARMS)
    conditional = sum(STAGE4_CONDITIONAL_PER_ARM.values()) * len(ARMS)
    per_fit = STAGE4_FACTORS["fit_seconds"] * STAGE4_FACTORS["rows"] * STAGE4_FACTORS["safety"]
    evaluation = STAGE4_MEASURED["evaluation_authentication_policy"] * STAGE4_FACTORS["evaluation_safety"]
    return {"sites_per_arm": STAGE4_SITES, "per_site": dict(STAGE4_PER_SITE), "per_arm": per_arm, "fits": fits,
            "conditional_fits": conditional, "seconds_per_fit": per_fit, "evaluation_seconds": round(evaluation, 1),
            "serial_hours": round(((fits + conditional) * per_fit + evaluation) / 3600, 3)}


def stage4_inner_plan(y) -> np.ndarray:
    """Inner fold of each Stage 4 fitting row (source order): StratifiedKFold(3, shuffle=True, 42)."""
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(y).astype(int)
    out = np.full(len(y), -1, dtype=np.int64)
    skf = StratifiedKFold(STAGE4_INNER["n_splits"], shuffle=True, random_state=STAGE4_INNER["random_state"])
    for j, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        out[va] = j
    return out


def stage4_subsets(y) -> Dict[str, np.ndarray]:
    """The registered disjoint fallback: classifier-fit, risk-fit and policy-lock masks of fold k's fitting rows."""
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(y).astype(int)
    part = np.full(len(y), -1, dtype=np.int64)
    skf = StratifiedKFold(STAGE4_SUBSETS["n_splits"], shuffle=True, random_state=STAGE4_SUBSETS["random_state"])
    for j, (_, va) in enumerate(skf.split(np.zeros(len(y)), y)):
        part[va] = j
    return {role: np.isin(part, STAGE4_SUBSETS[role]) for role in ("classifier", "risk", "policy")}


def stage4_populations(graph: Graph, X, y, fold: np.ndarray, first_day: Mapping[str, int]) -> Dict[str, Any]:
    """
    Stage 4 row accounting from each bundle's first eligible day (fit-free): a scored row is
    eligible under its producers' pool iff its contact day is at least the pool's first eligible
    day (the pool's eligibility is a day prefix). Class counts are population accounting only.
    """
    day = X["contact_day"].to_numpy(dtype=np.int64)
    yv = np.asarray(y).astype(int)

    def rows(req: str) -> Dict[str, Any]:
        r = graph.requests[req]
        m = np.asarray(fold) == r.target
        ok = m & (day >= first_day[r.context])
        return {"request": req, "block": r.target, "producers": r.context, "rows": int(m.sum()),
                "eligible": int(ok.sum()), "eligible_positives": int(yv[ok].sum()),
                "refused": int((m & ~ok).sum()), "refused_positives": int(yv[m & ~ok].sum())}

    folds = {}
    for k, f in graph.stage4["folds"].items():
        fit = [rows(r) for r in f["fit"]["glass"]]
        out = rows(f["outer"]["glass"])
        folds[k] = {"fit_streams": fit, "fit_rows": sum(x["eligible"] for x in fit),
                    "fit_positives": sum(x["eligible_positives"] for x in fit), "outer": out}
    final = [rows(r) for r in graph.stage4["final"]["fit"]["glass"]]
    return {"design": graph.design, "folds": folds,
            "final": {"fit_streams": final, "fit_rows": sum(x["eligible"] for x in final),
                      "fit_positives": sum(x["eligible_positives"] for x in final)},
            "note": "identical for both arms: both arms' producers of a bundle share its pool"}
