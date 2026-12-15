"""
corrected_cascade.preflight
===========================
PR 47 Commit 3, Step 3A: the fit-free preflight of the partition graph on the
actual training population and its five outer blocks. Nothing is fitted (the
meter is active and must count zero estimator fits); the test split is never
loaded; no row is scored.

Checks
    * the population, its labels and the five blocks are the registered ones
      (fingerprint ``8aea082fcaf371b7``);
    * every pool of both designs (16 + 5 contexts): fitting and history-only
      rows, positives and first eligible day; the 16 excluded-block pools equal
      the accepted Step 2A record (rows, positives, reference digests);
    * both graphs' structural checks (``graph.verify``) and, on the real rows,
      that no request's target rows are in its producers' pool and no fold's
      Stage 4 fitting rows are in its outer block;
    * eligibility accounting of every request and of the Stage 4 populations;
    * the fit ledger of both designs and every node's contract digest;
    * software, CBC binary, hardware, free disk and a writable output folder.
"""

from __future__ import annotations

import os
import platform
import shutil
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from . import graph as G

STEP2A_RUN = "c2_20261209_191247"
STEP2A_CONTENT = "c92b4123d480bf11d2991f0b3a1ff212b543909d1bf428b5177f109d92c8e65f"
#: Estimated bytes per fitting row of each node's stored outputs (fixture-scaled estimate, x4 margin).
STORE_BYTES_PER_ROW = 4 * 1200
ESTIMATOR_CALLS = ("lr_fits", "mlp_fits", "glass_fits", "forests", "ebm_fits", "xgb_fits", "rule_selections",
                   "cbc_phases", "calibration_maps", "cuts")


def _check(name: str, passed: bool, detail: Any = None) -> Dict[str, Any]:
    return {"check": name, "passed": bool(passed), "detail": detail}


def hardware(out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Cores, memory and free disk where they can be read (``None`` where they cannot)."""
    info: Dict[str, Any] = {"processor": platform.processor() or None, "machine": platform.machine(),
                            "logical_cores": os.cpu_count(), "physical_cores": None,
                            "memory_bytes": None, "memory_available_bytes": None}
    try:
        import psutil
        info["physical_cores"] = psutil.cpu_count(logical=False)
        vm = psutil.virtual_memory()
        info["memory_bytes"], info["memory_available_bytes"] = int(vm.total), int(vm.available)
    except Exception:
        if os.name == "nt":
            try:
                import ctypes

                class MS(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
                ms = MS()
                ms.dwLength = ctypes.sizeof(MS)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                    info["memory_bytes"], info["memory_available_bytes"] = int(ms.ullTotalPhys), int(ms.ullAvailPhys)
            except Exception:
                pass
        elif hasattr(os, "sysconf"):
            try:
                info["memory_bytes"] = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
            except (ValueError, OSError):
                pass
    if out_dir is not None:
        out_dir = Path(out_dir)
        probe = out_dir if out_dir.exists() else out_dir.parent
        info["disk_free_bytes"] = int(shutil.disk_usage(probe).free)
    return info


def pools(pop, contexts: Mapping[str, G.Context]) -> Dict[str, Dict[str, Any]]:
    """Every context's pool (fit-free): sizes, positives, first eligible day, reference digest, seconds."""
    from shared.features.fitting import FittingPool
    out = {}
    for name, ctx in contexts.items():
        m = ctx.mask(pop.fold)
        t = perf_counter()
        pool = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline, label=name)
        ident = pool.identity()
        out[name] = {"role": ctx.role, "excluded_blocks": list(ctx.excluded),
                     **{k: ident[k] for k in ("rows", "positives", "fitting_rows", "fitting_positives",
                                              "history_only_rows", "history_only_positives", "first_eligible_day",
                                              "reference_sha256")},
                     "seconds": round(perf_counter() - t, 3)}
    return out


def _requests(graph: G.Graph, pop, first_day: Mapping[str, int]) -> List[Dict[str, Any]]:
    day = pop.X["contact_day"].to_numpy(dtype=np.int64)
    out = []
    for r in graph.requests.values():
        ctx = graph.contexts[r.context]
        target = pop.fold == r.target
        overlap = int((target & ctx.mask(pop.fold)).sum())
        ok = target & (day >= first_day[r.context])
        out.append({"request": r.name, "purpose": r.purpose, "rows": int(target.sum()), "eligible": int(ok.sum()),
                    "refused": int((target & ~ok).sum()), "overlap_with_pool": overlap})
    return out


def run(out_dir: Optional[Path] = None, *, step2a_run: str = STEP2A_RUN) -> Dict[str, Any]:
    """The preflight record (also printed by ``python -m corrected_cascade --preflight``)."""
    from feature_research import pr47_asof_features as D
    from feature_research import research_records as records
    from . import execution as EX
    t0 = perf_counter()
    checks: List[Dict[str, Any]] = []
    with EX.Meter() as meter:
        pop = EX.training_population()
        checks.append(_check("five registered outer blocks", pop.identity["blocks_fingerprint"] == G.FOLD_FINGERPRINT,
                             pop.identity["blocks_fingerprint"]))
        rec = records.read_run_record(step2a_run, D.RECORD, root=D.ROOT)
        checks.append(_check("accepted Step 2A record", rec["content_sha256"] == STEP2A_CONTENT, rec["content_sha256"]))
        graphs = {d: G.build(d) for d in G.DESIGNS}
        every = {**graphs["excluded_block"].contexts, **graphs["economical"].contexts}
        pool_info = pools(pop, every)
        recorded = rec["availability"]["contexts"]
        mism = []
        for name in graphs["excluded_block"].contexts:
            fs, ref, got = recorded[name]["fitting_side"], recorded[name]["reference"], pool_info[name]
            want = (fs["eligible"]["rows"], fs["eligible"]["positives"],
                    fs["cold_start"]["rows"] + fs["insufficient_history"]["rows"], ref["sha256"])
            if (got["fitting_rows"], got["fitting_positives"], got["history_only_rows"], got["reference_sha256"]) != want:
                mism.append(name)
        checks.append(_check("excluded-block pools equal the accepted Step 2A contexts", not mism, mism))
        first_day = {c: v["first_eligible_day"] for c, v in pool_info.items()}
        out: Dict[str, Any] = {"population": pop.identity, "pools": pool_info, "designs": {}}
        settings = EX.registered_settings()
        code, env = G.code_sha256(), G.environment()
        for d, g in graphs.items():
            structural = G.verify(g)
            checks += [dict(c, check=f"{d}: {c['check']}") for c in structural]
            reqs = _requests(g, pop, first_day)
            checks.append(_check(f"{d}: no request scores rows of its producers' pool",
                                 all(r["overlap_with_pool"] == 0 for r in reqs)))
            s4 = G.stage4_populations(g, pop.X, pop.y, pop.fold, first_day)
            leak = [k for k, f in g.stage4["folds"].items()
                    if k in {g.requests[r].target for a in G.ARMS for r in f["fit"][a]}]
            checks.append(_check(f"{d}: no fold's Stage 4 fitting stream is its outer block", not leak, leak))
            contracts = G.contracts(g, pop.X, pop.y, pop.fold, settings.describe, code=code, env=env)
            digests = {n: G.digest(c) for n, c in contracts.items()}
            out["designs"][d] = {"bundles": len(g.contexts), "nodes": len(g.nodes), "requests": len(g.requests),
                                 "ledger": {k: G.ledger(g)[k] for k in ("total", "per_arm", "cbc_theoretical_ceiling_hours")},
                                 "requests_accounting": reqs, "stage4": s4,
                                 "contracts": {"count": len(digests),
                                               "manifest_sha256": G.digest({"digests": digests})}}
        from . import step3a
        checks += step3a.populations_match({"pools": pool_info, "designs": out["designs"]})
        fitting = sum(v["fitting_rows"] for c, v in pool_info.items() if c in graphs["excluded_block"].contexts)
        need = STORE_BYTES_PER_ROW * fitting * len(G.KINDS)
        hw = hardware(out_dir)
        out["hardware"] = hw
        out["storage_estimate_bytes"] = {"excluded_block": need, "basis": "estimate: fixture-scaled bytes per "
                                         "fitting row per node, x4 margin"}
        if hw.get("disk_free_bytes") is not None:
            checks.append(_check("free disk covers the estimated store (x2)", hw["disk_free_bytes"] > 2 * need,
                                 {"free": hw["disk_free_bytes"], "estimate": need}))
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=out_dir, delete=True) as fh:
                fh.write(b"ok")
            checks.append(_check("output folder writable", True, str(out_dir)))
        checks.append(_check("CBC binary present", env.get("cbc_sha256") is not None, env.get("cbc_sha256")))
        checks.append(_check("registered packages importable", all(v is not None for v in env["packages"].values()),
                             env["packages"]))
        out["environment"] = env
        out["code_sha256"] = code
    fits = {k: meter.calls.get(k, 0) for k in ESTIMATOR_CALLS}
    checks.append(_check("no estimator fitted, no rule selected, no map or cut fitted", not any(fits.values()), fits))
    failing = [c for c in checks if not c["passed"]]
    return {**out, "checks": checks, "failing": failing, "passed": not failing,
            "estimator_fits": sum(fits.values()), "seconds": round(perf_counter() - t0, 1),
            "feature_state_computations": meter.calls.get("feature_state_computations", 0)}
