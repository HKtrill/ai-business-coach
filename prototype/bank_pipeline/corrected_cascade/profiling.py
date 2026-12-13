"""
corrected_cascade.profiling
===========================
PR 47 Commit 3, Step 3A: the registered, bounded Windows profiling procedure
and the decision rule that turns its timings into the execution design.
Registered in ``research_logs/pr47/step3a_execution_v1.json`` (``profiling``,
``decision``) before it is run.

``run`` (``python -m corrected_cascade --profile --workers W``)
    P0  environment, hardware, code and registration identities.
    P1  fit-free: the 21 pools of both designs, timed (the accepted Step 2A
        construction; no estimator is fitted).
    P2  one bundle, serially, on ``pair_0_1`` (a three-block pool, the most
        numerous bundle type): every node kind once through its Step 2B
        procedure and node runner, except that the GLASS cross-fit runs its
        first fold only (each fold is one GLASS fit of the same procedure) and
        the EBM lock reads the RF cross-fit's abstentions as a timing stand-in
        (its 36 fits do not depend on them). A GLASS step is the whole PR 38
        procedure: the fit, its conditional M3 repeat and its fit status.
    P3  concurrency: W simultaneous copies of the identical P2 GLASS router
        step (fit, conditional M3 repeat, status), nothing else running; then
        W simultaneous copies of the LR fit for the slowdown of deterministic
        work.

Enforcement
    P1 and P2 run in one spawned worker and every P3 copy in its own, each
    leading its own process tree; this process only supervises. Every step
    gets its registered limit (``step_limit``), never more than what is left
    of the total (``LIMITS["total"]``). A step that exceeds it is stopped with
    its whole process tree (CBC included, ``execution.terminate``), recorded
    as ``timed_out`` with the permitted progress it had reported, and the run
    stops there. An interruption or an exception stops every worker first;
    the record is still written, marked incomplete. Nothing fitted leaves a
    worker: workers send only permitted fields (``PERMITTED``).

Permitted outputs (``PERMITTED``)
    Seconds, CPU seconds, peak memory, metered call counts and seconds, MLP
    epochs run and selected, LR iterations, CBC phase states / gaps / seconds,
    router fit-status categories, M3 reproduction outcomes and SHA-256 digests
    of selected rule sets. Never a score, probability, metric, threshold,
    calibration-gate or lock decision, rule content or selected interaction.

Completion and sufficiency
    ``attempt`` says whether the registered steps ran to their end.
    ``sufficiency`` says whether the profile supplies what the projection
    needs: a valid timing observation of every node kind, accepted GLASS
    cross-fit and full-fit procedures and the measured as-of state seconds
    the request allowance needs. ``decide`` recomputes both.

``decide`` (after the profile is reviewed and an allocation is approved)
    Authenticates the profile (procedure, registration, configuration, code,
    environment and population against the current ones), requires a
    sufficient profile and an approved W within the profiled configuration,
    then applies the registered rule: the solver policy from complete
    concurrency evidence (parallel GLASS only beside other GLASS fits, the
    workload P3 profiled), and the design from the projected makespans of both
    graphs (list scheduling under the executor's lane rule) against the
    upstream budget left after the registered reserves.
"""

from __future__ import annotations

import heapq
import math
import os
import queue as queue_module
import threading
import traceback
from pathlib import Path
from time import perf_counter, process_time
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from . import graph as G

PROCEDURE = "pr47-step3a-profiling 1.0.0 revision 2"
PROFILE_CONTEXT = "pair_0_1"
RECORD = "step3a_profile"
DESIGN_RECORD = "step3a_design"
#: Registered limits (seconds): all pools (P1), one node, one GLASS fit, one concurrency probe, the whole run.
LIMITS = {"pools": 1800, "node": 5400, "glass_fit": 5400, "concurrency": 7200, "total": 6 * 3600}
#: A GLASS profiling step is one fit and its conditional PR 38 M3 repeat: this many GLASS-fit limits.
GLASS_STEP_FITS = 2
GLASS_KINDS = ("glass_router", "glass_crossfit")
#: Keys a profiling step may record (anything else is dropped before it leaves a worker and again here).
PERMITTED = ("step", "context", "kind", "seconds", "cpu_seconds", "peak_memory_bytes", "meter", "warnings",
             "status", "m3", "copies", "copy", "expected_copies", "completed_copies", "fitting_rows",
             "history_only_rows", "first_eligible_day", "role", "limit_seconds", "partial", "error", "note")
METER_DETAILS = ("mlp_epochs", "lr_iterations", "cbc", "glass_rules", "glass_selections")
#: Step statuses that are not a valid timing observation.
INVALID = ("failed", "timed_out", "interrupted", "crashed", "not_accepted", "skipped")
#: Supervision polling and the progress heartbeat (seconds); progress is also reported after these metered calls.
POLL_SECONDS = 0.5
PROGRESS_SECONDS = 2.0
PROGRESS_ALWAYS = ("cbc_phases", "glass_fits")


def _permitted(entry: Mapping[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in entry.items() if k in PERMITTED}
    if "meter" in out:
        m = out["meter"] or {}
        out["meter"] = {"calls": dict(m.get("calls", {})), "seconds": dict(m.get("seconds", {})),
                        "details": {k: list(m.get("details", {}).get(k, [])) for k in METER_DETAILS}}
    if "copies" in out:
        out["copies"] = [_permitted(c) for c in out["copies"]]
    return out


def step_limit(step: str, kind: Optional[str] = None) -> float:
    """The registered limit of one profiling step (before the total's remainder bounds it)."""
    if step == "P1":
        return float(LIMITS["pools"])
    if step == "P3":
        return float(LIMITS["concurrency"])
    return float(LIMITS["glass_fit"] * GLASS_STEP_FITS if kind in GLASS_KINDS else LIMITS["node"])


def _bounded(step: str, kind: Optional[str], start: float) -> float:
    """A step's limit, never more than what is left of the total."""
    return max(0.0, min(step_limit(step, kind), LIMITS["total"] - (perf_counter() - start)))


# ---------------------------------------------------------------------------------------------------
# the measured procedures (inside a worker; nothing is persisted)
# ---------------------------------------------------------------------------------------------------
def _memory_job(name: str, node, pop, settings, outputs: Dict[str, Any]):
    from . import execution as EX

    class MemoryJob(EX.Job):
        def parent(self, kind, key=None):
            obj = outputs[f"{self.node.context}.{kind}"]
            k = key or next(iter(G.KINDS[kind]["outputs"]))
            return obj[0][k]

        def parent_arrays(self, kind):
            return outputs[f"{self.node.context}.{kind}"][1]
    return MemoryJob(name, node, pop, settings, None, {})


class Progress:
    """
    Reports the permitted meter summary of a running step: after every CBC phase and GLASS fit, and every
    ``PROGRESS_SECONDS`` from a heartbeat thread, so a step stopped at its limit keeps its latest evidence.
    """

    def __init__(self, emit: Callable[[Dict[str, Any]], None], step: str, kind: str, copy: Optional[int] = None):
        self.emit, self.step, self.kind, self.copy = emit, step, kind, copy
        self.t0, self.meter = perf_counter(), None
        self._done = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def send(self) -> None:
        if self.meter is None:
            return
        try:
            meter = _permitted({"meter": self.meter.summary()})["meter"]
        except RuntimeError:                 # the step changed the meter while it was copied; the next report catches up
            return
        self.emit({"event": "progress", "step": self.step, "kind": self.kind, "copy": self.copy,
                   "seconds": round(perf_counter() - self.t0, 3), "meter": meter})

    def listener(self, meter, category: str) -> None:
        if category in PROGRESS_ALWAYS:
            self.send()

    def start(self, meter) -> None:
        self.meter = meter

        def beat():
            while not self._done.wait(PROGRESS_SECONDS):
                self.send()
        self._thread = threading.Thread(target=beat, name="profiling-progress", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join()


def _timed(fn, *args, progress: Optional[Progress] = None, **kwargs) -> Tuple[Any, Dict[str, Any]]:
    from threadpoolctl import threadpool_limits
    import warnings
    from . import execution as EX
    t0, c0 = perf_counter(), process_time()
    with warnings.catch_warnings(record=True) as caught, threadpool_limits(1), \
            EX.Meter(listener=progress.listener if progress else None) as meter:
        warnings.simplefilter("always")
        if progress:
            progress.start(meter)
        try:
            value = fn(*args, **kwargs)
        finally:
            if progress:
                progress.stop()
    return value, {"seconds": round(perf_counter() - t0, 3), "cpu_seconds": round(process_time() - c0, 3),
                   "peak_memory_bytes": EX.peak_memory_bytes(), "meter": meter.summary(),
                   "warnings": {"count": len(caught)}}


def _glass_status(pool, settings, k: Optional[int]) -> Dict[str, Any]:
    """A GLASS fit (fold ``k`` of the cross-fit plan, or the full pool) with PR 38 M3 and its status category."""
    from stage2_crossfit import evidence as E, runner
    from glass_pipeline.glass_router.pipeline.crossfit import fit_glass_fold
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    from . import execution as EX, stage2
    a = settings.stage2
    if k is None:
        fit = stage2.fit_glass(pool, a)
        ev = runner.document_unproven(fit.evidence, lambda: stage2.fit_glass(pool, a).router)
        status = runner.fit_status(ev, a)
    else:
        plan = stage2.folds(pool)
        tr, va = plan[k]
        eng = pool.router_engineer()
        fold = fit_glass_fold(pool.X_fit.iloc[tr], pool.y_fit.iloc[tr], pool.X_fit.iloc[va], a.glass_config,
                              a.rf_params, random_state=settings.crossfit_random_state,
                              glass_rf_model=a.ranker["glass_rf_model"], rule_logger=RuleLogger(enabled=False),
                              inner_features=pool.router_inner_features(eng), engineer=eng)
        ev = E.glass_fold_evidence(fold.glass, fold.X_tr_eng, fold.y_tr, fold=k, heldout_index=pool.X_fit.index[va],
                                   inner_features=fold.inner_features)
        ev = runner.document_unproven(ev, lambda: EX._glass_refit_fold(pool, settings, plan, k))
        status = runner.fit_status(ev, a)
    m3 = ev.get(E.M3_KEY)
    # Which selections were unproven and whether the repeat documented them; never the rules themselves.
    return {"status": status["status"], "accepted": bool(status["accepted"]),
            "m3": None if not isinstance(m3, dict) else {
                "unproven_selections": sorted(m3.get("selections") or {}), "rerun_error": bool(m3.get("error")),
                "documented": status["status"] == "valid_unproven_documented"}}


P2_ORDER = ("pool", "stage3_block", "lr", "mlp", "rf_crossfit", "rf_router", "glass_router", "glass_crossfit",
            "ebm_lock", "xgb_lock", "ebm_producer", "xgb_producer")


def serial_bundle(pop, settings, context: str = PROFILE_CONTEXT, *,
                  emit: Optional[Callable[[Dict[str, Any]], None]] = None) -> List[Dict[str, Any]]:
    """P2: every node kind of one bundle once, in dependency order, in this process (``emit`` streams events)."""
    from . import execution as EX
    streaming = emit is not None
    emit = emit or (lambda event: None)
    graph = G.build("excluded_block").subgraph([f"{context}.{k}" for k in G.KINDS])
    outputs: Dict[str, Any] = {}
    steps: List[Dict[str, Any]] = []
    for kind in P2_ORDER:
        name = f"{context}.{kind}"
        node = graph.nodes[name]
        emit({"event": "start", "step": "P2", "kind": kind})
        progress = Progress(emit, "P2", kind) if streaming else None
        entry: Dict[str, Any] = {"step": "P2", "context": context, "kind": kind}
        try:
            if kind in GLASS_KINDS:
                pool = outputs[f"{context}.pool"][0]["pool"]
                value, t = _timed(_glass_status, pool, settings, None if kind == "glass_router" else 0,
                                  progress=progress)
                entry.update(t, status=value["status"], m3=value["m3"])
                if kind == "glass_crossfit":
                    entry["note"] = "first cross-fit fold only (one of five identical-procedure GLASS fits)"
            else:
                if kind == "ebm_lock":
                    outputs[f"{context}.glass_crossfit"] = ({}, outputs[f"{context}.rf_crossfit"][1])
                job = _memory_job(name, node, pop, settings, outputs)
                (objects, arrays, _record), t = _timed(EX.RUNNERS[kind], job, progress=progress)  # record not kept
                outputs[name] = (objects, arrays)
                entry.update(t, status="completed")
                if kind == "ebm_lock":
                    entry["note"] = "abstentions from the RF cross-fit as a timing stand-in; decision discarded"
                if kind == "pool":
                    p = objects["pool"]
                    entry.update(fitting_rows=int(len(p.X_fit)), history_only_rows=int(len(p.X_history)))
        except EX.NotAccepted as exc:
            entry.update(status="not_accepted", error=str(exc)[:500])
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:500])
        steps.append(_permitted(entry))
        emit({"event": "entry", "entry": steps[-1]})
        if entry["status"] == "failed" and kind in ("pool", "stage3_block"):
            break
    return steps


def _serial_worker(source: str, settings_spec: str, context: str, events) -> None:
    """Spawned: P1 and P2 in order, streaming permitted events (population identity, starts, progress, entries)."""
    import sys
    from . import execution as EX, preflight
    EX.own_process_group()
    sys.stdout = sys.stderr                     # procedure output never reaches the command's JSON
    emit = events.put
    try:
        with EX.worker_environment():
            settings = EX.load_callable(settings_spec)()
            pop = EX.load_callable(source)()
            emit({"event": "population", "identity": dict(pop.identity)})
            every = {**G.build("excluded_block").contexts, **G.build("economical").contexts}
            for name, p in preflight.pools(pop, every).items():
                emit({"event": "entry", "entry": _permitted({
                    "step": "P1", "context": name, "kind": "pool", "role": p["role"], "seconds": p["seconds"],
                    "status": "completed", "fitting_rows": p["fitting_rows"], "history_only_rows": p["history_only_rows"],
                    "first_eligible_day": p["first_eligible_day"]})})
            serial_bundle(pop, settings, context, emit=emit)
        emit({"event": "end"})
    except BaseException as exc:
        emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"[:500]})
        raise


def _probe_worker(kind: str, source: str, settings_spec: str, context: str, index: int, barrier, events,
                  wait: float) -> None:
    """Spawned: one concurrent copy (prepare, wait for every copy, then the timed procedure)."""
    import sys
    from . import execution as EX
    EX.own_process_group()
    sys.stdout = sys.stderr
    try:
        with EX.worker_environment():
            settings = EX.load_callable(settings_spec)()
            pop = EX.load_callable(source)()
            from shared.features.fitting import FittingPool
            from . import stage1
            m = G.contexts_for(context).mask(pop.fold)
            pool = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline, label=context)
            fn = (lambda: _glass_status(pool, settings, None)) if kind == "glass" else \
                (lambda: stage1.fit_lr(pool, settings.lr))
            events.put({"event": "ready", "copy": index})
            barrier.wait(timeout=max(1.0, wait))
            value, t = _timed(fn, progress=Progress(events.put, "P3", kind, index))
            entry = {"copy": index, "kind": kind, **t}
            entry.update({"status": value["status"], "m3": value["m3"]} if kind == "glass" else {"status": "completed"})
            events.put({"event": "entry", "copy": index, "entry": _permitted(entry)})
    except BaseException as exc:
        try:
            barrier.abort()                     # the other copies stop waiting
        except Exception:
            pass
        events.put({"event": "error", "copy": index, "error": f"{type(exc).__name__}: {exc}"[:500]})


# ---------------------------------------------------------------------------------------------------
# supervision (this process): limits, process trees, records
# ---------------------------------------------------------------------------------------------------
class Supervisor:
    """The spawned workers of one profiling run; ``stop_all`` leaves none running (CBC children included)."""

    def __init__(self):
        from multiprocessing import get_context
        self.ctx = get_context("spawn")
        self.procs: List[Any] = []

    def spawn(self, target, args) -> Any:
        from . import execution as EX
        saved = {k: os.environ.get(k) for k in EX.WORKER_ENV}
        os.environ.update(EX.WORKER_ENV)                 # inherited by the spawned worker
        try:
            proc = self.ctx.Process(target=target, args=args)
            proc.start()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.procs.append(proc)
        return proc

    def stop(self, proc) -> None:
        from . import execution as EX
        if proc.is_alive():
            EX.terminate(proc)
        else:
            proc.join()

    def stop_all(self) -> None:
        for proc in self.procs:
            self.stop(proc)


def _halted(current: Mapping[str, Any], progress: Optional[Mapping[str, Any]], status: str, context: str,
            note: str) -> Dict[str, Any]:
    """A step that did not finish: its elapsed seconds, limit and the permitted progress it had reported."""
    entry = {"step": current["step"], "context": context, "kind": current["kind"], "status": status,
             "seconds": round(perf_counter() - current["t0"], 3), "limit_seconds": round(current["limit"], 3),
             "partial": True, "error": note}
    if progress:
        entry["meter"] = progress["meter"]
    return _permitted(entry)


def _supervise_serial(sup: Supervisor, *, source: str, settings_spec: str, context: str, start: float,
                      body: Dict[str, Any]) -> Optional[str]:
    """P1 and P2 under their limits. Returns the stop reason, or ``None`` when both ran to their end."""
    events = sup.ctx.Queue()
    proc = sup.spawn(_serial_worker, (source, settings_spec, context, events))
    current = {"step": "P1", "kind": "pool", "t0": perf_counter(), "limit": _bounded("P1", None, start)}
    progress: Optional[Dict[str, Any]] = None
    where = lambda: "pools" if current["step"] == "P1" else context       # noqa: E731
    try:
        while True:
            if perf_counter() - current["t0"] > current["limit"]:
                sup.stop(proc)
                note = f"exceeded its limit of {current['limit']:.0f} s (registered step limit, bounded by the total)"
                body["steps"].append(_halted(current, progress, "timed_out", where(), note))
                return f"{current['step']} {current['kind']}: {note}"
            try:
                msg = events.get(timeout=POLL_SECONDS)
            except queue_module.Empty:
                if not proc.is_alive():
                    sup.stop(proc)
                    note = f"the profiling worker ended without finishing (exit code {proc.exitcode})"
                    body["steps"].append(_halted(current, progress, "crashed", where(), note))
                    return f"{current['step']} {current['kind']}: {note}"
                continue
            event = msg.get("event")
            if event == "population":
                body["population"] = msg["identity"]
            elif event == "start":
                current = {"step": msg["step"], "kind": msg["kind"], "t0": perf_counter(),
                           "limit": _bounded(msg["step"], msg["kind"], start)}
                progress = None
            elif event == "progress":
                progress = msg
            elif event == "entry":
                body["steps"].append(_permitted(msg["entry"]))
            elif event == "error":
                sup.stop(proc)
                note = f"the profiling worker failed: {msg.get('error')}"
                body["steps"].append(_halted(current, progress, "failed", where(), note))
                return f"{current['step']} {current['kind']}: {note}"
            elif event == "end":
                proc.join()
                return None
    except BaseException:
        sup.stop(proc)
        body["steps"].append(_halted(current, progress, "interrupted", where(), "the run was interrupted"))
        raise


def concurrency(kind: str, copies: int, *, source: str, settings_spec: str, context: str = PROFILE_CONTEXT,
                limit: float = LIMITS["concurrency"], sup: Optional[Supervisor] = None,
                into: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """
    P3: ``copies`` simultaneous copies of the same procedure on the same pool, nothing else running, within
    ``limit`` seconds. A copy that fails, does not finish or is stopped is recorded as such with the permitted
    progress it reported; no copy is left running. ``into`` receives the step if the run is interrupted.
    """
    own = sup is None
    sup = sup or Supervisor()
    barrier, events = sup.ctx.Barrier(copies), sup.ctx.Queue()
    t0 = perf_counter()
    procs = [sup.spawn(_probe_worker, (kind, source, settings_spec, context, i, barrier, events, limit))
             for i in range(copies)]
    done: Dict[int, Dict[str, Any]] = {}
    errors: Dict[int, str] = {}
    progress: Dict[int, Dict[str, Any]] = {}
    status = None

    def step(final_status: str) -> Dict[str, Any]:
        entries = [done[i] for i in sorted(done)]
        for i in range(copies):
            if i not in done:
                e = {"copy": i, "kind": kind, "partial": True,
                     "status": "failed" if i in errors else final_status,
                     "error": errors.get(i, f"{final_status} before this copy finished")}
                if i in progress:
                    e.update(seconds=progress[i]["seconds"], meter=progress[i]["meter"])
                entries.append(_permitted(e))
        return _permitted({"step": "P3", "kind": kind, "context": context, "status": final_status,
                           "expected_copies": copies, "completed_copies": len(done), "limit_seconds": round(limit, 3),
                           "seconds": round(perf_counter() - t0, 3), "copies": entries})
    try:
        while len(done) + len(errors) < copies:
            if perf_counter() - t0 > limit:
                status = "timed_out"
                break
            try:
                msg = events.get(timeout=POLL_SECONDS)
            except queue_module.Empty:
                if not any(p.is_alive() for p in procs):
                    status = "crashed"
                    break
                continue
            event, i = msg.get("event"), msg.get("copy")
            if event == "progress":
                progress[i] = msg
            elif event == "entry":
                done[i] = _permitted(msg["entry"])
            elif event == "error":
                errors[i] = msg.get("error") or "failed"
        if status is None:
            status = "failed" if errors else "complete"
        return step(status)
    except BaseException:
        for p in procs:
            sup.stop(p)
        if into is not None:
            into.append(step("interrupted"))
        raise
    finally:
        for p in procs:
            sup.stop(p)
        if own:
            sup.stop_all()


def _entry(profile: Mapping[str, Any], step: str, kind: str) -> Optional[Mapping[str, Any]]:
    got = [s for s in profile.get("steps") or [] if s.get("step") == step and s.get("kind") == kind]
    return got[0] if len(got) == 1 else None


def _valid(entry: Optional[Mapping[str, Any]]) -> bool:
    """A finished timing observation: not halted, no error, positive finite seconds."""
    if not entry or entry.get("partial") or "error" in entry or entry.get("status") in INVALID:
        return False
    try:
        secs = float(entry.get("seconds"))
    except (TypeError, ValueError):
        return False
    return math.isfinite(secs) and secs > 0


def run(*, workers: int, root: Path, source: str = None, settings_spec: str = None, write: bool = True,
        context: str = PROFILE_CONTEXT) -> Dict[str, Any]:
    """The registered profiling run; writes ``<root>/c3_<ts>/step3a_profile.json`` (timing only), complete or not."""
    from feature_research import research_records as records
    from . import execution as EX, preflight, step3a
    source = source or EX.PRODUCTION_SOURCE
    settings_spec = settings_spec or EX.PRODUCTION_SETTINGS
    start = perf_counter()
    body: Dict[str, Any] = {
        "procedure": PROCEDURE, "registration": step3a.EXECUTION_SHA256, "context": context,
        "configuration": {"workers": int(workers), "worker_env": dict(EX.WORKER_ENV), "start_method": "spawn",
                          "source": source, "settings": settings_spec},
        "limits": dict(LIMITS), "glass_step_fits": GLASS_STEP_FITS, "permitted": list(PERMITTED),
        "meter_details": list(METER_DETAILS), "code_sha256": G.code_sha256(), "node_environment": G.environment(),
        "hardware": preflight.hardware(root), "steps": []}
    sup = Supervisor()
    status, reason, interrupted = "complete", None, False
    try:
        reason = _supervise_serial(sup, source=source, settings_spec=settings_spec, context=context, start=start,
                                   body=body)
        if reason is None and workers > 1:
            for probe, base in (("glass", "glass_router"), ("lr", "lr")):
                serial = _entry(body, "P2", base)
                if not _valid(serial) or (probe == "glass" and serial.get("status") not in _accepted()):
                    body["steps"].append(_permitted({"step": "P3", "kind": probe, "context": context, "status": "skipped",
                                                     "expected_copies": int(workers), "completed_copies": 0,
                                                     "note": f"no valid accepted serial {base} observation to compare"}))
                    continue
                limit = _bounded("P3", probe, start)
                p3 = concurrency(probe, int(workers), source=source, settings_spec=settings_spec, context=context,
                                 limit=limit, sup=sup, into=body["steps"])
                body["steps"].append(p3)
                if p3["status"] == "timed_out":
                    reason = f"P3 {probe}: exceeded its limit of {limit:.0f} s (registered step limit, bounded by the total)"
                    break
        status = "complete" if reason is None else "stopped"
    except KeyboardInterrupt:
        status, reason, interrupted = "interrupted", "interrupted by the operator", True
    except Exception as exc:
        status, reason = "failed", f"{type(exc).__name__}: {exc}"
        body["error"] = traceback.format_exc()[-3000:]
    finally:
        sup.stop_all()
    body["seconds"] = round(perf_counter() - start, 1)
    body["attempt"] = {"status": status, "complete": status == "complete", "stopped": reason}
    body["complete"] = status == "complete"
    body["sufficiency"] = sufficiency(body)          # recorded for review; decide recomputes it
    if write:
        run_obj = records.start_run(commit=3, seeds={"outer_blocks": G.OUTER_SEED}, root=Path(root),
                                    notebook="corrected_cascade --profile",
                                    code_files=("corrected_cascade/profiling.py", "corrected_cascade/execution.py",
                                                "corrected_cascade/graph.py"))
        records.write_run_record(run_obj, RECORD, body)
        body["run_id"] = run_obj.run_id
    if interrupted:
        raise KeyboardInterrupt
    return body


def prior_profiles(root: Path) -> List[Dict[str, Any]]:
    """Earlier profiling attempts under ``root`` (the registered repeat rule counts them)."""
    from feature_research import research_records as records
    out = []
    for path in sorted(Path(root).glob("c3_*/" + RECORD + ".json")):
        try:
            rec = records.read_run_record(path.parent.name, RECORD, root=Path(root))
            out.append({"run_id": path.parent.name, "complete": bool(rec.get("complete")),
                        "sufficient": bool(sufficiency(rec)["sufficient"])})
        except Exception as exc:                          # an unreadable attempt still counts as an attempt
            out.append({"run_id": path.parent.name, "complete": False, "sufficient": False, "error": str(exc)[:200]})
    return out


def may_profile(prior: List[Mapping[str, Any]]) -> Tuple[bool, str]:
    """The registered repeat rule: one attempt, repeated once only if it was not sufficient."""
    if not prior:
        return True, "first attempt"
    if len(prior) == 1 and not prior[0]["sufficient"]:
        return True, f"the registered single repeat of the insufficient attempt {prior[0]['run_id']}"
    return False, (f"{len(prior)} profiling attempts exist ({', '.join(p['run_id'] for p in prior)}): the registered "
                   "procedure allows one repeat of an insufficient attempt only; decide on the existing profile or "
                   "register an amendment")


# ---------------------------------------------------------------------------------------------------
# sufficiency, authentication and the registered decision rule
# ---------------------------------------------------------------------------------------------------
#: Registered reserves (hours) taken before the upstream budget; ``recovery`` is a share of the projection.
#: The Stage 4 reserve covers the preliminary conservative expansion (``graph.stage4_preliminary``).
RESERVES = {"stage4_and_reliability": 2.5, "replay_and_authentication": 1.0, "standalone_benchmarks": 1.5,
            "recovery_share": 0.25}
#: Conservative factor for PR 38 M3 repeats on every projected GLASS fit: 2.0 where the serial probe needed a
#: repeat, else 1.8.
M3_FACTOR = {"observed": 2.0, "not_observed": 1.8}
#: Requests are not profiled (no held-out row may be scored): a registered allowance from the P2 LR node's
#: measured seconds per computed as-of state (factor x states + overhead), scaled by fitting rows.
REQUEST_ALLOWANCE = {"scoring_states": 3, "factor": 4.0, "overhead_seconds": 60.0}


def _accepted() -> Tuple[str, ...]:
    from shared.stage2.evaluation_protocol import ACCEPTED_FIT_STATUSES
    return tuple(ACCEPTED_FIT_STATUSES)


def _state_seconds(entry: Optional[Mapping[str, Any]]) -> Optional[float]:
    """Measured seconds per computed as-of state of a node (``None`` if the meter has none)."""
    m = (entry or {}).get("meter") or {}
    calls = (m.get("calls") or {}).get("feature_states") or 0
    secs = (m.get("seconds") or {}).get("feature_state_computations") or 0.0
    return float(secs) / calls if calls > 0 and secs > 0 else None


def _contexts() -> List[str]:
    return sorted({**G.build("excluded_block").contexts, **G.build("economical").contexts})


def sufficiency(profile: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Whether the profile supplies what the projection needs, apart from whether the attempt completed:
    the fitting rows of every pool, one valid timing observation of every node kind, accepted GLASS cross-fit
    and full-fit procedures, and measured as-of state seconds for the request allowance. Concurrency evidence
    is not required (its absence selects the registered serial fallback).
    """
    problems, rejected = [], []
    p1 = {s.get("context"): s for s in profile.get("steps") or [] if s.get("step") == "P1"}
    missing = [c for c in _contexts() if not (isinstance(p1.get(c, {}).get("fitting_rows"), int)
                                              and p1[c]["fitting_rows"] > 0)]
    if missing:
        problems.append(f"P1: no fitting-row count for {len(missing)} pool(s) (first: {missing[0]})")
    for kind in G.KINDS:
        got = [s for s in profile.get("steps") or [] if s.get("step") == "P2" and s.get("kind") == kind]
        if len(got) != 1:
            problems.append(f"P2 {kind}: {len(got)} observations (one required)")
        elif not _valid(got[0]):
            problems.append(f"P2 {kind}: no valid timing observation (status {got[0].get('status')!r})")
        elif kind in GLASS_KINDS and got[0].get("status") not in _accepted():
            rejected.append(f"P2 {kind}: fit status {got[0].get('status')!r} is not accepted")
    if _valid(_entry(profile, "P2", "lr")) and _state_seconds(_entry(profile, "P2", "lr")) is None:
        problems.append("P2 lr: no measured as-of state seconds (the request allowance needs them)")
    if problems:
        disposition = ("stop: the profile lacks valid observations the projection needs; repeat it once under the "
                       "registered procedure (never chosen by outcomes); a second insufficient profile needs a "
                       "registered amendment")
    elif rejected:
        disposition = ("stop: the registered GLASS procedure did not produce an accepted fit on the profiling pool; "
                       "no design can be executed as registered")
    else:
        disposition = "sufficient"
    return {"sufficient": not problems and not rejected, "problems": problems + rejected, "disposition": disposition,
            "attempt_complete": bool(profile.get("complete"))}


def current_identity(source: Optional[str] = None, settings_spec: Optional[str] = None) -> Dict[str, Any]:
    """What a profile must match before it can decide anything: registration, code, environment, population."""
    from . import execution as EX, step3a
    source = source or EX.PRODUCTION_SOURCE
    return {"registration": step3a.EXECUTION_SHA256, "code_sha256": G.code_sha256(), "node_environment": G.environment(),
            "population": dict(EX.load_callable(source)().identity), "source": source,
            "settings": settings_spec or EX.PRODUCTION_SETTINGS}


def authenticate(profile: Mapping[str, Any], current: Mapping[str, Any]) -> Dict[str, Any]:
    """The profile's procedure, registration, configuration, code, environment and population against ``current``."""
    from . import execution as EX
    failures: List[str] = []

    def need(ok: bool, message: str) -> None:
        if not ok:
            failures.append(message)
    cfg = profile.get("configuration") or {}
    need(profile.get("procedure") == PROCEDURE, f"procedure {profile.get('procedure')!r} is not {PROCEDURE!r}")
    need(profile.get("registration") == current.get("registration"), "made under another Step 3A registration")
    need(profile.get("context") == PROFILE_CONTEXT, "another profiling context")
    need(profile.get("limits") == LIMITS and profile.get("glass_step_fits") == GLASS_STEP_FITS, "other limits")
    need(profile.get("permitted") == list(PERMITTED) and profile.get("meter_details") == list(METER_DETAILS),
         "other permitted outputs")
    need(isinstance(cfg.get("workers"), int) and not isinstance(cfg.get("workers"), bool) and cfg["workers"] >= 1,
         "no valid profiled worker count")
    need(cfg.get("worker_env") == EX.WORKER_ENV and cfg.get("start_method") == "spawn", "another worker configuration")
    need(cfg.get("source") == current.get("source") and cfg.get("settings") == current.get("settings"),
         "another population source or settings provider")
    need(profile.get("code_sha256") == current.get("code_sha256"), "profiled under other code")
    need(profile.get("node_environment") == current.get("node_environment"), "profiled in another environment")
    need(profile.get("population") == current.get("population"), "profiled on another population")
    need(isinstance(profile.get("attempt"), Mapping), "no attempt record")
    return {"authenticated": not failures, "failures": failures}


#: Complete evidence of one GLASS fit: the registered ledger's GLASS fit (``graph.expand``), per fit.
GLASS_FIT_EVIDENCE = {k: G.expand("glass_router")["fixed"][k] for k in ("glass_fits", "rule_selections", "cbc_phases")}


def evidence_gaps(entry: Mapping[str, Any], label: str) -> List[str]:
    """
    Where one GLASS step's evidence is incomplete: its metered fits must be one, or two with an M3 repeat; one
    rule digest and one selection record per fit; its metered selections and CBC phases must be the registered
    per-fit expansion times its fits and match the recorded selection counts and phase sequence; every phase
    has a recorded state.
    """
    meter = entry.get("meter") or {}
    calls, details = meter.get("calls") or {}, meter.get("details") or {}
    rules, sels = list(details.get("glass_rules") or []), list(details.get("glass_selections") or [])
    cbc = list(details.get("cbc") or [])
    fits = int(calls.get("glass_fits") or 0)
    expected = 2 if entry.get("m3") else 1
    selections, phases = int(calls.get("rule_selections") or 0), int(calls.get("cbc_phases") or 0)
    per = GLASS_FIT_EVIDENCE
    gaps = []
    if fits != expected:
        gaps.append(f"{label}: {fits} metered GLASS fit(s), {expected} expected "
                    f"({'with' if expected == 2 else 'without'} an M3 repeat)")
    if len(rules) != fits or len(sels) != fits:
        gaps.append(f"{label}: {len(rules)} rule digest(s) and {len(sels)} selection record(s) for {fits} metered fit(s)")
    if selections != fits * per["rule_selections"] or sum(int(s or 0) for s in sels) != selections:
        gaps.append(f"{label}: {selections} metered rule selection(s), {sum(int(s or 0) for s in sels)} recorded; "
                    f"{fits * per['rule_selections']} registered for {fits} fit(s)")
    if phases != fits * per["cbc_phases"] or len(cbc) != phases:
        gaps.append(f"{label}: {phases} metered CBC phase(s), {len(cbc)} recorded; {fits * per['cbc_phases']} "
                    f"registered for {fits} fit(s)")
    if any(not (c or {}).get("state") for c in cbc):
        gaps.append(f"{label}: a CBC phase without a recorded state")
    return gaps


def _fit_evidence(entry: Mapping[str, Any]) -> Dict[str, Any]:
    """The comparable evidence of one GLASS step: status, M3 outcome, every fit's rule digest, every CBC phase state."""
    details = (entry.get("meter") or {}).get("details") or {}
    return {"status": entry.get("status"), "m3": entry.get("m3"), "rules": list(details.get("glass_rules") or []),
            "phases": [c.get("state") for c in details.get("cbc") or []]}


def glass_clearance(profile: Mapping[str, Any], workers: int) -> Dict[str, Any]:
    """
    Parallel GLASS only on complete evidence at the approved W: the profiled W equals it; the serial step's
    evidence is nonempty and complete (``evidence_gaps``); the W concurrent copies are exactly copies 0 to
    W - 1, each once, each finished with complete evidence and reproduced the serial step exactly (status, M3
    outcome, every fit's rule digest, the whole phase sequence).
    """
    reasons: List[str] = []
    profiled = (profile.get("configuration") or {}).get("workers")
    if workers <= 1:
        reasons.append("a single worker: no concurrency")
    if workers != profiled:
        reasons.append(f"the approved W ({workers}) is not the profiled W ({profiled}): registered conservative rule")
    serial = _entry(profile, "P2", "glass_router")
    ref = _fit_evidence(serial or {})
    if not _valid(serial):
        reasons.append("no valid serial GLASS observation")
    if not ref["rules"]:
        reasons.append("the serial rule-digest evidence is empty")
    if not ref["phases"]:
        reasons.append("the serial CBC phase-state evidence is empty")
    if serial:
        reasons += evidence_gaps(serial, "the serial step")
    p3 = _entry(profile, "P3", "glass")
    if p3 is None:
        reasons.append("no concurrency step")
    else:
        copies = list(p3.get("copies") or [])
        if p3.get("status") != "complete":
            reasons.append(f"the concurrency step is {p3.get('status')!r}, not complete")
        if p3.get("expected_copies") != profiled or p3.get("completed_copies") != profiled or len(copies) != profiled:
            reasons.append(f"{p3.get('completed_copies')} of {profiled} copies completed")
        ids = [c.get("copy") for c in copies]
        expected = list(range(profiled)) if isinstance(profiled, int) else []
        if not (all(isinstance(i, int) and not isinstance(i, bool) for i in ids) and sorted(ids) == expected):
            reasons.append(f"the copies are not copies 0 to {len(expected) - 1}, each once (got {ids})")
        for c in copies:
            i = c.get("copy")
            if not _valid(c):
                reasons.append(f"copy {i} did not finish ({c.get('status')!r})")
                continue
            reasons += evidence_gaps(c, f"copy {i}")
            got = _fit_evidence(c)
            for key, label in (("status", "fit status"), ("m3", "M3 outcome"), ("rules", "rule-digest sequence"),
                               ("phases", "CBC phase-state sequence")):
                if got[key] != ref[key]:
                    reasons.append(f"copy {i}: {label} differs from the serial step "
                                   f"({len(got[key]) if isinstance(got[key], list) else got[key]!r} vs "
                                   f"{len(ref[key]) if isinstance(ref[key], list) else ref[key]!r})")
    cleared = not reasons
    return {"cleared": cleared, "reasons": reasons, "profiled_workers": profiled,
            "serial_fits": len(ref["rules"]), "serial_phases": len(ref["phases"])}


def solver_policy(profile: Mapping[str, Any], workers: int) -> Dict[str, Any]:
    """Registered rule: stop unless the serial GLASS step is accepted; parallel GLASS only on complete evidence."""
    serial = _entry(profile, "P2", "glass_router") or {}
    if serial.get("status") not in _accepted() or not _valid(serial):
        return {"feasible": False, "reason": f"serial GLASS fit status {serial.get('status')!r} is not an accepted, "
                                             "valid observation: the registered router procedure cannot produce a "
                                             "usable fit; stop"}
    c = glass_clearance(profile, workers)
    if c["cleared"]:
        return {"feasible": True, "parallel_glass": True, "solver_workers": workers, "clearance": c,
                "reason": f"all {workers} profiled concurrent copies reproduced the serial step with complete evidence "
                          f"({c['serial_fits']} GLASS fit(s), {c['serial_phases']} CBC phases): up to {workers} GLASS "
                          "fits at a time, only beside each other (solver-only concurrency, the profiled workload)"}
    return {"feasible": True, "parallel_glass": False, "solver_workers": 1, "clearance": c,
            "reason": "no complete concurrency evidence at this W: GLASS fits run one at a time with nothing beside "
                      "them (time-limited incumbents depend on load)"}


def _kind_seconds(profile: Mapping[str, Any]) -> Tuple[Dict[str, float], bool]:
    """Seconds of one node of each kind on the profiling pool (per GLASS fit, M3 repeat excluded), and whether
    a serial GLASS step needed its M3 repeat. Valid observations only (``sufficiency``)."""
    out, m3_seen = {}, False
    for kind in G.KINDS:
        s = _entry(profile, "P2", kind)
        secs = float(s["seconds"])
        if kind in GLASS_KINDS:
            fits = int(((s.get("meter") or {}).get("calls") or {}).get("glass_fits") or (2 if s.get("m3") else 1))
            m3_seen = m3_seen or fits > 1
            secs /= max(1, fits)
        out[kind] = secs * (5 if kind == "glass_crossfit" else 1)       # five identical-procedure folds
    return out, m3_seen


def request_seconds(profile: Mapping[str, Any]) -> float:
    """The registered request allowance on the profiling pool (estimate; requests are not profiled)."""
    a = REQUEST_ALLOWANCE
    return a["factor"] * a["scoring_states"] * _state_seconds(_entry(profile, "P2", "lr")) + a["overhead_seconds"]


def durations(profile: Mapping[str, Any], graph: G.Graph, slowdown: Mapping[str, float]) -> Dict[str, float]:
    """
    Projected seconds of every node (estimates): the profiled kind scaled by the node's fitting rows
    relative to the profiling pool (never below 1), the conservative M3 factor on GLASS fits and the
    concurrency slowdown of its lane. Requests take the registered allowance.
    """
    per, m3_seen = _kind_seconds(profile)
    per["request"] = request_seconds(profile)
    rows = {s["context"]: s["fitting_rows"] for s in profile["steps"] if s.get("step") == "P1"}
    base = rows[profile["context"]]
    m3 = M3_FACTOR["observed" if m3_seen else "not_observed"]
    out = {}
    for name in graph.order():
        v = graph.nodes.get(name) or graph.requests[name]
        kind = v.kind if name in graph.nodes else "request"
        ratio = max(1.0, rows[v.context] / base)
        lane = v.lane if name in graph.nodes else "parallel"
        out[name] = per[kind] * ratio * (m3 if kind in GLASS_KINDS else 1.0) * \
            slowdown.get("solver" if lane == "solver" else "other", 1.0)
    return out


def simulate(graph: G.Graph, seconds: Mapping[str, float], *, workers: int, solver_workers: int,
             trace: Optional[List[Tuple[float, float, str]]] = None) -> float:
    """
    Makespan of the executor's lane rule (``execution.admit``, as ``run_graph`` applies it) with the given node
    durations; ``trace`` receives every node's (start, end, name).
    """
    from .execution import admit
    done, running, t = set(), [], 0.0
    pending = list(graph.order())
    lane = {n: (graph.nodes[n].lane if n in graph.nodes else "parallel") for n in pending}
    while pending or running:
        ready = [n for n in pending if all(p in done for p in graph.parents(n))]
        started = False
        for n in ready:
            verdict = admit(lane[n], [lane[m] for _, m in running], [lane[r] for r in ready if r != n],
                            workers=workers, solver_workers=solver_workers)
            if verdict == "stop":
                break
            if verdict == "skip":
                continue
            pending.remove(n)
            heapq.heappush(running, (t + seconds[n], n))
            if trace is not None:
                trace.append((t, t + seconds[n], n))
            started = True
        if not running:
            if not started:
                raise ValueError("unschedulable graph")
            continue
        t, n = heapq.heappop(running)
        done.add(n)
    return t


def slowdowns(profile: Mapping[str, Any], workers: int, policy: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Lane slowdowns (estimates from measurements): GLASS cleared in parallel takes its measured slowdown, GLASS
    run alone none; other work takes the LR probe's slowdown from a complete probe of every profiled copy, and
    without one the registered fallback of no parallel gain (W).
    """
    out: Dict[str, Any] = {"solver": 1.0, "other": 1.0, "basis": {}}
    if workers <= 1:
        out["basis"] = {"solver": "one worker", "other": "one worker"}
        return out
    profiled = (profile.get("configuration") or {}).get("workers")

    def measured(probe: str, base: str) -> Optional[float]:
        p3, b = _entry(profile, "P3", probe), _entry(profile, "P2", base)
        if not (p3 and p3.get("status") == "complete" and p3.get("completed_copies") == profiled and _valid(b)):
            return None
        copies = list(p3.get("copies") or [])
        if len(copies) != profiled or not all(_valid(c) for c in copies):
            return None
        return max(1.0, max(float(c["seconds"]) for c in copies) / float(b["seconds"]))
    if policy.get("parallel_glass"):
        out["solver"] = measured("glass", "glass_router") or float(workers)
        out["basis"]["solver"] = "measured (P3 GLASS)"
    else:
        out["basis"]["solver"] = "GLASS alone"
    lr = measured("lr", "lr")
    out["other"] = lr if lr is not None else float(workers)
    out["basis"]["other"] = "measured (P3 LR, at the profiled W)" if lr is not None else \
        "registered fallback: no complete LR probe, no parallel gain assumed (x W)"
    return out


def decide(profile: Mapping[str, Any], *, allocation_hours: float, workers: int,
           current: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """
    The registered decision (``decision`` in the Step 3A registration). Reads timings and identities only.
    ``current`` defaults to the production identity (``current_identity()``): the profile must have been made
    with the production population source and settings, this code and this environment.
    """
    auth = authenticate(profile, current if current is not None else current_identity())
    if not auth["authenticated"]:
        return {"design": None, "authentication": auth,
                "reason": "the profile does not authenticate: " + "; ".join(auth["failures"])}
    suff = sufficiency(profile)
    if not suff["sufficient"]:
        return {"design": None, "authentication": auth, "sufficiency": suff, "reason": suff["disposition"]}
    profiled = int(profile["configuration"]["workers"])
    if not 1 <= int(workers) <= profiled:
        return {"design": None, "authentication": auth, "sufficiency": suff,
                "reason": f"the approved W ({workers}) is outside the profiled configuration (1 to {profiled}): a "
                          "larger W needs a profile at that W"}
    policy = solver_policy(profile, workers)
    if not policy["feasible"]:
        return {"design": None, "authentication": auth, "sufficiency": suff, "policy": policy,
                "reason": policy["reason"]}
    slow = slowdowns(profile, workers, policy)
    projections, deadlines = {}, {}
    for d in G.DESIGNS:
        g = G.build(d)
        secs = durations(profile, g, slow)
        makespan = simulate(g, secs, workers=workers, solver_workers=policy["solver_workers"])
        projections[d] = {"makespan_hours": makespan / 3600, "cpu_hours": sum(secs.values()) / 3600,
                          "with_recovery_hours": makespan * (1 + RESERVES["recovery_share"]) / 3600}
        longest: Dict[str, float] = {}
        for n, v in secs.items():
            kind = g.nodes[n].kind if n in g.nodes else "request"
            longest[kind] = max(longest.get(kind, 0.0), v)
        deadlines[d] = {k: max(4.0 * v, 1800.0) for k, v in longest.items()}
    reserved = sum(v for k, v in RESERVES.items() if k != "recovery_share")
    budget = allocation_hours - reserved
    design = next((d for d in ("excluded_block", "economical") if projections[d]["with_recovery_hours"] <= budget), None)
    return {"design": design, "allocation_hours": allocation_hours, "reserved_hours": reserved,
            "upstream_budget_hours": budget, "workers": workers, "authentication": auth, "sufficiency": suff,
            "policy": policy, "slowdown": slow, "request_seconds": request_seconds(profile),
            "projections": projections, "deadline_seconds": deadlines.get(design),
            "basis": "estimates projected from measured profile timings",
            "reason": (f"{design} fits the upstream budget" if design else
                       "neither design fits the upstream budget: stop; a larger allocation or a registered "
                       "amendment is required, decided without outcomes")}
