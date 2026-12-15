"""
corrected_cascade.step3b
========================
PR 47 Commit 3, Step 3B: execute the sealed excluded-block design on the
training rows with the Step 3A graph, store, executor and fit ledger
(``pr47-step3b-producer-execution`` 1.0.0, ``research_logs/pr47/
step3b_execution_v1.json``, pinned here). Nothing about the graph, the lanes,
the contracts, the store or the resume rule changes: this module plans the run
from the design record, runs bounded sessions and keeps their accounts.

Run
    ``launch`` plans one run (``execution.plan_run``) of the design record's
    graph with its limits (W workers, solver-only GLASS concurrency at the
    recorded solver workers, the per-kind deadlines) and binds the plan to the
    design record, this registration and the code reconciliation; then it runs
    the first session. One Step 3B run exists: a second launch is refused
    (``resume`` continues the first; a new run needs a registered amendment).
Sessions
    ``session`` re-opens the run (code and environment equal the plan), re-reads
    the design record, and runs ``execution.run_graph`` (which re-derives every
    contract before it starts) with the session allocation set to what is left
    of the aggregate upstream allocation (the sum of every earlier session's
    wall seconds, ``journal``). When the aggregate is spent nothing more is
    launched; in-flight nodes finish or reach their deadline; continuing needs
    a new approval (no automatic extension). Every session, finished, stopped
    or interrupted, writes a write-once ``step3b_session_<k>`` record. A session
    that ended without one (power loss) is charged from its last heartbeat plus
    one heartbeat interval when the next session starts.
Progress
    While a session runs, a monitor thread rewrites ``step3b_progress.json``
    (Git-ignored) every ``HEARTBEAT_SECONDS`` and prints one line every
    ``PRINT_SECONDS``: completed, active (with elapsed time and deadline),
    pending, failed (with cause) and blocked nodes, and the allocation used and
    left. ``progress`` reads the same state from another process, read-only.
Unattended operation (Windows)
    The session asks Windows to keep the system awake while it runs
    (``SetThreadExecutionState``), and refuses to start while a process of an
    earlier attempt or session is still alive.

Never: relaxing a constraint, switching the design, raising W or the solver
workers, extending the allocation or switching a procedure after a failed or
infeasible fit. A failed node blocks its descendants only (``run_graph``).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import graph as G

PROCEDURE = "pr47-step3b-producer-execution 1.0.0"
ID, VERSION = "pr47-step3b-producer-execution", "1.0.0"
#: Canonical SHA-256 of ``step3b_execution_v1.json`` (held in ``step3b_pin``, whose text is fixed by it; the
#: registration pins every other Step 3B file); a change needs a new registered version.
from .step3b_pin import SHA256  # noqa: E402
PIN_FILE = "corrected_cascade/step3b_pin.py"


def pin_text(digest: str) -> str:
    """The only admissible content of ``step3b_pin.py`` for ``digest`` (LF line ends)."""
    return ('"""\n'
            "PR 47 Step 3B: the canonical SHA-256 of ``research_logs/pr47/step3b_execution_v1.json``.\n\n"
            "Kept apart so that the registration can pin the LF SHA-256 of every other Step 3B file (its\n"
            "``identities.executed.files``) without a circular hash. This file's content is fixed by the digest it holds:\n"
            "it must equal ``corrected_cascade.step3b.pin_text(SHA256)``.\n"
            '"""\n'
            f'SHA256 = "{digest}"\n')
JOURNAL = "step3b_session"
PROGRESS = "step3b_progress.json"
HEARTBEAT_SECONDS = 30.0
PRINT_SECONDS = 300.0
#: The ledger shape realized fits are reconciled with (the registered settings) and whether the GLASS rule search is
#: scripted (fixtures only: candidate generations and CBC phases are then not observed).
LEDGER_SHAPE = G.Shape()
SCRIPTED_SEARCH = False


class Step3BError(RuntimeError):
    """A Step 3B run cannot be planned, resumed, inspected or sealed."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise Step3BError(message)


def _path() -> Path:
    from upstream_regeneration.records import BANK_ROOT
    return BANK_ROOT / "research_logs" / "pr47" / "step3b_execution_v1.json"


def registration(path: Optional[Path] = None) -> Dict[str, Any]:
    """The Step 3B registration after its pinned canonical digest and identity are checked."""
    from feature_research.research_records import content_digest
    p = Path(path or _path())
    reg = json.loads(p.read_text(encoding="utf-8"))
    digest = content_digest({"registration": reg})
    _require(digest == SHA256, f"{p.name}: canonical SHA-256 {digest} is not the pinned {SHA256}")
    _require((reg.get("id"), reg.get("version")) == (ID, VERSION), "unexpected Step 3B registration identity")
    return reg


def registration_pin() -> Dict[str, Any]:
    return {"id": ID, "version": VERSION, "canonical_sha256": SHA256}


def default_root() -> Path:
    from upstream_regeneration.records import BANK_ROOT
    return BANK_ROOT / "research_logs" / "pr47"


def _now() -> str:
    """The research records' UTC timestamp (``isoformat``, seconds), comparable with attempt records."""
    from feature_research.research_records import _now as now
    return now()


# ---------------------------------------------------------------------------------------------------
# runs and their journal
# ---------------------------------------------------------------------------------------------------
def runs(root: Path) -> List[str]:
    """Step 3B runs under ``root``: plans that carry the Step 3B binding."""
    out = []
    for p in sorted(Path(root).glob("c3_*/plan.json")):
        try:
            if "step3b" in json.loads(p.read_text(encoding="utf-8")):
                out.append(p.parent.name)
        except ValueError:
            continue
    return out


def journal(root: Path, run_id: str) -> List[Dict[str, Any]]:
    """Every session record of a run, in order (authenticated)."""
    from feature_research import research_records as records
    out = []
    for p in sorted(Path(root, run_id).glob(f"{JOURNAL}_*.json"), key=lambda q: int(q.stem.rsplit("_", 1)[1])):
        out.append(records.read_run_record(run_id, p.stem, root=Path(root)))
    return out


def used_seconds(entries: Sequence[Mapping[str, Any]]) -> float:
    return float(sum(float(e.get("wall_seconds", 0.0)) for e in entries))


def _heartbeat(root: Path, run_id: str) -> Optional[Dict[str, Any]]:
    p = Path(root, run_id, PROGRESS)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except ValueError:
        return None


def _write_heartbeat(root: Path, run_id: str, body: Mapping[str, Any]) -> None:
    p = Path(root, run_id, PROGRESS)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(body, indent=1, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def _write_journal(store, k: int, body: Mapping[str, Any]) -> None:
    from feature_research import research_records as records
    from .execution import jsonable
    records.write_run_record(store._run, f"{JOURNAL}_{k}", jsonable(dict(body)))


def pid_alive(pid: Optional[int]) -> bool:
    """Whether a process id is running (Windows: OpenProcess / GetExitCodeProcess; POSIX: signal 0)."""
    if not pid or int(pid) == os.getpid():
        return False
    pid = int(pid)
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                code = wintypes.DWORD()
                ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
                return bool(ok) and code.value == 259                           # STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class KeepAwake:
    """Windows: keep the system awake while a session runs (no effect elsewhere)."""

    def __enter__(self):
        self.active = False
        if os.name == "nt":
            try:
                import ctypes
                self.active = bool(ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001))
            except Exception:
                self.active = False
        return self

    def __exit__(self, *exc):
        if self.active:
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            except Exception:
                pass


# ---------------------------------------------------------------------------------------------------
# status scan (read-only, file-level; the executor's ``statuses`` verifies receipts in full)
# ---------------------------------------------------------------------------------------------------
def scan(root: Path, run_id: str, plan: Mapping[str, Any], *, since_utc: Optional[str] = None) -> Dict[str, Any]:
    """
    Every planned node's state from the store's files: ``completed`` (receipt present), ``failed`` (the latest
    attempt has a failure record), ``active`` (an attempt of this session without either), ``interrupted`` (an
    earlier attempt without either), ``pending``; ``blocked``: descendants of terminal failures.
    """
    from .execution import RETRIABLE
    from .store import NodeStore
    store = NodeStore(Path(root), run_id)
    graph = G.build(plan["design"])
    nodes: Dict[str, Dict[str, Any]] = {}
    for name in graph.order():
        d = store.node_dir(name)
        if store.receipt_path(name).is_file():
            nodes[name] = {"state": "completed"}
            continue
        attempts = store._attempts(name)
        if not attempts:
            nodes[name] = {"state": "pending"}
            continue
        last = attempts[-1]
        try:
            start = json.loads((d / f"attempt_{last}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            start = {}
        failed = d / f"attempt_{last}.failed.json"
        if failed.is_file():
            try:
                f = json.loads(failed.read_text(encoding="utf-8"))
            except ValueError:
                f = {"cause": "unreadable"}
            nodes[name] = {"state": "failed" if f.get("cause") not in RETRIABLE else "retry", "cause": f.get("cause"),
                           "error": str(f.get("error", ""))[:400], "attempt": last}
            continue
        mine = since_utc is not None and str(start.get("started_utc", "")) >= since_utc
        nodes[name] = {"state": "active" if mine else "interrupted", "attempt": last, "pid": start.get("pid"),
                       "started_utc": start.get("started_utc")}
    terminal = [n for n, v in nodes.items() if v["state"] == "failed"]
    blocked = set()
    for n in terminal:
        blocked |= set(graph.descendants(n))
    for n in blocked:
        if nodes[n]["state"] in ("pending", "interrupted", "retry"):
            nodes[n]["state"] = "blocked"
    counts: Dict[str, int] = {}
    for v in nodes.values():
        counts[v["state"]] = counts.get(v["state"], 0) + 1
    return {"nodes": nodes, "counts": dict(sorted(counts.items())), "total": len(nodes),
            "failed": {n: {k: v[k] for k in ("cause", "error", "attempt")} for n, v in nodes.items()
                       if v["state"] == "failed"},
            "blocked_by": {n: sorted(set(graph.descendants(n)) & blocked) for n in terminal}}


def sealed(root: Path, run_id: str) -> bool:
    """Whether the run has a stream seal record (then no session may run: the seal is final)."""
    from .streams import RECORD
    return Path(root, run_id, f"{RECORD}.json").exists() or Path(root, run_id, f"{RECORD}.json.sha256").exists()


def next_step(snap: Mapping[str, Any], running: bool) -> Dict[str, str]:
    """
    What the operator does next: ``wait`` (a session is running), ``resume`` (nodes can still run and the
    allocation is not spent), ``seal`` (every node completed) or ``review`` (nothing more can run: terminal
    failures block the rest, or the allocation is spent; the partial streams are sealed after review).
    """
    c, total = snap["counts"], snap["total"]
    left = float(snap["allocation"]["remaining_seconds"])
    if running:
        return {"action": "wait", "reason": "a session is running"}
    if c.get("completed", 0) == total:
        return {"action": "seal", "reason": "every node completed"}
    runnable = sum(c.get(k, 0) for k in ("pending", "retry", "interrupted", "active"))
    if runnable and left > 0:
        return {"action": "resume", "reason": f"{runnable} nodes can still run; {left / 3600:.2f} h of the "
                                              "allocation remain"}
    why = (f"the allocation is spent with {runnable} nodes unrun" if runnable
           else "every remaining node depends on a terminal failure")
    return {"action": "review", "reason": f"{why}; review the failures, then seal the partial streams"}


def _kind(name: str, plan: Mapping[str, Any]) -> str:
    return "request" if name in plan.get("requests", []) else name.split(".", 1)[1]


def snapshot(root: Path, run_id: str, plan: Mapping[str, Any], *, session: Optional[int] = None,
             session_started_utc: Optional[str] = None, session_started: Optional[float] = None,
             used_before: float = 0.0) -> Dict[str, Any]:
    """What the heartbeat and ``progress`` report."""
    s = scan(root, run_id, plan, since_utc=session_started_utc)
    budget = float(plan["step3b"]["upstream_allocation_seconds"])
    elapsed = (perf_counter() - session_started) if session_started is not None else 0.0
    deadlines = plan["limits"]["deadline_seconds"]
    now = datetime.now(timezone.utc)
    active = []
    for n, v in s["nodes"].items():
        if v["state"] == "active":
            try:
                age = (now - datetime.fromisoformat(v["started_utc"])).total_seconds()
            except (TypeError, ValueError):
                age = None
            active.append({"node": n, "attempt": v["attempt"], "elapsed_seconds": age,
                           "deadline_seconds": deadlines.get(_kind(n, plan))})
    return {"run_id": run_id, "session": session, "pid": os.getpid(), "session_started_utc": session_started_utc,
            "heartbeat_utc": _now(), "session_elapsed_seconds": round(elapsed, 1),
            "allocation": {"upstream_seconds": budget, "used_seconds": round(used_before + elapsed, 1),
                           "remaining_seconds": round(budget - used_before - elapsed, 1)},
            "counts": s["counts"], "total": s["total"], "active": active, "failed": s["failed"],
            "blocked_by": s["blocked_by"]}


def _line(snap: Mapping[str, Any]) -> str:
    def hms(x):
        x = int(max(0, x or 0))
        return f"{x // 3600}:{x % 3600 // 60:02d}:{x % 60:02d}"
    c, a = snap["counts"], snap["allocation"]
    act = ", ".join(f"{x['node']} {hms(x['elapsed_seconds'])}/{hms(x['deadline_seconds'])}" for x in snap["active"])
    return (f"[step3b] session {hms(snap['session_elapsed_seconds'])} | allocation used {a['used_seconds'] / 3600:.2f} "
            f"of {a['upstream_seconds'] / 3600:.1f} h | completed {c.get('completed', 0)}/{snap['total']} | "
            f"failed {c.get('failed', 0)} | blocked {c.get('blocked', 0)} | pending {c.get('pending', 0)} | "
            f"active: {act or '-'}")


class Monitor(threading.Thread):
    """The session's heartbeat (file every ``HEARTBEAT_SECONDS``, line every ``PRINT_SECONDS``); reads only."""

    def __init__(self, root: Path, run_id: str, plan: Mapping[str, Any], *, session: int, started_utc: str,
                 started: float, used_before: float, heartbeat: float = HEARTBEAT_SECONDS,
                 every: float = PRINT_SECONDS, stream=None):
        super().__init__(daemon=True, name="step3b-monitor")
        self.args = (root, run_id, plan)
        self.kw = dict(session=session, session_started_utc=started_utc, session_started=started,
                       used_before=used_before)
        self.heartbeat, self.every, self.stream = heartbeat, every, stream or sys.stderr
        self.stop_event = threading.Event()
        self.last: Optional[Dict[str, Any]] = None

    def beat(self, *, final: Optional[str] = None) -> Optional[Dict[str, Any]]:
        try:
            snap = snapshot(*self.args, **self.kw)
            if final is not None:
                snap["final"] = final
            _write_heartbeat(self.args[0], self.args[1], snap)
            self.last = snap
            return snap
        except Exception as exc:                      # the monitor never stops a session
            print(f"[step3b] monitor: {type(exc).__name__}: {exc}", file=self.stream)
            return None

    def run(self) -> None:
        last_print = -1e18
        while not self.stop_event.wait(self.heartbeat if self.last is not None else 0.0):
            snap = self.beat()
            if snap is not None and perf_counter() - last_print >= self.every:
                print(_line(snap), file=self.stream, flush=True)
                last_print = perf_counter()

    def stop(self, final: str) -> Optional[Dict[str, Any]]:
        self.stop_event.set()
        self.join(timeout=60)
        return self.beat(final=final)


# ---------------------------------------------------------------------------------------------------
# plan, sessions, progress
# ---------------------------------------------------------------------------------------------------
def _bound(plan: Mapping[str, Any], rec: Mapping[str, Any], code: Mapping[str, Any]) -> None:
    from . import design
    b = plan.get("step3b") or {}
    _require(b.get("registration") == registration_pin(), "the run was planned under another Step 3B registration")
    _require(b.get("design") == design.pin(rec), "the run was planned under another design record")
    _require(plan.get("design") == rec["design"], "the run's graph is not the sealed design")
    lim = rec["limits"]
    _require(plan["limits"]["workers"] == lim["workers"] and plan["limits"]["solver_workers"] == lim["solver_workers"]
             and plan["limits"]["deadline_seconds"] == lim["deadline_seconds"],
             "the run's limits are not the design record's")
    _require(float(b.get("upstream_allocation_seconds", -1)) == float(lim["upstream_allocation_seconds"]),
             "the run's aggregate allocation is not the design record's")
    # planned under this code, or (a run under the registered recovery) under the executed code this tree reconciles to
    _require(code["reconciled"] and b.get("code_sha256") in (code["current_code_sha256"],
                                                             code.get("executed_code_sha256")),
             "the code is not the code the run was planned with")


def launch(root: Optional[Path] = None, *, run_id: Optional[str] = None, source: Optional[str] = None,
           settings: Optional[str] = None, names: Optional[Sequence[str]] = None,
           current: Optional[Mapping[str, Any]] = None, design_rec: Optional[Mapping[str, Any]] = None,
           code: Optional[Mapping[str, Any]] = None, **session_kw) -> Dict[str, Any]:
    """Plan the single Step 3B run from the design record and run its first session."""
    from feature_research.research_records import new_run_id
    from . import design, execution as EX
    root = Path(root or default_root())
    registration()
    _require(not runs(root), f"a Step 3B run already exists ({', '.join(runs(root))}): resume it; a new run needs "
                             "a registered amendment")
    code = dict(code or design.code_reconciliation())
    _require(code["reconciled"], "the code is not the decided code plus the registered Step 3B files")
    rec = dict(design_rec or design.read(root, current=current, code=code))
    graph = G.build(rec["design"])
    _require(len(graph.nodes) == rec["graph"]["nodes"] and len(graph.requests) == rec["graph"]["requests"],
             "the graph differs from the design record")
    lim = design.limits(rec)
    run_id = run_id or new_run_id(3)
    extra = {"step3b": {"procedure": PROCEDURE, "registration": registration_pin(), "design": design.pin(rec),
                        "upstream_allocation_seconds": float(rec["limits"]["upstream_allocation_seconds"]),
                        "code_sha256": code["current_code_sha256"],
                        "code_reconciliation": {k: v for k, v in code.items() if k != "changed_files_differ"},
                        "identities": rec["identities"]}}
    EX.plan_run(graph, root=root, run_id=run_id, source=source or EX.PRODUCTION_SOURCE,
                settings=settings or EX.PRODUCTION_SETTINGS, limits=lim, extra=extra)
    print(f"[step3b] planned run {run_id}: {len(graph.nodes)} nodes, {len(graph.requests)} requests "
          f"({rec['design']}, W={lim.workers}, solver workers {lim.solver_workers})", file=sys.stderr, flush=True)
    out = session(root, run_id, names=names, current=current, design_rec=rec, code=code, **session_kw)
    return {"run_id": run_id, "planned": True, **out}


def _recover_unclosed(store, root: Path, run_id: str, entries: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Charge a session that ended without its record (from its last heartbeat plus one interval)."""
    hb = _heartbeat(root, run_id)
    if not hb or hb.get("session") is None or hb.get("final"):
        return None
    k = int(hb["session"])
    if any(int(e.get("session", -1)) == k for e in entries):
        return None
    _require(not pid_alive(hb.get("pid")), f"session {k} (pid {hb.get('pid')}) is still running")
    body = {"session": k, "outcome": "unclosed", "started_utc": hb.get("session_started_utc"),
            "ended_utc": hb.get("heartbeat_utc"),
            "wall_seconds": float(hb.get("session_elapsed_seconds") or 0.0) + HEARTBEAT_SECONDS,
            "charged": "last heartbeat plus one heartbeat interval (the session ended without its record)",
            "last_heartbeat": hb}
    _write_journal(store, k, body)
    return body


def session(root: Optional[Path], run_id: str, *, names: Optional[Sequence[str]] = None,
            current: Optional[Mapping[str, Any]] = None, design_rec: Optional[Mapping[str, Any]] = None,
            code: Optional[Mapping[str, Any]] = None, heartbeat: float = HEARTBEAT_SECONDS,
            every: float = PRINT_SECONDS, stop_after: Optional[int] = None) -> Dict[str, Any]:
    """One bounded session of the run (also ``resume``)."""
    from . import design, execution as EX
    from .store import NodeStore
    root = Path(root or default_root())
    registration()
    _require(not sealed(root, run_id), f"{run_id} is sealed (step3b_streams): its numerical execution is closed")
    _require(not Path(root, run_id, "recovery_plan.json").exists(),
             f"{run_id} is under the registered recovery: continue it with --recover, never an ordinary resume")
    store = NodeStore(root, run_id)
    plan = store.reopen()                               # strict: an ordinary resume needs the recorded code exactly
    _require("step3b" in plan, f"{run_id} is not a Step 3B run")
    code = dict(code or design.code_reconciliation())
    rec = dict(design_rec or design.read(root, current=current, code=code))
    _bound(plan, rec, code)
    _require(plan["code_sha256"] == code["current_code_sha256"],
             f"{run_id} was executed under {plan['code_sha256'][:12]}...; this tree adds the registered recovery "
             "layer: only --recover may continue it")
    entries = journal(root, run_id)
    recovered = _recover_unclosed(store, root, run_id, entries)
    if recovered:
        entries = journal(root, run_id)
    hb = _heartbeat(root, run_id)
    _require(not (hb and not hb.get("final") and pid_alive(hb.get("pid"))),
             f"another session (pid {hb and hb.get('pid')}) of {run_id} is running")
    s = scan(root, run_id, plan)
    alive = [(n, v.get("pid")) for n, v in s["nodes"].items() if v["state"] == "interrupted" and pid_alive(v.get("pid"))]
    _require(not alive, f"processes of earlier attempts are still running: {alive[:5]}; stop them first")
    budget = float(plan["step3b"]["upstream_allocation_seconds"])
    used = used_seconds(entries)
    remaining = budget - used
    k = 1 + max([int(e.get("session", 0)) for e in entries] or [0])
    _require(remaining > 0, f"the aggregate upstream allocation is spent ({used / 3600:.2f} of {budget / 3600:.1f} h): "
                            "continuing needs a new approval")
    lim = design.limits(rec)
    lim.allocation_seconds = remaining
    graph = G.build(plan["design"])
    started_utc, started = _now(), perf_counter()
    mon = Monitor(root, run_id, plan, session=k, started_utc=started_utc, started=started, used_before=used,
                  heartbeat=heartbeat, every=every)
    print(f"[step3b] {run_id} session {k}: allocation left {remaining / 3600:.2f} of {budget / 3600:.1f} h",
          file=sys.stderr, flush=True)
    outcome, summary, error = "finished", None, None
    with KeepAwake() as awake:
        mon.start()
        try:
            summary = EX.run_graph(graph, root=root, run_id=run_id, limits=lim, names=names, stop_after=stop_after)
            spent = perf_counter() - started >= remaining
            outcome = ("complete" if summary["complete"] else "allocation_spent" if spent and summary.get("not_run")
                       else "failures" if summary.get("failed") else "incomplete")
        except KeyboardInterrupt:
            outcome, error = "interrupted", "interrupted by the operator"
        except BaseException as exc:
            outcome, error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            wall = perf_counter() - started
            final = mon.stop(outcome)
            body = {"session": k, "outcome": outcome, "error": error, "started_utc": started_utc, "ended_utc": _now(),
                    "wall_seconds": round(wall, 3), "allocation_before_seconds": round(remaining, 3),
                    "allocation_after_seconds": round(remaining - wall, 3), "keep_awake": bool(awake.active),
                    "recovered_unclosed": recovered and recovered["session"],
                    "summary": summary, "final_state": final and {kk: final[kk] for kk in ("counts", "failed",
                                                                                         "blocked_by")}}
            _write_journal(store, k, body)
    if outcome == "interrupted":
        raise KeyboardInterrupt
    if outcome == "failed":
        raise Step3BError(f"session {k} stopped: {error}")
    return {"run_id": run_id, "session": k, "outcome": outcome, "wall_seconds": round(wall, 1),
            "allocation_used_seconds": round(used + wall, 1), "allocation_left_seconds": round(remaining - wall, 1),
            "counts": final and final["counts"], "failed": final and final["failed"],
            "blocked_by": final and final["blocked_by"], "complete": bool(summary and summary["complete"])}


def find_run(root: Optional[Path] = None, run_id: Optional[str] = None) -> str:
    root = Path(root or default_root())
    if run_id:
        return run_id
    all_runs = runs(root)
    _require(len(all_runs) == 1, f"expected one Step 3B run under {root}, found {all_runs}")
    return all_runs[0]


def progress(root: Optional[Path] = None, run_id: Optional[str] = None, *, ledger: bool = True) -> Dict[str, Any]:
    """Read-only: the run's state, allocation, failures with causes, blocked dependents and realized ledger."""
    from feature_research import research_records as records
    root = Path(root or default_root())
    run_id = find_run(root, run_id)
    plan = records.read_run_record(run_id, "plan", root=root)
    entries = journal(root, run_id)
    hb = _heartbeat(root, run_id)
    running = bool(hb and not hb.get("final") and pid_alive(hb.get("pid")))
    snap = snapshot(root, run_id, plan, session_started_utc=hb.get("session_started_utc") if running else None,
                    used_before=used_seconds(entries))
    if running:
        snap["allocation"] = hb["allocation"]
        snap["session"] = hb.get("session")
    out = {"run_id": run_id, "design": plan["design"], "session_running": running,
           "heartbeat_utc": hb and hb.get("heartbeat_utc"), "sessions": [
               {k: e.get(k) for k in ("session", "outcome", "started_utc", "ended_utc", "wall_seconds", "error")}
               for e in entries], **{k: snap[k] for k in ("allocation", "counts", "total", "active", "failed",
                                                         "blocked_by")},
           "next": ({"action": "sealed", "reason": "the streams are sealed; the run is closed"}
                    if sealed(root, run_id) else next_step(snap, running))}
    if ledger:
        out["realized"] = realized(root, run_id, plan)
    return out


def realized(root: Path, run_id: str, plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Realized trainer calls of the completed nodes (receipts' meters) against the ledger's bounds."""
    shape = LEDGER_SHAPE
    total = {c: 0 for c in G.CATEGORIES}
    outside, seconds = {}, {}
    recovered: Dict[str, Any] = {}
    for p in [*Path(root, run_id).glob("node_*.json"), *Path(root, run_id).glob("recovered_*.json")]:
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        rec = d.get("record") or {}
        kind = rec.get("kind")
        if kind is None or "meter" not in rec:
            continue
        got = G.measured(kind, rec["meter"])
        for c in G.CATEGORIES:
            total[c] += got[c]
        if p.name.startswith("recovered_"):
            # the registered bounds, with the phases authenticated R2 proofs omitted added back (recovery.ledger)
            from . import recovery
            led = recovery.ledger(kind, rec, shape, scripted_search=SCRIPTED_SEARCH)
            bad = led["outside"]
            recovered[d["node"]] = {"kind": kind, "calls": got, "accounting": led["accounting"],
                                    "seconds": rec.get("seconds")}
        else:
            bad = G.reconcile(kind, rec["meter"], shape, scripted_search=SCRIPTED_SEARCH)
        if bad:
            outside[d["node"]] = bad
        seconds[kind] = round(seconds.get(kind, 0.0) + float(rec.get("seconds", 0.0)), 3)
    out = {"calls": total, "outside_ledger": outside, "node_seconds_by_kind": seconds}
    if recovered:
        out["recovered"] = recovered
    return out
