"""
corrected_cascade.glass_continuation
====================================
Step 3A revision 4: the registered GLASS-only profiling continuation
(``pr47-step3a-glass-continuation 1.0.0``, ``profiling.continuation`` in the
Step 3A registration) and the decision on the composed profile.

The first profiling attempt, ``c3_20261210_160315`` (procedure
``pr47-step3a-profiling 1.0.0 revision 2``, registration revision 3), is
kept as it is: it is legitimate evidence that the registered GLASS
configuration was infeasible on the corrected inputs, and its other
observations (21 pools, ten P2 node kinds, the P3 LR probe) are valid timing
observations of procedures the amendment does not touch. The continuation
measures only what that attempt could not: P2 ``glass_router``, P2
``glass_crossfit`` (fold 0) and P3 ``glass`` (W copies at the base W), with
the profile's own functions (``profiling._glass_status``, ``_timed``,
``Progress``, ``concurrency``), limits and permitted outputs, under the
amended GLASS configuration. It runs only after an accepted feasibility
validation (``feasibility``), and it neither counts as nor consumes the
base procedure's single repeat.

The decision composes the two records (``compose``): the base record's
steps with the three GLASS steps replaced by the continuation's. It is
taken only when the composition reconciles (``reconcile``):

* the base record is the registered one (run id, content digest,
  procedure, registration, code) and authenticates as the profile did;
* the continuation was made under the current registration, code,
  environment and population, at the base W, on the same hardware, with
  the profile's limits and outputs, after the registered validation;
* code: the current code differs from the profiled code only in the
  registered files (``CHANGED`` with their profiled LF SHA-256, ``ADDED``):
  re-deriving the code identity with those substitutions reproduces the
  base record's ``code_sha256`` (the profile harness ``profiling.py``,
  ``execution.py`` and ``graph.py`` are unchanged);
* configuration: every retained kind's settings section equals its section
  in the profiled code (``RETAINED_SECTIONS``), apart from the amendment
  reference the router sections now carry.

The profile's own decision rule (``profiling.decide``) then runs on the
composed profile, authenticated against the reconciled identity (the base
record's registration and code), never against identities it does not have.
"""

from __future__ import annotations

import copy
import hashlib
import queue as queue_module
import traceback
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import graph as G
from . import profiling as P

PROCEDURE = "pr47-step3a-glass-continuation 1.0.0"
RECORD = "step3a_glass_continuation"
#: The registered base record: the first profiling attempt (insufficient: GLASS infeasible in Pass 1).
BASE = {"run_id": "c3_20261210_160315",
        "content_sha256": "d470da08bd11348e1ed20772da9f031f37b4fe029672e9e39d2422b7b0a3801b",
        "procedure": "pr47-step3a-profiling 1.0.0 revision 2",
        "registration": "c338b041b7a1854e3c15f61e9664648790a78c08781d78e5df3e0308df5d668a",
        "code_sha256": "2f40cb717d9581d6ca6f58eb2dedf4f71dc6bd8a5067813eaaa5a8ec6b6e0152"}
#: The steps the continuation supersedes (the three GLASS steps); every other base step is retained.
SUPERSEDED = (("P2", "glass_router"), ("P2", "glass_crossfit"), ("P3", "glass"))
#: Code files of the current tree that differ from the profiled code, with their LF SHA-256 in it.
CHANGED = {
    "corrected_cascade/__main__.py": "f31b310c33a828ee4960542acffd9de24a13064a165517e072f9d4df0865b07d",
    "corrected_cascade/registration.py": "3c701c0f81bc3e0d8e9ddf4bf3959ae64e1571181d7284effbc6a40802a48f7e",
    "corrected_cascade/stage2.py": "8a716e4142fb4cd782fe2f613718719664ca3d9205ec310ca7d80cd9d5519c65",
    "corrected_cascade/step3a.py": "d0ff4048da4318925254c8e863cffdb05bb4bf76bf755741457f6e4d8c2a5484",
}
#: Code files the profiled code did not have.
ADDED = ("corrected_cascade/amendment.py", "corrected_cascade/feasibility.py", "corrected_cascade/glass_continuation.py")
#: Settings-section digests (``graph.digest``) of the retained kinds in the profiled code.
RETAINED_SECTIONS = {
    "pool": "d4529e785d19ef8400b4f7b4094058beff6e7669f8d65de411586cd76e6a4ce9",
    "stage3_block": "2e9b120711915afa3bd63c707f106060e6c1b99f6d7279185b2cfd98bdba3b5b",
    "lr": "1d30267b2cadfae120f2d1b5ccfaf145deb85f8e56c225a77ccce6fac4bbbbd8",
    "mlp": "22d33a77df05eb3ad875951bde69065c37226b900e318edbb445c5dd68c48a81",
    "rf_crossfit": "0a6a8f126096a043c072ac6e5aea3f6b8ae716b9143d5b288bf9c13fc51cf505",
    "rf_router": "0a6a8f126096a043c072ac6e5aea3f6b8ae716b9143d5b288bf9c13fc51cf505",
    "ebm_lock": "507aec19ac3a86ac6ea86242aaba1180cfabd2f154c4080628c27213585e63ed",
    "ebm_producer": "507aec19ac3a86ac6ea86242aaba1180cfabd2f154c4080628c27213585e63ed",
    "xgb_lock": "fff08ba800707b985044d4862822d92aa23e461c6e54e747b90fa4be0d941af0",
    "xgb_producer": "cfada6f41a748fe87a73c819d38ae0b13263370239b46fabef2dc71b3c670950",
}
#: The amendment reference the router sections carry (removed before they are compared).
AMENDMENT_KEY = ("stage2", "amendments")
#: Hardware fields a continuation must share with the base record (free memory and disk vary).
HARDWARE = ("logical_cores", "physical_cores", "memory_bytes", "machine", "processor")


# ---------------------------------------------------------------------------------------------------
# reconciliation of code and configuration identities
# ---------------------------------------------------------------------------------------------------
def profiled_code_sha256(root: Optional[Path] = None, roots=G.CODE_ROOTS) -> str:
    """``graph.code_sha256`` of this tree with each ``CHANGED`` file's profiled digest and without ``ADDED``."""
    from upstream_regeneration.records import BANK_ROOT, file_sha256_lf
    root = Path(root or BANK_ROOT)
    files = sorted({p for top in roots for p in (root / top).rglob("*.py") if "__pycache__" not in p.parts})
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel in ADDED:
            continue
        h.update(rel.encode("utf-8") + b"\0")
        h.update(bytes.fromhex(CHANGED.get(rel) or file_sha256_lf(p)))
    return h.hexdigest()


def code_reconciliation(root: Optional[Path] = None) -> Dict[str, Any]:
    """Whether the current code differs from the profiled code only in the registered files."""
    from upstream_regeneration.records import BANK_ROOT, file_sha256_lf
    root = Path(root or BANK_ROOT)
    got = profiled_code_sha256(root)
    present = {rel: (root / rel).is_file() for rel in (*CHANGED, *ADDED)}
    changed = {rel: file_sha256_lf(root / rel) != digest for rel, digest in CHANGED.items() if present[rel]}
    ok = got == BASE["code_sha256"] and all(present.values())
    return {"reconciled": ok, "profiled_code_sha256": got, "base_code_sha256": BASE["code_sha256"],
            "current_code_sha256": G.code_sha256(root), "changed": sorted(CHANGED), "added": list(ADDED),
            "changed_files_differ": changed}


def _strip(section: Mapping[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(dict(section))
    outer, inner = AMENDMENT_KEY
    if isinstance(out.get(outer), dict):
        out[outer].pop(inner, None)
    return out


def section_digests(description: Mapping[str, Any]) -> Dict[str, str]:
    """Digest of every kind's settings section, the amendment reference removed."""
    return {k: G.digest(_strip(v)) for k, v in description.items() if isinstance(v, Mapping)}


def retained_kinds() -> List[str]:
    """Node kinds whose base observations the composition keeps."""
    sup = {k for _, k in SUPERSEDED}
    return [k for k in G.KINDS if k not in sup]


def settings_reconciliation(description: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Every retained kind's current settings section against its profiled section."""
    from . import execution as EX
    description = description if description is not None else EX.registered_settings().describe
    got = section_digests(description)
    differ = sorted(k for k in retained_kinds() if got.get(k) != RETAINED_SECTIONS.get(k))
    amended = sorted(k for k, v in description.items() if isinstance(v, Mapping)
                     and AMENDMENT_KEY[1] in (v.get(AMENDMENT_KEY[0]) or {}))
    return {"reconciled": not differ and bool(RETAINED_SECTIONS), "differ": differ, "sections": got,
            "carry_amendment": amended}


# ---------------------------------------------------------------------------------------------------
# the continuation run
# ---------------------------------------------------------------------------------------------------
def _glass_worker(source: str, settings_spec: str, context: str, events) -> None:
    """Spawned: the pool, then the two serial GLASS steps of P2, timed as ``serial_bundle`` times them."""
    import sys
    from . import execution as EX
    EX.own_process_group()
    sys.stdout = sys.stderr
    emit = events.put
    try:
        with EX.worker_environment():
            settings = EX.load_callable(settings_spec)()
            pop = EX.load_callable(source)()
            emit({"event": "population", "identity": dict(pop.identity)})
            from shared.features.fitting import FittingPool
            m = G.contexts_for(context).mask(pop.fold)
            pool = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline, label=context)
            for kind in P.GLASS_KINDS:
                emit({"event": "start", "step": "P2", "kind": kind})
                entry: Dict[str, Any] = {"step": "P2", "context": context, "kind": kind}
                try:
                    value, t = P._timed(P._glass_status, pool, settings, None if kind == "glass_router" else 0,
                                        progress=P.Progress(emit, "P2", kind))
                    entry.update(t, status=value["status"], m3=value["m3"])
                    if kind == "glass_crossfit":
                        entry["note"] = "first cross-fit fold only (one of five identical-procedure GLASS fits)"
                except EX.NotAccepted as exc:
                    entry.update(status="not_accepted", error=str(exc)[:500])
                except Exception as exc:
                    entry.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:500])
                emit({"event": "entry", "entry": P._permitted(entry)})
        emit({"event": "end"})
    except BaseException as exc:
        emit({"event": "error", "error": f"{type(exc).__name__}: {exc}"[:500]})
        raise


def _supervise_glass(sup: "P.Supervisor", *, source: str, settings_spec: str, context: str, start: float,
                     body: Dict[str, Any]) -> Optional[str]:
    """The serial GLASS steps under the profile's limits (``profiling._supervise_serial``'s rule)."""
    events = sup.ctx.Queue()
    proc = sup.spawn(_glass_worker, (source, settings_spec, context, events))
    current = {"step": "P2", "kind": "pool", "t0": perf_counter(), "limit": P._bounded("P1", None, start)}
    progress: Optional[Dict[str, Any]] = None
    try:
        while True:
            if perf_counter() - current["t0"] > current["limit"]:
                sup.stop(proc)
                note = f"exceeded its limit of {current['limit']:.0f} s (registered step limit, bounded by the total)"
                body["steps"].append(P._halted(current, progress, "timed_out", context, note))
                return f"{current['step']} {current['kind']}: {note}"
            try:
                msg = events.get(timeout=P.POLL_SECONDS)
            except queue_module.Empty:
                if not proc.is_alive():
                    sup.stop(proc)
                    note = f"the profiling worker ended without finishing (exit code {proc.exitcode})"
                    body["steps"].append(P._halted(current, progress, "crashed", context, note))
                    return f"{current['step']} {current['kind']}: {note}"
                continue
            event = msg.get("event")
            if event == "population":
                body["population"] = msg["identity"]
            elif event == "start":
                current = {"step": msg["step"], "kind": msg["kind"], "t0": perf_counter(),
                           "limit": P._bounded(msg["step"], msg["kind"], start)}
                progress = None
            elif event == "progress":
                progress = msg
            elif event == "entry":
                body["steps"].append(P._permitted(msg["entry"]))
            elif event == "error":
                sup.stop(proc)
                note = f"the profiling worker failed: {msg.get('error')}"
                body["steps"].append(P._halted(current, progress, "failed", context, note))
                return f"{current['step']} {current['kind']}: {note}"
            elif event == "end":
                proc.join()
                return None
    except BaseException:
        sup.stop(proc)
        body["steps"].append(P._halted(current, progress, "interrupted", context, "the run was interrupted"))
        raise


def read_base(root: Path) -> Dict[str, Any]:
    """The registered base record (sidecar and content digest checked by ``read_run_record``), pinned."""
    from feature_research import research_records as records
    rec = records.read_run_record(BASE["run_id"], P.RECORD, root=Path(root))
    got = {"run_id": (rec.get("run") or {}).get("run_id"), "content_sha256": rec.get("content_sha256"),
           "procedure": rec.get("procedure"), "registration": rec.get("registration"),
           "code_sha256": rec.get("code_sha256")}
    if got != BASE:
        raise records.RecordError(f"the base profiling record is not the registered one: {got}")
    return rec


def run(*, root: Path, source: str = None, settings_spec: str = None, write: bool = True,
        context: str = P.PROFILE_CONTEXT, validation: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The registered continuation; writes ``<root>/c3_<ts>/step3a_glass_continuation.json``, complete or not."""
    from feature_research import research_records as records
    from . import execution as EX, preflight, step3a
    source = source or EX.PRODUCTION_SOURCE
    settings_spec = settings_spec or EX.PRODUCTION_SETTINGS
    base = read_base(root)
    workers = int(base["configuration"]["workers"])
    start = perf_counter()
    body: Dict[str, Any] = {
        "procedure": PROCEDURE, "registration": step3a.EXECUTION_SHA256, "context": context,
        "base": {"run_id": BASE["run_id"], "content_sha256": BASE["content_sha256"]},
        "validation": dict(validation) if validation else None,
        "superseded": [list(s) for s in SUPERSEDED],
        "configuration": {"workers": workers, "worker_env": dict(EX.WORKER_ENV), "start_method": "spawn",
                          "source": source, "settings": settings_spec},
        "limits": dict(P.LIMITS), "glass_step_fits": P.GLASS_STEP_FITS, "permitted": list(P.PERMITTED),
        "meter_details": list(P.METER_DETAILS), "code_sha256": G.code_sha256(), "node_environment": G.environment(),
        "hardware": preflight.hardware(root), "steps": []}
    sup = P.Supervisor()
    status, reason, interrupted = "complete", None, False
    try:
        reason = _supervise_glass(sup, source=source, settings_spec=settings_spec, context=context, start=start,
                                  body=body)
        if reason is None and workers > 1:
            serial = P._entry(body, "P2", "glass_router")
            if not P._valid(serial) or serial.get("status") not in P._accepted():
                body["steps"].append(P._permitted({"step": "P3", "kind": "glass", "context": context,
                                                   "status": "skipped", "expected_copies": workers,
                                                   "completed_copies": 0,
                                                   "note": "no valid accepted serial glass_router observation to compare"}))
            else:
                limit = P._bounded("P3", "glass", start)
                p3 = P.concurrency("glass", workers, source=source, settings_spec=settings_spec, context=context,
                                   limit=limit, sup=sup, into=body["steps"])
                body["steps"].append(p3)
                if p3["status"] == "timed_out":
                    reason = f"P3 glass: exceeded its limit of {limit:.0f} s (registered step limit, bounded by the total)"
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
    body["sufficiency"] = P.sufficiency(compose(base, body))        # recorded for review; decide recomputes it
    if write:
        run_obj = records.start_run(commit=3, seeds={"outer_blocks": G.OUTER_SEED}, root=Path(root),
                                    notebook="corrected_cascade --profile-glass",
                                    code_files=("corrected_cascade/glass_continuation.py",
                                                "corrected_cascade/profiling.py", "corrected_cascade/stage2.py"))
        records.write_run_record(run_obj, RECORD, body)
        body["run_id"] = run_obj.run_id
    if interrupted:
        raise KeyboardInterrupt
    return body


def prior(root: Path) -> List[Dict[str, Any]]:
    """Earlier continuations under ``root`` (the registered repeat rule counts them)."""
    from feature_research import research_records as records
    out = []
    for path in sorted(Path(root).glob("c3_*/" + RECORD + ".json")):
        try:
            rec = records.read_run_record(path.parent.name, RECORD, root=Path(root))
            out.append({"run_id": path.parent.name, "complete": bool(rec.get("complete")),
                        "sufficient": bool((rec.get("sufficiency") or {}).get("sufficient"))})
        except Exception as exc:
            out.append({"run_id": path.parent.name, "complete": False, "sufficient": False, "error": str(exc)[:200]})
    return out


def may_continue(earlier: List[Mapping[str, Any]]) -> Tuple[bool, str]:
    """The registered repeat rule: one continuation, repeated once only if the composed profile was insufficient."""
    if not earlier:
        return True, "first continuation"
    if len(earlier) == 1 and not earlier[0]["sufficient"]:
        return True, f"the registered single repeat of the insufficient continuation {earlier[0]['run_id']}"
    return False, (f"{len(earlier)} continuation(s) exist ({', '.join(e['run_id'] for e in earlier)}): one repeat "
                   "of an insufficient continuation only; decide on the existing one or register an amendment")


# ---------------------------------------------------------------------------------------------------
# composition, reconciliation and the decision
# ---------------------------------------------------------------------------------------------------
def compose(base: Mapping[str, Any], cont: Mapping[str, Any]) -> Dict[str, Any]:
    """The base record's steps with the superseded GLASS steps replaced by the continuation's."""
    keep = [copy.deepcopy(s) for s in base.get("steps") or [] if (s.get("step"), s.get("kind")) not in SUPERSEDED]
    new = [copy.deepcopy(s) for s in cont.get("steps") or [] if (s.get("step"), s.get("kind")) in SUPERSEDED]
    out = {k: copy.deepcopy(base.get(k)) for k in ("procedure", "registration", "context", "configuration", "limits",
                                                   "glass_step_fits", "permitted", "meter_details", "code_sha256",
                                                   "node_environment", "population", "hardware")}
    out.update(steps=keep + new, complete=bool(base.get("complete")) and bool(cont.get("complete")),
               attempt={"base": copy.deepcopy(base.get("attempt")), "continuation": copy.deepcopy(cont.get("attempt"))},
               composition={"base": {"run_id": (base.get("run") or {}).get("run_id"),
                                     "content_sha256": base.get("content_sha256")},
                            "continuation": {"run_id": (cont.get("run") or {}).get("run_id"),
                                             "content_sha256": cont.get("content_sha256"),
                                             "procedure": cont.get("procedure"),
                                             "registration": cont.get("registration"),
                                             "code_sha256": cont.get("code_sha256")},
                            "retained": len(keep), "superseded": [list(s) for s in SUPERSEDED]})
    return out


def reconcile(base: Mapping[str, Any], cont: Mapping[str, Any], current: Mapping[str, Any], *,
              root: Optional[Path] = None, code: Optional[Mapping[str, Any]] = None,
              settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Whether the composition may decide: base pinned, continuation current, code and settings reconciled."""
    from . import feasibility as F
    failures: List[str] = []

    def need(ok: bool, message: str) -> None:
        if not ok:
            failures.append(message)
    got = {"run_id": (base.get("run") or {}).get("run_id"), "content_sha256": base.get("content_sha256"),
           "procedure": base.get("procedure"), "registration": base.get("registration"),
           "code_sha256": base.get("code_sha256")}
    need(got == BASE, f"the base record is not the registered one ({got})")
    reconciled = {**dict(current), "registration": BASE["registration"], "code_sha256": BASE["code_sha256"]}
    base_auth = P.authenticate(base, reconciled)
    failures += [f"base: {f}" for f in base_auth["failures"]]
    cfg = cont.get("configuration") or {}
    need(cont.get("procedure") == PROCEDURE, f"continuation procedure {cont.get('procedure')!r} is not {PROCEDURE!r}")
    need(cont.get("registration") == current.get("registration"), "continuation made under another registration")
    need(cont.get("code_sha256") == current.get("code_sha256"), "continuation made under other code")
    need(cont.get("base") == {"run_id": BASE["run_id"], "content_sha256": BASE["content_sha256"]},
         "the continuation names another base record")
    need(cont.get("context") == base.get("context") == P.PROFILE_CONTEXT, "another profiling context")
    need(cont.get("limits") == base.get("limits") == P.LIMITS and cont.get("glass_step_fits") == P.GLASS_STEP_FITS,
         "other limits")
    need(cont.get("permitted") == base.get("permitted") and cont.get("meter_details") == base.get("meter_details"),
         "other permitted outputs")
    need(cfg == (base.get("configuration") or {}), "another configuration (W, worker environment, source or settings)")
    need(cont.get("node_environment") == current.get("node_environment") == base.get("node_environment"),
         "another environment")
    need(cont.get("population") == current.get("population") == base.get("population"), "another population")
    hw_b, hw_c = base.get("hardware") or {}, cont.get("hardware") or {}
    need(all(hw_b.get(k) == hw_c.get(k) for k in HARDWARE), "other hardware")
    need(cont.get("superseded") == [list(s) for s in SUPERSEDED], "other superseded steps")
    need(isinstance(cont.get("attempt"), Mapping), "no continuation attempt record")
    v = cont.get("validation") or {}
    if root is not None:
        try:
            from feature_research import research_records as records
            rec = records.read_run_record(v.get("run_id") or "", F.RECORD, root=Path(root))
            need(rec.get("content_sha256") == v.get("content_sha256") and F.acceptance(rec)["accepted"]
                 and rec.get("registration") == cont.get("registration")
                 and rec.get("code_sha256") == cont.get("code_sha256"),
                 "the continuation's feasibility validation is not an accepted one under its registration and code")
        except Exception as exc:
            failures.append(f"the continuation's feasibility validation does not authenticate: {exc}"[:300])
    else:
        need(bool(v.get("run_id")) and bool(v.get("content_sha256")), "no feasibility validation recorded")
    code = code if code is not None else code_reconciliation()
    need(code["reconciled"], "the current code differs from the profiled code outside the registered files")
    settings = settings if settings is not None else settings_reconciliation()
    need(settings["reconciled"], f"retained settings sections differ from the profiled ones: {settings['differ']}")
    return {"authenticated": not failures, "failures": failures, "reconciled_identity": {
        "registration": BASE["registration"], "code_sha256": BASE["code_sha256"]},
        "code": {k: code[k] for k in ("profiled_code_sha256", "base_code_sha256", "current_code_sha256", "changed",
                                      "added")},
        "settings": {"retained_kinds": retained_kinds(), "carry_amendment": settings.get("carry_amendment")}}


def decide(base: Mapping[str, Any], cont: Mapping[str, Any], *, allocation_hours: float, workers: int,
           current: Optional[Mapping[str, Any]] = None, root: Optional[Path] = None,
           code: Optional[Mapping[str, Any]] = None, settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The registered decision on the composed profile, only after the composition reconciles."""
    current = current if current is not None else P.current_identity()
    rec = reconcile(base, cont, current, root=root, code=code, settings=settings)
    if not rec["authenticated"]:
        return {"design": None, "reconciliation": rec,
                "reason": "the composition does not reconcile: " + "; ".join(rec["failures"])}
    composed = compose(base, cont)
    d = P.decide(composed, allocation_hours=allocation_hours, workers=workers,
                 current={**dict(current), **rec["reconciled_identity"]})
    return {**d, "reconciliation": rec, "composition": composed["composition"]}
