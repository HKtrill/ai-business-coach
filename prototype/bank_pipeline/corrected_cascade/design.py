"""
corrected_cascade.design
========================
PR 47 Commit 3, Step 3B: the write-once Step 3A execution-design record
(``step3a_design``; Step 3A registration ``decision.record``: "Step 3B
requires it") and the identities Step 3B executes under.

Three identities, never treated as one another
    profiled   registration revision 3 ``c338b041...``, code ``2f40cb71...``:
               the base profile ``c3_20261210_160315`` was made under them
               (the reconciled historical profiling identity);
    decided    registration revision 4 ``42229500...``, code ``ff09347a...``:
               the feasibility validation ``c3_20261210_191912``, the GLASS
               continuation ``c3_20261210_211310`` and the decision were made
               under them (the amended identity);
    executed   the decided registration plus the Step 3B registration, and
               the current code, which differs from the decided code only in
               the registered files (``CHANGED`` with their decided LF
               SHA-256, ``ADDED``).

``code_reconciliation`` re-derives the code identity of this tree with those
substitutions (reproducing ``ff09347a...``) and then with the revision 4
substitutions too (``glass_continuation.CHANGED`` / ``ADDED``, reproducing
``2f40cb71...``). Only then is the decision re-derived (``decide``): the
unchanged ``glass_continuation.decide`` on the registered base and
continuation records, authenticated against the decided identity, with the
validation re-checked. Adding Step 3B code never bypasses that
authentication: a code change outside the registered files fails it.

``seal`` writes the record once, only when the re-derived decision equals the
approved values registered in ``step3b_execution_v1.json`` (``approval``):
design, W, solver policy, allocation split, projections and per-kind
deadlines. A second call verifies the existing record instead of writing.
``read`` authenticates the single record and re-derives its decision;
``limits`` turns it into the executor's limits.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

from . import glass_continuation as GC
from . import graph as G

RECORD = "step3a_design"
PROCEDURE = "pr47-step3a-design-record 1.0.0"
#: The decided (revision 4) identity: registration and code of the validation, continuation and decision.
DECIDED = {"registration": "422295005e5d6f21bf85dd6812118b606104d7fec0af033cd4e1351d90af6206",
           "code_sha256": "ff09347a90b2047ef18508a1c6078933efbe1a61fb4abdeae1e6c03a5192d197"}
#: The profiled (revision 3) identity the decision was reconciled to.
PROFILED = {"registration": GC.BASE["registration"], "code_sha256": GC.BASE["code_sha256"]}
#: The registered records the decision rests on.
FEASIBILITY = {"run_id": "c3_20261210_191912",
               "content_sha256": "b4aabd5a56883ac9c142d0e4c11d0479801100f490b1bb551293d3af7ec3cd58"}
CONTINUATION = {"run_id": "c3_20261210_211310",
                "content_sha256": "46e9384cb8df509a83f7fd163daf03f30acaec4dc3a09d1fa912ce9270c55cde"}
#: Code files Step 3B changes, with their LF SHA-256 in the decided code.
CHANGED = {"corrected_cascade/__main__.py": "1fbf1b52c46e53a1c906da008e78f127cf3291656a857c9e7529b3b1aa943364",
           "corrected_cascade/step3a.py": "8b8dda127d7d3d7ffaeee19500baa289fe58ba0a3e8f55514e354745bc8c21d6"}
#: Code files the decided code did not have.
ADDED = ("corrected_cascade/design.py", "corrected_cascade/step3b.py", "corrected_cascade/step3b_pin.py",
         "corrected_cascade/streams.py")
#: Relative tolerance of the re-derived projections and deadlines against the approved values (float64 arithmetic of
#: the same records; the approved values are the authoritative Windows decision output).
REL_TOL = 1e-12


class DesignError(RuntimeError):
    """The design record cannot be written, read or used."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise DesignError(message)


# ---------------------------------------------------------------------------------------------------
# code: executed -> decided -> profiled
# ---------------------------------------------------------------------------------------------------
def _code_identity(root: Path, substitute: Mapping[str, str], skip: Iterable[str]) -> str:
    """``graph.code_sha256`` of ``root`` with substituted file digests and without ``skip``."""
    from upstream_regeneration.records import file_sha256_lf
    skip = set(skip)
    files = sorted({p for top in G.CODE_ROOTS for p in (root / top).rglob("*.py") if "__pycache__" not in p.parts})
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(root).as_posix()
        if rel in skip:
            continue
        h.update(rel.encode("utf-8") + b"\0")
        h.update(bytes.fromhex(substitute.get(rel) or file_sha256_lf(p)))
    return h.hexdigest()


def code_reconciliation(root: Optional[Path] = None) -> Dict[str, Any]:
    """
    Whether this tree is the decided code plus the registered Step 3B files, and through the revision 4
    registration the profiled code: both substituted identities must reproduce the recorded ones.
    """
    from upstream_regeneration.records import BANK_ROOT, file_sha256_lf
    from . import recovery
    root = Path(root or BANK_ROOT)
    layer = recovery.code_layer(root)                 # recovery -> executed (absent in a Step 3B tree)
    sub, skip = dict(layer["substitute"]), set(layer["skip"])
    executed_id = _code_identity(root, sub, skip)
    decided = _code_identity(root, {**sub, **CHANGED}, set(ADDED) | skip)
    profiled = _code_identity(root, {**sub, **CHANGED, **GC.CHANGED}, set(ADDED) | set(GC.ADDED) | skip)
    present = {rel: (root / rel).is_file() for rel in (*CHANGED, *ADDED)}
    differ = {rel: file_sha256_lf(root / rel) != d for rel, d in CHANGED.items() if present[rel]}
    executed = executed_files(root, substitute=sub)
    return {"reconciled": decided == DECIDED["code_sha256"] and profiled == PROFILED["code_sha256"]
            and all(present.values()) and executed["authenticated"] and layer["authenticated"],
            "current_code_sha256": G.code_sha256(root), "executed_code_sha256": executed_id,
            "decided_code_sha256": decided,
            "profiled_code_sha256": profiled, "changed_since_decided": dict(CHANGED),
            "added_since_decided": list(ADDED), "changed_files_differ": differ, "executed": executed,
            "recovery": {k: layer[k] for k in layer if k not in ("substitute", "skip")},
            "rule": "graph.code_sha256 with the registered substitutions: recovery -> executed (when the "
                    "registered recovery layer is present), Step 3B -> decided (ff09347a...), then revision 4 -> "
                    "profiled (2f40cb71...); every Step 3B file is the registered executed one "
                    "(identities.executed.files; step3b_pin.py by its canonical text) and every recovery file "
                    "the registered recovery one"}


def executed_files(root: Optional[Path] = None, substitute: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """
    The approved executed implementation: every Step 3B file (changed or added since the decided code) has the
    LF SHA-256 the pinned Step 3B registration records for it, and ``step3b_pin.py`` is exactly the canonical
    text of the pinned digest. With the two substitution layers this fixes the whole current code identity.
    """
    from upstream_regeneration.records import BANK_ROOT, file_sha256_lf
    from . import step3b
    root = Path(root or BANK_ROOT)
    failures: List[str] = []
    try:
        files = dict(step3b.registration()["identities"]["executed"]["files"])
    except Exception as exc:
        return {"authenticated": False, "failures": [f"registration: {exc}"[:300]], "files": {}}
    want = (set(CHANGED) | set(ADDED)) - {step3b.PIN_FILE}
    if set(files) != want:
        failures.append(f"registered executed files {sorted(files)} are not the Step 3B files {sorted(want)}")
    sub = dict(substitute or {})                      # files a registered recovery layer changed
    got = {rel: (sub.get(rel) or (file_sha256_lf(root / rel) if (root / rel).is_file() else None)) for rel in files}
    failures += [f"{rel} is not the registered executed file" for rel in sorted(files) if got[rel] != files[rel]]
    pin = root / step3b.PIN_FILE
    text = pin.read_bytes().replace(b"\r\n", b"\n").decode("utf-8") if pin.is_file() else None
    if text != step3b.pin_text(step3b.SHA256):
        failures.append(f"{step3b.PIN_FILE} is not the canonical text of the pinned registration digest")
    return {"authenticated": not failures, "failures": failures, "files": got,
            "pin": {"file": step3b.PIN_FILE, "canonical_sha256": step3b.SHA256}}


def continuation_code(root: Optional[Path] = None, code: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """
    The revision 4 reconciliation (``glass_continuation.code_reconciliation`` shape) of a Step 3B tree: the
    code reconciles to the profiled code only through the registered Step 3B files and then the revision 4
    files. Used where revision 4 code asks whether this code is the profiled code (the Step 3A registration
    check and the composed decision); it is never reconciled for a tree that is not the decided code plus
    the registered Step 3B files.
    """
    code = code if code is not None else code_reconciliation(root)
    return {"reconciled": bool(code["reconciled"]), "profiled_code_sha256": code["profiled_code_sha256"],
            "base_code_sha256": PROFILED["code_sha256"], "current_code_sha256": historical_code(code),
            "decided_code_sha256": code["decided_code_sha256"],
            "changed": sorted({*GC.CHANGED, *CHANGED}), "added": sorted({*GC.ADDED, *ADDED}),
            "through": "step3b", "recovery_code_sha256": code["current_code_sha256"]
            if (code.get("recovery") or {}).get("present") else None}


def historical_code(code: Mapping[str, Any]) -> str:
    """
    The code identity the sealed decision was made and recorded under. In a Step 3B tree it is the current
    code. Under the registered recovery layer it is the authenticated EXECUTED identity (0aa81405...) that
    the layer reconciles to - the recovery files are not part of the historical decision - while the
    recovery identity itself (``current_code_sha256``) stays what recovery contracts and execution
    authenticate. Only a reconciled, authenticated layer substitutes; the decision digest is compared exactly.
    """
    layer = code.get("recovery") or {}
    if layer.get("present"):
        _require(bool(code.get("reconciled")) and bool(layer.get("authenticated")) and code.get("executed_code_sha256"),
                 "the recovery layer does not reconcile to the executed code")
        return code["executed_code_sha256"]
    return code["current_code_sha256"]


# ---------------------------------------------------------------------------------------------------
# the decision, re-derived
# ---------------------------------------------------------------------------------------------------
def records_in(root: Path) -> Dict[str, Dict[str, Any]]:
    """The registered base, feasibility and continuation records, authenticated and pinned."""
    from feature_research import research_records as records
    from . import feasibility as F
    base = GC.read_base(root)
    cont = records.read_run_record(CONTINUATION["run_id"], GC.RECORD, root=Path(root))
    val = records.read_run_record(FEASIBILITY["run_id"], F.RECORD, root=Path(root))
    for name, rec, pin in (("continuation", cont, CONTINUATION), ("feasibility", val, FEASIBILITY)):
        _require((rec.get("run") or {}).get("run_id") == pin["run_id"] and rec.get("content_sha256") == pin["content_sha256"],
                 f"the {name} record is not the registered one")
    _require(cont.get("validation") == FEASIBILITY, "the continuation names another feasibility validation")
    _require(cont.get("base") == {"run_id": GC.BASE["run_id"], "content_sha256": GC.BASE["content_sha256"]},
             "the continuation names another base record")
    for name, rec in (("continuation", cont), ("feasibility", val)):
        _require({k: rec.get(k) for k in ("registration", "code_sha256")} == DECIDED,
                 f"the {name} record was not made under the decided identity")
    return {"base": base, "continuation": cont, "feasibility": val}


def decide(root: Path, *, allocation_hours: float, workers: int, current: Optional[Mapping[str, Any]] = None,
           code: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """
    The registered decision on the composed profile, re-derived under this code: only after the code reconciles
    through both layers, authenticated against the decided identity (never the executed one).
    """
    from . import profiling as P, step3a
    code = dict(code or code_reconciliation())
    _require(code["reconciled"], "the code is not the decided code plus the registered Step 3B files: "
                                 f"decided {code['decided_code_sha256']}, profiled {code['profiled_code_sha256']}")
    _require(step3a.EXECUTION_SHA256 == DECIDED["registration"], "the Step 3A registration is not revision 4")
    recs = records_in(root)
    cur = dict(current if current is not None else P.current_identity())
    _require(cur.get("registration") == DECIDED["registration"], "the current Step 3A registration is not the decided one")
    cur["code_sha256"] = DECIDED["code_sha256"]               # the reconciled decided identity
    d = GC.decide(recs["base"], recs["continuation"], allocation_hours=float(allocation_hours), workers=int(workers),
                  current=cur, root=Path(root), code=continuation_code(code=code))
    return {**d, "identities": identities(code)}


def identities(code: Mapping[str, Any]) -> Dict[str, Any]:
    from . import step3b
    return {"profiled": dict(PROFILED), "decided": dict(DECIDED),
            "executed": {"registration": DECIDED["registration"],
                         "step3b_registration": {"id": step3b.ID, "version": step3b.VERSION,
                                                 "canonical_sha256": step3b.SHA256},
                         "code_sha256": code["current_code_sha256"], "changed_since_decided": dict(CHANGED),
                         "added_since_decided": list(ADDED)}}


def _close(a: Any, b: Any) -> bool:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return math.isclose(float(a), float(b), rel_tol=REL_TOL, abs_tol=0.0)
    return a == b


def against_approval(d: Mapping[str, Any], approval: Mapping[str, Any]) -> List[str]:
    """Every approved value the re-derived decision must reproduce; returns what differs."""
    want = approval["decision"]
    got = {"design": d.get("design"), "allocation_hours": d.get("allocation_hours"),
           "reserved_hours": d.get("reserved_hours"), "upstream_budget_hours": d.get("upstream_budget_hours"),
           "workers": d.get("workers"),
           "parallel_glass": (d.get("policy") or {}).get("parallel_glass"),
           "solver_workers": (d.get("policy") or {}).get("solver_workers"),
           "makespan_hours": ((d.get("projections") or {}).get(d.get("design") or "") or {}).get("makespan_hours"),
           "with_recovery_hours": ((d.get("projections") or {}).get(d.get("design") or "") or {}).get("with_recovery_hours"),
           "deadline_seconds": d.get("deadline_seconds"),
           "authenticated": (d.get("authentication") or {}).get("authenticated"),
           "reconciled": (d.get("reconciliation") or {}).get("authenticated"),
           "sufficient": (d.get("sufficiency") or {}).get("sufficient")}
    return [k for k in want if not _close(got.get(k), want[k])]


def graph_counts(design: str) -> Dict[str, Any]:
    g = G.build(design)
    per_arm = {a: sum(1 for c in g.contexts) for a in G.ARMS}
    return {"design": design, "bundles_per_arm": per_arm, "contexts": list(g.contexts), "nodes": len(g.nodes),
            "requests": len(g.requests),
            "nodes_by_kind": {k: sum(1 for n in g.nodes.values() if n.kind == k) for k in G.KINDS},
            "requests_by_arm": {a: sum(1 for r in g.requests.values() if r.arm == a) for a in G.ARMS}}


# ---------------------------------------------------------------------------------------------------
# the write-once record
# ---------------------------------------------------------------------------------------------------
def existing(root: Path) -> List[str]:
    return sorted(p.parent.name for p in Path(root).glob(f"c3_*/{RECORD}.json"))


def body(d: Mapping[str, Any], approval: Mapping[str, Any], code: Mapping[str, Any]) -> Dict[str, Any]:
    from feature_research.research_records import content_digest
    from . import execution as EX, profiling as P
    design = d["design"]
    s = (d.get("policy") or {})
    deadlines = {k: float(v) for k, v in d["deadline_seconds"].items()}
    upstream = float(d["upstream_budget_hours"])
    return {
        "procedure": PROCEDURE,
        "approval": {k: approval[k] for k in ("approved_by", "approved_on", "instruction")},
        "approved": dict(approval["decision"]),
        "design": design, "graph": graph_counts(design),
        "workers": int(d["workers"]),
        "solver_policy": {"parallel_glass": bool(s.get("parallel_glass")), "solver_workers": int(s.get("solver_workers")),
                          "solver_only_concurrency": True, "clearance": EX.jsonable(s.get("clearance")),
                          "reason": s.get("reason")},
        "allocation": {"total_hours": float(d["allocation_hours"]), "upstream_hours": upstream,
                       "downstream_reserve_hours": float(d["reserved_hours"]),
                       "downstream_reserves": {k: v for k, v in P.RESERVES.items() if k != "recovery_share"},
                       "recovery_share": P.RESERVES["recovery_share"],
                       "upstream_with_recovery_hours": d["projections"][design]["with_recovery_hours"]},
        "projection": {"makespan_hours": d["projections"][design]["makespan_hours"],
                       "cpu_hours": d["projections"][design]["cpu_hours"],
                       "with_recovery_hours": d["projections"][design]["with_recovery_hours"],
                       "all": EX.jsonable(d["projections"]), "basis": d.get("basis")},
        "deadline_seconds": deadlines, "request_seconds": d.get("request_seconds"),
        "slowdown": EX.jsonable(d.get("slowdown")),
        "limits": {"workers": int(d["workers"]), "solver_workers": int(s.get("solver_workers")),
                   "deadline_seconds": deadlines, "upstream_allocation_seconds": upstream * 3600.0},
        "records": {"base": {"run_id": GC.BASE["run_id"], "content_sha256": GC.BASE["content_sha256"]},
                    "feasibility": dict(FEASIBILITY), "continuation": dict(CONTINUATION)},
        "identities": d["identities"],
        "code_reconciliation": {k: v for k, v in code.items() if k != "changed_files_differ"},
        "decision": EX.jsonable({k: v for k, v in d.items() if k != "identities"}),
        "decision_sha256": content_digest({"decision": EX.jsonable({k: v for k, v in d.items() if k != "identities"})}),
    }


def seal(root: Path, *, design: str, allocation_hours: float, workers: int,
         current: Optional[Mapping[str, Any]] = None, code: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Write the design record once (or verify the existing one). Refuses anything but the approved decision."""
    from feature_research import research_records as records
    from . import step3b
    root = Path(root)
    approval = step3b.registration()["approval"]
    asked = {"design": design, "allocation_hours": float(allocation_hours), "workers": int(workers)}
    _require({k: approval["decision"][k] for k in asked} == asked,
             f"the requested design {asked} is not the registered approval "
             f"{ {k: approval['decision'][k] for k in asked} }")
    there = existing(root)
    if there:
        rec = read(root, current=current, code=code)
        return {"written": False, "already_sealed": True, "run_id": there[0], "content_sha256": rec["content_sha256"],
                "design": rec["design"], "verified": True}
    code = dict(code or code_reconciliation())
    d = decide(root, allocation_hours=allocation_hours, workers=workers, current=current, code=code)
    _require(d.get("design") is not None, f"no design: {d.get('reason')}")
    differ = against_approval(d, approval)
    _require(not differ, f"the re-derived decision differs from the approved values: {differ}")
    b = body(d, approval, code)
    _require(b["graph"]["nodes"] == approval["graph"]["nodes"] and b["graph"]["requests"] == approval["graph"]["requests"]
             and b["graph"]["bundles_per_arm"] == approval["graph"]["bundles_per_arm"],
             f"the graph is not the approved one: {b['graph']['nodes']} nodes, {b['graph']['requests']} requests")
    run = records.start_run(commit=3, seeds={"outer_blocks": G.OUTER_SEED}, root=root,
                            notebook="corrected_cascade --seal-design",
                            code_files=("corrected_cascade/design.py", "corrected_cascade/glass_continuation.py",
                                        "corrected_cascade/profiling.py", "corrected_cascade/step3b.py"))
    path = records.write_run_record(run, RECORD, b)
    _require(existing(root) == [run.run_id], "more than one design record exists")
    saved = records.read_run_record(run.run_id, RECORD, root=root)
    return {"written": True, "already_sealed": False, "run_id": run.run_id, "path": str(path),
            "content_sha256": saved["content_sha256"], "design": b["design"], "verified": True}


def read(root: Path, *, current: Optional[Mapping[str, Any]] = None, code: Optional[Mapping[str, Any]] = None,
         rederive: bool = True) -> Dict[str, Any]:
    """
    The single design record, authenticated (sidecar and content digest), with its approval and identities checked
    against the registration and, by default, its decision re-derived from the registered records under this code.
    """
    from feature_research import research_records as records
    from feature_research.research_records import content_digest
    from . import step3b
    root = Path(root)
    there = existing(root)
    _require(len(there) == 1, f"expected exactly one design record under {root}, found {there}")
    rec = records.read_run_record(there[0], RECORD, root=root)
    approval = step3b.registration()["approval"]
    _require(rec.get("procedure") == PROCEDURE and rec.get("approved") == approval["decision"],
             "the design record does not carry the registered approval")
    _require(rec["identities"]["profiled"] == PROFILED and rec["identities"]["decided"] == DECIDED,
             "the design record's identities are not the registered ones")
    _require(content_digest({"decision": rec["decision"]}) == rec["decision_sha256"], "decision digest differs")
    _require(not against_approval(rec["decision"], approval), "the recorded decision differs from the approval")
    if rederive:
        code = dict(code or code_reconciliation())
        d = decide(root, allocation_hours=rec["allocation"]["total_hours"], workers=rec["workers"], current=current,
                   code=code)
        from . import execution as EX
        again = EX.jsonable({k: v for k, v in d.items() if k != "identities"})
        _require(content_digest({"decision": again}) == rec["decision_sha256"],
                 "the decision re-derived under this code differs from the sealed decision")
    return rec


def pin(rec: Mapping[str, Any]) -> Dict[str, Any]:
    """What a Step 3B run plan binds of the design record."""
    return {"run_id": rec["run"]["run_id"], "content_sha256": rec["content_sha256"], "design": rec["design"],
            "decision_sha256": rec["decision_sha256"]}


def limits(rec: Mapping[str, Any]):
    """The executor's limits from the design record (the session allocation is set per session)."""
    from . import execution as EX
    lim = rec["limits"]
    return EX.Limits(workers=int(lim["workers"]), solver_workers=int(lim["solver_workers"]),
                     deadline_seconds={k: float(v) for k, v in lim["deadline_seconds"].items()},
                     allocation_seconds=None)
