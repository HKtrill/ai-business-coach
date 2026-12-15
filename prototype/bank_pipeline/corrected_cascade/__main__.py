"""
python -m corrected_cascade --check
    The Step 2B registration (pinned canonical digest) and every bound setting
    re-derived from its historical source, and the registered GLASS amendment
    (``amendment.verify``). Reads records only; nothing is fitted.
python -m corrected_cascade --pools <step2a run id>
    Fit-free. Builds a ``FittingPool`` for each of the 16 partition contexts of
    the training rows and compares it with the accepted Step 2A record:
    fitting rows and positives = the record's eligible rows, history-only rows =
    its cold-start plus insufficient-history rows, the pool reference digest =
    the recorded reference digest, and the history-only rows a contact-day
    prefix. The test split is never loaded (``draw_training_side(indices_only=True)``).
python -m corrected_cascade --graph
    Step 3A. Both registrations (pinned digests) re-derived from the code and the
    historical records (``step3a.verify``): node kinds, both designs' structural
    checks and ledgers, worker environment, profiling and decision constants,
    and the PR 45/46 governing digests. No data is read; nothing is fitted.
python -m corrected_cascade --preflight [--out FILE]
    Step 3A. Fit-free preflight on the training rows and the five outer blocks
    (``preflight.run``): every pool of both designs against the registered
    populations and the Step 2A record, isolation on the real rows, eligibility
    accounting, ledgers, contract digests, software, CBC, hardware and disk.
    The meter must count zero fits. ``--out`` writes the full record.
python -m corrected_cascade --profile --workers W [--root DIR]
    Step 3A. The registered, bounded profiling run (``profiling.run``): fits on
    the fitting rows of pair_0_1 only, in supervised workers under the
    registered limits, timing outputs only, nothing persisted but the timing
    record ``<root>/c3_*/step3a_profile.json`` (written complete or not).
    Refused when the registered repeat rule allows no further attempt.
    Passes when the profile is sufficient for the decision; the attempt's
    status (complete, stopped, interrupted, failed) is reported beside it.
python -m corrected_cascade --decide RUN_ID --allocation-hours H --workers W [--root DIR]
                            [--continuation CONT_RUN_ID]
    Step 3A. The registered decision rule on a profile record that
    authenticates (sidecar, content digest, procedure, registration,
    configuration, code, environment and population against the current
    ones). Prints the decision; it writes nothing (the design record is
    written only after the profile is reviewed and the allocation approved).
    With ``--continuation`` (revision 4): RUN_ID must be the registered base
    record and CONT_RUN_ID a GLASS-only continuation; the decision is taken
    on the composed profile only when the composition reconciles
    (``glass_continuation.decide``).
python -m corrected_cascade --feasibility [--root DIR]
    Step 3A revision 4. The registered GLASS feasibility validation
    (``feasibility.run``): the two GLASS steps of the first profiling attempt
    (router fit and cross-fit fold 0 on pair_0_1) under the amended GLASS
    configuration, every rule selection recorded; writes
    ``<root>/c3_*/step3a_glass_feasibility.json`` accepted or not. Passes
    when the registered acceptance requirements hold. A finished validation
    is final; an unfinished one may be repeated once.
python -m corrected_cascade --profile-glass [--root DIR]
    Step 3A revision 4. The registered GLASS-only profiling continuation
    (``glass_continuation.run``) of the registered base record, at its W, after
    an accepted validation under this registration and code; writes
    ``<root>/c3_*/step3a_glass_continuation.json`` complete or not. Passes
    when the composed profile is sufficient. One repeat of an insufficient
    continuation; it never counts as, or consumes, the base procedure's repeat.

Step 3B (``step3b_execution_v1.json``; ``design``, ``step3b``, ``streams``)

python -m corrected_cascade --step3b-check [--root DIR]
    Fit-free, no data: the Step 3B registration (pinned), the approval it
    records, the code reconciliation (this code -> decided ff09347a... ->
    profiled 2f40cb71...), the approved graph, and the base, feasibility and
    continuation records when present under ``--root``.
python -m corrected_cascade --seal-design --approve-design excluded_block --allocation-hours 60 --workers 2 [--root DIR]
    Re-derive the decision from the registered records under this code and,
    only if it equals the registered approval, write the write-once
    ``<root>/c3_*/step3a_design.json``. A second call verifies the existing
    record and writes nothing.
python -m corrected_cascade --design [--root DIR]
    Read the design record, authenticate it and re-derive its decision.
python -m corrected_cascade --preflight-3b [--out FILE] [--root DIR]
    Fit-free on the training rows: the Step 3A preflight, the design record,
    the run's limits and contracts, disk and the absence of an earlier run.
python -m corrected_cascade --launch [--root DIR]
    Plan the single Step 3B run from the design record and run its first
    session (hours: the full regeneration). Ctrl+C interrupts it safely.
python -m corrected_cascade --resume RUN_ID [--root DIR]
    The next session of the run, within what is left of the allocation.
python -m corrected_cascade --progress [RUN_ID] [--root DIR]
    Read-only: completed, active, pending, failed and blocked nodes, failure
    causes, allocation used and left, sessions, realized fits and the next
    step (wait, resume, seal or review).
python -m corrected_cascade --seal-streams RUN_ID [--root DIR]
    Authenticate every output and write the write-once stream seal
    (``step3b_streams.json`` and ``step3b_streams.npz``), complete or partial.
    Refused while a session runs or while nodes can still run within the
    allocation (a seal is final).
python -m corrected_cascade --streams RUN_ID [--root DIR]
    Open the stream seal (every array against its digest) and summarize it.

Step 3B recovery (``step3b_recovery_v1.json``; ``recovery``)

python -m corrected_cascade --recovery-check
    Fit-free, no data: the supplement (pinned), the code layers (recovery ->
    executed 0aa81405... -> decided -> profiled) and the registered scope.
python -m corrected_cascade --recovery-preflight RUN_ID [--out FILE] [--root DIR]
    Fit-free on the run: the original plan, session, 225 receipts and the
    four failure records exactly as registered, the blocked nodes untouched,
    every original contract under the executed code, the recovery contracts,
    the remaining allocation and the supplement hooks. Writes nothing.
python -m corrected_cascade --recover RUN_ID [--root DIR]
    Plan the recovery once (``recovery_plan.json``) and run one session of
    the 17 authorized nodes only, under the registered lanes, deadlines and
    what is left of the 55-hour allocation (an admission limit: no node starts
    once it is spent; a running node finishes or meets its deadline, and any
    overrun is reported). Ctrl+C interrupts it safely; the same command
    resumes it.
python -m corrected_cascade --recovery-progress RUN_ID [--root DIR]
    Read-only: the original failures (kept), every recovery node's state, the
    allocation and the next step (wait, resume, seal, review or sealed).
python -m corrected_cascade --recovery-diagnose CONTEXT:FOLD [--out FILE]
    Diagnostic only (fits the fold's rankers and Pass 1 searches; never part
    of the run): reproduce one GLASS cross-fit fold up to its failing Pass 1
    selection with the revision 4 feasibility recorder and report the binding
    constraints, candidates, support, NPV, leakage and the inner fold.

Each prints one JSON object and exits 1 on any failed check.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


def check() -> Dict[str, Any]:
    from . import amendment as A, registration as R
    reg = R.load()
    a = A.load()
    checks = R.verify_sources(reg) + A.verify(a)
    failing = [c for c in checks if not c["passed"]]
    return {"registration": {"id": reg["id"], "version": reg["version"], "canonical_sha256": R.SHA256},
            "amendment": {"id": a["id"], "version": a["version"], "canonical_sha256": A.SHA256,
                          "changes": a["changes"]},
            "checks": len(checks), "failing": failing, "passed": not failing, "estimator_fits": 0}


def pools(run_id: str) -> Dict[str, Any]:
    from feature_research import pr47_asof_features as D
    from feature_research import research_records as records
    from shared.features.asof import contact_day_index, timeline_identity
    from shared.features.fitting import FittingPool

    reg = D.registration()
    rec = records.read_run_record(run_id, D.RECORD, root=D.ROOT)
    X, y, fold, ids = D.population(reg)
    T = contact_day_index(X.drop(columns=["contact_day"]))
    timeline = timeline_identity(X)
    out: List[Dict[str, Any]] = []
    recorded = rec["availability"]["contexts"]
    for name, fit, _ in D.contexts(fold):
        pool = FittingPool(X.loc[fit], y.loc[fit], timeline=T, label=name)   # prefix check inside
        got = pool.identity()
        fs, ref = recorded[name]["fitting_side"], recorded[name]["reference"]
        want = {"fitting_rows": fs["eligible"]["rows"], "fitting_positives": fs["eligible"]["positives"],
                "history_only_rows": fs["cold_start"]["rows"] + fs["insufficient_history"]["rows"],
                "history_only_positives": fs["cold_start"]["positives"] + fs["insufficient_history"]["positives"],
                "reference_sha256": ref["sha256"]}
        have = {k: got[k] for k in want}
        out.append({"context": name, **have, "first_eligible_day": got["first_eligible_day"],
                    "matches_step2a": have == want})
    failing = [o["context"] for o in out if not o["matches_step2a"]]
    if not all(timeline[k] == rec["timeline"][k] for k in ("rows", "contact_days", "sha256")):
        failing.append("timeline")
    return {"step2a_run": run_id, "step2a_content_sha256": rec["content_sha256"],
            "timeline_sha256": timeline["sha256"],
            "timeline_matches": all(timeline[k] == rec["timeline"][k] for k in ("rows", "contact_days", "sha256")),
            "population": {k: ids[k] for k in ("train_rows", "train_positives", "train_label_fingerprint")},
            "contexts": out, "failing": failing, "passed": not failing, "estimator_fits": 0}


def graph_check() -> Dict[str, Any]:
    from . import graph as G, step3a
    checks = step3a.verify()
    failing = [c for c in checks if not c["passed"]]
    designs = {}
    for d in G.DESIGNS:
        L = G.ledger(G.build(d))
        designs[d] = {"bundles": L["bundles"], "nodes": L["nodes"], "requests": L["requests"],
                      "fixed": {k: v for k, v in L["total"]["fixed"].items() if v},
                      "conditional_max": {k: v for k, v in L["total"]["conditional_max"].items() if v},
                      "cbc_theoretical_ceiling_hours": L["cbc_theoretical_ceiling_hours"]}
    from . import amendment as A
    return {"registrations": {"execution": step3a.EXECUTION_SHA256, "comparisons": step3a.COMPARISONS_SHA256,
                              "step2b_amendment": A.SHA256},
            "checks": len(checks), "failing": failing, "passed": not failing, "designs": designs,
            "estimator_fits": 0}


def preflight(out: str = None) -> Dict[str, Any]:
    from . import preflight as PF
    rec = PF.run(Path(out).parent if out else None)
    if out:
        Path(out).write_text(json.dumps(rec, indent=1, default=str) + "\n", encoding="utf-8")
    compact = {k: rec[k] for k in ("population", "hardware", "code_sha256", "estimator_fits", "seconds",
                                   "feature_state_computations", "storage_estimate_bytes")}
    compact["pools"] = {n: {k: v[k] for k in ("fitting_rows", "fitting_positives", "history_only_rows",
                                              "first_eligible_day", "seconds")} for n, v in rec["pools"].items()}
    compact["designs"] = {d: {"bundles": v["bundles"], "nodes": v["nodes"], "requests": v["requests"],
                              "contracts": v["contracts"],
                              "stage4": {k: {"fit_rows": f["fit_rows"], "outer_eligible": f["outer"]["eligible"]}
                                         for k, f in v["stage4"]["folds"].items()}}
                          for d, v in rec["designs"].items()}
    return {**compact, "checks": len(rec["checks"]), "failing": rec["failing"], "passed": rec["passed"]}


def profile(workers: int, root: str = None) -> Dict[str, Any]:
    from . import profiling as P
    import contextlib
    root = Path(root) if root else Path(__file__).resolve().parents[1] / "research_logs" / "pr47"
    prior = P.prior_profiles(root)
    allowed, why = P.may_profile(prior)
    if not allowed:
        return {"run_id": None, "refused": why, "prior": prior, "passed": False}
    with contextlib.redirect_stdout(sys.stderr):          # procedure output never mixes with the JSON
        body = P.run(workers=workers, root=root)
    steps = []
    for s in body["steps"]:
        if s.get("step") == "P1":
            continue
        entry = {k: s[k] for k in ("step", "kind", "seconds", "status", "limit_seconds", "error") if k in s}
        if s.get("step") == "P3":
            entry.update(completed_copies=s.get("completed_copies"), expected_copies=s.get("expected_copies"),
                         copies_seconds=[c.get("seconds") for c in s.get("copies", [])])
        steps.append(entry)
    suff = body["sufficiency"]
    return {"run_id": body.get("run_id"), "attempt": why, "complete": body["complete"],
            "stopped": body["attempt"]["stopped"], "sufficient": suff["sufficient"], "problems": suff["problems"],
            "disposition": suff["disposition"], "seconds": body["seconds"], "steps": steps,
            "hardware": body["hardware"], "passed": bool(suff["sufficient"])}


def _root(root: str = None) -> Path:
    return Path(root) if root else Path(__file__).resolve().parents[1] / "research_logs" / "pr47"


def decide(run_id: str, allocation_hours: float, workers: int, root: str = None,
           continuation: str = None) -> Dict[str, Any]:
    from feature_research import research_records as records
    from . import glass_continuation as GC, profiling as P
    root = _root(root)
    rec = records.read_run_record(run_id, P.RECORD, root=root)          # sidecar and content digest
    if (rec.get("run") or {}).get("run_id") != run_id:
        raise records.RecordError(f"the record in {run_id} names another run")
    if continuation:
        cont = records.read_run_record(continuation, GC.RECORD, root=root)
        if (cont.get("run") or {}).get("run_id") != continuation:
            raise records.RecordError(f"the record in {continuation} names another run")
        if GC.code_reconciliation()["reconciled"]:
            d = GC.decide(rec, cont, allocation_hours=allocation_hours, workers=workers,
                          current=P.current_identity(), root=root)
        else:                                   # Step 3B tree: only the registered records, through its layer
            from . import design
            if (run_id, continuation) != (GC.BASE["run_id"], design.CONTINUATION["run_id"]):
                raise SystemExit("with the Step 3B files present only the registered base and continuation "
                                 f"({GC.BASE['run_id']}, {design.CONTINUATION['run_id']}) can be decided")
            d = design.decide(root, allocation_hours=allocation_hours, workers=workers)
        return {**d, "profile": {"run": run_id, "content_sha256": rec["content_sha256"]},
                "continuation": {"run": continuation, "content_sha256": cont["content_sha256"]}, "written": False,
                "passed": d.get("design") is not None}
    d = P.decide(rec, allocation_hours=allocation_hours, workers=workers, current=P.current_identity())
    return {**d, "profile": {"run": run_id, "content_sha256": rec["content_sha256"]}, "written": False,
            "passed": d.get("design") is not None}


def feasibility(root: str = None) -> Dict[str, Any]:
    import contextlib
    from . import feasibility as F
    root = _root(root)
    earlier = F.prior(root)
    allowed, why = F.may_validate(earlier)
    if not allowed:
        return {"run_id": None, "refused": why, "prior": earlier, "passed": False}
    with contextlib.redirect_stdout(sys.stderr):
        body = F.run(root=root)
    steps = []
    for s in body["steps"]:
        sels = []
        for i, r in enumerate(s.get("selections") or []):
            rep = next(iter((r.get("reports") or {}).values()), {})
            sels.append({"selection": f"fit {i // len(F.SELECTIONS)} {F.SELECTIONS[i % len(F.SELECTIONS)]}",
                         "rows": r.get("rows"), "outcome": r.get("outcome"),
                         "selected": (r.get("selected") or {}).get((r.get("passes") or ["pass1"])[0]),
                         "candidates": rep.get("candidates_after_merge"),
                         "phases": [p.get("state") for p in rep.get("phases") or []],
                         **({"message": str(r.get("message"))[:600], "relaxations": r.get("relaxations")}
                            if r.get("outcome") == "infeasible" else {})})
        steps.append({"step": s.get("step"), "status": s.get("status"), "accepted": s.get("accepted"),
                      "seconds": s.get("seconds"), "m3": s.get("m3"), "error": s.get("error"),
                      "pathways": [e.get("pathway") for e in s.get("evidence") or []], "selections": sels})
    acc = body["acceptance"]
    return {"run_id": body.get("run_id"), "attempt": why, "status": body["attempt"]["status"],
            "seconds": body["seconds"], "pool": body.get("pool"), "accepted": acc["accepted"],
            "problems": acc["problems"], "steps": steps, "passed": bool(acc["accepted"])}


def profile_glass(root: str = None) -> Dict[str, Any]:
    import contextlib
    from . import feasibility as F, glass_continuation as GC, profiling as P
    root = _root(root)
    try:
        GC.read_base(root)
    except Exception as exc:
        return {"run_id": None, "refused": f"the registered base record does not authenticate: {exc}"[:600],
                "passed": False}
    current = P.current_identity()
    validation = F.accepted_validation(root, current)
    if validation is None:
        return {"run_id": None, "refused": "no accepted feasibility validation under this registration and code",
                "prior_validations": F.prior(root), "passed": False}
    earlier = GC.prior(root)
    allowed, why = GC.may_continue(earlier)
    if not allowed:
        return {"run_id": None, "refused": why, "prior": earlier, "passed": False}
    with contextlib.redirect_stdout(sys.stderr):
        body = GC.run(root=root, validation=validation)
    steps = []
    for s in body["steps"]:
        entry = {k: s[k] for k in ("step", "kind", "seconds", "status", "limit_seconds", "error") if k in s}
        if s.get("step") == "P3":
            entry.update(completed_copies=s.get("completed_copies"), expected_copies=s.get("expected_copies"),
                         copies_seconds=[c.get("seconds") for c in s.get("copies", [])])
        steps.append(entry)
    suff = body["sufficiency"]
    return {"run_id": body.get("run_id"), "base": body["base"], "validation": validation, "attempt": why,
            "complete": body["complete"], "stopped": body["attempt"]["stopped"], "sufficient": suff["sufficient"],
            "problems": suff["problems"], "disposition": suff["disposition"], "seconds": body["seconds"],
            "workers": body["configuration"]["workers"], "steps": steps, "hardware": body["hardware"],
            "passed": bool(suff["sufficient"])}


def _sealed(root) -> List[str]:
    from . import design
    return design.existing(_root(root))


def step3b_check(root: str = None) -> Dict[str, Any]:
    from . import design, step3b
    checks: List[Dict[str, Any]] = []

    def need(name, ok, detail=None):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
    try:
        reg = step3b.registration()
        need("Step 3B registration: pinned canonical digest and identity", True, step3b.SHA256)
    except Exception as exc:
        need("Step 3B registration: pinned canonical digest and identity", False, str(exc))
        reg = None
    code = design.code_reconciliation()
    need("code: this code is the decided code plus the registered Step 3B files", code["reconciled"],
         {k: code[k] for k in ("current_code_sha256", "decided_code_sha256", "profiled_code_sha256")})
    need("code: every Step 3B file is the registered executed one (pin canonical)", code["executed"]["authenticated"],
         code["executed"]["failures"])
    if reg is not None:
        a = reg["approval"]
        g = design.graph_counts(a["decision"]["design"])
        need("graph: the approved design's bundles, nodes and requests",
             (g["nodes"], g["requests"], g["bundles_per_arm"]) == (a["graph"]["nodes"], a["graph"]["requests"],
                                                                   a["graph"]["bundles_per_arm"]), g)
        need("approval: total = upstream + downstream reserves",
             abs(a["decision"]["allocation_hours"] - a["decision"]["upstream_budget_hours"]
                 - a["decision"]["reserved_hours"]) < 1e-12)
        need("identities: decided and profiled pins", (design.DECIDED, design.PROFILED) ==
             (reg["identities"]["decided"], reg["identities"]["profiled"]))
        need("code: the registered Step 3B file changes", (reg["identities"]["executed"]["changed_since_decided"],
                                                          reg["identities"]["executed"]["added_since_decided"])
             == (design.CHANGED, list(design.ADDED)))
    r = _root(root)
    try:
        design.records_in(r)
        need("records: base, feasibility and continuation present, authenticated and pinned", True)
    except Exception as exc:
        need("records: base, feasibility and continuation present, authenticated and pinned", False, str(exc)[:300])
    need("design record: none or exactly one", len(design.existing(r)) <= 1, design.existing(r))
    failing = [c for c in checks if not c["passed"]]
    return {"registration": step3b.registration_pin(), "checks": checks, "failing": failing,
            "passed": not failing, "estimator_fits": 0, "design_records": design.existing(r),
            "step3b_runs": step3b.runs(r)}


def seal_design(root, design_name, allocation_hours, workers) -> Dict[str, Any]:
    from . import design
    out = design.seal(_root(root), design=design_name, allocation_hours=allocation_hours, workers=workers)
    rec = design.read(_root(root), rederive=False)
    keep = ("design", "graph", "workers", "solver_policy", "allocation", "projection", "deadline_seconds", "limits",
            "records", "identities", "decision_sha256")
    return {**out, "record": {k: rec[k] for k in keep}, "passed": True}


def design_show(root) -> Dict[str, Any]:
    from . import design
    rec = design.read(_root(root))
    keep = ("design", "graph", "workers", "solver_policy", "allocation", "projection", "deadline_seconds", "limits",
            "records", "identities", "decision_sha256")
    return {"run_id": rec["run"]["run_id"], "content_sha256": rec["content_sha256"], "verified": True,
            **{k: rec[k] for k in keep}, "passed": True}


def preflight_3b(out: str = None, root: str = None) -> Dict[str, Any]:
    from . import design, execution as EX, preflight as PF, step3b
    r = _root(root)
    base = PF.run(r)                         # disk and writability where the node store will live
    checks = list(base["checks"])

    def need(name, ok, detail=None):
        checks.append({"check": f"step3b: {name}", "passed": bool(ok), "detail": detail})
    rec = None
    try:
        rec = design.read(r)
        need("design record authenticated and its decision re-derived", True, design.pin(rec))
    except Exception as exc:
        need("design record authenticated and its decision re-derived", False, str(exc)[:400])
    need("no Step 3B run exists yet (launch) or exactly one (resume)", len(step3b.runs(r)) <= 1, step3b.runs(r))
    if rec is not None:
        d = base["designs"][rec["design"]]
        need("the design's graph", (d["nodes"], d["requests"]) == (rec["graph"]["nodes"], rec["graph"]["requests"]),
             {"nodes": d["nodes"], "requests": d["requests"]})
        lim = design.limits(rec)
        need("limits from the design record", lim.workers == 2 and lim.solver_workers == 2 and
             set(lim.deadline_seconds) == set(G_kinds()), lim.record())
        disk = base["hardware"].get("disk_free_bytes")
        need("free disk covers the excluded-block store estimate (x2)",
             disk is not None and disk > 2 * base["storage_estimate_bytes"]["excluded_block"],
             {"free": disk, "estimate": base["storage_estimate_bytes"]["excluded_block"]})
        cores = base["hardware"].get("logical_cores") or 0
        need("logical cores at least W", cores >= lim.workers, cores)
    failing = [c for c in checks if not c["passed"]]
    body = {**{k: base[k] for k in ("population", "environment", "code_sha256", "hardware", "storage_estimate_bytes")},
            "design": rec and design.pin(rec), "contracts": rec and base["designs"][rec["design"]]["contracts"],
            "ledger": rec and base["designs"][rec["design"]]["ledger"], "checks": checks, "failing": failing,
            "passed": not failing, "estimator_fits": base["estimator_fits"], "seconds": base["seconds"]}
    if out:
        Path(out).write_text(json.dumps(body, indent=1, default=str), encoding="utf-8")
    return body


def G_kinds() -> List[str]:
    from . import graph as G
    return [*G.KINDS, "request"]


def launch(root) -> Dict[str, Any]:
    from . import step3b
    out = step3b.launch(_root(root))
    return {**out, "passed": bool(out.get("complete"))}


def resume(run_id, root) -> Dict[str, Any]:
    from . import step3b
    out = step3b.session(_root(root), run_id)
    return {**out, "passed": bool(out.get("complete"))}


def show_progress(run_id, root) -> Dict[str, Any]:
    from . import step3b
    out = step3b.progress(_root(root), run_id or None)
    return {**out, "passed": not out["failed"]}


def seal_streams(run_id, root) -> Dict[str, Any]:
    from . import streams
    out = streams.seal(_root(root), run_id)
    return {**out, "passed": out["disposition"] == "complete"}


def show_streams(run_id, root) -> Dict[str, Any]:
    from . import streams
    s = streams.Streams(_root(root), run_id)
    r = s.record
    return {"run_id": run_id, "content_sha256": r["content_sha256"], "disposition": r["disposition"],
            "acceptance": r["acceptance"], "archive": {k: r["archive"][k] for k in ("file", "sha256", "bytes")},
            "arrays": len(s.arrays), "sites": {k: v["usable"] for k, v in r["sites"].items()},
            "full": {k: v["usable"] for k, v in r["full"].items()}, "passed": r["disposition"] == "complete"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m corrected_cascade")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--pools", metavar="STEP2A_RUN_ID")
    g.add_argument("--graph", action="store_true")
    g.add_argument("--preflight", action="store_true")
    g.add_argument("--profile", action="store_true")
    g.add_argument("--decide", metavar="PROFILE_RUN_ID")
    g.add_argument("--feasibility", action="store_true")
    g.add_argument("--profile-glass", action="store_true")
    g.add_argument("--step3b-check", action="store_true")
    g.add_argument("--seal-design", action="store_true")
    g.add_argument("--design", dest="show_design", action="store_true")
    g.add_argument("--preflight-3b", action="store_true")
    g.add_argument("--launch", action="store_true")
    g.add_argument("--resume", metavar="RUN_ID")
    g.add_argument("--progress", metavar="RUN_ID", nargs="?", const="")
    g.add_argument("--seal-streams", metavar="RUN_ID")
    g.add_argument("--streams", metavar="RUN_ID")
    g.add_argument("--recovery-check", action="store_true")
    g.add_argument("--recovery-preflight", metavar="RUN_ID")
    g.add_argument("--recover", metavar="RUN_ID")
    g.add_argument("--recovery-progress", metavar="RUN_ID")
    g.add_argument("--recovery-diagnose", metavar="CONTEXT:FOLD")
    ap.add_argument("--continuation", metavar="CONTINUATION_RUN_ID")
    ap.add_argument("--approve-design", dest="approve_design", metavar="DESIGN")
    ap.add_argument("--out")
    ap.add_argument("--root")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--allocation-hours", type=float)
    a = ap.parse_args(argv)
    if (a.profile or a.decide) and not a.workers:
        ap.error("--workers is required")
    if a.decide and a.allocation_hours is None:
        ap.error("--allocation-hours is required")
    if a.continuation and not a.decide:
        ap.error("--continuation is a --decide option")
    if a.seal_design and (not a.approve_design or a.allocation_hours is None or not a.workers):
        ap.error("--seal-design needs --approve-design, --allocation-hours and --workers")
    if (a.profile or a.feasibility or a.profile_glass) and _sealed(a.root):
        print(json.dumps({"refused": "the execution design is sealed (step3a_design): profiling is closed",
                          "design_records": _sealed(a.root), "passed": False}, indent=1))
        return 1
    try:
        return _dispatch(a)
    except KeyboardInterrupt:
        nxt = ("python -m corrected_cascade --recovery-progress RUN_ID, then --recover RUN_ID" if a.recover
               else "python -m corrected_cascade --progress, then --resume RUN_ID")
        print(json.dumps({"interrupted": True, "passed": False, "next": nxt}, indent=1))
        return 130


def recovery_check(root) -> Dict[str, Any]:
    """The recovery supplement and the code layers (no run is read)."""
    from . import design, recovery, step3b
    checks = []

    def need(name, ok, detail=None):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
    try:
        reg = recovery.registration()
        need("registration: canonical digest is the pinned one", True, recovery.registration_pin())
    except Exception as exc:
        reg = None
        need("registration: canonical digest is the pinned one", False, str(exc))
    code = design.code_reconciliation()
    need("code: recovery layer present and authenticated", code["recovery"].get("present") and
         code["recovery"]["authenticated"], code["recovery"].get("failures"))
    need("code: recovery -> executed -> decided -> profiled", code["reconciled"],
         {k: code.get(k) for k in ("current_code_sha256", "executed_code_sha256", "decided_code_sha256",
                                   "profiled_code_sha256")})
    need("code: the executed identity is the run's", reg is not None and code["executed_code_sha256"] ==
         reg["identities"]["executed_code_sha256"], code["executed_code_sha256"])
    need("Step 3B registration unchanged", step3b.registration_pin()["canonical_sha256"] == step3b.SHA256)
    if reg is not None:
        sc = reg["scope"]
        need("scope: 4 failed GLASS nodes and their 13 descendants", (len(sc["failed"]), len(sc["blocked"])) == (4, 13),
             {"failed": sc["failed"], "blocked": sc["blocked"]})
    failing = [c for c in checks if not c["passed"]]
    return {"registration": recovery.registration_pin(), "checks": checks, "failing": failing, "passed": not failing}


def recovery_preflight(run_id, out, root) -> Dict[str, Any]:
    from . import recovery
    res = recovery.preflight(_root(root), run_id)
    if out:
        Path(out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return res


def recover(run_id, root) -> Dict[str, Any]:
    from . import recovery
    out = recovery.session(_root(root), run_id)
    return {**out, "passed": bool(out.get("complete"))}


def recovery_progress(run_id, root) -> Dict[str, Any]:
    from . import recovery
    out = recovery.progress(_root(root), run_id)
    return {**out, "passed": out["next"]["action"] in ("seal", "sealed", "wait", "resume")}


def recovery_diagnose(spec, out, root) -> Dict[str, Any]:
    from . import recovery_diagnostics
    context, fold = spec.split(":")
    res = recovery_diagnostics.diagnose(context, int(fold))
    if out:
        Path(out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    return {**{k: res[k] for k in ("context", "fold", "error", "seconds", "summary")}, "passed": res["reproduced"]}


def _dispatch(a) -> int:
    if a.recovery_check:
        result = recovery_check(a.root)
    elif a.recovery_preflight:
        result = recovery_preflight(a.recovery_preflight, a.out, a.root)
    elif a.recover:
        result = recover(a.recover, a.root)
    elif a.recovery_progress:
        result = recovery_progress(a.recovery_progress, a.root)
    elif a.recovery_diagnose:
        result = recovery_diagnose(a.recovery_diagnose, a.out, a.root)
    elif a.step3b_check:
        result = step3b_check(a.root)
    elif a.seal_design:
        result = seal_design(a.root, a.approve_design, a.allocation_hours, a.workers)
    elif a.show_design:
        result = design_show(a.root)
    elif a.preflight_3b:
        result = preflight_3b(a.out, a.root)
    elif a.launch:
        result = launch(a.root)
    elif a.resume:
        result = resume(a.resume, a.root)
    elif a.progress is not None:
        result = show_progress(a.progress, a.root)
    elif a.seal_streams:
        result = seal_streams(a.seal_streams, a.root)
    elif a.streams:
        result = show_streams(a.streams, a.root)
    elif a.check:
        result = check()
    elif a.pools:
        result = pools(a.pools)
    elif a.graph:
        result = graph_check()
    elif a.preflight:
        result = preflight(a.out)
    elif a.profile:
        result = profile(a.workers, a.root)
    elif a.feasibility:
        result = feasibility(a.root)
    elif a.profile_glass:
        result = profile_glass(a.root)
    else:
        result = decide(a.decide, a.allocation_hours, a.workers, a.root, a.continuation)
    print(json.dumps(result, indent=1, default=str))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
