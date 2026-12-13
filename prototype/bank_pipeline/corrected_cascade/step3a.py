"""
corrected_cascade.step3a
========================
The two Step 3A registrations, loaded only after their pinned canonical
SHA-256 matches (``research_records.content_digest({"registration": ...})``,
the Step 2B convention), and ``verify``: every registered structure, count,
setting and governing digest re-derived from the code and the historical
records. Reads records and code only; nothing is fitted and no data is read.

``research_logs/pr47/step3a_execution_v1_r4.json`` (revision 4)
    The partition graph, isolation, identities, store, execution, stop and
    recovery, ledger, profiling procedure, decision rule and Stage 4 plan;
    revision 4 adds the GLASS feasibility amendment: the Step 2B GLASS
    amendment it binds, the feasibility validation, the GLASS-only profiling
    continuation of the first attempt and the composed decision.
``research_logs/pr47/step3a_execution_v1.json`` (revision 3)
    Kept byte for byte as historical evidence: the first profiling attempt
    (``c3_20261210_160315``) was made under it (``HISTORICAL``).
``research_logs/pr47/development_comparisons_v1.json``
    The PR 47 development comparisons (the outstanding Commit 1 registrations).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from . import graph as G

BANK_ROOT = Path(__file__).resolve().parents[1]
ROOT = BANK_ROOT / "research_logs" / "pr47"
EXECUTION = ROOT / "step3a_execution_v1_r4.json"
COMPARISONS = ROOT / "development_comparisons_v1.json"
#: Canonical SHA-256 of each registration; a change needs a new registered version.
EXECUTION_SHA256 = "422295005e5d6f21bf85dd6812118b606104d7fec0af033cd4e1351d90af6206"
COMPARISONS_SHA256 = "3baef45d2a5ccbb6d9c1293a114ecd3d5e1d60f9d21322ad0c9351698af407fe"
IDS = {EXECUTION: ("pr47-step3a-partition-graph", "1.0.0"), COMPARISONS: ("pr47-development-comparisons", "1.0.0")}
#: Earlier revisions under which evidence was produced, kept byte for byte: revision -> (path, canonical SHA-256).
HISTORICAL = {3: (ROOT / "step3a_execution_v1.json",
                  "c338b041b7a1854e3c15f61e9664648790a78c08781d78e5df3e0308df5d668a")}


class RegistrationError(ValueError):
    pass


def canonical(path: Path) -> str:
    from feature_research.research_records import content_digest
    return content_digest(dict(registration=json.loads(Path(path).read_text(encoding="utf-8"))))


def load(path: Path = EXECUTION) -> Dict[str, Any]:
    want = {EXECUTION: EXECUTION_SHA256, COMPARISONS: COMPARISONS_SHA256}[Path(path)]
    got = canonical(path)
    if got != want:
        raise RegistrationError(f"{Path(path).name}: canonical SHA-256 {got} is not the pinned {want}")
    reg = json.loads(Path(path).read_text(encoding="utf-8"))
    if (reg.get("id"), reg.get("version")) != IDS[Path(path)]:
        raise RegistrationError("unexpected registration identity")
    return reg


def _check(name: str, passed: bool, detail: Any = None) -> Dict[str, Any]:
    return {"check": name, "passed": bool(passed), "detail": detail}


def _json(value: Any) -> Any:
    return json.loads(json.dumps(value))


def verify() -> List[Dict[str, Any]]:
    """Re-derive the registrations' structures, counts and governing digests from code and records."""
    from feature_research import arbiter_refinement as R, pr46_amendment as A, stage_value as SV
    from feature_research import arbiter_registration as AR, pr47_asof_features as D
    from . import amendment as GA, execution as EX, feasibility as F, glass_continuation as GC, profiling as P
    from . import registration as R2B
    ex, cmp = load(EXECUTION), load(COMPARISONS)
    out = []
    for number, (path, digest) in HISTORICAL.items():
        out.append(_check(f"revision {number} registration kept byte for byte (historical evidence)",
                          path.is_file() and canonical(path) == digest
                          and json.loads(path.read_text(encoding="utf-8"))["revision"]["number"] == number
                          and {k: ex["revision"]["supersedes"].get(k) for k in ("revision", "canonical_sha256", "path")}
                          == {"revision": number, "canonical_sha256": digest,
                              "path": path.relative_to(BANK_ROOT).as_posix()},
                          digest))
    amend = ex["prerequisites"]["step2b_amendment"]
    a_checks = GA.verify()
    out.append(_check("Step 2B GLASS amendment: digest, bounds and application",
                      (amend["id"], amend["version"], amend["canonical_sha256"]) == (GA.ID, GA.VERSION, GA.SHA256)
                      and amend["amends"] == R2B.SHA256
                      and all(c["passed"] for c in a_checks),
                      [c["check"] for c in a_checks if not c["passed"]]))
    fz = ex["feasibility"]
    out.append(_check("feasibility validation: procedure, steps, limits, selections, constraints and relaxations",
                      fz["procedure"] == F.PROCEDURE and fz["record"] == F.RECORD
                      and fz["steps"] == [list(s) for s in F.STEPS] and fz["limits_seconds"] == F.LIMITS
                      and fz["selections_per_fit"] == list(F.SELECTIONS)
                      and fz["constraints"] == F.expected_constraints()
                      and fz["relaxations"] == _json(F.RELAXATIONS) and fz["pathway"] == F.PATHWAY))
    cont = ex["profiling"]["continuation"]
    out.append(_check("GLASS continuation: procedure, base record, superseded steps and limits",
                      cont["procedure"] == GC.PROCEDURE and cont["record"] == GC.RECORD and cont["base"] == GC.BASE
                      and cont["superseded"] == [list(s) for s in GC.SUPERSEDED]
                      and cont["retained_kinds"] == GC.retained_kinds() and cont["hardware"] == list(GC.HARDWARE)
                      and GC.BASE["procedure"] == P.PROCEDURE and cont["limits_seconds"] == P.LIMITS))
    code = GC.code_reconciliation()
    if not code["reconciled"]:                  # Step 3B: through its registered files to the decided code first
        from . import design
        code = design.continuation_code()
    out.append(_check("code reconciliation: the code differs from the profiled code only in the registered files",
                      code["reconciled"] and cont["code"]["changed"] == GC.CHANGED
                      and cont["code"]["added"] == list(GC.ADDED)
                      and cont["code"]["profiled_code_sha256"] == GC.BASE["code_sha256"],
                      {k: code[k] for k in ("profiled_code_sha256", "current_code_sha256")}))
    sections = GC.settings_reconciliation()
    out.append(_check("settings reconciliation: every retained kind's settings section is the profiled one",
                      sections["reconciled"] and cont["retained_sections"] == GC.RETAINED_SECTIONS,
                      sections["differ"]))
    pre = ex["prerequisites"]
    out.append(_check("Step 2B registration digest", pre["step2b"]["canonical_sha256"] == R2B.SHA256, R2B.SHA256))
    out.append(_check("Step 2A registration digest", pre["step2a"]["registration"] == D.REGISTRATION_SHA256,
                      D.REGISTRATION_SHA256))
    out.append(_check("outer block fingerprint", ex["blocks"]["fingerprint"] == G.FOLD_FINGERPRINT))
    kinds = {k: {"arm": v["arm"] or "shared", "entry": v["entry"], "parents": list(v["parents"]), "lane": v["lane"],
                 "outputs": v["outputs"]} for k, v in G.KINDS.items()}
    out.append(_check("node kinds, entry points, parents, lanes and outputs", ex["nodes"]["kinds"] == kinds))
    out.append(_check("request producers and outputs",
                      ex["nodes"]["requests"]["producers"] == _json(G.REQUEST_PRODUCERS)
                      and ex["nodes"]["requests"]["outputs"] == G.REQUEST_OUTPUTS))
    for d in G.DESIGNS:
        g = G.build(d)
        structural = G.verify(g)
        out.append(_check(f"{d}: structural checks", all(c["passed"] for c in structural),
                          [c["check"] for c in structural if not c["passed"]]))
        L = G.ledger(g)
        reg = ex["ledger"]["designs"][d]
        out.append(_check(f"{d}: ledger totals", reg["fixed"] == L["total"]["fixed"]
                          and reg["conditional_max"] == L["total"]["conditional_max"]
                          and (reg["bundles"], reg["nodes"], reg["requests"]) == (L["bundles"], L["nodes"], L["requests"]),
                          {"bundles": L["bundles"], "nodes": L["nodes"], "requests": L["requests"]}))
    out.append(_check("per-kind expansions", ex["ledger"]["per_kind"] == _json({k: G.expand(k) for k in (*G.KINDS, "request")})))
    out.append(_check("ledger shape and categories", ex["ledger"]["shape"] == dict(G.Shape().__dict__)
                      and ex["ledger"]["categories"] == list(G.CATEGORIES)))
    out.append(_check("worker environment and failure classes",
                      ex["execution"]["worker_environment"] == EX.WORKER_ENV
                      and ex["execution"]["failures"] == {"retried_on_resume": list(EX.RETRIABLE),
                                                          "terminal": list(EX.TERMINAL)}))
    prof = ex["profiling"]
    out.append(_check("profiling procedure, context, limits and permitted outputs",
                      prof["procedure"].startswith(P.PROCEDURE + " ") and prof["context"] == P.PROFILE_CONTEXT
                      and prof["limits_seconds"] == P.LIMITS and prof["glass_step_fits"] == P.GLASS_STEP_FITS
                      and prof["permitted"] == list(P.PERMITTED) and prof["meter_details"] == list(P.METER_DETAILS)))
    dec = ex["decision"]
    out.append(_check("decision factors, reserves, GLASS evidence per fit and the request allowance",
                      dec["m3_factor"] == P.M3_FACTOR and dec["evidence_per_fit"] == P.GLASS_FIT_EVIDENCE
                      and dec["reserves_hours"] == {k: v for k, v in P.RESERVES.items() if k != "recovery_share"}
                      and dec["recovery_share"] == P.RESERVES["recovery_share"]
                      and {k: dec["request_allowance"][k] for k in P.REQUEST_ALLOWANCE} == P.REQUEST_ALLOWANCE))
    s4 = ex["ledger"]["downstream"]["stage4"]
    s4pre = G.stage4_preliminary()
    out.append(_check("Stage 4 preliminary expansion and its reserve",
                      s4["per_site_upper_bounds"] == G.STAGE4_PER_SITE and _json(s4["expansion"]) == _json(s4pre)
                      and G.STAGE4_FACTORS["fit_seconds"] >= G.STAGE4_MEASURED["largest_fit"]
                      and P.RESERVES["stage4_and_reliability"] >= s4pre["serial_hours"],
                      {"serial_hours": s4pre["serial_hours"], "reserve": P.RESERVES["stage4_and_reliability"]}))
    out.append(_check("Stage 4 consumers", ex["stage4_plan"]["consumers"] == G.STAGE4_CONSUMERS))
    out.append(_check("router accepted statuses (PR 38 frozen protocol)",
                      ex["procedures"]["router_protocol"]["accepted"] == list(_accepted())))
    out.append(_check("GLASS fit-time attributes dropped from the serving copy",
                      "GLASS_FIT_ONLY" in ex["procedures"]["glass_serving_copy"] and bool(EX.GLASS_FIT_ONLY)))
    gov = cmp["governing"]
    spec = BANK_ROOT / gov["comparison_specification"]["path"]
    amend = BANK_ROOT / gov["amendment"]["path"]
    out.append(_check("comparison specification 1.0.0 digest", R.canonical(spec) ==
                      gov["comparison_specification"]["canonical_sha256"]))
    out.append(_check("comparison amendment 1.1.0 digest", R.canonical(amend) == gov["amendment"]["canonical_sha256"]
                      == A.AMENDMENT_SHA256))
    try:
        A.read()                                     # 1.1.0 authenticates 1.0.0 and protocol 1.0.1
        ok = True
    except Exception as exc:                         # pragma: no cover - recorded, never raised
        ok = str(exc)
    out.append(_check("amendment 1.1.0 reads (binds 1.0.0 and protocol 1.0.1)", ok is True, ok))
    out.append(_check("protocol 1.0.1 digest", gov["protocol"]["canonical_sha256"] == AR.DIGEST))
    fam = cmp["family"]
    out.append(_check("primary family size", fam["m"] == len(fam["slots"]) == 8))
    out.append(_check("margins are protocol 1.0.1's (verdict probes)",
                      cmp["margins"]["loss"] == cmp["margins"]["ap"] == 0.005
                      and R.verdict(0.0051, 0.02, 0.01, 0.0, True, 0.0) == "improved"
                      and R.verdict(-0.004, 0.004, 0.0, 0.0, True, 0.0) == "comparable"
                      and R.verdict(-0.02, -0.0051, -0.01, 0.0, True, 0.0) == "worse"
                      and R.verdict(-0.004, 0.02, 0.0, 0.0, True, 0.0) == "noninferior"))
    out.append(_check("bootstrap seed and replicates (PR 45 training side)",
                      "seed 4506" in cmp["uncertainty"]["bootstrap"] and "12,000" in cmp["uncertainty"]["bootstrap"]
                      and (SV.SEED, SV.REPLICATES) == (4506, 12000)))
    s4 = ex["populations"]["stage4"]["excluded_block"]["folds"]
    out.append(_check("corrected outer population equals the registered Stage 4 outer rows",
                      cmp["populations"]["corrected_outer"]["rows"] == sum(v["outer"]["eligible"] for v in s4.values())
                      and cmp["populations"]["corrected_outer"]["per_fold"] == {k: v["outer"] for k, v in s4.items()}))
    return out


def _accepted():
    from shared.stage2.evaluation_protocol import ACCEPTED_FIT_STATUSES
    return ACCEPTED_FIT_STATUSES


def populations_match(preflight: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The preflight's fit-free pools and Stage 4 populations against the registered ones."""
    ex = load(EXECUTION)
    reg = ex["populations"]
    keys = ("fitting_rows", "fitting_positives", "history_only_rows", "history_only_positives", "first_eligible_day")
    pools = {n: {k: v[k] for k in keys} for n, v in preflight["pools"].items()}
    out = [_check("pools equal the registered populations", pools == reg["pools"],
                  sorted(n for n in pools if pools[n] != reg["pools"].get(n)))]
    for d in G.DESIGNS:
        got = _json(preflight["designs"][d]["stage4"])
        want = reg["stage4"][d]
        same = all(got["folds"][k]["fit_rows"] == want["folds"][k]["fit_rows"]
                   and got["folds"][k]["outer"]["eligible"] == want["folds"][k]["outer"]["eligible"]
                   for k in want["folds"]) and got["final"]["fit_rows"] == want["final"]["fit_rows"]
        out.append(_check(f"{d}: Stage 4 populations equal the registered ones", same))
    return out
