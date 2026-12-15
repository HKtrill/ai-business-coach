"""
corrected_cascade.recovery
==========================
PR 47 Step 3B recovery supplement (``pr47-step3b-recovery 1.0.0``,
``research_logs/pr47/step3b_recovery_v1.json``): the registered, narrowly scoped recovery of the
authoritative Step 3B run ``c3_20261211_013655``, whose only failures are four GLASS nodes (one router
rejected by the PR 38 M3/M4 reproduction rule, three cross-fits stopped by a proven-infeasible inner
Pass 1 selection) and their thirteen descendants.

Two conditional rules, applied only to the recovery nodes and only where the registered procedure
does not already succeed (``supplement_status``):

R1  bounded time-limited incumbent (``valid_unproven_bounded``). A selection that ended as a CBC
    time-limit incumbent and whose identical repeat (M3) selected different rules is accepted if: the
    in-process independent validation found no problem in either phase; CBC's log authenticates the
    stop, the incumbent objective and a finite search bound; the selection meets its rule-count,
    union-ratio and union-support floors on its own recorded counts (and the frozen recount of the
    evidence); its union coverage is within ``GAP_MAX`` of the Phase 1 bound; the repeat raised no
    error, is itself a validated ILP selection with authenticated solver and validation evidence of
    both phases (retained in full, ``REPEAT_KEY``), solved the SAME optimisation problem (equal problem
    fingerprints: selection population, candidate contract and constraints, ``PROBLEM_KEY``) so that the
    bound is shared, lies within ``GAP_MAX`` of that bound and meets the same floors, and the two
    coverages differ by at most ``STABILITY_MAX`` of the bound. The FIRST fit is the artifact (the
    repeat is evidence only, never substituted); the frozen artifact must route its fitting rows
    identically after a serialisation round trip. Historical evidence that kept only the repeat's
    summary (rule ids and counts) supports a retrospective diagnosis, never an acceptance.

R2  empty Pass 1 (``pass1_empty_no_decision``). When the registered non-empty Pass 1 selection is
    PROVEN infeasible (CBC proof or a proven candidate shortfall), that Pass 1 issues no decision: the
    selection returns no rule, its report keeps the original infeasibility proof and is marked with the
    disposition, every row it would have judged stays in the Pass 2 population, Pass 2 keeps every
    registered constraint, and unresolved rows abstain to Stage 3. An unproven failure (no solution,
    greedy failure) is never turned into an empty Pass 1. Feasible selections are untouched.

Ledger: a proof of infeasibility ends a selection before Phase 2 (or before CBC); ``ledger`` reconciles a
recovered GLASS node with the registered bounds after adding back exactly the phases its authenticated R2
proofs omitted, and keeps first fits, conditional M3 repeats and the original failed attempts apart.

Everything else is the registered Step 3B procedure. Completed work is reused byte for byte: original
receipts, contracts, attempts and failure records are only read; recovered nodes live in their own
namespace (``recovery/<slug>/`` and ``recovered_<slug>.json``) under recovery contracts that name the
original contract they replace, the supplement and the recovery code.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
import traceback
import warnings
from fractions import Fraction
from pathlib import Path
from time import perf_counter, process_time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import graph as G
from .store import NodeStore, StateError, _sha256_file, slug

ID = "pr47-step3b-recovery"
VERSION = "1.0.3"
PROCEDURE = f"{ID} {VERSION}"
#: Canonical SHA-256 of ``step3b_recovery_v1.json`` (held in ``recovery_pin``; its text is fixed by it).
from .recovery_pin import SHA256  # noqa: E402
PIN_FILE = "corrected_cascade/recovery_pin.py"
REGISTRATION_FILE = "step3b_recovery_v1.json"

#: Step 3B files this layer changes, with their registered EXECUTED digests (the Step 3B registration's
#: ``identities.executed.files``), and the files it adds. Substituting the first and leaving out the second
#: reproduces the executed code identity of the run.
CHANGED = {
    "corrected_cascade/__main__.py": "eaee3a29d7abc46aa8c8a5ff9998debd84747af778181262993308c1dae0eb82",
    "corrected_cascade/design.py": "d3fba674ceb98b6570efde932e6c28c090ce0b6954d0d909243416c43cb8e36a",
    "corrected_cascade/step3b.py": "affd340c602b3c1142c3172135829f7b08570f530c7c4c77814a4d16adc932d2",
    "corrected_cascade/streams.py": "25e633995ca455bada6efc71eb9f1b7207ea759e20906431835ea3667c5c8d1e",
}
ADDED = ("corrected_cascade/recovery.py", "corrected_cascade/recovery_diagnostics.py", "corrected_cascade/recovery_pin.py")
#: Registered recovery files that lie inside the repository-wide TREE identity a run's plan records
#: (``research_records.code_identity`` -> ``upstream_regeneration.records.code_identity``, whose roots exclude
#: ``corrected_cascade``): the recovery test module only. Leaving them out restores the executed tree.
TREE_ADDED = ("tests/corrected_cascade/test_step3b_recovery.py",)

# -- dispositions --------------------------------------------------------------------------------------------
EMPTY = "pass1_empty_no_decision"
BOUNDED = "valid_unproven_bounded"
EMPTY_DISPOSITION = "empty_no_decision"
#: Most severe first: the frozen order with the two supplement dispositions after the undocumented
#: incumbent (both are accepted, below every historical accepted status).
def _order() -> Tuple[str, ...]:
    from shared.stage2 import evaluation_protocol as ep
    out = list(ep.FIT_STATUSES)
    i = out.index(ep.FIT_UNPROVEN_UNDOCUMENTED) + 1
    return tuple(out[:i] + [EMPTY, BOUNDED] + out[i:])


def accepted_statuses() -> Tuple[str, ...]:
    from shared.stage2 import evaluation_protocol as ep
    return tuple(ep.ACCEPTED_FIT_STATUSES) + (EMPTY, BOUNDED)


#: R1 safeguards (exact rationals).
GAP_MAX = Fraction(1, 10)          # union coverage >= 90% of CBC's Phase 1 upper bound
STABILITY_MAX = Fraction(1, 100)   # the repeat's coverage within 1% of the bound

RECOVERY_DIR = "recovery"
RECEIPT_PREFIX = "recovered"
PLAN_RECORD = "recovery_plan"
JOURNAL = "recovery_session"
PROGRESS = "step3b_recovery_progress.json"
CONTRACT_FORMAT = "pr47.step3b.recovery_contract/1"
#: The full selection reports of the M3 repeat, retained beside the registered M3 summary (``E.M3_KEY``).
REPEAT_KEY = "recovery_repeat"
REPEAT_FORMAT = "pr47.step3b.recovery_repeat/1"
#: The optimisation problem a selection solved, recorded in its report by the recovery hook.
PROBLEM_KEY = "problem"
PROBLEM_FORMAT = "pr47.step3b.recovery_problem/1"
GLASS_KINDS = ("glass_router", "glass_crossfit")
#: What each recovered kind runs differently (everything else: the registered runner unchanged).
PROCEDURES = {
    "glass_crossfit": ["R2 empty Pass 1 on a proven-infeasible Pass 1 selection", "R1 bounded incumbent"],
    "glass_router": ["R2 empty Pass 1 on a proven-infeasible Pass 1 selection", "R1 bounded incumbent",
                     "frozen-artifact round-trip routing check"],
}


class RecoveryError(RuntimeError):
    """The recovery is refused (identity, scope, state or allocation)."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise RecoveryError(message)


# ---------------------------------------------------------------------------------------------------
# registration and code layer
# ---------------------------------------------------------------------------------------------------
def pin_text(digest: str) -> str:
    """The only admissible content of ``recovery_pin.py`` for ``digest`` (LF line ends)."""
    return ('"""\n'
            "PR 47 Step 3B recovery: the canonical SHA-256 of ``research_logs/pr47/step3b_recovery_v1.json``.\n\n"
            "Kept apart so that the registration can pin every other recovery file without a circular hash;\n"
            "this file's content must equal ``corrected_cascade.recovery.pin_text(SHA256)``.\n"
            '"""\n'
            f'SHA256 = "{digest}"\n')


def _path() -> Path:
    from upstream_regeneration.records import BANK_ROOT
    return Path(BANK_ROOT) / "research_logs" / "pr47" / REGISTRATION_FILE


def registration(path: Optional[Path] = None) -> Dict[str, Any]:
    """The supplement, refused unless its canonical digest is the pinned one."""
    from feature_research.research_records import content_digest
    reg = json.loads(Path(path or _path()).read_text(encoding="utf-8"))
    got = content_digest({"registration": reg})
    _require(got == SHA256, f"{REGISTRATION_FILE}: canonical SHA-256 {got} != pinned {SHA256}")
    return reg


def registration_pin() -> Dict[str, Any]:
    return {"id": ID, "version": VERSION, "canonical_sha256": SHA256}


def scope() -> Dict[str, Any]:
    """The run this supplement recovers: its failed and blocked nodes and the pins of its records."""
    return registration()["scope"]


def code_layer(root: Optional[Path] = None) -> Dict[str, Any]:
    """
    The recovery layer of this tree: absent (a Step 3B tree), or present with every recovery file at its
    registered digest and the pin canonical. ``substitute`` / ``skip`` turn this tree back into the
    executed Step 3B code (``design.code_reconciliation``).
    """
    from upstream_regeneration.records import BANK_ROOT, file_sha256_lf
    root = Path(root or BANK_ROOT)
    if not any((root / rel).is_file() for rel in ADDED):
        return {"present": False, "substitute": {}, "skip": [], "authenticated": True, "failures": []}
    failures: List[str] = []
    try:
        files = dict(registration()["identities"]["recovery"]["files"])
    except Exception as exc:
        return {"present": True, "substitute": dict(CHANGED), "skip": list(ADDED), "authenticated": False,
                "failures": [f"registration: {exc}"[:300]]}
    want = (set(CHANGED) | set(ADDED)) - {PIN_FILE}
    if set(files) != want:
        failures.append(f"registered recovery files {sorted(files)} are not {sorted(want)}")
    got = {rel: (file_sha256_lf(root / rel) if (root / rel).is_file() else None) for rel in files}
    failures += [f"{rel} is not the registered recovery file" for rel in sorted(files) if got[rel] != files[rel]]
    pin = root / PIN_FILE
    text = pin.read_bytes().replace(b"\r\n", b"\n").decode("utf-8") if pin.is_file() else None
    if text != pin_text(SHA256):
        failures.append(f"{PIN_FILE} is not the canonical text of the pinned registration digest")
    return {"present": True, "substitute": dict(CHANGED), "skip": list(ADDED), "authenticated": not failures,
            "failures": failures, "files": got, "pin": {"file": PIN_FILE, "canonical_sha256": SHA256}}


# ---------------------------------------------------------------------------------------------------
# R2: the empty Pass 1 disposition (installed in the process that fits a recovery node)
# ---------------------------------------------------------------------------------------------------
_SAVED: Dict[str, Any] = {}


def _sha(*parts: bytes) -> str:
    import hashlib
    h = hashlib.sha256()
    for part in parts:
        h.update(len(part).to_bytes(8, "big") + part)
    return h.hexdigest()


def _canon(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=repr).encode("utf-8")


def _v(v: Any) -> Any:
    """A canonical scalar (Python float repr for every floating type, int for every integer type)."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return v


def _scalars(obj: Any) -> Dict[str, Any]:
    """The configuration scalars of a selector component (no caches, no per-solve state)."""
    out = {}
    for k, v in sorted(vars(obj).items()) if hasattr(obj, "__dict__") else ():
        if k.startswith("_") or k.endswith("_") or k.startswith("last_"):
            continue
        if v is None or isinstance(v, (bool, int, float, str, np.generic)):
            out[k] = _v(v)
        elif isinstance(v, (tuple, list)) and all(x is None or isinstance(x, (bool, int, float, str, np.generic))
                                                  for x in v):
            out[k] = [_v(x) for x in v]
    return out


def problem_fingerprint(y, candidates: Sequence[Any], constraints: Mapping[str, Any], *, index=None) -> Dict[str, Any]:
    """
    The identity of one selection problem: its population (row index when known, labels in order), its
    candidate contract (every candidate's definition, validation metrics and covered rows) and its
    constraints and selector configuration. Two selections with equal ``problem_sha256`` solved the same
    integer programme, so a valid upper bound of one bounds the other.
    """
    yy = np.asarray(y).astype(np.int8).ravel()
    idx = None if index is None else _sha(_canon([str(v) for v in index]))
    population = _sha(b"population/1", len(yy).to_bytes(8, "big"), yy.tobytes(), (idx or "").encode())
    cands = _sha(b"candidates/1", *[_canon(c) for c in candidates])
    cons = _sha(b"constraints/1", _canon(dict(constraints)))
    return {"format": PROBLEM_FORMAT, "rows": int(len(yy)), "positives": int(yy.sum()), "index_sha256": idx,
            "population_sha256": population, "candidates": len(candidates), "candidates_sha256": cands,
            "constraints_sha256": cons, "problem_sha256": _sha(b"problem/1", population.encode(), cands.encode(),
                                                                cons.encode())}


def _candidate(rule, n_rows: int) -> List[Any]:
    """One candidate's contract: its public fields and its covered positional rows."""
    import dataclasses
    from glass_pipeline.glass_router.ilp_rule_selector.utils import get_covered_array
    try:
        rows = _sha(get_covered_array(rule, n_rows).tobytes())
    except Exception as exc:                                    # recorded: the selector would refuse it too
        rows = f"unavailable: {type(exc).__name__}"
    fields = ({f.name: getattr(rule, f.name) for f in dataclasses.fields(rule) if not f.name.startswith("_")}
              if dataclasses.is_dataclass(rule) else _scalars(rule))
    seg = fields.pop("segment", None)
    return [sorted([str(f), _v(b)] for f, b in seg) if seg is not None else None,
            {k: _v(v) for k, v in sorted(fields.items())}, rows]


def install() -> None:
    """
    In the process that fits a recovery node: (R2) wrap ``GlassRouterPipeline._fit_pass1_only`` so that a
    PROVEN-infeasible Pass 1 selection returns no rule; (R1) wrap ``ILPRuleSelector._optimize_pass`` so that
    every selection report records the problem it solved (``PROBLEM_KEY``). Neither changes a selection.
    """
    from glass_pipeline.glass_router.pipeline import glass_router_pipeline as GRP
    from glass_pipeline.glass_router.ilp_rule_selector import ilp_rule_selector as S
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
    if "fit_pass1_only" in _SAVED:
        return
    real = GRP.GlassRouterPipeline._fit_pass1_only
    real_opt = S.ILPRuleSelector._optimize_pass

    def _optimize_pass(self, candidates, min_rules, max_rules, pass_name, scoring_mode, y_val=None, **kw):
        n = 0 if y_val is None else len(y_val)
        fp = problem_fingerprint(
            np.zeros(0) if y_val is None else y_val, [_candidate(r, n) for r in candidates],
            {"pass_name": pass_name, "scoring_mode": scoring_mode, "min_rules": min_rules, "max_rules": max_rules,
             "kwargs": {k: _v(v) for k, v in sorted(kw.items())},
             "time_limit_per_solve": self.TIME_LIMIT_PER_SOLVE, "selector": _scalars(self),
             **{name: _scalars(getattr(self, name, None)) for name in
                ("quality_filter", "novelty_analyzer", "diversity_analyzer", "greedy_selector", "ilp_builder")}},
            index=getattr(y_val, "index", None))
        try:
            return real_opt(self, candidates, min_rules, max_rules, pass_name, scoring_mode, y_val=y_val, **kw)
        finally:
            rep = (getattr(self, "selection_report_", None) or {}).get(pass_name)
            if isinstance(rep, dict):
                rep[PROBLEM_KEY] = fp

    def _fit_pass1_only(self, X, y, generator, evaluator, selector):
        try:
            return real(self, X, y, generator, evaluator, selector)
        except SelectorInfeasibleError as exc:
            rep = (getattr(selector, "selection_report_", None) or {}).get(GRP.PASS1_REPORT_KEY)
            if not exc.proven or not isinstance(rep, dict) or rep.get("source") != "infeasible":
                raise                                   # only a proof of infeasibility becomes an empty Pass 1
            rep.update(disposition=EMPTY_DISPOSITION, supplement=PROCEDURE, n_selected=0, selected_rule_ids=[],
                       proof=str(exc).splitlines()[0][:400])
            self.__dict__.setdefault("recovery_empty_pass1_", []).append(
                {"rows": int(len(y)), "positives": int(np.asarray(y).astype(int).sum()), "proof": rep["proof"]})
            return []
    _SAVED["fit_pass1_only"] = (GRP.GlassRouterPipeline, real)
    _SAVED["optimize_pass"] = (S.ILPRuleSelector, real_opt)
    GRP.GlassRouterPipeline._fit_pass1_only = _fit_pass1_only
    S.ILPRuleSelector._optimize_pass = _optimize_pass


def installed() -> bool:
    return {"fit_pass1_only", "optimize_pass"} <= set(_SAVED)


def uninstall() -> None:
    saved = _SAVED.pop("fit_pass1_only", None)
    if saved:
        saved[0]._fit_pass1_only = saved[1]
    saved = _SAVED.pop("optimize_pass", None)
    if saved:
        saved[0]._optimize_pass = saved[1]


def document_unproven(ev: Dict[str, Any], refit) -> Dict[str, Any]:
    """
    PR 38 M3 exactly as registered (``runner.document_unproven``: the identical fit repeated once, its
    summary in ``E.M3_KEY``) and, beside it, the repeat's FULL selection reports (``REPEAT_KEY``): R1 needs
    the repeat's solver states, logs, validation problems and problem fingerprints, and the ledger needs its
    R2 proofs. The original reports are never changed.
    """
    from stage2_crossfit import evidence as E
    from .execution import jsonable
    keys = E.unproven_selections(ev)
    if keys:
        try:
            reports = refit().selection_reports()
        except Exception as exc:                    # recorded; the status stays undocumented
            err = f"{type(exc).__name__}: {exc}"
            ev[E.M3_KEY] = E.m3_record(keys, error=err)
            ev[REPEAT_KEY] = {"format": REPEAT_FORMAT, "error": err, "keys": list(keys), "reports": None}
        else:
            ev[E.M3_KEY] = E.m3_record(keys, reports)
            ev[REPEAT_KEY] = {"format": REPEAT_FORMAT, "error": None, "keys": list(keys),
                              "reports": jsonable(E._glass_slots(reports))}
    return ev


# ---------------------------------------------------------------------------------------------------
# R1 and R2: the supplement's fit status
# ---------------------------------------------------------------------------------------------------
def _num(v) -> Optional[Fraction]:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        return None
    return Fraction(str(v))


def _floors_met(rows, good, n_selected, rep) -> List[str]:
    out = []
    if not isinstance(rows, int) or not isinstance(good, int) or rows <= 0:
        return [f"union counts missing ({rows!r}, {good!r})"]
    floor = rep.get("union_ratio_floor")
    if floor is not None and Fraction(good, rows) < Fraction(str(floor)):
        out.append(f"union {rep.get('union_ratio')} {good}/{rows} below {floor}")
    if rep.get("union_support_floor") is not None and rows < int(rep["union_support_floor"]):
        out.append(f"union rows {rows} below {rep['union_support_floor']}")
    if n_selected is not None and not (int(rep.get("min_rules", 0)) <= int(n_selected) <= int(rep.get("max_rules", 10 ** 6))):
        out.append(f"{n_selected} rules outside [{rep.get('min_rules')}, {rep.get('max_rules')}]")
    return out


def _phase_evidence(rep: Mapping[str, Any], who: str) -> List[str]:
    """
    Authenticated solver and validation evidence of a validated ILP selection (fit or repeat): Phase 1 a
    CBC time-limit incumbent (``feasible_unproven``, sol_status 2, log "Stopped on time limit") or a proven
    optimum (``proven_optimal``, sol_status 1, log "Optimal solution found"); Phase 2 present as a usable
    solution (proven or time-limited incumbent); no validation problem in either phase.
    """
    out: List[str] = []
    p1, p2 = rep.get("phase1"), rep.get("phase2")
    if not isinstance(p1, Mapping) or not isinstance(p2, Mapping):
        return [f"{who}: no solver record of both phases"]
    log = p1.get("solver_log") or {}
    result = str(log.get("result") or "")
    if p1.get("state") == "feasible_unproven":
        if p1.get("sol_status") != 2 or not result.startswith("Stopped on time limit"):
            out.append(f"{who}: Phase 1 is not an authenticated time-limit incumbent "
                       f"(sol_status {p1.get('sol_status')!r}, log {log.get('result')!r})")
    elif p1.get("state") == "proven_optimal":
        if p1.get("sol_status") != 1 or not result.startswith("Optimal solution found"):
            out.append(f"{who}: Phase 1 is not an authenticated proven optimum "
                       f"(sol_status {p1.get('sol_status')!r}, log {log.get('result')!r})")
    else:
        out.append(f"{who}: Phase 1 state {p1.get('state')!r}")
    if p2.get("state") not in ("proven_optimal", "feasible_unproven"):
        out.append(f"{who}: Phase 2 state {p2.get('state')!r}")
    if p1.get("problems") or p2.get("problems"):
        out.append(f"{who}: the in-process independent validation reported problems "
                   f"{list(p1.get('problems') or []) + list(p2.get('problems') or [])}"[:300])
    if p1.get("problems") is None or p2.get("problems") is None:
        out.append(f"{who}: the independent validation result of a phase is missing")
    return out


def _same_constraints(rep: Mapping[str, Any], rerun: Mapping[str, Any]) -> List[str]:
    keys = ("min_rules", "max_rules", "union_ratio", "union_ratio_floor", "union_support_floor", "union_leakage_cap",
            "novelty_floor", "base_reuse_limit", "union_objective", "scoring_mode")
    return [f"repeat: {k} {rerun.get(k)!r} is not the fit's {rep.get(k)!r}" for k in keys if rerun.get(k) != rep.get(k)]


def bounded(rep: Mapping[str, Any], rerun: Optional[Mapping[str, Any]], m3_error: Optional[str], *,
            retained: bool = True) -> Dict[str, Any]:
    """
    R1 for one selection. ``rerun`` is the repeat's FULL selection report (``REPEAT_KEY``); ``retained``
    False means only the M3 summary exists (historical evidence): the result is then a retrospective
    diagnosis of the numbers, never an acceptance. Problems are split into ``evidence`` (what an
    acceptance must authenticate) and ``numbers`` (bound gap, floors, instability); ``accepted`` needs
    neither.
    """
    evidence: List[str] = []
    numbers: List[str] = []
    p1 = rep.get("phase1") or {}
    log = p1.get("solver_log") or {}
    if rep.get("source") != "ilp" or rep.get("lexicographic_guarantee") == "proven":
        evidence.append("not an unproven ILP incumbent")
    if p1.get("state") != "feasible_unproven" or p1.get("sol_status") != 2:
        evidence.append(f"Phase 1 is not a time-limited incumbent (state {p1.get('state')!r})")
    if not str(log.get("result", "")).startswith("Stopped on time limit"):
        evidence.append(f"CBC log does not authenticate a time-limit stop ({log.get('result')!r})")
    evidence += _phase_evidence(rep, "fit")
    bound, objective = _num(log.get("bound")), _num(log.get("objective"))
    if bound is None or objective is None or bound <= 0 or log.get("bound_basis") != "search":
        evidence.append("no finite search bound and incumbent objective in the CBC log")
    cov = rep.get("union_coverage")
    numbers += _floors_met(rep.get("union_rows"), rep.get("union_good"), rep.get("n_selected"), rep)
    gap = stability = rerun_gap = None
    if bound is not None and bound > 0 and isinstance(cov, int):
        gap = (bound - cov) / bound
        if cov > bound:
            evidence.append(f"coverage {cov} above the bound {bound}")
        elif gap > GAP_MAX:
            numbers.append(f"bound gap {float(gap):.4f} above {float(GAP_MAX)}")
    if m3_error:
        evidence.append(f"the repeat raised: {m3_error}"[:300])
    comparable = None
    if not isinstance(rerun, Mapping):
        evidence.append("no repeated selection")
    else:
        rcov = rerun.get("union_coverage")
        if rerun.get("source") != "ilp":
            evidence.append(f"the repeat is not an ILP selection ({rerun.get('source')!r})")
        if not retained:
            evidence.append("the repeat's solver states, logs, validation results and problem fingerprint were not "
                            "retained (historical M3 summary): retrospective diagnosis only")
        else:
            evidence += _phase_evidence(rerun, "repeat")
            evidence += _same_constraints(rep, rerun)
            fa, fb = rep.get(PROBLEM_KEY), rerun.get(PROBLEM_KEY)
            if not isinstance(fa, Mapping) or not isinstance(fb, Mapping) or not fa.get("problem_sha256"):
                evidence.append("no problem fingerprint for the fit or the repeat: comparability is not authenticated")
                comparable = False
            else:
                comparable = fa.get("problem_sha256") == fb.get("problem_sha256")
                if not comparable:
                    parts = [k for k in ("population_sha256", "candidates_sha256", "constraints_sha256")
                             if fa.get(k) != fb.get(k)]
                    evidence.append(f"the repeat solved a different problem ({', '.join(parts)} differ): the fit's "
                                    "bound does not bound it")
            rlog = (rerun.get("phase1") or {}).get("solver_log") or {}
            rbound = _num(rlog.get("bound"))
            if isinstance(cov, int) and rbound is not None and rbound > 0 and cov > rbound:
                evidence.append(f"coverage {cov} above the repeat's bound {rbound}")
            if ((rerun.get("phase1") or {}).get("state") == "proven_optimal" and isinstance(cov, int)
                    and isinstance(rcov, int) and cov > rcov):
                evidence.append(f"coverage {cov} above the repeat's proven optimum {rcov}")
        numbers += [f"repeat: {p}" for p in _floors_met(rerun.get("union_rows"), rerun.get("union_good"),
                                                        len(rerun.get("selected_rule_ids") or ()), rep)]
        if bound is not None and bound > 0 and isinstance(rcov, int) and isinstance(cov, int):
            rerun_gap = (bound - rcov) / bound
            stability = Fraction(abs(cov - rcov)) / bound
            if rcov > bound:
                evidence.append(f"repeat coverage {rcov} above the bound {bound}")
            elif rerun_gap > GAP_MAX:
                numbers.append(f"repeat bound gap {float(rerun_gap):.4f} above {float(GAP_MAX)}")
            if stability > STABILITY_MAX:
                numbers.append(f"coverage instability {float(stability):.4f} of the bound above {float(STABILITY_MAX)}")
        else:
            numbers.append("coverage of the repeat or of the fit missing")
    f = (lambda v: None if v is None else round(float(v), 6))
    problems = evidence + numbers
    return {"accepted": retained and not problems, "basis": "authoritative" if retained else "retrospective",
            "problems": problems, "evidence_problems": evidence, "number_problems": numbers,
            "numbers_within_r1": not numbers, "comparable": comparable, "coverage": cov,
            "repeat_coverage": None if not isinstance(rerun, Mapping) else rerun.get("union_coverage"),
            "phase1_bound": None if bound is None else float(bound), "bound_gap": f(gap),
            "repeat_bound_gap": f(rerun_gap), "instability": f(stability),
            "same_rules": isinstance(rerun, Mapping) and list(rerun.get("selected_rule_ids") or []) ==
            list(rep.get("selected_rule_ids") or []),
            "phase2_gap": ((rep.get("phase2") or {}).get("solver_log") or {}).get("gap_rel")}


def _slots(ev: Mapping[str, Any]) -> Dict[str, Any]:
    from stage2_crossfit import evidence as E
    return E._glass_slots(ev.get("selection_reports"))


def empty_key(ev: Mapping[str, Any], key: str) -> List[str]:
    """R2 checks of one Pass 1 key: the proof is kept, the disposition is marked and nothing is routed."""
    rep = _slots(ev).get(key) or {}
    problems = []
    if not key.startswith(("pass1", "inner_pass1")):
        problems.append("R2 applies to Pass 1 selections only")
    if rep.get("source") != "infeasible" or rep.get("disposition") != EMPTY_DISPOSITION:
        problems.append("the report is not a marked infeasible Pass 1 selection")
    proven = (rep.get("stage") is not None or (rep.get("phase1") or {}).get("state") == "infeasible")
    if not proven:
        problems.append("infeasibility is not proven")
    c = (ev.get("counts") or {}).get(key) or {}
    if c.get("routed_rows") != 0:
        problems.append(f"the empty Pass 1 routes {c.get('routed_rows')!r} rows")
    if key == "pass1" and (ev.get("rule_ids") or {}).get("pass1"):
        problems.append("the fitted Pass 1 still holds rules")
    return problems


def _retained_repeat(ev: Mapping[str, Any], key: str, summary, m3_error) -> Tuple[Any, bool, List[str]]:
    """
    The repeat of ``key`` R1 may judge: its retained full report, authenticated against the registered M3
    summary (the same source, rule ids and union counts; the same error), or - when nothing was retained
    (historical evidence) - the summary itself for a retrospective diagnosis.
    """
    from stage2_crossfit import evidence as E
    kept = ev.get(REPEAT_KEY)
    if not isinstance(kept, Mapping):
        return summary, False, []
    problems = []
    if kept.get("format") != REPEAT_FORMAT:
        problems.append(f"retained repeat format {kept.get('format')!r}")
    if kept.get("error") != m3_error:
        problems.append("the retained repeat's error is not the M3 record's")
    full = (kept.get("reports") or {}).get(key) if isinstance(kept.get("reports"), Mapping) else None
    if isinstance(full, Mapping):
        if not isinstance(summary, Mapping) or any(full.get(k) != summary.get(k) for k in E.M3_FIELDS):
            problems.append("the retained repeat report is not the repeat the M3 record summarises")
    return full, True, problems


def supplement_status(ev: Mapping[str, Any], arm_settings) -> Dict[str, Any]:
    """
    The fold's (or router's) status under the supplement: the registered status when it is accepted;
    otherwise each selection keeps its frozen status except an R2-marked proven-infeasible Pass 1
    (``pass1_empty_no_decision``) and an undocumented unproven incumbent that passes R1
    (``valid_unproven_bounded``). A stop, an incomplete or contradicted record, or any other status is
    never changed.
    """
    from stage2_crossfit import evidence as E
    from stage2_crossfit import runner
    from shared.stage2 import evaluation_protocol as ep
    hist = runner.fit_status(ev, arm_settings)
    base = {"supplement": PROCEDURE, "registered": {k: hist.get(k) for k in ("status", "accepted", "by_key")}}
    if hist["accepted"] or hist.get("status_only") or not hist.get("by_key") or hist.get("problems"):
        return {**hist, **base, "basis": "registered"}
    slots = _slots(ev)
    m3 = ev.get(E.M3_KEY) or {}
    by_key, detail, problems = dict(hist["by_key"]), {}, []
    for key, st in hist["by_key"].items():
        if st == ep.FIT_INFEASIBLE and (slots.get(key) or {}).get("disposition") == EMPTY_DISPOSITION:
            bad = empty_key(ev, key)
            detail[key] = {"rule": "R2", "problems": bad}
            if bad:
                problems += [f"{key}: {b}" for b in bad]
            else:
                by_key[key] = EMPTY
        elif st == ep.FIT_UNPROVEN_UNDOCUMENTED:
            summary = ((m3.get("selections") or {}).get(key) or {}).get("rerun")
            rerun, retained, extra = _retained_repeat(ev, key, summary, m3.get("error"))
            b = bounded(slots.get(key) or {}, rerun, m3.get("error"), retained=retained)
            if extra:
                b = {**b, "accepted": False, "problems": extra + b["problems"],
                     "evidence_problems": extra + b["evidence_problems"]}
            detail[key] = {"rule": "R1", **b}
            if b["accepted"]:
                by_key[key] = BOUNDED
            else:
                problems += [f"{key}: {p}" for p in b["problems"]]
    order = _order()
    status = min(by_key.values(), key=order.index)
    return {"status": status, "accepted": status in accepted_statuses(), "status_only": False,
            "by_key": by_key, "problems": problems, **base, "basis": "supplement", "rules": detail}


# ---------------------------------------------------------------------------------------------------
# artifact-level verification (R1 B1 on the fitted rules; R1 B5 frozen routing)
# ---------------------------------------------------------------------------------------------------
def verify_rules(glass, X_fit, y_fit, status: Mapping[str, Any]) -> Dict[str, Any]:
    """
    The full-population selections of a fitted router under R1 or R2, recounted from its rules alone on the
    population each was selected on (``pass1``: the fitting rows; ``pass2``: the Pass 2 remainder): rule
    count, union rows and good rows against the report, the union floors, and the novelty floor (every rule
    keeps >= ratio of its rows, and >= 1 row, uniquely). Raises ``StateError`` on any difference.
    """
    from glass_pipeline.glass_router.pipeline.glass_router_pipeline import GlassRouterPipeline as GRP
    y = np.asarray(y_fit).astype(int)
    reports = glass.selection_reports()
    rem = np.asarray((glass.fit_report_ or {}).get("remainder_mask", np.ones(len(y), dtype=bool)), dtype=bool)
    out = {}
    for key, st in (status.get("by_key") or {}).items():
        if st not in (BOUNDED, EMPTY) or key not in ("pass1", "pass2"):
            continue
        rules = glass.pass1_rules if key == "pass1" else glass.pass2_rules
        rep = reports[key] or {}
        if st == EMPTY:
            if rules:
                raise StateError(f"{key}: an empty Pass 1 holds rules")
            out[key] = {"rules": 0}
            continue
        X = X_fit if key == "pass1" else X_fit.iloc[np.flatnonzero(rem)]
        yy = y if key == "pass1" else y[rem]
        masks = [GRP._rules_mask([r], X) for r in rules]
        union = np.zeros(len(X), dtype=bool)
        for m in masks:
            union |= m
        good = int(((yy == 0) if key == "pass1" else (yy == 1))[union].sum())
        if [r.rule_id for r in rules] != list(rep.get("selected_rule_ids") or []):
            raise StateError(f"{key}: the fitted rules are not the reported selection")
        if (int(union.sum()), good) != (rep.get("union_rows"), rep.get("union_good")):
            raise StateError(f"{key}: recounted union {int(union.sum())}/{good} differs from the report")
        bad = _floors_met(int(union.sum()), good, len(rules), rep)
        floor = rep.get("novelty_floor")
        if floor:
            ratio, min_rows = Fraction(str(floor[0])), int(floor[1])
            for i, m in enumerate(masks):
                others = np.zeros(len(X), dtype=bool)
                for j, o in enumerate(masks):
                    if j != i:
                        others |= o
                unique, own = int((m & ~others).sum()), int(m.sum())
                if unique < min_rows or Fraction(unique) < ratio * own:
                    bad.append(f"rule {rules[i].rule_id} keeps {unique} of {own} rows uniquely")
        if bad:
            raise StateError(f"{key}: the fitted selection breaks a hard constraint: {bad}")
        out[key] = {"rules": len(rules), "union_rows": int(union.sum()), "union_good": good, "verified": True}
    return out


def frozen_round_trip(router, bins) -> Dict[str, Any]:
    """The frozen serving copy routes the fitting rows identically after a joblib round trip."""
    import io
    import joblib
    buf = io.BytesIO()
    joblib.dump(router, buf)
    buf.seek(0)
    again = joblib.load(buf)
    a, b = router.predict(bins), again.predict(bins)
    if not all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b)):
        raise StateError("the frozen GLASS router does not route its fitting rows identically after reload")
    return {"rows": int(len(bins)), "identical": True}


# ---------------------------------------------------------------------------------------------------
# ledger: R2 proofs omit phases; first fits, conditional M3 repeats and failed attempts are kept apart
# ---------------------------------------------------------------------------------------------------
SEARCH_CATEGORIES = ("glass_fits", "candidate_generations", "rule_selections", "cbc_phases", "ranker_forests")


def _omitted(rep: Mapping[str, Any]) -> int:
    """CBC phases an authenticated R2 proof omitted: 1 after a CBC proof (no Phase 2), 2 after a stage proof."""
    if not isinstance(rep, Mapping) or rep.get("disposition") != EMPTY_DISPOSITION or rep.get("source") != "infeasible":
        return 0
    if (rep.get("phase1") or {}).get("state") == "infeasible":
        return 1
    return 2 if rep.get("stage") is not None and rep.get("phase1") is None else 0


def _recorded_phases(rep: Mapping[str, Any]) -> int:
    """CBC phases a selection report records (each is one metered ``_solve_phase`` call)."""
    return sum(1 for ph in ("phase1", "phase2") if isinstance(rep, Mapping) and isinstance(rep.get(ph), Mapping))


def _infeasible_phases(rep: Mapping[str, Any]) -> int:
    return sum(1 for ph in ("phase1", "phase2") if isinstance(rep, Mapping)
               and (rep.get(ph) or {}).get("state") == "infeasible")


def _evidence_list(record: Mapping[str, Any]) -> List[Mapping[str, Any]]:
    ev = record.get("evidence")
    return [e for e in (ev if isinstance(ev, list) else [ev]) if isinstance(e, Mapping)]


def ledger_accounting(record: Mapping[str, Any]) -> Dict[str, Any]:
    """
    What a recovered GLASS node's evidence says it ran: first fits, conditional M3 repeats (with their
    retained reports), selections, and the R2 proofs with the CBC phases they omitted.
    """
    from stage2_crossfit import evidence as E
    first = [e for e in _evidence_list(record) if "stop" not in e]
    reports = [r for e in first for r in E._glass_slots(e.get("selection_reports")).values() if isinstance(r, Mapping)]
    repeats, repeat_reports, unretained = 0, [], 0
    for e in first:
        if E.M3_KEY not in e:
            continue
        repeats += 1
        kept = e.get(REPEAT_KEY)
        if isinstance(kept, Mapping) and isinstance(kept.get("reports"), Mapping):
            repeat_reports += [r for r in kept["reports"].values() if isinstance(r, Mapping)]
        else:
            unretained += 1
    every = reports + repeat_reports
    proofs = [r for r in every if _omitted(r)]
    return {"first_fits": len(first), "m3_repeats": repeats, "m3_repeats_without_retained_reports": unretained,
            "selections": {"first_fits": len(reports), "m3_repeats": len(repeat_reports), "total": len(every)},
            "r2_proofs": {"cbc": sum(1 for r in proofs if _omitted(r) == 1),
                          "stage": sum(1 for r in proofs if _omitted(r) == 2),
                          "first_fits": sum(1 for r in reports if _omitted(r)),
                          "m3_repeats": sum(1 for r in repeat_reports if _omitted(r))},
            "omitted_cbc_phases": sum(_omitted(r) for r in every),
            "recorded_cbc_phases": sum(_recorded_phases(r) for r in every),
            "recorded_infeasible_phases": sum(_infeasible_phases(r) for r in every)}


def ledger(kind: str, record: Mapping[str, Any], shape=None, *, scripted_search: Optional[bool] = None) -> Dict[str, Any]:
    """
    A recovered node's realized calls against the REGISTERED ledger bounds (``G.reconcile``, unchanged).
    For GLASS kinds, the CBC phases its authenticated R2 proofs omitted are added back before the bounds are
    applied, and the accounting must be exact: every metered infeasible phase is a recorded proof (and
    vice versa), metered phases = the phases the selection reports record, metered selections = the
    evidence's selections, and metered GLASS fits = first fits + M3 repeats. Only R2 proofs add phases
    back: every other selection is held to the registered two phases by the registered bounds, exactly as
    for an original node. Returns ``{"outside": ..., "accounting": ...}``.
    """
    from . import step3b
    shape = step3b.LEDGER_SHAPE if shape is None else shape
    scripted = step3b.SCRIPTED_SEARCH if scripted_search is None else scripted_search
    meter = dict(record.get("meter") or {})
    if kind not in GLASS_KINDS:
        return {"outside": G.reconcile(kind, meter, shape, scripted_search=scripted), "accounting": None}
    acc = ledger_accounting(record)
    got = G.measured(kind, meter)
    adjusted = {**meter, "calls": {**dict(meter.get("calls") or {}),
                                   "cbc_phases": int((meter.get("calls") or {}).get("cbc_phases", 0))
                                   + acc["omitted_cbc_phases"]}}
    outside: Dict[str, Any] = dict(G.reconcile(kind, adjusted, shape, scripted_search=scripted))
    if acc["m3_repeats_without_retained_reports"]:
        outside["m3_repeat_reports"] = (acc["m3_repeats"], acc["m3_repeats"],
                                        acc["m3_repeats"] - acc["m3_repeats_without_retained_reports"])
    fits = acc["first_fits"] + acc["m3_repeats"]
    if got["glass_fits"] != fits:
        outside["glass_fit_identity"] = (fits, fits, got["glass_fits"])
    if got["rule_selections"] != acc["selections"]["total"]:
        outside["selection_identity"] = (acc["selections"]["total"], acc["selections"]["total"], got["rule_selections"])
    if not scripted:
        metered_infeasible = sum(1 for c in (meter.get("details") or {}).get("cbc") or []
                                 if isinstance(c, Mapping) and c.get("state") == "infeasible")
        if metered_infeasible != acc["recorded_infeasible_phases"]:
            outside["r2_proof_identity"] = (acc["recorded_infeasible_phases"], acc["recorded_infeasible_phases"],
                                            metered_infeasible)
        if got["cbc_phases"] != acc["recorded_cbc_phases"]:
            outside["cbc_phase_identity"] = (acc["recorded_cbc_phases"], acc["recorded_cbc_phases"], got["cbc_phases"])
    e = G.expand(kind, shape)
    acc["metered"] = {c: got[c] for c in SEARCH_CATEGORIES}
    acc["registered_bounds"] = {c: [e["fixed"][c], e["fixed"][c] + e["conditional_max"][c]] for c in SEARCH_CATEGORIES}
    acc["scripted_search"] = bool(scripted)
    return {"outside": outside, "accounting": acc}


def attempt_workload(failure: Mapping[str, Any]) -> Dict[str, Any]:
    """
    A failed original attempt's GLASS work, DERIVED from its failure evidence (the attempt was never metered
    into a receipt; its wall time is part of the Step 3B session seconds): fits begun, selections and CBC
    phases recorded, M3 repeats (whose phases the historical summary does not record).
    """
    from stage2_crossfit import evidence as E
    evs = _evidence_list(failure.get("record") or {})
    reports = [r for e in evs for r in E._glass_slots(e.get("selection_reports")).values() if isinstance(r, Mapping)]
    return {"source": "derived from the failure evidence (not metered)", "fits_begun": len(evs),
            "fits_completed": sum(1 for e in evs if "stop" not in e), "selections_recorded": len(reports),
            "cbc_phases_recorded": sum(1 for r in reports for ph in ("phase1", "phase2") if isinstance(r.get(ph), Mapping)),
            "m3_repeats": sum(1 for e in evs if E.M3_KEY in e), "cause": failure.get("cause"),
            "wall_seconds": "within the Step 3B session seconds"}


def seal_ledger(root: Path, run_id: str, rplan: Mapping[str, Any], realized: Mapping[str, Any]) -> Dict[str, Any]:
    """
    The seal's recovery workload, kept apart: the original failed attempts (derived from their failure
    evidence, unmetered), the recovered nodes' metered calls with first fits, conditional M3 repeats and
    R2-omitted phases, and the registered bounds of the recovered nodes (the successful-node bounds,
    unchanged) - the additional workload the recovery ran beyond the 225 original receipts.
    """
    store = NodeStore(root, run_id)
    attempts = {}
    for n in rplan["failed"]:
        p = store.node_dir(n) / "attempt_1.failed.json"
        attempts[n] = attempt_workload(json.loads(p.read_text(encoding="utf-8"))) if p.is_file() else None
    rec = dict(realized.get("recovered") or {})
    totals = {c: sum(int(v["calls"].get(c, 0)) for v in rec.values()) for c in G.CATEGORIES}
    bounds = {c: [0, 0] for c in G.CATEGORIES}
    graph = G.build(json.loads(Path(root, run_id, "plan.json").read_text(encoding="utf-8"))["design"])
    from . import step3b
    for n in rplan["authorized"]:
        kind = graph.nodes[n].kind if n in graph.nodes else "request"
        e = G.expand(kind, step3b.LEDGER_SHAPE)
        for c in G.CATEGORIES:
            bounds[c][0] += e["fixed"][c]
            bounds[c][1] += e["fixed"][c] + e["conditional_max"][c]
    glass = [v["accounting"] for v in rec.values() if v.get("accounting")]
    return {"original_failed_attempts": attempts,
            "recovered_nodes": {n: {"kind": v["kind"], "accounting": v["accounting"], "seconds": v["seconds"]}
                                for n, v in sorted(rec.items())},
            "recovered_calls": totals, "recovered_registered_bounds": bounds,
            "first_fits": sum(a["first_fits"] for a in glass), "m3_repeats": sum(a["m3_repeats"] for a in glass),
            "r2_omitted_cbc_phases": sum(a["omitted_cbc_phases"] for a in glass),
            "outside_ledger": {n: v for n, v in (realized.get("outside_ledger") or {}).items() if n in rec}}


def allocation(root: Path, run_id: str, plan: Mapping[str, Any]) -> Dict[str, Any]:
    """
    The shared upper allocation as the scheduler enforces it: an ADMISSION limit. No node is admitted once
    the remaining allocation is spent, but a node already running finishes or meets its per-kind deadline,
    so used seconds may exceed the allocation by at most the remaining deadline of the nodes then running;
    the overrun is reported, never hidden.
    """
    used = used_seconds(root, run_id)
    budget = float(plan["step3b"]["upstream_allocation_seconds"])
    return {"upstream_seconds": budget, **used, "remaining_seconds": round(budget - used["total"], 3),
            "overrun_seconds": round(max(0.0, used["total"] - budget), 3),
            "rule": "admission limit: running nodes may finish after admission stops, each within its deadline"}


# ---------------------------------------------------------------------------------------------------
# recovery runners (the registered runners with the supplement status)
# ---------------------------------------------------------------------------------------------------
def run_glass_crossfit(job) -> Tuple[Dict, Dict, Dict]:
    from . import execution as EX, stage2
    from stage2_crossfit import evidence as E, runner
    pool, s = job.parent("pool"), job.settings
    plan = stage2.folds(pool)
    evs: List[Dict[str, Any]] = []

    def callback(k, fit, tr, va):
        ev = E.glass_fold_evidence(fit.glass, fit.X_tr_eng, fit.y_tr, fold=k,
                                   heldout_index=pool.X_fit.index[va], inner_features=fit.inner_features)
        ev = document_unproven(ev, lambda: EX._glass_refit_fold(pool, s, plan, k))
        ev["fit_status"] = supplement_status(ev, s.stage2)
        evs.append(ev)
        if not ev["fit_status"]["accepted"]:
            raise runner.FoldNotAccepted(f"GLASS fold {k}: fit status {ev['fit_status']['status']!r} (M4, {PROCEDURE})")
        ev["artifact_checks"] = verify_rules(fit.glass, fit.X_tr_eng, fit.y_tr, ev["fit_status"])
        ev["recovery_empty_pass1"] = EX.jsonable(getattr(fit.glass, "recovery_empty_pass1_", []))
        return ev
    try:
        res = stage2.crossfit_glass(pool, s.stage2, plan=plan, fold_callback=callback)
    except runner.FoldNotAccepted as exc:
        raise EX.NotAccepted(str(exc), EX.jsonable(evs)) from None
    except Exception as exc:
        partial = getattr(exc, "partial_fold_fit", None)
        evs.append(E.stop_evidence(E.ARM_GLASS, len(evs), exc,
                                   None if partial is None else partial.glass.selection_reports()))
        raise EX.NotAccepted(f"GLASS fold {len(evs) - 1} stopped: {type(exc).__name__}: {exc}", EX.jsonable(evs)) from None
    if not res.index.equals(pool.y_fit.index):
        raise StateError("the GLASS cross-fit is not indexed like the pool's fitting rows")
    arrays = EX._routes_arrays(res.index, res.glass_pred, res.glass_confidence, res.glass_decisions)
    arrays["fold"] = np.asarray(res.fold_id, dtype=np.int64)
    return {}, arrays, {"evidence": EX.jsonable(evs), "statuses": [e["fit_status"]["status"] for e in evs],
                        "protocol": EX.jsonable(res.protocol), "supplement": registration_pin()}


def run_router(job) -> Tuple[Dict, Dict, Dict]:
    from dataclasses import replace
    from . import execution as EX, stage2
    from stage2_crossfit import evidence as E, runner
    pool, s = job.parent("pool"), job.settings
    try:
        fit = stage2.fit_glass(pool, s.stage2)
    except Exception as exc:
        ev = E.stop_evidence(E.ARM_GLASS, "pool", exc)
        raise EX.NotAccepted(f"router stopped: {type(exc).__name__}: {exc}", EX.jsonable([ev])) from None
    ev = document_unproven(fit.evidence, lambda: stage2.fit_glass(pool, s.stage2).router)
    status = supplement_status(ev, s.stage2)
    if not status["accepted"]:
        raise EX.NotAccepted(f"router fit status {status['status']!r} is not accepted (M4, {PROCEDURE})", EX.jsonable([ev]))
    checks = verify_rules(fit.router, fit.bins, pool.y_fit, status)
    router = EX.glass_serving_copy(fit.router, fit.bins)
    trip = frozen_round_trip(router, fit.bins)
    kept = replace(fit, router=router, provider=None, evidence=ev, status=status)
    return {"router": kept}, {}, {"evidence": EX.jsonable(ev), "status": EX.jsonable(status),
                                  "artifact_checks": checks, "frozen_round_trip": trip,
                                  "recovery_empty_pass1": EX.jsonable(getattr(fit.router, "recovery_empty_pass1_", [])),
                                  "serving_copy": "fit-time machinery dropped; fitting rows routed identically",
                                  "reference_sha256": fit.engineer.reference_.digest(), "supplement": registration_pin()}


RUNNERS = {"glass_crossfit": run_glass_crossfit, "glass_router": run_router}


# ---------------------------------------------------------------------------------------------------
# the recovery store: recovered nodes in their own namespace; everything else is the original store
# ---------------------------------------------------------------------------------------------------
def _same_reopening(store: "RecoveryStore", rplan: Mapping[str, Any]) -> None:
    """The run reopens now exactly as it did when the recovery was planned (the same trees and differing fields)."""
    planned = (rplan.get("code_identity") or {}).get("run_reopening")
    if planned is None:
        raise StateError("the recovery plan does not record how the historical run was reopened")
    now = {"differing_fields": store.identity["differing_fields"], "recorded_tree": store.identity["recorded"].get("tree"),
           "current_tree": store.identity["current"].get("tree"), "restored_tree": store.identity["restored_tree"]}
    if json.loads(json.dumps(now, default=str)) != json.loads(json.dumps(planned, default=str)):
        raise StateError("the historical run does not reopen as it did when the recovery was planned")


def historical_identity(saved: Mapping[str, Any], *, code: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """
    Authenticate this recovery tree against the code identity the historical run's plan recorded, field by field.
    ``NodeStore.reopen`` requires exact equality; the registered recovery layer legitimately changes the
    repository-wide tree identity (its test module is a tree file). Required here:

    * the recovery layer is present and authenticated, and the tree reconciles through it to the plan's EXECUTED
      graph identity (``design.code_reconciliation``: executed == ``plan["code_sha256"]``);
    * HEAD, the uncommitted-changes flag and every code file the plan pinned (``files_sha256_lf``) are exactly the
      recorded ones;
    * the only differing field is ``tree``, and the tree identity recomputed with exactly the registered tree
      additions left out (each at its registered digest) is the recorded tree identity (digest, file count and
      definition).

    Returns the recorded identity, the current one (what records written by the recovery carry), the differing
    fields and the restoration. Raises ``StateError`` naming the fields otherwise.
    """
    from feature_research import research_records as records
    from upstream_regeneration.records import BANK_ROOT, code_identity as tree_identity, file_sha256_lf
    from . import design
    recorded = dict(saved["code"])
    current = records.code_identity(code_files=tuple(recorded.get("files_sha256_lf") or ()))
    differ = sorted(k for k in set(recorded) | set(current) if recorded.get(k) != current.get(k))
    code = dict(code or design.code_reconciliation())
    layer = code.get("recovery") or {}
    if not (layer.get("present") and layer.get("authenticated")):
        raise StateError(f"the recovery layer is not present and authenticated: {layer.get('failures')}")
    if not (code.get("reconciled") and code.get("executed_code_sha256") == saved.get("code_sha256")):
        raise StateError(f"this tree does not reconcile to the run's executed code {str(saved.get('code_sha256'))[:12]}"
                         f"... (executed {str(code.get('executed_code_sha256'))[:12]}..., reconciled "
                         f"{code.get('reconciled')})")
    if set(differ) - {"tree"}:
        raise StateError(f"code differs from the run being recovered beyond the registered tree additions: {differ}")
    reg = registration()["identities"]["tree"]["added"]
    if sorted(reg) != sorted(TREE_ADDED):
        raise StateError(f"the registered tree additions {sorted(reg)} are not {list(TREE_ADDED)}")
    for rel, digest in reg.items():
        path = Path(BANK_ROOT) / rel
        if not path.is_file() or file_sha256_lf(path) != digest:
            raise StateError(f"{rel} is not the registered recovery tree file")
    restored = tree_identity(overrides={rel: None for rel in TREE_ADDED})
    want = recorded.get("tree") or {}
    ok = (restored["code_sha256"] == want.get("code_sha256") and restored["files"] == want.get("files")
          and want.get("definition") == "upstream_regeneration.records.code_identity"
          and restored["head"] == recorded.get("head"))
    if differ and not ok:
        raise StateError(f"the tree without the registered recovery additions ({restored['code_sha256'][:12]}..., "
                         f"{restored['files']} files) is not the run's recorded tree "
                         f"({str(want.get('code_sha256'))[:12]}..., {want.get('files')} files)")
    return {"recorded": recorded, "current": current, "differing_fields": differ,
            "restored_tree": {"code_sha256": restored["code_sha256"], "files": restored["files"],
                              "left_out": list(TREE_ADDED)} if differ else None,
            "executed_code_sha256": code["executed_code_sha256"], "recovery_code_sha256": code["current_code_sha256"]}


class RecoveryStore(NodeStore):
    """``NodeStore`` whose authorized names live in ``recovery/<slug>/`` with ``recovered_<slug>`` receipts."""

    def __init__(self, root: Path, run_id: str, authorized: Iterable[str] = ()):
        super().__init__(root, run_id)
        self.authorized = frozenset(authorized)
        self.identity: Optional[Dict[str, Any]] = None

    def reopen(self, *, check_environment: bool = True, code: Optional[Mapping[str, Any]] = None):
        """
        The run handle of the historical run under the registered recovery (``NodeStore.reopen`` stays strict for
        every ordinary run). The code identity is authenticated field by field (``historical_identity``), the
        environment must be the recorded one exactly, and the historical plan is only read. The handle's code is
        the CURRENT (recovery) identity: every record the recovery writes - recovery plan, sessions, recovered
        receipts, stream seal - states the code that wrote it; the plan keeps the executed identity.
        """
        from feature_research import research_records as records
        from upstream_regeneration.records import environment
        from .store import PLAN
        saved = records.read_run_record(self.run_id, PLAN, root=self.root)
        ident = historical_identity(saved, code=code)
        if check_environment and environment() != saved["environment"]:
            raise StateError("environment differs from the run being recovered")
        r = saved["run"]
        written = sorted(p.name[:-5] for p in self.folder.glob("*.json"))
        self._run = records.Run(run_id=self.run_id, commit=r["commit"], notebook=r["notebook"], seeds=saved["seeds"],
                                started_utc=r["started_utc"], code=ident["current"], environment=saved["environment"],
                                root=self.root, written=written)
        self.identity = ident
        return saved

    def node_dir(self, name: str) -> Path:
        if name in self.authorized:
            return self.folder / RECOVERY_DIR / slug(name)
        return super().node_dir(name)

    def receipt_name(self, name: str) -> str:
        return f"{RECEIPT_PREFIX}_{slug(name)}" if name in self.authorized else f"node_{slug(name)}"

    def receipt_path(self, name: str) -> Path:
        return self.folder / f"{self.receipt_name(name)}.json"

    def verify(self, name: str, digest: str) -> Dict[str, Any]:
        from feature_research import research_records as records
        try:
            rec = records.read_run_record(self.run_id, self.receipt_name(name), root=self.root)
        except Exception as exc:
            raise StateError(f"{name}: receipt does not authenticate: {exc}") from None
        if rec.get("contract_sha256") != digest or rec.get("node") != name:
            raise StateError(f"{name}: receipt was written for another contract (stale state)")
        out = self.node_dir(name) / "outputs"
        recorded = rec.get("outputs", {})
        present = sorted(p.name for p in out.iterdir()) if out.is_dir() else []
        if present != sorted(v["file"] for v in recorded.values()):
            raise StateError(f"{name}: outputs {present} are not the recorded outputs (corrupted)")
        for key, v in recorded.items():
            p = out / v["file"]
            if p.stat().st_size != v["bytes"] or _sha256_file(p) != v["sha256"]:
                raise StateError(f"{name}: output {key} does not match its recorded SHA-256 (corrupted)")
        return rec

    def begin(self, name: str, contract: Mapping[str, Any], digest: str, *, worker: str) -> int:
        if name not in self.authorized:
            raise StateError(f"{name}: not an authorized recovery node; completed and unrelated nodes never run here")
        return super().begin(name, contract, digest, worker=worker)

    def complete(self, name: str, attempt: int, digest: str, *, objects, arrays, record) -> Dict[str, Any]:
        import joblib
        from feature_research import research_records as records
        from .store import ARRAYS, OBJECT, array_digest
        if name not in self.authorized:
            raise StateError(f"{name}: not an authorized recovery node")
        if self._run is None:
            raise StateError("reopen the run (authenticated) before completing a node")
        d = self.node_dir(name)
        tmp = d / f"tmp_{attempt}"
        tmp.mkdir(exist_ok=False)
        files: Dict[str, Dict[str, Any]] = {}
        for key, obj in objects.items():
            p = tmp / f"{key}.{OBJECT}"
            joblib.dump(obj, p, compress=3)
            files[key] = {"file": p.name}
        if arrays:
            p = tmp / f"streams.{ARRAYS}"
            with open(p, "xb") as fh:
                np.savez_compressed(fh, **{k: np.asarray(v) for k, v in arrays.items()})
            files["streams"] = {"file": p.name}
        for v in files.values():
            p = tmp / v["file"]
            with open(p, "rb+") as fh:
                os.fsync(fh.fileno())
            v.update(sha256=_sha256_file(p), bytes=p.stat().st_size)
        os.replace(tmp, d / "outputs")
        streams = {k: {"sha256": array_digest(np.asarray(v)), "shape": list(np.shape(v)), "dtype": np.asarray(v).dtype.str}
                   for k, v in arrays.items()}
        body = {"node": name, "contract_sha256": digest, "attempt": attempt, "outputs": files, "streams": streams,
                "record": dict(record), "provenance": "recovered", "supplement": registration_pin()}
        records.write_run_record(self._run, self.receipt_name(name), body)
        return body


# ---------------------------------------------------------------------------------------------------
# contracts and authentication
# ---------------------------------------------------------------------------------------------------
def recovery_contract(graph: G.Graph, name: str, pop, describe: Mapping[str, Any], effective: Mapping[str, str],
                      original: str, *, code: str, env: Mapping[str, Any]) -> Dict[str, Any]:
    """A recovered node's contract: its registered contract under the recovery code, with recovered parents'
    recovery digests (Merkle), naming the original contract it replaces and the supplement."""
    if name in graph.nodes:
        node = graph.nodes[name]
        inner = G.node_contract(node, G.context_identity(graph.contexts[node.context], pop.X, pop.y, pop.fold),
                                describe, {p: effective[p] for p in node.parents}, code=code, env=env)
        kind = node.kind
    else:
        req = graph.requests[name]
        inner = G.request_contract(req, G.target_identity(pop.X, pop.fold, req.target),
                                   {p: effective[p] for p in req.parents}, code=code, env=env)
        kind = "request"
    return {"format": CONTRACT_FORMAT, "node": name, "original_contract_sha256": original,
            "supplement": registration_pin(), "procedure": PROCEDURES.get(kind, ["registered runner unchanged"]),
            "contract": inner}


def derive(graph: G.Graph, plan: Mapping[str, Any], pop, describe: Mapping[str, Any], authorized: Sequence[str], *,
           executed_code: str, recovery_code: str, env: Mapping[str, Any]) -> Dict[str, Any]:
    """
    The original contracts re-derived under the EXECUTED code identity (they must equal the plan's), then the
    recovery contracts of the authorized nodes under the RECOVERY code. Returns both and the effective digests.
    """
    original = {n: G.digest(c) for n, c in G.contracts(graph, pop.X, pop.y, pop.fold, describe,
                                                       code=executed_code, env=env).items()}
    changed = sorted(n for n, d in plan["contracts"].items() if original.get(n) != d)
    _require(not changed, f"{len(changed)} original contracts do not re-derive under the executed code "
                          f"(first: {changed[:1]}): the run's dependencies changed")
    effective = dict(plan["contracts"])
    contracts: Dict[str, Dict[str, Any]] = {}
    for name in graph.order():
        if name not in authorized:
            continue
        c = recovery_contract(graph, name, pop, describe, effective, plan["contracts"][name],
                              code=recovery_code, env=env)
        contracts[name] = c
        effective[name] = G.digest(c)
    return {"contracts": contracts, "digests": {n: effective[n] for n in contracts}, "effective": effective}


def read_plan(root: Path, run_id: str) -> Optional[Dict[str, Any]]:
    from feature_research import research_records as records
    if not Path(root, run_id, f"{PLAN_RECORD}.json").is_file():
        return None
    return records.read_run_record(run_id, PLAN_RECORD, root=Path(root))


def _original_state(root: Path, run_id: str, plan: Mapping[str, Any], sc: Mapping[str, Any]) -> Dict[str, Any]:
    """
    The original run exactly as the supplement registered it: plan and first session digests, the 225
    receipts (each authenticated against its planned contract, content digests equal to the session's),
    the failed nodes' attempt-1 failure records (content digests) and nothing started for blocked nodes.
    Returns the raw file digests that must stay unchanged for the rest of the run's life.
    """
    from feature_research import research_records as records
    from feature_research.research_records import content_digest
    store = NodeStore(root, run_id)
    _require(plan["content_sha256"] == sc["plan_content_sha256"], "the run's plan is not the registered plan")
    s1 = records.read_run_record(run_id, "step3b_session_1", root=Path(root))
    _require(s1["content_sha256"] == sc["session_1_content_sha256"], "session 1 is not the registered session")
    receipts = s1["summary"]["receipts"]
    _require(content_digest({"receipts": receipts}) == sc["receipts_sha256"] and len(receipts) == sc["completed"],
             "the completed receipts are not the registered ones")
    files: Dict[str, str] = {}
    for name, sha in receipts.items():
        rec = store.verify(name, plan["contracts"][name])
        _require(rec["content_sha256"] == sha, f"{name}: receipt differs from session 1")
        files[f"node_{slug(name)}.json"] = _sha256_file(store.receipt_path(name))
    for name, pinned in sc["failures"].items():
        d = store.node_dir(name)
        p = d / "attempt_1.failed.json"
        _require(p.is_file() and not store.receipt_path(name).exists(), f"{name}: the registered failure is missing")
        _require(sorted(q.name for q in d.glob("attempt_*.json")) == ["attempt_1.failed.json", "attempt_1.json"],
                 f"{name}: attempts other than the registered failed attempt 1 exist")
        _require(content_digest({"attempt_failure": json.loads(p.read_text(encoding="utf-8"))}) == pinned,
                 f"{name}: the attempt-1 failure record is not the registered one")
        files[f"nodes/{slug(name)}/attempt_1.failed.json"] = _sha256_file(p)
        files[f"nodes/{slug(name)}/attempt_1.json"] = _sha256_file(d / "attempt_1.json")
        files[f"nodes/{slug(name)}/contract.json"] = _sha256_file(d / "contract.json")
    for name in sc["blocked"]:
        _require(not store.receipt_path(name).exists() and not store._attempts(name),
                 f"{name}: a registered blocked node was started")
    for k in (1,):
        files[f"step3b_session_{k}.json"] = _sha256_file(Path(root, run_id, f"step3b_session_{k}.json"))
    files["plan.json"] = _sha256_file(Path(root, run_id, "plan.json"))
    return {"files": files, "receipts": dict(receipts)}


def unchanged(root: Path, run_id: str, files: Mapping[str, str]) -> List[str]:
    """Original files whose bytes differ from the recovery plan's record (must be empty)."""
    out = []
    for rel, sha in files.items():
        p = Path(root, run_id, rel)
        if not p.is_file() or _sha256_file(p) != sha:
            out.append(rel)
    return out


def authenticate(root: Path, run_id: str, plan: Mapping[str, Any], rplan: Mapping[str, Any], code: Mapping[str, Any]):
    """Every session and the seal: the original state byte for byte and every contract re-derived."""
    from . import execution as EX
    graph = G.build(plan["design"])
    settings = EX.load_callable(plan["settings"]["provider"])()
    pop = EX.load_callable(plan["source"])()
    _require(pop.identity == plan["population"], "the population is not the planned one")
    _require(G.digest(settings.describe) == plan["settings"]["describe_sha256"], "the settings are not the planned ones")
    bad = unchanged(root, run_id, rplan["original"]["files"])
    _require(not bad, f"original files changed since the recovery was planned: {bad[:5]}")
    d = derive(graph, plan, pop, settings.describe, rplan["authorized"], executed_code=code["executed_code_sha256"],
               recovery_code=code["current_code_sha256"], env=G.environment())
    _require(d["digests"] == rplan["contracts"], "the recovery contracts do not re-derive under this code")
    return graph, settings, pop, d


# ---------------------------------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------------------------------
def _code(code: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    from . import design
    code = dict(code or design.code_reconciliation())
    _require(code["reconciled"], f"the code does not reconcile: {code.get('executed', {}).get('failures')} "
                                 f"{code.get('recovery', {}).get('failures')}")
    _require(code.get("recovery", {}).get("present"), "this tree has no registered recovery layer")
    return code


def plan_recovery(root: Path, run_id: str, *, current=None, design_rec=None, code=None) -> Dict[str, Any]:
    """Write the recovery plan once (or return the existing one, verified)."""
    from feature_research import research_records as records
    from . import design, step3b
    root = Path(root)
    sc = scope()
    _require(run_id == sc["run_id"], f"{run_id} is not the run this supplement recovers ({sc['run_id']})")
    authorized = list(sc["failed"]) + list(sc["blocked"])
    code = _code(code)
    store = RecoveryStore(root, run_id, authorized)
    plan = store.reopen(code=code)
    _require("step3b" in plan, f"{run_id} is not a Step 3B run")
    _require(not step3b.sealed(root, run_id), f"{run_id} is sealed: nothing can be recovered")
    rec = dict(design_rec or design.read(root, current=current, code=code))
    step3b._bound(plan, rec, code)
    existing = read_plan(root, run_id)
    if existing is not None:
        _require(existing["supplement"] == registration_pin(), "the recovery was planned under another supplement")
        authenticate(root, run_id, plan, existing, code)
        return existing
    graph = G.build(plan["design"])
    _require(set(authorized) <= set(plan["contracts"]), "authorized names are not planned nodes")
    blocked_now = set()
    for n in sc["failed"]:
        blocked_now |= set(graph.descendants(n))
    _require(blocked_now == set(sc["blocked"]), "the registered blocked set is not the failed nodes' descendants")
    orig = _original_state(root, run_id, plan, sc)
    _require(not (set(orig["receipts"]) & set(authorized)), "an authorized node has a completed receipt")
    from . import execution as EX
    settings = EX.load_callable(plan["settings"]["provider"])()
    pop = EX.load_callable(plan["source"])()
    _require(pop.identity == plan["population"], "the population is not the planned one")
    d = derive(graph, plan, pop, settings.describe, authorized, executed_code=code["executed_code_sha256"],
               recovery_code=code["current_code_sha256"], env=G.environment())
    used = step3b.used_seconds(step3b.journal(root, run_id))
    budget = float(plan["step3b"]["upstream_allocation_seconds"])
    body = {"procedure": PROCEDURE, "supplement": registration_pin(), "authorized": authorized,
            "failed": list(sc["failed"]), "blocked": list(sc["blocked"]),
            "original": {"plan_content_sha256": plan["content_sha256"], "receipts": orig["receipts"],
                         "files": orig["files"], "code_sha256": plan["code_sha256"]},
            "code_identity": {"executed_code_sha256": code["executed_code_sha256"],
                     "recovery_code_sha256": code["current_code_sha256"], "layer": code["recovery"],
                     "run_reopening": {"differing_fields": store.identity["differing_fields"],
                                       "recorded_tree": store.identity["recorded"].get("tree"),
                                       "current_tree": store.identity["current"].get("tree"),
                                       "restored_tree": store.identity["restored_tree"]}},
            "contracts": d["digests"], "design": design.pin(rec), "limits": rec["limits"],
            "allocation": {"upstream_seconds": budget, "used_by_step3b_sessions": round(used, 3),
                           "remaining_at_plan": round(budget - used, 3),
                           "rule": "every recovery session is charged its wall seconds against the same 55-hour "
                                   "upstream allocation; nothing is added"},
            "procedures": PROCEDURES}
    records.write_run_record(store._run, PLAN_RECORD, EX.jsonable(body))
    return read_plan(root, run_id)


# ---------------------------------------------------------------------------------------------------
# one recovery node (worker body)
# ---------------------------------------------------------------------------------------------------
def execute_node(root: str, run_id: str, name: str, worker: str = "inline") -> int:
    from threadpoolctl import threadpool_limits
    from . import design, execution as EX
    rplan = read_plan(Path(root), run_id)
    store = RecoveryStore(Path(root), run_id, (rplan or {}).get("authorized", ()))
    attempt = None
    try:
        envinfo = EX._check_env()
        if rplan is None or name not in rplan["authorized"]:
            raise StateError(f"{name}: not an authorized recovery node")
        code = design.code_reconciliation()
        plan = store.reopen(code=code)
        if not (code["reconciled"] and code["executed_code_sha256"] == plan["code_sha256"]
                and code["current_code_sha256"] == rplan["code_identity"]["recovery_code_sha256"]):
            raise StateError("the code is not the planned recovery code")
        _same_reopening(store, rplan)
        settings = EX.load_callable(plan["settings"]["provider"])()
        pop = EX.load_callable(plan["source"])()
        if pop.identity != plan["population"] or G.digest(settings.describe) != plan["settings"]["describe_sha256"]:
            raise StateError("the population or settings are not the planned ones")
        graph = G.build(plan["design"])
        effective = {**plan["contracts"], **rplan["contracts"]}
        contract = recovery_contract(graph, name, pop, settings.describe, effective, plan["contracts"][name],
                                     code=code["current_code_sha256"], env=G.environment())
        digest = G.digest(contract)
        if digest != rplan["contracts"][name]:
            raise StateError(f"{name}: the recovery contract re-derived in the worker is not the planned one")
        attempt = store.begin(name, contract, digest, worker=worker)
    except StateError as exc:
        if attempt is not None:
            store.fail(name, attempt, cause="lineage", error=str(exc))
        print(f"{name}: {exc}", file=sys.stderr)
        return 4
    node = graph.nodes.get(name) or graph.requests[name]
    kind = node.kind if name in graph.nodes else "request"
    install()
    job = EX.Job(name, node, pop, settings, store, effective)
    t0, c0 = perf_counter(), process_time()
    try:
        runner = RUNNERS.get(kind) or (EX.run_request if kind == "request" else EX.RUNNERS[kind])
        with warnings.catch_warnings(record=True) as caught, threadpool_limits(1), EX.Meter() as meter:
            warnings.simplefilter("always")
            objects, arrays, record = runner(job)
        record = {**record, "kind": kind, "seconds": round(perf_counter() - t0, 3),
                  "cpu_seconds": round(process_time() - c0, 3), "peak_memory_bytes": EX.peak_memory_bytes(),
                  "meter": meter.summary(), "worker": {"name": worker, "pid": os.getpid(), **envinfo},
                  "warnings": {"count": len(caught),
                               "distinct": sorted({f"{w.category.__name__}: {w.message}" for w in caught})[:40]},
                  "recovery": {"supplement": registration_pin(), "original_contract_sha256": plan["contracts"][name]}}
        store.complete(name, attempt, digest, objects=objects, arrays=arrays, record=EX.jsonable(record))
        return 0
    except EX.NotAccepted as exc:
        store.fail(name, attempt, cause="not_accepted", error=str(exc), record={"evidence": exc.evidence})
        return 3
    except StateError as exc:
        store.fail(name, attempt, cause="lineage", error=str(exc))
        return 4
    except Exception as exc:
        store.fail(name, attempt, cause="exception", error=f"{type(exc).__name__}: {exc}",
                   record={"traceback": traceback.format_exc()[-6000:]})
        return 2


def worker(root: str, run_id: str, name: str, worker_name: str) -> None:
    from . import execution as EX
    EX.own_process_group()
    sys.exit(execute_node(root, run_id, name, worker_name))


# ---------------------------------------------------------------------------------------------------
# scheduling (the registered lanes, deadlines and allocation; authorized nodes only)
# ---------------------------------------------------------------------------------------------------
def states(graph: G.Graph, store: RecoveryStore, rplan: Mapping[str, Any]) -> Dict[str, Tuple[str, Dict]]:
    return {n: store.status(n, rplan["contracts"][n]) for n in graph.order() if n in rplan["authorized"]}


def run(root: Path, run_id: str, *, limits, poll: float = 0.2, stop_after: Optional[int] = None) -> Dict[str, Any]:
    from multiprocessing import get_context
    from . import execution as EX
    rplan = read_plan(root, run_id)
    _require(rplan is not None, f"{run_id} has no recovery plan")
    authorized = list(rplan["authorized"])
    store = RecoveryStore(root, run_id, authorized)
    plan = store.reopen()
    _same_reopening(store, rplan)
    graph = G.build(plan["design"])
    order = [n for n in graph.order() if n in authorized]
    for n in order:                      # every original parent is a verified cache hit
        for p in graph.parents(n):
            if p not in authorized:
                store.verify(p, plan["contracts"][p])
    st = states(graph, store, rplan)
    done = {n for n, (s, _) in st.items() if s == "completed"}
    hits = sorted(done)
    failed = {n: d for n, (s, d) in st.items() if s == "failed" and d.get("cause") not in EX.RETRIABLE}
    retried = sorted(n for n, (s, d) in st.items() if s == "interrupted" or (s == "failed" and d.get("cause") in EX.RETRIABLE))
    blocked = set()
    for n in failed:
        blocked |= set(graph.descendants(n)) & set(authorized)
    pending = [n for n in order if n not in done and n not in failed and n not in blocked]
    running: Dict[str, Tuple[Any, float]] = {}
    started = perf_counter()
    completions, exits = 0, {}
    solver_cap = limits.solver_workers if limits.solver_workers is not None else max(limits.workers, 1)

    def ready_now():
        return [n for n in pending if all(p in done or p not in authorized for p in graph.parents(n))]

    def settle(n, code):
        nonlocal completions
        s, d = store.status(n, rplan["contracts"][n])
        if s == "completed":
            done.add(n)
            completions += 1
            return
        if s != "failed":
            EX._fail_latest(store, n, "crash", f"worker exited with code {code} without a receipt")
            d = {"cause": "crash"}
        failed[n] = d
        for x in graph.descendants(n):
            if x in authorized:
                blocked.add(x)
                if x in pending:
                    pending.remove(x)

    env_saved = {k: os.environ.get(k) for k in EX.WORKER_ENV}
    os.environ.update(EX.WORKER_ENV)
    try:
        while pending or running:
            if stop_after is not None and completions >= stop_after and not running:
                break
            ready = ready_now()
            out_of_time = limits.allocation_seconds is not None and perf_counter() - started >= limits.allocation_seconds
            launched = False
            for n in ready:
                if out_of_time or (stop_after is not None and completions + len(running) >= stop_after):
                    break
                verdict = EX.admit(EX._lane(graph, n), [EX._lane(graph, r) for r in running],
                                   [EX._lane(graph, r) for r in ready if r != n], workers=limits.workers,
                                   solver_workers=solver_cap)
                if verdict == "stop":
                    break
                if verdict == "skip":
                    continue
                pending.remove(n)
                if limits.workers == 0:
                    with EX.worker_environment():
                        code = execute_node(str(root), run_id, n, "inline")
                    exits[n] = code
                    settle(n, code)
                    launched = True
                    break
                proc = get_context("spawn").Process(target=worker, args=(str(root), run_id, n, f"r{len(running)}"),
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
                deadline = limits.deadline_seconds.get(EX._kind(graph, n))
                if proc.is_alive() and deadline is not None and perf_counter() - t0 > deadline:
                    EX.terminate(proc)
                    EX._fail_latest(store, n, "deadline", f"exceeded {deadline} s")
                if not proc.is_alive():
                    proc.join()
                    running.pop(n)
                    exits[n] = proc.exitcode
                    settle(n, proc.exitcode)
    except BaseException:
        for n, (proc, _) in running.items():
            if proc.is_alive():
                EX.terminate(proc)
                EX._fail_latest(store, n, "interrupted", "the recovery session stopped while this node ran")
        raise
    finally:
        for k, v in env_saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    receipts = {n: store.verify(n, rplan["contracts"][n])["content_sha256"] for n in sorted(done)}
    return {"session_seconds": round(perf_counter() - started, 3), "limits": limits.record(), "cache_hits": hits,
            "retried": retried, "receipts": receipts, "completed": sorted(done - set(hits)),
            "failed": {n: failed[n].get("cause") for n in sorted(failed)}, "blocked": sorted(blocked),
            "not_run": sorted(pending), "exit_codes": exits,
            "complete": not pending and not failed and not blocked and len(done) == len(order)}


# ---------------------------------------------------------------------------------------------------
# sessions, journal and progress
# ---------------------------------------------------------------------------------------------------
def journal(root: Path, run_id: str) -> List[Dict[str, Any]]:
    from feature_research import research_records as records
    out = []
    for p in sorted(Path(root, run_id).glob(f"{JOURNAL}_*.json"), key=lambda q: int(q.stem.rsplit("_", 1)[1])):
        out.append(records.read_run_record(run_id, p.stem, root=Path(root)))
    return out


def used_seconds(root: Path, run_id: str) -> Dict[str, float]:
    from . import step3b
    a = step3b.used_seconds(step3b.journal(root, run_id))
    b = step3b.used_seconds(journal(root, run_id))
    return {"step3b_sessions": round(a, 3), "recovery_sessions": round(b, 3), "total": round(a + b, 3)}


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


def scan(root: Path, run_id: str, rplan: Mapping[str, Any]) -> Dict[str, Any]:
    """File-level state of every authorized node (read-only; safe while a session runs)."""
    from . import step3b
    store = RecoveryStore(root, run_id, rplan["authorized"])
    graph = G.build(json.loads(Path(root, run_id, "plan.json").read_text(encoding="utf-8"))["design"])
    nodes: Dict[str, Dict[str, Any]] = {}
    for n in [x for x in graph.order() if x in rplan["authorized"]]:
        d = store.node_dir(n)
        if store.receipt_path(n).is_file():
            nodes[n] = {"state": "completed"}
            continue
        attempts = store._attempts(n)
        if not attempts:
            nodes[n] = {"state": "pending"}
            continue
        last = attempts[-1]
        f = d / f"attempt_{last}.failed.json"
        if f.is_file():
            body = json.loads(f.read_text(encoding="utf-8"))
            nodes[n] = {"state": "retry" if body.get("cause") in ("crash", "interrupted") else "failed",
                        "cause": body.get("cause"), "error": str(body.get("error", ""))[:400], "attempt": last}
            continue
        a = json.loads((d / f"attempt_{last}.json").read_text(encoding="utf-8"))
        nodes[n] = {"state": "active" if step3b.pid_alive(a.get("pid")) else "interrupted", "attempt": last,
                    "started_utc": a.get("started_utc"), "pid": a.get("pid")}
    failed = [n for n, v in nodes.items() if v["state"] == "failed"]
    for n in failed:
        for x in graph.descendants(n):
            if x in nodes and nodes[x]["state"] == "pending":
                nodes[x] = {"state": "blocked", "by": n}
    counts: Dict[str, int] = {}
    for v in nodes.values():
        counts[v["state"]] = counts.get(v["state"], 0) + 1
    return {"nodes": nodes, "counts": counts, "total": len(nodes)}


def next_step(s: Mapping[str, Any], left: float, running: bool, sealed: bool) -> Dict[str, str]:
    c = s["counts"]
    if sealed:
        return {"action": "sealed", "reason": "the streams are sealed; the run is closed"}
    if running:
        return {"action": "wait", "reason": "a recovery session is running"}
    if c.get("completed", 0) == s["total"]:
        return {"action": "seal", "reason": "every recovery node completed"}
    runnable = sum(c.get(k, 0) for k in ("pending", "retry", "interrupted", "active"))
    if runnable and left > 0:
        return {"action": "resume", "reason": f"{runnable} recovery nodes can still run; {left / 3600:.2f} h left"}
    why = (f"the allocation is spent with {runnable} recovery nodes unrun" if runnable
           else "every remaining recovery node depends on a terminal failure")
    return {"action": "review", "reason": f"{why}; review, then seal the partial streams"}


def progress(root: Path, run_id: str) -> Dict[str, Any]:
    """Read-only recovery progress: original failures (historical), recovered states, allocation, next step."""
    from . import step3b
    root = Path(root)
    rplan = read_plan(root, run_id)
    _require(rplan is not None, f"{run_id} has no recovery plan (plan it with --recover)")
    plan = json.loads(Path(root, run_id, "plan.json").read_text(encoding="utf-8"))
    s = scan(root, run_id, rplan)
    used = used_seconds(root, run_id)
    budget = float(plan["step3b"]["upstream_allocation_seconds"])
    hb = _heartbeat(root, run_id)
    running = bool(hb and not hb.get("final") and step3b.pid_alive(hb.get("pid")))
    store = NodeStore(root, run_id)
    historical = {}
    for n in rplan["failed"]:
        p = store.node_dir(n) / "attempt_1.failed.json"
        body = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
        historical[n] = {"attempt": 1, "cause": body.get("cause"), "error": str(body.get("error", ""))[:300],
                         "kept": p.is_file()}
    return {"run_id": run_id, "supplement": registration_pin(), "session_running": running,
            "heartbeat": hb, "original_failures": historical, "counts": s["counts"], "total": s["total"],
            "nodes": s["nodes"], "allocation": allocation(root, run_id, plan),
            "sessions": [{k: e.get(k) for k in ("session", "outcome", "wall_seconds")} for e in journal(root, run_id)],
            "next": next_step(s, budget - used["total"], running, step3b.sealed(root, run_id))}


class _Monitor(threading.Thread):
    def __init__(self, root, run_id, rplan, *, session, started_utc, started, used_before, budget, heartbeat, every):
        super().__init__(daemon=True)
        self.args = (root, run_id, rplan)
        self.session, self.started_utc, self.started = session, started_utc, started
        self.used_before, self.budget, self.heartbeat, self.every = used_before, budget, heartbeat, every
        self._stop = threading.Event()
        self.last = None

    def snap(self, final=None):
        from . import step3b
        root, run_id, rplan = self.args
        s = scan(root, run_id, rplan)
        elapsed = perf_counter() - self.started
        body = {"session": self.session, "pid": os.getpid(), "session_started_utc": self.started_utc,
                "heartbeat_utc": step3b._now(), "session_elapsed_seconds": round(elapsed, 1),
                "allocation_used_seconds": round(self.used_before + elapsed, 1),
                "allocation_left_seconds": round(self.budget - self.used_before - elapsed, 1),
                "counts": s["counts"], "active": [n for n, v in s["nodes"].items() if v["state"] == "active"],
                "final": final}
        _write_heartbeat(root, run_id, body)
        self.last = body
        return body

    def run(self):
        last_print = -1e9
        while not self._stop.wait(self.heartbeat):
            b = self.snap()
            if perf_counter() - last_print >= self.every:
                last_print = perf_counter()
                print(f"[recovery] session {self.session} {b['session_elapsed_seconds'] / 3600:.2f} h | used "
                      f"{b['allocation_used_seconds'] / 3600:.2f} of {self.budget / 3600:.1f} h | {b['counts']} | "
                      f"active: {', '.join(b['active']) or '-'}", file=sys.stderr, flush=True)

    def stop(self, outcome):
        self._stop.set()
        self.join(timeout=5)
        return self.snap(final=outcome)


def _recover_unclosed(store, root, run_id, entries, heartbeat_seconds):
    from . import step3b
    hb = _heartbeat(root, run_id)
    if not hb or hb.get("session") is None or hb.get("final"):
        return None
    k = int(hb["session"])
    if any(int(e.get("session", -1)) == k for e in entries):
        return None
    _require(not step3b.pid_alive(hb.get("pid")), f"recovery session {k} (pid {hb.get('pid')}) is still running")
    body = {"session": k, "outcome": "unclosed", "started_utc": hb.get("session_started_utc"),
            "ended_utc": hb.get("heartbeat_utc"),
            "wall_seconds": float(hb.get("session_elapsed_seconds") or 0.0) + heartbeat_seconds,
            "charged": "last heartbeat plus one heartbeat interval", "last_heartbeat": hb}
    _write_journal(store, k, body)
    return body


def _write_journal(store, k: int, body: Mapping[str, Any]) -> None:
    from feature_research import research_records as records
    from .execution import jsonable
    records.write_run_record(store._run, f"{JOURNAL}_{k}", jsonable(dict(body)))


def session(root: Path, run_id: str, *, current=None, design_rec=None, code=None, heartbeat: float = 30.0,
            every: float = 300.0, stop_after: Optional[int] = None) -> Dict[str, Any]:
    """Plan (once) and run one recovery session of the authorized nodes."""
    from . import design, step3b
    root = Path(root)
    code = _code(code)
    rec = dict(design_rec or design.read(root, current=current, code=code))
    rplan = plan_recovery(root, run_id, design_rec=rec, code=code)
    store = RecoveryStore(root, run_id, rplan["authorized"])
    plan = store.reopen(code=code)
    _same_reopening(store, rplan)
    _require(not step3b.sealed(root, run_id), f"{run_id} is sealed: its numerical execution is closed")
    step3b._bound(plan, rec, code)
    _require(code["current_code_sha256"] == rplan["code_identity"]["recovery_code_sha256"],
             "the code is not the code the recovery was planned with")
    authenticate(root, run_id, plan, rplan, code)
    shb = step3b._heartbeat(root, run_id)
    _require(not (shb and not shb.get("final") and step3b.pid_alive(shb.get("pid"))), "a Step 3B session is running")
    entries = journal(root, run_id)
    recovered = _recover_unclosed(store, root, run_id, entries, heartbeat)
    if recovered:
        entries = journal(root, run_id)
    hb = _heartbeat(root, run_id)
    _require(not (hb and not hb.get("final") and step3b.pid_alive(hb.get("pid"))), "another recovery session is running")
    s = scan(root, run_id, rplan)
    alive = [n for n, v in s["nodes"].items() if v["state"] == "interrupted" and step3b.pid_alive(v.get("pid"))]
    _require(not alive, f"processes of earlier recovery attempts are still running: {alive[:5]}")
    budget = float(plan["step3b"]["upstream_allocation_seconds"])
    used = used_seconds(root, run_id)
    remaining = budget - used["total"]
    _require(remaining > 0, f"the aggregate upstream allocation is spent ({used['total'] / 3600:.2f} of "
                            f"{budget / 3600:.1f} h): continuing needs a new approval")
    lim = design.limits(rec)
    lim.allocation_seconds = remaining
    k = 1 + max([int(e.get("session", 0)) for e in entries] or [0])
    started_utc, started = step3b._now(), perf_counter()
    mon = _Monitor(root, run_id, rplan, session=k, started_utc=started_utc, started=started,
                   used_before=used["total"], budget=budget, heartbeat=heartbeat, every=every)
    print(f"[recovery] {run_id} session {k}: {s['total']} authorized nodes, allocation left "
          f"{remaining / 3600:.2f} of {budget / 3600:.1f} h", file=sys.stderr, flush=True)
    outcome, summary, error = "finished", None, None
    with step3b.KeepAwake() as awake:
        mon.start()
        try:
            summary = run(root, run_id, limits=lim, stop_after=stop_after)
            spent = perf_counter() - started >= remaining
            outcome = ("complete" if summary["complete"] else "allocation_spent" if spent and summary["not_run"]
                       else "failures" if summary["failed"] else "incomplete")
        except KeyboardInterrupt:
            outcome, error = "interrupted", "interrupted by the operator"
        except BaseException as exc:
            outcome, error = "failed", f"{type(exc).__name__}: {exc}"
        finally:
            wall = perf_counter() - started
            final = mon.stop(outcome)
            _write_journal(store, k, {"session": k, "outcome": outcome, "error": error, "started_utc": started_utc,
                                      "ended_utc": step3b._now(), "wall_seconds": round(wall, 3),
                                      "allocation_before_seconds": round(remaining, 3),
                                      "allocation_after_seconds": round(remaining - wall, 3),
                                      "keep_awake": bool(awake.active), "recovered_unclosed": recovered and recovered["session"],
                                      "supplement": registration_pin(), "summary": summary,
                                      "final_counts": final and final["counts"]})
    if outcome == "interrupted":
        raise KeyboardInterrupt
    if outcome == "failed":
        raise RecoveryError(f"recovery session {k} stopped: {error}")
    return {"run_id": run_id, "session": k, "outcome": outcome, "wall_seconds": round(wall, 1),
            "allocation_left_seconds": round(remaining - wall, 1), "summary": summary,
            "complete": bool(summary and summary["complete"])}


# ---------------------------------------------------------------------------------------------------
# fit-free preflight
# ---------------------------------------------------------------------------------------------------
def preflight(root: Path, run_id: str, *, current=None, design_rec=None, code=None) -> Dict[str, Any]:
    """
    Everything the recovery checks before it fits, without fitting or writing: registration and code layers,
    the original run exactly as registered (plan, session, 225 receipts, failure records, untouched blocked
    nodes), the design record, every original contract under the executed code, the recovery contracts,
    the authorized set, the remaining allocation and the supplement hooks.
    """
    from . import design, execution as EX, step3b
    t0 = perf_counter()
    root = Path(root)
    checks: List[Dict[str, Any]] = []

    def need(name, ok, detail=None):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
    with EX.Meter() as meter:
        reg = registration()
        need("registration pinned", True, registration_pin())
        code = design.code_reconciliation()
        need("code: recovery layer authenticated", code.get("recovery", {}).get("authenticated")
             and code["recovery"].get("present"), code.get("recovery", {}).get("failures"))
        need("code: executed identity reproduced", code["reconciled"],
             {k: code.get(k) for k in ("current_code_sha256", "executed_code_sha256", "decided_code_sha256",
                                       "profiled_code_sha256")})
        sc = scope()
        need("scope: the registered run", run_id == sc["run_id"], sc["run_id"])
        store = RecoveryStore(root, run_id, list(sc["failed"]) + list(sc["blocked"]))
        plan = store.reopen(code=code)
        need("run: reopened under the recovery - plan code files, HEAD and environment exactly the planned ones; "
             "the tree identity differs only by the registered recovery additions",
             set(store.identity["differing_fields"]) <= {"tree"},
             {"differing_fields": store.identity["differing_fields"], "restored_tree": store.identity["restored_tree"]})
        need("run: executed code is the plan's", code["executed_code_sha256"] == plan["code_sha256"],
             [code["executed_code_sha256"], plan["code_sha256"]])
        need("run: not sealed", not step3b.sealed(root, run_id))
        rec = dict(design_rec or design.read(root, current=current, code=code))
        need("design record verified and decision re-derived", True, design.pin(rec))
        try:
            step3b._bound(plan, rec, code)
            need("run bound to the design record and the executed code", True)
        except Exception as exc:
            need("run bound to the design record and the executed code", False, str(exc))
        graph = G.build(plan["design"])
        orig = _original_state(root, run_id, plan, sc)
        need("original: plan, session 1, receipts and failure records are the registered ones", True,
             {"receipts": len(orig["receipts"]), "files": len(orig["files"])})
        blocked = set()
        for n in sc["failed"]:
            blocked |= set(graph.descendants(n))
        need("scope: blocked = descendants of the failed nodes", blocked == set(sc["blocked"]), sorted(blocked))
        authorized = list(sc["failed"]) + list(sc["blocked"])
        need("scope: no authorized node is completed", not (set(authorized) & set(orig["receipts"])))
        need("scope: every other node is completed",
             set(orig["receipts"]) | set(authorized) == set(plan["contracts"]),
             len(set(plan["contracts"]) - set(orig["receipts"]) - set(authorized)))
        settings = EX.load_callable(plan["settings"]["provider"])()
        pop = EX.load_callable(plan["source"])()
        need("population is the planned one", pop.identity == plan["population"])
        need("settings are the planned ones", G.digest(settings.describe) == plan["settings"]["describe_sha256"])
        d = derive(graph, plan, pop, settings.describe, authorized, executed_code=code["executed_code_sha256"],
                   recovery_code=code["current_code_sha256"], env=G.environment())
        need("contracts: all 242 original contracts re-derive under the executed code", True, len(plan["contracts"]))
        rp = read_plan(root, run_id)
        need("contracts: recovery contracts derived (and equal the recovery plan's, if planned)",
             rp is None or rp["contracts"] == d["digests"], len(d["digests"]))
        used = used_seconds(root, run_id)
        budget = float(plan["step3b"]["upstream_allocation_seconds"])
        need("allocation: remaining > 0", budget - used["total"] > 0,
             {"upstream_seconds": budget, **used, "remaining_seconds": round(budget - used["total"], 1)})
        lim = rec["limits"]
        need("limits: the design record's workers, solver workers and deadlines are the run's",
             (lim["workers"], lim["solver_workers"], lim["deadline_seconds"]) ==
             (plan["limits"]["workers"], plan["limits"]["solver_workers"], plan["limits"]["deadline_seconds"]),
             {"workers": lim["workers"], "solver_workers": lim["solver_workers"]})
        install()
        from glass_pipeline.glass_router.pipeline import glass_router_pipeline as GRP
        from glass_pipeline.glass_router.ilp_rule_selector import ilp_rule_selector as S
        need("hooks: R2 on GlassRouterPipeline._fit_pass1_only and the R1 problem record on "
             "ILPRuleSelector._optimize_pass installed",
             installed() and GRP.GlassRouterPipeline._fit_pass1_only is not _SAVED["fit_pass1_only"][1]
             and S.ILPRuleSelector._optimize_pass is not _SAVED["optimize_pass"][1])
        uninstall()
    fits = sum(int(v) for v in meter.summary().get("calls", {}).values())
    failing = [c for c in checks if not c["passed"]]
    return {"run_id": run_id, "supplement": registration_pin(), "passed": not failing, "failing": failing,
            "checks": checks, "estimator_fits": fits, "seconds": round(perf_counter() - t0, 1),
            "authorized": authorized, "code": {k: code.get(k) for k in ("current_code_sha256", "executed_code_sha256")}}
