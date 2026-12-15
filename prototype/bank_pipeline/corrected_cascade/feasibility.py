"""
corrected_cascade.feasibility
=============================
Step 3A revision 4: the registered GLASS feasibility validation
(``pr47-step3a-glass-feasibility 1.0.0``, ``feasibility`` in the Step 3A
registration). It runs the two GLASS steps the first profiling attempt
(``c3_20261210_160315``) could not complete, P2 ``glass_router`` and P2
``glass_crossfit`` (fold 0) on pair_0_1, exactly as the profile runs them
(``profiling._glass_status``: the fit, the PR 38 M3 repeat when a selection
is unproven, the fit status), under the amended GLASS configuration. The two
steps run side by side in supervised spawned workers (feasibility, not
timing, is measured), each under the registered GLASS step limit.

A recorder on ``ILPRuleSelector.select_rules`` keeps, for every rule
selection, its pass, the rows and positives of the population it selects on
(fitting rows of the pool, whose labels the selection itself uses), the
configured constraints, the candidate counts after the quality gates and the
constraint-equivalent merge, the outcome, the CBC phase states and the union
counts its own constraints bound. A recorder on
``stage2_crossfit.evidence.glass_fold_evidence`` keeps each fit's inner-fold
feature pathway and isolation checks. No rule, prediction, score or metric is
recorded; nothing is scored outside the pool.

An infeasible selection fails its fit, as registered: nothing is relaxed to
continue. The recorder then re-solves that selection once under each single
registered relaxation and records which would have been feasible (diagnostic
only, for a further registered amendment if one is needed).
"""

from __future__ import annotations

import copy
import math
import queue as queue_module
import traceback
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Mapping, Optional, Tuple

from . import graph as G
from . import profiling as P

PROCEDURE = "pr47-step3a-glass-feasibility 1.0.0"
RECORD = "step3a_glass_feasibility"
#: The two GLASS steps the first profiling attempt could not complete: (label, cross-fit fold or None).
STEPS = (("glass_router", None), ("glass_crossfit", 0))
#: The registered GLASS step limit (both fits of a step: the fit and its M3 repeat), the profile's; the two
#: steps run side by side, so it bounds the whole validation (population loading included).
LIMITS = {"step": P.LIMITS["glass_fit"] * P.GLASS_STEP_FITS}
#: Selections of one GLASS fit (``pass2_population="oof_remainder"``, five inner folds): Pass 1 on the fitting
#: rows, Pass 1 in each inner fold, Pass 2 on the out-of-fit remainder.
SELECTIONS = ("pass1_full",) + tuple(f"pass1_inner_{j}" for j in range(5)) + ("pass2_remainder",)
#: The selector attributes of each pass the recorder reports (their registered values are in the registration).
CONSTRAINTS = {
    "pass1": ("min_pass1_rules", "max_pass1_rules", "min_novelty_ratio_pass1", "min_union_npv_pass1",
              "max_union_leakage_rate_pass1", "min_union_support_pass1"),
    "pass2": ("min_pass2_rules", "max_pass2_rules", "min_novelty_ratio_pass2", "min_union_precision_pass2",
              "min_union_support_pass2", "pass2_union_objective"),
}
#: Diagnostic single relaxations of an infeasible selection (never used to continue a fit).
RELAXATIONS = {
    "pass1": {"min_rules_1": {"min_pass1_rules": 1}, "novelty_floor_off": {"novelty": False},
              "union_npv_off": {"min_union_npv_pass1": None}, "union_leakage_off": {"max_union_leakage_rate_pass1": None},
              "union_support_off": {"min_union_support_pass1": None}},
    "pass2": {"min_rules_1": {"min_pass2_rules": 1}, "novelty_floor_off": {"novelty": False},
              "union_precision_off": {"min_union_precision_pass2": None},
              "union_support_off": {"min_union_support_pass2": None}},
}
#: Report keys a selection record keeps (counts and solver states only).
REPORT_KEYS = ("source", "lexicographic_guarantee", "n_selected", "candidates_after_gates", "candidates_after_merge",
               "union_coverage", "union_positives", "union_leakage_cap", "union_support_floor", "union_ratio_floor",
               "min_rules", "max_rules")
PATHWAY = "asof_fold_label_excluded"


# ---------------------------------------------------------------------------------------------------
# recorders (installed in the worker only)
# ---------------------------------------------------------------------------------------------------
def _value(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (bool, int, float, str)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_value(x) for x in v]
    return str(v)


def _phase(info: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(info, Mapping):
        return None
    return {k: _value(info.get(k)) for k in ("state", "status", "sol_status", "seconds") if k in info}


def _report(selector, pass_name: str) -> Dict[str, Any]:
    rep = (getattr(selector, "selection_report_", None) or {}).get(pass_name) or {}
    out = {k: _value(rep.get(k)) for k in REPORT_KEYS if k in rep}
    out["phases"] = [p for p in (_phase(rep.get("phase1")), _phase(rep.get("phase2"))) if p is not None]
    return out


def _pass_name(selector, which: str) -> str:
    names = [k for k in (getattr(selector, "selection_report_", None) or {}) if k.lower().startswith(
        "pass 1" if which == "pass1" else "pass 2")]
    return names[0] if names else ""


class Recorder:
    """Every rule selection and every GLASS fit's evidence pathway, in order (this worker only)."""

    def __init__(self, diagnose: bool = True):
        self.selections: List[Dict[str, Any]] = []
        self.evidence: List[Dict[str, Any]] = []
        self.diagnose = diagnose
        self._saved: List[Tuple[Any, str, Any]] = []

    def install(self) -> "Recorder":
        from glass_pipeline.glass_router.ilp_rule_selector import ilp_rule_selector as S
        from stage2_crossfit import evidence as E
        select, evidence = S.ILPRuleSelector.select_rules, E.glass_fold_evidence
        rec = self

        def select_rules(selector, *args, **kwargs):
            return rec._select(select, selector, args, kwargs)

        def glass_fold_evidence(glass, X_fit, y_fit, **kwargs):
            ev = evidence(glass, X_fit, y_fit, **kwargs)
            iso = ev.get("isolation") or {}
            rec.evidence.append({"fold": _value(ev.get("fold")),
                                 "pathway": (ev.get("inner_feature_pathway") or {}).get("pathway"),
                                 "inner_folds": len(((ev.get("inner_feature_pathway") or {}).get("inner_folds")) or []),
                                 "isolation": {k: _value(v) for k, v in iso.items()}})
            return ev
        self._saved = [(S.ILPRuleSelector, "select_rules", select), (E, "glass_fold_evidence", evidence)]
        S.ILPRuleSelector.select_rules = select_rules
        E.glass_fold_evidence = glass_fold_evidence
        return self

    def uninstall(self) -> None:
        for owner, name, value in self._saved:
            setattr(owner, name, value)
        self._saved = []

    def _select(self, select, selector, args, kwargs):
        import numpy as np
        from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
        y = np.asarray(kwargs["y_val"] if "y_val" in kwargs else args[1])
        passes = tuple(kwargs.get("passes") or ("pass1", "pass2"))
        rec: Dict[str, Any] = {"index": len(self.selections), "passes": list(passes), "rows": int(len(y)),
                               "positives": int(y.sum()),
                               "constraints": {a: _value(getattr(selector, a, None))
                                               for p in passes for a in CONSTRAINTS[p]},
                               "novelty_constraints": bool(selector.novelty_analyzer.enable_novelty_constraints)}
        self.selections.append(rec)
        t0 = perf_counter()
        try:
            out = select(selector, *args, **kwargs)
            rec.update(outcome="feasible",
                       selected={"pass1": len(out["pass1_rules"]), "pass2": len(out["pass2_rules"])},
                       reports={p: _report(selector, _pass_name(selector, p)) for p in passes})
            return out
        except SelectorInfeasibleError as exc:
            message = str(exc)
            failing = "pass1" if message.lstrip().lower().startswith("pass 1") else "pass2"
            rec.update(outcome="infeasible", failing_pass=failing, message=message[:4000],
                       proven=bool(getattr(exc, "proven", True)),
                       reports={failing: _report(selector, _pass_name(selector, failing))})
            if self.diagnose:
                rec["relaxations"] = {name: self._relaxed(select, selector, args, kwargs, change)
                                      for name, change in RELAXATIONS[failing].items()}
            raise
        finally:
            rec["seconds"] = round(perf_counter() - t0, 3)

    @staticmethod
    def _relaxed(select, selector, args, kwargs, change) -> Dict[str, Any]:
        """Diagnostic only: the same selection with one constraint relaxed, on a copy (never returned)."""
        from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
        trial = copy.deepcopy(selector)
        for k, v in change.items():
            if k == "novelty":
                trial.novelty_analyzer.enable_novelty_constraints = v
            else:
                setattr(trial, k, v)
        t0 = perf_counter()
        try:
            out = select(trial, *args, **kwargs)
            return {"feasible": True, "selected": {"pass1": len(out["pass1_rules"]), "pass2": len(out["pass2_rules"])},
                    "seconds": round(perf_counter() - t0, 3)}
        except SelectorInfeasibleError as exc:
            return {"feasible": False, "message": str(exc).splitlines()[0][:300], "seconds": round(perf_counter() - t0, 3)}
        except Exception as exc:                          # recorded, never raised: diagnostics cannot fail a step
            return {"feasible": None, "error": f"{type(exc).__name__}: {exc}"[:300]}


# ---------------------------------------------------------------------------------------------------
# workers and supervision
# ---------------------------------------------------------------------------------------------------
def _worker(label: str, fold: Optional[int], source: str, settings_spec: str, context: str, events) -> None:
    """Spawned: one GLASS step (``profiling._glass_status``) with the recorders installed."""
    import sys
    from . import execution as EX
    EX.own_process_group()
    sys.stdout = sys.stderr
    rec = Recorder()
    t0 = perf_counter()
    try:
        with EX.worker_environment():
            settings = EX.load_callable(settings_spec)()
            pop = EX.load_callable(source)()
            from shared.features.fitting import FittingPool
            m = G.contexts_for(context).mask(pop.fold)
            pool = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline, label=context)
            events.put({"event": "population", "step": label, "identity": dict(pop.identity),
                        "fitting_rows": int(len(pool.X_fit)), "fitting_positives": int(pool.y_fit.sum())})
            rec.install()
            try:
                value = P._glass_status(pool, settings, fold)
                status, error = value["status"], None
                accepted, m3 = bool(value["accepted"]), value["m3"]
            except Exception as exc:
                status, accepted, m3 = "failed", False, None
                error = f"{type(exc).__name__}: {exc}"[:4000]
            finally:
                rec.uninstall()
        events.put({"event": "entry", "step": label, "entry": {
            "step": label, "fold": fold, "status": status, "accepted": accepted, "m3": m3, "error": error,
            "seconds": round(perf_counter() - t0, 3), "selections": rec.selections, "evidence": rec.evidence}})
    except BaseException as exc:
        events.put({"event": "error", "step": label, "error": f"{type(exc).__name__}: {exc}"[:2000],
                    "selections": rec.selections, "evidence": rec.evidence})


def _supervise(sup: "P.Supervisor", *, source: str, settings_spec: str, context: str,
               body: Dict[str, Any]) -> Optional[str]:
    """Both steps side by side under their limits; returns the stop reason, or ``None``."""
    events = sup.ctx.Queue()
    t0 = perf_counter()
    procs = {label: sup.spawn(_worker, (label, fold, source, settings_spec, context, events)) for label, fold in STEPS}
    done: Dict[str, Dict[str, Any]] = {}
    reason, unfinished = None, "crashed"
    try:
        while len(done) < len(STEPS):
            if perf_counter() - t0 > LIMITS["step"]:
                reason, unfinished = f"exceeded the registered step limit of {LIMITS['step']:.0f} s", "timed_out"
                break
            try:
                msg = events.get(timeout=P.POLL_SECONDS)
            except queue_module.Empty:
                if not any(p.is_alive() for label, p in procs.items() if label not in done):
                    reason = "a feasibility worker ended without finishing"
                    break
                continue
            label = msg.get("step")
            if msg.get("event") == "population":
                body.setdefault("population", msg["identity"])
                if msg["identity"] != body["population"]:
                    reason = "the two workers loaded different populations"
                    break
                body.setdefault("pool", {"context": context, "fitting_rows": msg["fitting_rows"],
                                         "fitting_positives": msg["fitting_positives"]})
            elif msg.get("event") == "entry":
                done[label] = msg["entry"]
            elif msg.get("event") == "error":
                done[label] = {"step": label, "status": "crashed", "accepted": False, "error": msg.get("error"),
                               "selections": msg.get("selections") or [], "evidence": msg.get("evidence") or []}
        return reason
    except BaseException:
        reason, unfinished = "the run was interrupted", "interrupted"
        raise
    finally:
        for p in procs.values():
            sup.stop(p)
        for label, fold in STEPS:
            body["steps"].append(done.get(label) or {"step": label, "fold": fold, "status": unfinished,
                                                     "accepted": False, "partial": True,
                                                     "error": reason or "did not finish", "selections": [],
                                                     "evidence": []})


# ---------------------------------------------------------------------------------------------------
# the registered acceptance requirements
# ---------------------------------------------------------------------------------------------------
def expected_constraints() -> Dict[str, Dict[str, Any]]:
    """The registered constraints every selection must run with (the amended corrected GLASS config)."""
    from . import stage2
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        c = stage2.settings().glass_config
    return {p: {a: _value(getattr(c, a)) for a in attrs} for p, attrs in CONSTRAINTS.items()}


def evidence_records(fold: Optional[int], fits: int) -> int:
    """
    Fit evidence records a step computes (``profiling._glass_status``): the router step computes it for its
    fit and for an M3 refit (``stage2.fit_glass``); a cross-fit fold for its original fit only (the M3 refit,
    ``execution._glass_refit_fold``, is compared by the M3 rule, not re-evidenced).
    """
    return fits if fold is None else 1


def acceptance(body: Mapping[str, Any], expected: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """
    The registered acceptance requirements: both steps finished with an accepted fit status; every fit made
    exactly the seven selections in order, each feasible with two recorded CBC phase states; every selection
    ran with the registered constraints; every fit evidence the step computed (``evidence_records``) shows
    the label-excluded as-of pathway with five inner folds and passes every isolation check.
    """
    expected = expected or expected_constraints()
    problems: List[str] = []
    steps = {s.get("step"): s for s in body.get("steps") or []}
    for label, fold in STEPS:
        s = steps.get(label)
        if s is None:
            problems.append(f"{label}: no record")
            continue
        if s.get("status") not in P._accepted() or not s.get("accepted"):
            problems.append(f"{label}: fit status {s.get('status')!r} is not accepted"
                            + (f" ({str(s.get('error'))[:200]})" if s.get("error") else ""))
        sels = list(s.get("selections") or [])
        fits = 2 if (s.get("m3") or {}).get("unproven_selections") else 1
        if len(sels) != fits * len(SELECTIONS):
            problems.append(f"{label}: {len(sels)} selections recorded; {fits * len(SELECTIONS)} registered for "
                            f"{fits} fit(s)")
        for i, r in enumerate(sels):
            name = f"{label} fit {i // len(SELECTIONS)} {SELECTIONS[i % len(SELECTIONS)]}"
            want = ["pass2"] if SELECTIONS[i % len(SELECTIONS)].startswith("pass2") else ["pass1"]
            if r.get("passes") != want:
                problems.append(f"{name}: passes {r.get('passes')} (expected {want})")
                continue
            if r.get("outcome") != "feasible":
                problems.append(f"{name}: {r.get('outcome')}: {str(r.get('message', ''))[:300]}")
                continue
            if r.get("constraints") != expected[want[0]] or not r.get("novelty_constraints"):
                problems.append(f"{name}: ran with other constraints {r.get('constraints')}")
            phases = (r.get("reports") or {}).get(want[0], {}).get("phases") or []
            if len(phases) != 2 or not all(p.get("state") for p in phases):
                problems.append(f"{name}: {len(phases)} CBC phase state(s) recorded (2 registered)")
        evs = list(s.get("evidence") or [])
        want = evidence_records(fold, fits)
        if len(evs) != want:
            problems.append(f"{label}: {len(evs)} fit evidence record(s); {want} expected for {fits} fit(s)")
        for e in evs:
            iso = e.get("isolation") or {}
            ranker = iso.get("inner_rankers_fitted_on_their_inner_train_rows")
            if e.get("pathway") != PATHWAY or e.get("inner_folds") != 5:
                problems.append(f"{label}: inner-fold pathway {e.get('pathway')!r} with {e.get('inner_folds')} folds")
            if not (iso.get("held_out_rows_in_fit") == 0 and iso.get("remainder_held_out_rows") == 0
                    and iso.get("inner_features_match_the_fit") is True
                    and isinstance(ranker, list) and len(ranker) == 5 and all(x is True for x in ranker)):
                problems.append(f"{label}: an isolation check failed {iso}")
    return {"accepted": not problems, "problems": problems}


# ---------------------------------------------------------------------------------------------------
# the registered run and its repeat rule
# ---------------------------------------------------------------------------------------------------
def run(*, root: Path, source: str = None, settings_spec: str = None, write: bool = True,
        context: str = P.PROFILE_CONTEXT) -> Dict[str, Any]:
    """The registered validation; writes ``<root>/c3_<ts>/step3a_glass_feasibility.json``, accepted or not."""
    from feature_research import research_records as records
    from . import execution as EX, preflight, step3a
    source = source or EX.PRODUCTION_SOURCE
    settings_spec = settings_spec or EX.PRODUCTION_SETTINGS
    start = perf_counter()
    body: Dict[str, Any] = {
        "procedure": PROCEDURE, "registration": step3a.EXECUTION_SHA256, "context": context,
        "configuration": {"worker_env": dict(EX.WORKER_ENV), "start_method": "spawn", "source": source,
                          "settings": settings_spec, "steps": [list(s) for s in STEPS]},
        "limits": dict(LIMITS), "code_sha256": G.code_sha256(), "node_environment": G.environment(),
        "hardware": preflight.hardware(root), "steps": []}
    sup = P.Supervisor()
    status, reason, interrupted = "complete", None, False
    try:
        reason = _supervise(sup, source=source, settings_spec=settings_spec, context=context, body=body)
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
    body["acceptance"] = acceptance(body)
    if write:
        run_obj = records.start_run(commit=3, seeds={"outer_blocks": G.OUTER_SEED}, root=Path(root),
                                    notebook="corrected_cascade --feasibility",
                                    code_files=("corrected_cascade/feasibility.py", "corrected_cascade/amendment.py",
                                                "corrected_cascade/stage2.py"))
        records.write_run_record(run_obj, RECORD, body)
        body["run_id"] = run_obj.run_id
    if interrupted:
        raise KeyboardInterrupt
    return body


def prior(root: Path) -> List[Dict[str, Any]]:
    """Earlier validations under ``root`` (finished or not, accepted or not)."""
    from feature_research import research_records as records
    out = []
    for path in sorted(Path(root).glob("c3_*/" + RECORD + ".json")):
        try:
            rec = records.read_run_record(path.parent.name, RECORD, root=Path(root))
            out.append({"run_id": path.parent.name, "complete": bool((rec.get("attempt") or {}).get("complete")),
                        "accepted": bool((rec.get("acceptance") or {}).get("accepted")),
                        "registration": rec.get("registration"), "code_sha256": rec.get("code_sha256")})
        except Exception as exc:
            out.append({"run_id": path.parent.name, "complete": False, "accepted": False, "error": str(exc)[:200]})
    return out


def may_validate(earlier: List[Mapping[str, Any]]) -> Tuple[bool, str]:
    """The registered repeat rule: one validation; one repeat only if it did not finish (a finished one is final)."""
    if not earlier:
        return True, "first validation"
    if len(earlier) == 1 and not earlier[0]["complete"]:
        return True, f"the registered single repeat of the unfinished validation {earlier[0]['run_id']}"
    return False, (f"{len(earlier)} validation(s) exist ({', '.join(e['run_id'] for e in earlier)}): a finished "
                   "validation is final and an unfinished one is repeated once only; a further attempt needs a "
                   "registered amendment")


def accepted_validation(root: Path, current: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The latest validation, if it finished, was accepted and was made under ``current``'s registration and code."""
    from feature_research import research_records as records
    earlier = prior(root)
    if not earlier:
        return None
    last = earlier[-1]
    if not (last["complete"] and last["accepted"] and last.get("registration") == current.get("registration")
            and last.get("code_sha256") == current.get("code_sha256")):
        return None
    rec = records.read_run_record(last["run_id"], RECORD, root=Path(root))
    if rec.get("node_environment") != current.get("node_environment") or rec.get("population") != current.get("population"):
        return None
    if not acceptance(rec)["accepted"]:                     # re-derived, never trusted from the record alone
        return None
    return {"run_id": last["run_id"], "content_sha256": rec["content_sha256"]}
