"""
PR 47 Step 3B recovery supplement (``pr47-step3b-recovery 1.0.3``).

Contract
1. Identity: this tree reconciles recovery -> executed (0aa81405...) -> decided -> profiled, and every recovery
   file is the registered one; the registration scopes exactly the four failed GLASS nodes and their 13
   dependants.
2. R1 (bounded incumbents): every safeguard is a boundary (bound gap, instability, repeat error, missing bound
   or log, phase problems, union floors of fit and repeat); the repeat's own solver and validation evidence
   (retained in full) and the comparability of the two problems (fingerprints) are authenticated before the
   bound is shared; a summary-only repeat - the actual historical router record - is a retrospective
   diagnosis, never an acceptance; a scripted non-reproducing time-limited fit with its retained repeat becomes
   ``valid_unproven_bounded`` through the PR 38 runner, its fitted rules recount to the report and the frozen
   router routes identically after a round trip.
3. R2 (empty Pass 1): only a PROVEN-infeasible Pass 1 becomes an empty, marked no-decision selection; every
   row of that inner fold stays in the Pass 2 remainder; an unproven failure stays a failure; an empty full
   Pass 1 serves new rows with no Pass 1 decision.
4. Ledger (real rule search, CBC and the execution Meter; no scripted-search bypass): an authenticated R2
   CBC proof omits exactly Phase 2; the recovery ledger adds back only authenticated omissions, keeps first
   fits and the conditional M3 repeat apart, ties the meter to the recorded phases, and a valid recovered
   node stays within the seal's ledger where the registered reconciliation alone would put it outside.
5. Historical reopening: the authoritative plan's recorded code identity (HEAD, code files, the 591-file
   tree 0e97734d...) is reproduced field by field from this recovery tree with only the registered tree
   addition left out; the ordinary NodeStore reopening stays strict and refuses it; the environment is still
   checked. The fixture's original run records the EXECUTED tree (not this one), so every recovery boundary -
   preflight, planning, the worker entry, sessions and the seal - crosses the same distinction.
6. Recovery of a failed fixture run (five outer bundles, every inner Pass 1 proven infeasible): the original
   failures and every original file stay byte for byte; only the authorized nodes run, in their own
   namespace, under recovery contracts; an interrupted session resumes from verified cache hits; ordinary
   resume is refused; the seal authenticates original and recovered artifacts with their provenance, the
   recovered GLASS site passes the Stage 4 contract, and a sealed run cannot run again.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import itertools
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import glass_pipeline.glass_router.pipeline.crossfit as crossfit_mod
import stage2_crossfit.evidence as E
import stage2_crossfit.runner as RN
from corrected_cascade import design as D
from corrected_cascade import graph as G
from corrected_cascade import recovery as R
from corrected_cascade import step3b, streams
from corrected_cascade.store import NodeStore, StateError
from feature_research.research_records import content_digest
from tests.corrected_cascade.test_step3b import fixture_design, fixture_ledger
from tests.support import graph_world as GW
from tests.support import stage2_crossfit_world as W

LOGS = Path(__file__).resolve().parents[2] / "research_logs" / "pr47"
REAL = "c3_20261211_013655"
ROUTER_FAILURE = LOGS / REAL / "nodes" / "outer_1__glass_router" / "attempt_1.failed.json"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in (GW.SCRIPT_ENV, GW.FAIL_ENV, GW.SLOW_ENV, GW.PREDICTOR_ENV):
        monkeypatch.delenv(name, raising=False)
    GW.restore()
    yield
    R.uninstall()
    GW.restore()


# ---------------------------------------------------------------------------------------------------
# 1. identity and scope
# ---------------------------------------------------------------------------------------------------
def test_the_code_reconciles_through_every_registered_layer(monkeypatch):
    code = D.code_reconciliation()
    reg = R.registration()
    assert code["reconciled"] and code["recovery"]["present"] and code["recovery"]["authenticated"]
    assert code["executed_code_sha256"] == reg["identities"]["executed_code_sha256"] != code["current_code_sha256"]
    assert code["executed_code_sha256"].startswith("0aa81405")
    assert (code["decided_code_sha256"], code["profiled_code_sha256"]) == (D.DECIDED["code_sha256"],
                                                                          D.PROFILED["code_sha256"])
    harness = {f"corrected_cascade/{m}.py" for m in ("graph", "execution", "store", "profiling", "stage2", "stage3")}
    assert harness.isdisjoint({*R.CHANGED, *R.ADDED})        # the executor, store and every producer unchanged
    tampered = copy.deepcopy(reg)
    tampered["identities"]["recovery"]["files"]["corrected_cascade/recovery.py"] = "0" * 64
    monkeypatch.setattr(R, "registration", lambda *a, **k: tampered)
    bad = D.code_reconciliation()
    assert not bad["reconciled"] and bad["recovery"]["failures"] == [
        "corrected_cascade/recovery.py is not the registered recovery file"]


def test_the_registration_scopes_the_four_failures_and_their_dependants():
    sc = R.registration()["scope"]
    assert sc["run_id"] == REAL and sc["completed"] == 225
    assert sc["failed"] == ["outer_1.glass_router", "pair_1_2.glass_crossfit", "pair_1_3.glass_crossfit",
                            "pair_1_4.glass_crossfit"]
    assert sc["blocked"] == sorted(["outer_1.glass.score_b1"] + [f"pair_1_{k}.{x}" for k in (2, 3, 4) for x in (
        "ebm_lock", "ebm_producer", "glass.score_b1", f"glass.score_b{k}")])
    graph = G.build("excluded_block")
    assert set().union(*(graph.descendants(n) for n in sc["failed"])) == set(sc["blocked"])
    from fractions import Fraction
    assert len(sc["failures"]) == 4 and (R.GAP_MAX, R.STABILITY_MAX) == (Fraction(1, 10), Fraction(1, 100))
    assert {R.EMPTY, R.BOUNDED} <= set(R.accepted_statuses())
    order = R._order()
    assert order.index("valid_unproven_undocumented") < order.index(R.EMPTY) < order.index(R.BOUNDED) < \
        order.index("valid_unproven_documented")


_PROFILING = [LOGS / r for r in (D.GC.BASE["run_id"], D.FEASIBILITY["run_id"], D.CONTINUATION["run_id"])]


def _sealing_identity(root):
    """The current identity the design was sealed under on the authoritative machine (the continuation's)."""
    from feature_research import research_records as records
    c = records.read_run_record(D.CONTINUATION["run_id"], D.GC.RECORD, root=root)
    return {"registration": c["registration"], "code_sha256": c["code_sha256"], "node_environment": c["node_environment"],
            "population": c["population"], "source": c["configuration"]["source"],
            "settings": c["configuration"]["settings"]}


def _decision_digest(d):
    from corrected_cascade import execution as EX
    return content_digest({"decision": EX.jsonable({k: v for k, v in d.items() if k != "identities"})})


@pytest.mark.skipif(not all(p.is_dir() for p in _PROFILING), reason="the registered profiling records are not present")
def test_the_recovery_layer_reproduces_the_sealed_decision_and_still_authenticates_the_recovery_code(
        monkeypatch, tmp_path):
    """
    The authoritative sealed decision (design record c3_20261210_230449, decision 0be663e4...) is re-derived
    from the registered base, feasibility and continuation records under this recovery tree: the historical
    reconciliation carries the authenticated EXECUTED identity, the recovery identity stays the current one.
    """
    reg = R.registration()
    sealed = reg["base"]["design_record"]["decision_sha256"]
    assert sealed == "0be663e437d4de74a73be633e6b6a56f4e24e88ed66a501561f322d4927b2df7"
    code = D.code_reconciliation()
    assert code["reconciled"] and code["recovery"]["present"] and code["recovery"]["authenticated"]
    assert code["executed_code_sha256"] == reg["identities"]["executed_code_sha256"] != code["current_code_sha256"]
    cc = D.continuation_code(code=code)
    assert cc["current_code_sha256"] == code["executed_code_sha256"]
    assert cc["recovery_code_sha256"] == code["current_code_sha256"]
    win = _sealing_identity(LOGS)
    d = D.decide(LOGS, allocation_hours=60.0, workers=2, current=dict(win), code=code)
    assert d["design"] == "excluded_block" and _decision_digest(d) == sealed                # exactly the sealed one
    assert d["reconciliation"]["code"]["current_code_sha256"] == code["executed_code_sha256"]
    # the recovery implementation is still what execution authenticates: an edited recovery file breaks the layer
    bad = {**code, "reconciled": False, "recovery": {**code["recovery"], "authenticated": False}}
    with pytest.raises(D.DesignError, match="does not reconcile to the executed code"):
        D.historical_code(bad)
    # the 1.0.1 defect: the recovery identity in the historical reconciliation does not reproduce the decision
    with monkeypatch.context() as m:
        m.setattr(D, "historical_code", lambda c: c["current_code_sha256"])
        assert _decision_digest(D.decide(LOGS, allocation_hours=60.0, workers=2, current=dict(win), code=code)) != sealed
    # the --design gate end to end: design.read re-derives and compares the decision digest exactly
    import shutil
    for src in _PROFILING:
        shutil.copytree(src, tmp_path / src.name)
    from corrected_cascade import profiling as P
    monkeypatch.setattr(P, "current_identity", lambda *a, **k: dict(win))
    D.seal(tmp_path, design="excluded_block", allocation_hours=60.0, workers=2)
    rec = D.read(tmp_path)                                                                  # rederive=True
    assert rec["decision_sha256"] == sealed


# ---------------------------------------------------------------------------------------------------
# 2. R1: bounded time-limited incumbents
# ---------------------------------------------------------------------------------------------------
PROBLEM = R.problem_fingerprint(np.r_[np.zeros(20000), np.ones(2738)], [["pass2 candidates", 98]],
                                {"pass_name": "Pass 2 (SUBSCRIBE)"})


def _phases(state1="feasible_unproven", sol1=2, result="Stopped on time limit", bound=6352.0, objective=5802.0,
            state2="feasible_unproven", problems1=(), problems2=()):
    return {"phase1": {"state": state1, "sol_status": sol1, "problems": list(problems1),
                       "solver_log": {"bound": bound, "bound_basis": "search", "objective": objective,
                                      "gap_rel": 0.0948, "result": result, "source": "cbc_log"}},
            "phase2": {"state": state2, "sol_status": 2 if state2 == "feasible_unproven" else 1,
                       "problems": list(problems2), "solver_log": {"gap_rel": 0.2507, "result": "Stopped on time limit"}}}


def _report(coverage=5899, good=1771, bound=6352.0, result="Stopped on time limit", problems=(), ids=(5852, 5955, 5919),
            problem=PROBLEM, **phase):
    return {"source": "ilp", "lexicographic_guarantee": "UNPROVEN", "selected_rule_ids": list(ids),
            "union_coverage": coverage, "union_rows": coverage, "union_good": good, "n_selected": len(ids),
            "min_rules": 2, "max_rules": 8, "union_ratio": "precision", "union_ratio_floor": "3/10",
            "union_support_floor": 75, R.PROBLEM_KEY: dict(problem) if problem else None,
            **_phases(result=result, bound=bound, problems1=problems, **phase)}


def _rerun(coverage=5871, good=1763, ids=(5896, 5737, 6361), **kw):
    """The repeat's FULL retained report (as ``R.document_unproven`` keeps it)."""
    return _report(coverage=coverage, good=good, ids=ids, **kw)


def _summary(full):
    return {k: full.get(k) for k in E.M3_FIELDS}


def test_r1_accepts_a_comparable_authenticated_repeat_with_other_rules():
    b = R.bounded(_report(), _rerun(), None)
    assert b["accepted"] and b["basis"] == "authoritative" and b["comparable"] and not b["same_rules"]
    assert (b["bound_gap"], b["repeat_bound_gap"], b["instability"]) == (0.071316, 0.075724, 0.004408)


def test_r1_refuses_a_repeat_with_a_no_solution_phase_and_validation_problems():
    """The reviewed counterexample: numbers inside the thresholds, repeat evidence invalid -> never accepted."""
    bad = _rerun(state2="no_solution", problems=["union 5870 below locked 5871"])
    b = R.bounded(_report(), bad, None)
    assert not b["accepted"] and b["numbers_within_r1"]
    assert any("repeat: Phase 2 state 'no_solution'" in p for p in b["evidence_problems"])
    assert any("repeat: the in-process independent validation reported problems" in p for p in b["evidence_problems"])


@pytest.mark.parametrize("change, problem", [
    (dict(state1="no_solution"), "repeat: Phase 1 state 'no_solution'"),
    (dict(state1="rejected"), "repeat: Phase 1 state 'rejected'"),
    (dict(state2="no_solution"), "repeat: Phase 2 state 'no_solution'"),
    (dict(problems2=["union 5870 below locked 5871"]), "repeat: the in-process independent validation"),
    (dict(result="Optimal solution found"), "repeat: Phase 1 is not an authenticated time-limit incumbent"),
    (dict(sol1=1), "repeat: Phase 1 is not an authenticated time-limit incumbent"),
    (dict(state1="proven_optimal", sol1=1), "repeat: Phase 1 is not an authenticated proven optimum"),
    (dict(problem=None), "no problem fingerprint"),
    (dict(problem={**PROBLEM, "population_sha256": "0" * 64, "problem_sha256": "1" * 64}),
     "population_sha256 differ"),
    (dict(problem={**PROBLEM, "candidates_sha256": "0" * 64, "problem_sha256": "1" * 64}),
     "candidates_sha256 differ"),
    (dict(bound=5800.0), "coverage 5899 above the repeat's bound"),
])
def test_r1_authenticates_the_repeats_own_evidence_and_comparability(change, problem):
    b = R.bounded(_report(), _rerun(**change), None)
    assert not b["accepted"] and any(problem in p for p in b["problems"]), b["problems"]


def test_r1_refuses_a_repeat_under_other_constraints_and_one_without_both_phases():
    other = {**_rerun(), "union_ratio_floor": "1/4"}
    assert any("repeat: union_ratio_floor" in p for p in R.bounded(_report(), other, None)["problems"])
    one_phase = {k: v for k, v in _rerun().items() if k != "phase2"}
    assert any("repeat: no solver record of both phases" in p for p in R.bounded(_report(), one_phase, None)["problems"])


def test_r1_on_a_summary_only_repeat_is_a_retrospective_diagnosis_never_an_acceptance():
    b = R.bounded(_report(), _summary(_rerun()), None, retained=False)
    assert b["basis"] == "retrospective" and not b["accepted"] and b["numbers_within_r1"]
    assert any("retrospective diagnosis only" in p for p in b["evidence_problems"])


@pytest.mark.skipif(not ROUTER_FAILURE.is_file(), reason="the run's failure records are not under research_logs/pr47")
def test_r1_on_the_actual_outer_1_router_failure_record_is_retrospective_only():
    from corrected_cascade import execution as EX
    rec = json.loads(ROUTER_FAILURE.read_text(encoding="utf-8"))
    assert content_digest({"attempt_failure": rec}) == R.registration()["scope"]["failures"]["outer_1.glass_router"]
    ev = rec["record"]["evidence"][0]
    st = R.supplement_status(ev, EX.registered_settings().stage2)
    assert st["registered"]["status"] == "valid_unproven_undocumented" and not st["registered"]["accepted"]
    assert st["status"] == "valid_unproven_undocumented" and not st["accepted"]        # historical: not accepted
    r1 = st["rules"]["pass2"]
    assert r1["basis"] == "retrospective" and r1["numbers_within_r1"] and r1["instability"] == 0.004408
    assert (r1["bound_gap"], r1["repeat_bound_gap"]) == (0.071316, 0.075724)
    assert R.REPEAT_KEY not in ev                                                     # the historical record kept


def test_r1_the_retained_repeat_must_be_the_repeat_m3_summarises():
    ev = {"arm": E.ARM_GLASS, E.M3_KEY: {"error": None, "selections": {"pass2": {"rerun": _summary(_rerun())}}},
          R.REPEAT_KEY: {"format": R.REPEAT_FORMAT, "error": None, "keys": ["pass2"],
                         "reports": {"pass2": _rerun(coverage=5870, good=1763)}}}
    rerun, retained, extra = R._retained_repeat(ev, "pass2", _summary(_rerun()), None)
    assert retained and any("not the repeat the M3 record summarises" in p for p in extra)
    ev[R.REPEAT_KEY]["reports"]["pass2"] = _rerun()
    assert R._retained_repeat(ev, "pass2", _summary(_rerun()), None)[2] == []
    assert R._retained_repeat(ev, "pass2", _summary(_rerun()), "RuntimeError: boom")[2]   # errors must agree


def test_problem_fingerprints_separate_populations_candidates_and_constraints():
    y = np.r_[np.zeros(50), np.ones(5)]
    base = R.problem_fingerprint(y, [["a", 1]], {"floor": "19/20"})
    assert base == R.problem_fingerprint(y.copy(), [["a", 1]], {"floor": "19/20"})
    assert base["problem_sha256"] != R.problem_fingerprint(y[::-1], [["a", 1]], {"floor": "19/20"})["problem_sha256"]
    assert base["problem_sha256"] != R.problem_fingerprint(y, [["a", 2]], {"floor": "19/20"})["problem_sha256"]
    assert base["problem_sha256"] != R.problem_fingerprint(y, [["a", 1]], {"floor": "9/10"})["problem_sha256"]
    idx = pd.Index(range(55))
    assert R.problem_fingerprint(y, [], {}, index=idx)["population_sha256"] != \
        R.problem_fingerprint(y, [], {}, index=idx + 1)["population_sha256"]


def test_r1_boundaries_are_inclusive():
    edge = _report(coverage=9000, good=2700, bound=10000.0)
    assert R.bounded(edge, _rerun(coverage=9000, good=2700, bound=10000.0), None)["accepted"]       # gap exactly 10%
    assert R.bounded(edge, _rerun(coverage=9100, good=2730, bound=10000.0), None)["accepted"]       # instability 1%
    assert not R.bounded(_report(coverage=8999, good=2700, bound=10000.0),
                         _rerun(coverage=8999, good=2700, bound=10000.0), None)["accepted"]


@pytest.mark.parametrize("change, problem", [
    (dict(rep={"coverage": 5716}), "bound gap"),                       # 10.01% below the bound
    (dict(rerun={"coverage": 5835, "good": 1751}), "instability"),     # 64 rows = 1.01% of the bound
    (dict(error="RuntimeError: boom"), "the repeat raised"),
    (dict(no_rerun=True), "no repeated selection"),
    (dict(rep={"bound": float("nan")}), "no finite search bound"),
    (dict(rep={"result": "Optimal solution found"}), "time-limit stop"),
    (dict(rep={"problems": ["union 1 below locked 2"]}), "independent validation"),
    (dict(rep={"good": 1769}), "union precision 1769/5899 below 3/10"),
    (dict(rerun={"good": 1761}), "repeat: union precision"),
    (dict(rep={"coverage": 6400, "good": 1920}), "above the bound"),
])
def test_r1_refuses_outside_each_safeguard(change, problem):
    rep_kw = dict(change.get("rep", {}))
    if "coverage" in rep_kw and "good" not in rep_kw:
        rep_kw["good"] = int(np.ceil(0.3 * rep_kw["coverage"]))
    rep = _report(**rep_kw)
    rerun = None if change.get("no_rerun") else _rerun(**change.get("rerun", {}))
    b = R.bounded(rep, rerun, change.get("error"))
    assert not b["accepted"] and any(problem in p for p in b["problems"]), b["problems"]


def _time_limited(*, bound=81.0):
    """Pass 2 a time-limited incumbent whose repeat picks another rule id (same union) - the router's failure.
    The scripted selector writes what the recovery hook and CBC write for a real one: both phases, their
    validation results and the problem fingerprint (the same rows, so the same problem in the repeat)."""
    base, calls = W.wired_glass_class(), itertools.count()

    class Sel(W._Sel):
        def _pass(self, scope, X, y):
            rule = super()._pass(scope, X, y)
            if scope != "pass2":
                return rule
            rule = dataclasses.replace(rule, rule_id=10 + next(calls))
            rep = self.selection_report_[W.P2]
            rows = rep["union_rows"]
            rep.update(lexicographic_guarantee="UNPROVEN", selected_rule_ids=[rule.rule_id], union_coverage=rows,
                       n_selected=1, min_rules=1, max_rules=8, union_ratio="precision", union_ratio_floor="1/5",
                       union_support_floor=10,
                       phase1={"status": "Optimal", "sol_status": 2, "state": "feasible_unproven", "problems": [],
                               "solver_log": {"bound": float(bound or rows), "bound_basis": "search",
                                              "objective": float(rows), "gap_rel": 0.0, "gap_abs": 0.0,
                                              "result": "Stopped on time limit", "source": "cbc_log"}},
                       phase2={"status": "Optimal", "sol_status": 1, "state": "proven_optimal", "problems": []})
            rep[R.PROBLEM_KEY] = R.problem_fingerprint(np.asarray(y), [["scripted pass2"]], {"scope": scope},
                                                       index=getattr(y, "index", None))
            return rule

    class TimeLimited(base):
        def _new_selector(self):
            return Sel(self)
    return TimeLimited


def _picklable(cls):
    """A fitted fixture router must survive the frozen round trip: name its class at module level."""
    cls.__module__, cls.__name__, cls.__qualname__ = __name__, "FixtureGlass", "FixtureGlass"
    globals()["FixtureGlass"] = cls
    return cls


def _fit(monkeypatch, cls, k=0, *, recovery_m3=False):
    W.wired(monkeypatch, _picklable(cls))
    if recovery_m3:                                    # the recovery runners' M3 (full repeat reports retained)
        monkeypatch.setattr(RN, "document_unproven", R.document_unproven)
    settings = W.make_settings()
    out = RN.fit_fold(W.synthetic_train_side(), settings, k, arms=(E.ARM_GLASS,), keep_fits=True)
    return out["arms"][E.ARM_GLASS], out["fits"].get(E.ARM_GLASS), settings


def test_r1_through_the_pr38_runner_and_the_artifact_checks(monkeypatch):
    ev, fit, settings = _fit(monkeypatch, _time_limited(bound=None), recovery_m3=True)
    assert ev["fit_status"]["status"] == "valid_unproven_undocumented"          # the registered M3 verdict
    assert ev[R.REPEAT_KEY]["reports"]["pass2"]["phase1"]["state"] == "feasible_unproven"
    st = R.supplement_status(ev, settings)
    assert st["status"] == R.BOUNDED and st["accepted"] and st["rules"]["pass2"]["instability"] == 0.0
    assert st["rules"]["pass2"]["comparable"] and st["rules"]["pass2"]["basis"] == "authoritative"
    checks = R.verify_rules(fit.glass, fit.X_tr_eng, fit.y_tr, st)
    assert checks["pass2"]["verified"] and checks["pass2"]["rules"] == 1
    from corrected_cascade.execution import glass_serving_copy
    assert R.frozen_round_trip(glass_serving_copy(fit.glass, fit.X_tr_eng), fit.X_tr_eng)["identical"]
    fit.glass.pass2_ilp_selector_.selection_report_[W.P2]["union_rows"] += 1       # a report the rules contradict
    with pytest.raises(StateError, match="recounted union"):
        R.verify_rules(fit.glass, fit.X_tr_eng, fit.y_tr, st)


def test_r1_through_the_runner_without_retained_repeat_evidence_is_not_accepted(monkeypatch):
    ev, _, settings = _fit(monkeypatch, _time_limited(bound=None))                  # the registered M3 only
    st = R.supplement_status(ev, settings)
    assert not st["accepted"] and st["rules"]["pass2"]["basis"] == "retrospective"


def test_r1_through_the_runner_refuses_a_loose_bound(monkeypatch):
    ev, _, settings = _fit(monkeypatch, _time_limited(bound=10 ** 6), recovery_m3=True)
    st = R.supplement_status(ev, settings)
    assert st["status"] == "valid_unproven_undocumented" and not st["accepted"]
    assert any("bound gap" in p for p in st["problems"])


# ---------------------------------------------------------------------------------------------------
# 3. R2: the empty Pass 1 disposition
# ---------------------------------------------------------------------------------------------------
def test_r2_turns_only_a_proven_infeasible_inner_pass1_into_an_empty_marked_selection(monkeypatch):
    script = {3: "infeasible"}                                         # call 3: inner Pass 1 of inner fold 1
    ev, _, settings = _fit(monkeypatch, W.wired_glass_class(script))
    assert "stop" in ev and ev["fit_status"]["status"] == "proven_infeasible"   # registered: the fit stops
    assert not R.supplement_status(ev, settings)["accepted"]                    # a stop is never changed
    R.install()
    ev, fit, settings = _fit(monkeypatch, W.wired_glass_class(script))
    rep = ev["selection_reports"]["inner_pass1"][1]
    assert rep["source"] == "infeasible" and rep["disposition"] == R.EMPTY_DISPOSITION and rep["selected_rule_ids"] == []
    assert ev["counts"]["inner_pass1[1]"]["routed_rows"] == 0 and fit.glass.inner_pass1_rules_[1] == []
    st = R.supplement_status(ev, settings)
    assert ev["fit_status"]["status"] == "proven_infeasible" and st["registered"]["by_key"]["inner_pass1[1]"] == \
        "proven_infeasible"
    assert st["accepted"] and st["status"] == R.EMPTY and st["by_key"]["inner_pass1[1]"] == R.EMPTY
    assert all(v == "valid_optimal" for k, v in st["by_key"].items() if k != "inner_pass1[1]")
    inner = np.asarray(fit.glass.inner_fold_id_)
    rem = pd.Index(ev["remainder"]["index"])
    assert set(fit.X_tr_eng.index[inner == 1]) <= set(rem)              # every row of that fold stays for Pass 2
    assert ev["isolation"]["held_out_rows_in_fit"] == 0 and ev["isolation"]["remainder_held_out_rows"] == 0


def test_r2_never_converts_an_unproven_failure(monkeypatch):
    R.install()
    ev, _, settings = _fit(monkeypatch, W.wired_glass_class({3: "no_solution"}))
    assert "stop" in ev and ev["stop"]["fit_status"] == "no_feasible_solution"
    assert not R.supplement_status(ev, settings)["accepted"]


def test_r2_an_empty_full_pass1_serves_new_rows_without_pass1_decisions(monkeypatch):
    R.install()
    ev, fit, settings = _fit(monkeypatch, W.wired_glass_class({1: "infeasible"}))
    st = R.supplement_status(ev, settings)
    assert st["accepted"] and st["by_key"]["pass1"] == R.EMPTY and fit.glass.pass1_rules == []
    assert R.verify_rules(fit.glass, fit.X_tr_eng, fit.y_tr, st)["pass1"] == {"rules": 0}
    pred, conf, dec = fit.glass.predict(fit.X_tr_eng)
    assert "pass1" not in set(dec) and set(dec) <= {"pass2", "uncertain"}
    from corrected_cascade.execution import glass_serving_copy
    assert R.frozen_round_trip(glass_serving_copy(fit.glass, fit.X_tr_eng), fit.X_tr_eng)["identical"]


def test_r2_evidence_checks():
    ev = {"selection_reports": {"pass1": None, "pass2": None, "inner_pass1": [
        {"source": "infeasible", "disposition": R.EMPTY_DISPOSITION, "phase1": {"state": "no_solution"}}]},
        "counts": {"inner_pass1[0]": {"routed_rows": 3}}}
    problems = R.empty_key(ev, "inner_pass1[0]")
    assert "infeasibility is not proven" in problems and any("routes 3 rows" in p for p in problems)
    assert R.empty_key(ev, "pass2")[0] == "R2 applies to Pass 1 selections only"


# ---------------------------------------------------------------------------------------------------
# 4. ledger: a real metered GLASS fit with an R2 proof (no scripted-search bypass)
# ---------------------------------------------------------------------------------------------------
def _merged(a, b):
    """Two meter summaries as one node's meter (the same counters, summed; details concatenated)."""
    keys = lambda k: set(a[k]) | set(b[k])                                         # noqa: E731
    return {"calls": {k: a["calls"].get(k, 0) + b["calls"].get(k, 0) for k in keys("calls")},
            "seconds": {k: round(a["seconds"].get(k, 0) + b["seconds"].get(k, 0), 3) for k in keys("seconds")},
            "details": {k: list(a["details"].get(k, [])) + list(b["details"].get(k, [])) for k in keys("details")}}


def _as_node(meter, fits):
    """
    The synthetic harness bins its frame without the corrected feature states and with two W-world scalers per
    fit; only those two non-search categories are set to what a GLASS node meters (6 feature states per fit, no
    scaler). Every GLASS search category - fits, generations, selections, CBC phases, ranker forests - stays
    exactly as metered.
    """
    calls = {k: v for k, v in meter["calls"].items() if k != "scalers"}
    return {**meter, "calls": {**calls, "feature_states": 6 * fits}}


@pytest.fixture(scope="module")
def metered():
    """
    One REAL GLASS fold fit (rule generation, evaluation, ILP, CBC; registered selector, smaller rule search)
    under the execution Meter with the recovery hooks installed, then the M3 repeat under a second Meter, forced
    here as if Pass 2 were unproven so that the conditional repeat is metered too. Test-only perturbation: the
    inner Pass 1 of inner fold 1 (the third Pass 1 selection of each fit) gets a union support floor above its
    row count, so CBC PROVES it infeasible and R2 applies in the fit and in its repeat.
    """
    import glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector as ilp_mod
    from corrected_cascade import execution as EX
    from glass_pipeline.glass_router import profile as glass_profile
    from glass_pipeline.glass_router.contract import glass_config_from_contract
    from tests.support.rf_router_world import serial_forests
    gs = W.split_frame(W.make_bank_frame(n=1500, seed=7, positive_rate=0.12), test_size=0.2)
    ts = RN.make_train_side(gs["X_train"], gs["y_train"].astype(int), gs["X_test"])
    base = dataclasses.replace(glass_profile.glass_base_config(glass_profile.load_glass_primary_profile()),
                               min_support_pass1=40, min_support_pass2=15, max_pass1_rules=2, max_pass2_rules=2)
    glass = dataclasses.replace(glass_config_from_contract(base, W.LOOSE), remainder_min_size=100)
    settings = W.make_settings(glass_config=glass)
    calls = itertools.count(0)
    R.uninstall()
    with pytest.MonkeyPatch.context() as mp, serial_forests():
        mp.setattr(ilp_mod.ILPRuleSelector, "TIME_LIMIT_PER_SOLVE", 30)
        R.install()
        hooked = ilp_mod.ILPRuleSelector._optimize_pass

        def perturbed(self, candidates, min_rules, max_rules, pass_name, scoring_mode, y_val=None, **kw):
            if "Pass 1" in pass_name and next(calls) % 6 == 2:
                kw["min_union_support"] = int(len(y_val)) + 1
            return hooked(self, candidates, min_rules, max_rules, pass_name, scoring_mode, y_val=y_val, **kw)
        mp.setattr(ilp_mod.ILPRuleSelector, "_optimize_pass", perturbed)
        try:
            with EX.Meter() as first:
                fit = RN._glass_fold(ts, settings, 0, False)
            ev = E.glass_fold_evidence(fit.glass, fit.X_tr_eng, fit.y_tr, fold=0,
                                       heldout_index=ts.X_train.index[ts.folds[0][1]], inner_features=fit.inner_features)
            alone = copy.deepcopy(ev)
            mp.setattr(E, "unproven_selections", lambda e: ["pass2"])
            with EX.Meter() as second:
                ev = R.document_unproven(ev, lambda: RN._glass_fold(ts, settings, 0, False).glass)
        finally:
            R.uninstall()
    a, b = first.summary(), second.summary()
    return {"alone": json.loads(json.dumps(EX.jsonable({"evidence": alone, "meter": _as_node(a, 1)}))),
            "repeated": json.loads(json.dumps(EX.jsonable({"evidence": ev, "meter": _as_node(_merged(a, b), 2)}))),
            "raw": (a, b), "ev": EX.jsonable(ev)}


def test_a_real_cbc_proof_omits_exactly_phase_2_in_the_fit_and_its_repeat(metered):
    a, b = metered["raw"]
    for m in (a, b):
        states = [c["state"] for c in m["details"]["cbc"]]
        assert states.count("infeasible") == 1 and m["calls"]["rule_selections"] == 7 and m["calls"]["glass_fits"] == 1
        assert m["calls"]["cbc_phases"] == 2 * 7 - 1                                # the proof ended before Phase 2
    ev = metered["ev"]
    for reports in (E._glass_slots(ev["selection_reports"]), ev[R.REPEAT_KEY]["reports"]):
        proof = reports["inner_pass1[1]"]
        assert proof["disposition"] == R.EMPTY_DISPOSITION and proof["phase1"]["state"] == "infeasible"
        assert "phase2" not in proof
        assert all(isinstance(r.get(R.PROBLEM_KEY), dict) for r in reports.values())
    first, again = E._glass_slots(ev["selection_reports"]), ev[R.REPEAT_KEY]["reports"]
    assert all(first[k][R.PROBLEM_KEY] == again[k][R.PROBLEM_KEY] for k in first)    # the identical problems
    assert first["pass1"][R.PROBLEM_KEY]["population_sha256"] != first["inner_pass1[0]"][R.PROBLEM_KEY]["population_sha256"]


def test_the_recovery_ledger_keeps_the_registered_bounds_and_adds_back_only_r2_omissions(metered):
    alone, repeated = metered["alone"], metered["repeated"]
    # registered reconciliation alone: one first fit with a proof is one CBC phase short of its fixed count
    assert G.reconcile("glass_router", alone["meter"], G.Shape(), scripted_search=False) == {"cbc_phases": (14, 28, 13)}
    led = R.ledger("glass_router", alone, G.Shape(), scripted_search=False)
    assert led["outside"] == {}
    acc = led["accounting"]
    assert (acc["first_fits"], acc["m3_repeats"], acc["omitted_cbc_phases"]) == (1, 0, 1)
    assert acc["r2_proofs"] == {"cbc": 1, "stage": 0, "first_fits": 1, "m3_repeats": 0}
    assert acc["registered_bounds"]["cbc_phases"] == [14, 28] and acc["metered"]["cbc_phases"] == 13
    # with the conditional M3 repeat: first fit and repeat accounted apart, each with its own proof
    led = R.ledger("glass_router", repeated, G.Shape(), scripted_search=False)
    assert led["outside"] == {}
    acc = led["accounting"]
    assert (acc["first_fits"], acc["m3_repeats"], acc["omitted_cbc_phases"], acc["metered"]["cbc_phases"]) == (1, 1, 2, 26)
    assert acc["selections"] == {"first_fits": 7, "m3_repeats": 7, "total": 14}
    assert acc["r2_proofs"] == {"cbc": 2, "stage": 0, "first_fits": 1, "m3_repeats": 1}


def test_the_recovery_ledger_never_excuses_an_unauthenticated_omission(metered):
    unmarked = copy.deepcopy(metered["alone"])
    E._glass_slots(unmarked["evidence"]["selection_reports"])["inner_pass1[1]"].pop("disposition")
    assert R.ledger("glass_router", unmarked, G.Shape(), scripted_search=False)["outside"]["cbc_phases"] == (14, 28, 13)
    short = copy.deepcopy(metered["alone"])
    short["meter"]["calls"]["cbc_phases"] -= 1                                       # a phase nobody recorded
    out = R.ledger("glass_router", short, G.Shape(), scripted_search=False)["outside"]
    assert out["cbc_phase_identity"] == (13, 13, 12) and out["cbc_phases"] == (14, 28, 13)
    forged = copy.deepcopy(metered["alone"])
    forged["meter"]["details"]["cbc"][0]["state"] = "infeasible"                     # a proof the evidence lacks
    assert "r2_proof_identity" in R.ledger("glass_router", forged, G.Shape(), scripted_search=False)["outside"]
    lost = copy.deepcopy(metered["repeated"])
    lost["evidence"][R.REPEAT_KEY]["reports"] = None                                 # repeat evidence not retained
    out = R.ledger("glass_router", lost, G.Shape(), scripted_search=False)["outside"]
    assert {"m3_repeat_reports", "selection_identity", "cbc_phase_identity", "r2_proof_identity"} <= set(out)


def test_a_valid_recovered_node_with_an_r2_proof_stays_inside_the_seal_ledger(metered, tmp_path, monkeypatch):
    monkeypatch.setattr(step3b, "SCRIPTED_SEARCH", False)
    monkeypatch.setattr(step3b, "LEDGER_SHAPE", G.Shape())
    folder = tmp_path / "run"
    folder.mkdir()
    record = {**metered["alone"], "kind": "glass_router", "seconds": 1.0}
    recovered = {"node": "outer_1.glass_router", "provenance": "recovered", "record": record}
    original = {"node": "outer_2.glass_router", "record": record}                  # the same fit as an original receipt
    (folder / "recovered_outer_1__glass_router.json").write_text(json.dumps(recovered))
    (folder / "node_outer_2__glass_router.json").write_text(json.dumps(original))
    led = step3b.realized(tmp_path, "run", {})
    assert "outer_1.glass_router" not in led["outside_ledger"]                     # the seal's ledger_within_bounds
    assert led["outside_ledger"]["outer_2.glass_router"] == {"cbc_phases": (14, 28, 13)}   # registered path unchanged
    assert led["recovered"]["outer_1.glass_router"]["accounting"]["omitted_cbc_phases"] == 1
    assert streams.node_report("outer_1.glass_router", "glass_router", recovered, None)["ledger_outside"] == {}
    assert streams.node_report("outer_2.glass_router", "glass_router", original, None)["ledger_outside"] == \
        {"cbc_phases": [14, 28, 13]}
    (folder / "node_outer_2__glass_router.json").unlink()
    assert not step3b.realized(tmp_path, "run", {})["outside_ledger"]              # -> ledger_within_bounds True


# ---------------------------------------------------------------------------------------------------
# 5. reopening the historical run under the recovery tree
# ---------------------------------------------------------------------------------------------------
REAL_PLAN = LOGS / REAL / "plan.json"


@pytest.mark.skipif(not REAL_PLAN.is_file(), reason="the authoritative run's plan is not under research_logs/pr47")
def test_the_authoritative_plan_reopens_only_through_the_authenticated_recovery_identity():
    from feature_research import research_records as records
    from upstream_regeneration.records import environment
    reg = R.registration()
    plan = records.read_run_record(REAL, "plan", root=LOGS)                 # sidecar and content authenticated
    assert plan["content_sha256"] == reg["scope"]["plan_content_sha256"]
    assert plan["code"] == reg["identities"]["tree"]["recorded_by_the_run"]
    ident = R.historical_identity(plan)
    assert ident["differing_fields"] == ["tree"]                             # HEAD, flag and code files exact
    assert ident["recorded"]["files_sha256_lf"] == ident["current"]["files_sha256_lf"]
    assert ident["restored_tree"]["code_sha256"] == plan["code"]["tree"]["code_sha256"] == \
        "0e97734d41273bb7e36c94fb70d708494d418a4d0d401ddf684031f4a207ec29"
    assert ident["restored_tree"]["files"] == plan["code"]["tree"]["files"] == ident["current"]["tree"]["files"] - 1
    assert ident["executed_code_sha256"] == plan["code_sha256"] != ident["recovery_code_sha256"]
    with pytest.raises(StateError, match="code differs from the run being resumed"):
        NodeStore(LOGS, REAL).reopen()                                       # the ordinary reopening stays strict
    store = R.RecoveryStore(LOGS, REAL, reg["scope"]["failed"] + reg["scope"]["blocked"])
    if environment() != plan["environment"]:                                 # not the authoritative machine
        with pytest.raises(StateError, match="environment differs"):
            store.reopen()
        store.reopen(check_environment=False)
    else:
        store.reopen()
    assert store._run.code == ident["current"] and store._run.environment == plan["environment"]
    assert store._run.run_id == REAL and store._run.started_utc == plan["run"]["started_utc"]


@pytest.mark.skipif(not REAL_PLAN.is_file(), reason="the authoritative run's plan is not under research_logs/pr47")
def test_the_recovery_reopening_refuses_any_other_code_difference(monkeypatch):
    import copy as _copy
    from feature_research import research_records as records
    plan = records.read_run_record(REAL, "plan", root=LOGS)
    for field, value in (("head", "0" * 40), ("uncommitted_tracked_changes", False)):
        other = _copy.deepcopy(plan)
        other["code"][field] = value
        with pytest.raises(StateError, match="beyond the registered tree additions"):
            R.historical_identity(other)
    other = _copy.deepcopy(plan)
    other["code"]["files_sha256_lf"]["corrected_cascade/graph.py"] = "0" * 64              # a changed plan code file
    with pytest.raises(StateError, match="beyond the registered tree additions"):
        R.historical_identity(other)
    other = _copy.deepcopy(plan)
    other["code"]["tree"]["code_sha256"] = "0" * 64                                         # another historical tree
    with pytest.raises(StateError, match="is not the run's recorded tree"):
        R.historical_identity(other)
    other = _copy.deepcopy(plan)
    other["code_sha256"] = "0" * 64                                                         # another executed code
    with pytest.raises(StateError, match="does not reconcile to the run's executed code"):
        R.historical_identity(other)
    reg = R.registration()
    bad = _copy.deepcopy(reg)
    bad["identities"]["tree"]["added"][R.TREE_ADDED[0]] = "0" * 64                         # an unregistered test module
    monkeypatch.setattr(R, "registration", lambda *a, **k: bad)
    with pytest.raises(StateError, match="is not the registered recovery tree file"):
        R.historical_identity(plan, code=D.code_reconciliation())


# ---------------------------------------------------------------------------------------------------
# 6. recovery of a failed fixture run
# ---------------------------------------------------------------------------------------------------
BUNDLES = ("outer_0", "outer_1", "outer_2", "outer_3", "outer_4")
SCRIPT = {str(k): "infeasible" for k in range(2, 7)}            # every inner Pass 1 proven infeasible


def _hashes(folder: Path):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob("*") if p.is_file() and not p.relative_to(folder).as_posix().startswith(
                ("recovery/", "recovered_", "recovery_", "step3b_recovery_progress", "step3b_streams"))
            and p.name != "step3b_progress.json"}


@pytest.fixture(scope="module")
def recovered(tmp_path_factory):
    root = tmp_path_factory.mktemp("recovery")
    os.environ[GW.SCRIPT_ENV] = json.dumps(SCRIPT)
    names = [n for n in G.build("excluded_block").order() if n.split(".")[0] in BUNDLES]
    code = D.code_reconciliation()
    executed = code["executed_code_sha256"]
    from feature_research import research_records as RR
    from upstream_regeneration import records as UR
    real_code, real_scope, real_identity = G.code_sha256, R.scope, RR.code_identity

    def executed_tree(*a, **k):
        """The repository-wide identity the executed tree recorded: this tree without the recovery test module."""
        out = real_identity(*a, **k)
        t = UR.code_identity(overrides={rel: None for rel in R.TREE_ADDED})
        return {**out, "tree": {**out["tree"], "code_sha256": t["code_sha256"], "files": t["files"]}}
    try:
        G.code_sha256 = lambda *a, **k: executed                    # the original run: the executed code
        RR.code_identity = executed_tree                            # ... and the executed tree identity
        with fixture_ledger():
            first = step3b.launch(root, run_id=REAL, source=GW.SOURCE, settings=GW.PROVIDER, names=names,
                                  design_rec=fixture_design(), code={**code, "current_code_sha256": executed},
                                  heartbeat=0.5, every=3600)
        G.code_sha256, RR.code_identity = real_code, real_identity
        folder = root / REAL
        plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
        s1 = json.loads((folder / "step3b_session_1.json").read_text(encoding="utf-8"))
        failed = sorted(s1["summary"]["failed"])
        sc = {"run_id": REAL, "plan_content_sha256": plan["content_sha256"],
              "session_1_content_sha256": s1["content_sha256"], "completed": len(s1["summary"]["receipts"]),
              "receipts_sha256": content_digest({"receipts": s1["summary"]["receipts"]}), "failed": failed,
              "blocked": sorted(s1["summary"]["blocked"]),
              "failures": {n: content_digest({"attempt_failure": json.loads(
                  (folder / "nodes" / n.replace(".", "__") / "attempt_1.failed.json").read_text(encoding="utf-8"))})
                  for n in failed}}
        R.scope = lambda: sc
        before = _hashes(folder)
        pre = R.preflight(root, REAL, design_rec=fixture_design(), code=code)
        with fixture_ledger():
            part = R.session(root, REAL, design_rec=fixture_design(), code=code, heartbeat=0.5, every=3600,
                             stop_after=4)
            rest = R.session(root, REAL, design_rec=fixture_design(), code=code, heartbeat=0.5, every=3600)
        after_recovery = _hashes(folder)
        with fixture_ledger():
            sealed = streams.seal(root, REAL, design_rec=fixture_design(), code=code)
        after_seal = _hashes(folder)
        yield {"root": root, "folder": folder, "code": code, "first": first, "scope": sc, "pre": pre,
               "sessions": (part, rest), "before": before, "after_recovery": after_recovery,
               "after_seal": after_seal, "sealed": sealed, "plan": plan}
    finally:
        G.code_sha256, R.scope, RR.code_identity = real_code, real_scope, real_identity
        os.environ.pop(GW.SCRIPT_ENV, None)
        GW.restore()
        R.uninstall()


def test_the_fixture_run_records_the_executed_tree_and_only_the_recovery_reopening_opens_it(recovered):
    root, plan = recovered["root"], recovered["plan"]
    with pytest.raises(StateError, match="code differs from the run being resumed"):
        NodeStore(root, REAL).reopen()                                      # strict: this tree is not the run's
    rplan = R.read_plan(root, REAL)
    reo = rplan["code_identity"]["run_reopening"]
    assert reo["differing_fields"] == ["tree"] and reo["recorded_tree"] == plan["code"]["tree"]
    assert reo["restored_tree"]["code_sha256"] == plan["code"]["tree"]["code_sha256"] != reo["current_tree"]["code_sha256"]
    # every record the recovery wrote states the recovery tree; the plan keeps the executed one
    for name in ["recovery_plan", "recovery_session_1", "recovery_session_2", "step3b_streams",
                 *[p.stem for p in (root / REAL).glob("recovered_*.json")]]:
        body = json.loads((root / REAL / f"{name}.json").read_text(encoding="utf-8"))
        assert body["code"]["tree"] == reo["current_tree"], name
    assert recovered["pre"]["passed"] is False and [c["check"] for c in recovered["pre"]["failing"]] == \
        ["scope: every other node is completed"]


def test_the_fixture_run_fails_like_the_authoritative_run(recovered):
    first, sc = recovered["first"], recovered["scope"]
    assert first["outcome"] == "failures"
    assert sc["failed"] == sorted(f"{b}.glass_{k}" for b in BUNDLES for k in ("crossfit", "router"))
    assert set(sc["blocked"]) == {f"{b}.{x}" for b in BUNDLES for x in ("ebm_lock", "ebm_producer")} | \
        {f"outer_{k}.glass.score_b{k}" for k in range(5)}
    for n in sc["failed"]:
        f = json.loads((recovered["folder"] / "nodes" / n.replace(".", "__") / "attempt_1.failed.json").read_text())
        assert f["cause"] == "not_accepted" and "infeasible" in f["error"]


def test_the_preflight_is_fit_free_and_authenticates_the_original_run(recovered):
    pre = recovered["pre"]
    assert pre["estimator_fits"] == 0
    # five of the sixteen bundles were run in this fixture: the only failing check is the full-run scope
    assert [c["check"] for c in pre["failing"]] == ["scope: every other node is completed"]
    assert len(pre["authorized"]) == 25


def test_recovery_runs_only_the_authorized_nodes_and_resumes_from_cache_hits(recovered):
    part, rest = recovered["sessions"]
    assert part["outcome"] == "incomplete" and len(part["summary"]["completed"]) == 4
    assert rest["outcome"] == "complete" and rest["complete"]
    assert sorted(rest["summary"]["cache_hits"]) == sorted(part["summary"]["completed"])
    assert set(part["summary"]["completed"]) | set(rest["summary"]["completed"]) == \
        set(recovered["scope"]["failed"]) | set(recovered["scope"]["blocked"])
    j = R.journal(recovered["root"], REAL)
    assert [e["session"] for e in j] == [1, 2] and [e["outcome"] for e in j] == ["incomplete", "complete"]
    used = R.used_seconds(recovered["root"], REAL)
    assert used["total"] == pytest.approx(used["step3b_sessions"] + used["recovery_sessions"])
    rec_dirs = {p.name for p in (recovered["folder"] / R.RECOVERY_DIR).iterdir()}
    assert rec_dirs == {n.replace(".", "__") for n in [*recovered["scope"]["failed"], *recovered["scope"]["blocked"]]}


def test_every_original_file_is_unchanged_byte_for_byte(recovered):
    before = recovered["before"]
    assert before == {k: v for k, v in recovered["after_recovery"].items() if k in before}
    assert before == {k: v for k, v in recovered["after_seal"].items() if k in before}
    new = set(recovered["after_seal"]) - set(before)
    assert not any(k.startswith(("node_", "nodes/")) for k in new), sorted(new)[:5]   # nothing new in the original namespace
    for n in recovered["scope"]["failed"]:
        d = recovered["folder"] / "nodes" / n.replace(".", "__")
        assert sorted(p.name for p in d.iterdir()) == ["attempt_1.failed.json", "attempt_1.json", "contract.json"]


def test_recovered_nodes_carry_recovery_contracts_and_supplement_statuses(recovered):
    folder, plan = recovered["folder"], recovered["plan"]
    rplan = R.read_plan(recovered["root"], REAL)
    for n in rplan["authorized"]:
        stored = json.loads((folder / R.RECOVERY_DIR / n.replace(".", "__") / "contract.json").read_text())
        c = stored["contract"]
        assert c["format"] == R.CONTRACT_FORMAT and c["original_contract_sha256"] == plan["contracts"][n]
        assert c["supplement"] == R.registration_pin() and stored["digest"] == rplan["contracts"][n] != plan["contracts"][n]
        assert c["contract"]["code_sha256"] == recovered["code"]["current_code_sha256"]
    for b in BUNDLES:
        cf = json.loads((folder / f"recovered_{b}__glass_crossfit.json").read_text())["record"]
        assert cf["statuses"] == [R.EMPTY] * 5
        for ev in cf["evidence"]:
            assert ev["fit_status"]["registered"]["status"] == "proven_infeasible"
            assert ev["isolation"]["held_out_rows_in_fit"] == 0 and ev["isolation"]["remainder_held_out_rows"] == 0
            assert all(ev["isolation"]["inner_rankers_fitted_on_their_inner_train_rows"])
            assert ev["remainder"]["rows"] == ev["n_train"]           # every inner Pass 1 empty: all rows to Pass 2
        router = json.loads((folder / f"recovered_{b}__glass_router.json").read_text())["record"]
        assert router["status"]["status"] == R.EMPTY and router["frozen_round_trip"]["identical"]


def test_only_authorized_nodes_can_execute_and_ordinary_resume_is_refused(recovered):
    root, folder = recovered["root"], recovered["folder"]
    from corrected_cascade import execution as EX
    with EX.worker_environment():
        assert R.execute_node(str(root), REAL, "outer_0.lr") == 4      # refused before any attempt
    assert not (folder / R.RECOVERY_DIR / "outer_0__lr").exists()
    store = R.RecoveryStore(root, REAL, R.read_plan(root, REAL)["authorized"])
    with pytest.raises(StateError, match="not an authorized recovery node"):
        store.begin("outer_0.lr", {}, "0" * 64, worker="test")
    with pytest.raises(step3b.Step3BError, match="sealed|recover"):
        step3b.session(root, REAL, design_rec=fixture_design(), code=recovered["code"])


def test_the_seal_authenticates_original_and_recovered_artifacts(recovered):
    s = streams.Streams(recovered["root"], REAL)
    rec = s.record
    assert recovered["sealed"]["failed_nodes"] == {}
    prov = {n: v.get("provenance") for n, v in rec["nodes"].items() if v["state"] == "completed"}
    authorized = set(recovered["scope"]["failed"]) | set(recovered["scope"]["blocked"])
    assert {n for n, p in prov.items() if p == "recovered"} == authorized
    assert all(p == "original" for n, p in prov.items() if n not in authorized)
    for n in recovered["scope"]["failed"]:
        assert rec["nodes"][n]["original_state"] == "failed"
        assert rec["nodes"][n]["original_contract_sha256"] == recovered["plan"]["contracts"][n]
    site = rec["sites"]["glass.final"]
    assert site["usable"] and site["stage4"]["failing"] == [] and len(site["recovered_streams"]) == 5
    assert rec["sites"]["opaque.final"]["usable"] and rec["sites"]["opaque.final"]["recovered_streams"] == []
    assert all(rec["streams"][r]["provenance"] == "recovered" for r in site["fit"])
    st, chk = s.stage4_streams("glass", "final")
    assert chk.failing == [] and [x.name for x in st] == ["lr", "glass", "ebm"]
    assert rec["recovery"]["supplement"] == R.registration_pin() and len(rec["recovery"]["sessions"]) == 2
    assert rec["recovery"]["original_failures_kept"]
    assert rec["acceptance"]["ledger_within_bounds"]
    led = rec["recovery"]["ledger"]
    assert set(led["original_failed_attempts"]) == set(recovered["scope"]["failed"])
    assert all(v["source"].startswith("derived") for v in led["original_failed_attempts"].values())
    assert set(led["recovered_nodes"]) == authorized and led["outside_ledger"] == {}
    # every inner Pass 1 is a stage proof here (two phases omitted each): 5 routers + 5 cross-fits x 5 folds
    assert led["m3_repeats"] == 0 and led["first_fits"] == 5 + 25 and led["r2_omitted_cbc_phases"] == 2 * 5 * 30
    alloc = rec["recovery"]["allocation"]
    assert alloc["overrun_seconds"] == 0.0 and alloc["rule"].startswith("admission limit")


def test_a_sealed_run_cannot_recover_again(recovered):
    with pytest.raises(R.RecoveryError, match="sealed"):
        R.session(recovered["root"], REAL, design_rec=fixture_design(), code=recovered["code"])
    assert R.progress(recovered["root"], REAL)["next"]["action"] == "sealed"
