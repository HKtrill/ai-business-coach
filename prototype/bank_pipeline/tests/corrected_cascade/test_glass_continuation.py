"""
PR 47 Step 3A revision 4: the GLASS feasibility validation and the GLASS-only
profiling continuation.

Contract
1. Feasibility recorder: every rule selection is recorded with its
   population size, configured constraints, candidate counts, outcome and
   CBC phase states; an infeasible selection still fails (nothing relaxed to
   continue) and is diagnosed by single registered relaxations, run on
   copies and never returned.
2. Feasibility acceptance: both steps accepted, exactly seven feasible
   selections per fit (fourteen with an M3 repeat) in the registered order,
   the registered constraints, two CBC phase states per selection, the
   label-excluded as-of inner pathway and every isolation check.
3. Repeat rules: a finished validation is final; a continuation is repeated
   once only if insufficient; neither counts as, nor consumes, the base
   profile's repeat.
4. Composition: the base record's steps with the three GLASS steps replaced;
   the decision on it equals the decision on the same observations made in
   one profile.
5. Reconciliation: the composition decides only when the base record is the
   registered one and the continuation was made under the current
   registration, code, environment, population, W, hardware, limits and
   outputs after an accepted validation, and code and settings reconcile.
6. On this tree the current code differs from the profiled code only in the
   registered files, and every retained kind's settings section is the
   profiled one.
7. Both runs execute on fixtures in supervised spawned workers, write their
   records and leave no worker running; the composed fixture profile decides.
"""

from __future__ import annotations

import contextlib
import copy
import io

import numpy as np
import pytest

import glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector as ilp_mod
from corrected_cascade import feasibility as F
from corrected_cascade import glass_continuation as GC
from corrected_cascade import profiling as P
from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
from tests.corrected_cascade.test_step3a_registration import CURRENT, _glass, _profile
from tests.stage2.test_ilp_rule_selector_union import FakeRule, make_selector, rng
from tests.stage2.test_ilp_rule_selector_union import _StubSelected

W = 2
HW = {"logical_cores": 12, "physical_cores": 6, "memory_bytes": 16312721408, "machine": "AMD64",
      "processor": "AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD", "memory_available_bytes": 4 * 2 ** 30}


# ---------------------------------------------------------------------------------------------------
# 1. the selection recorder
# ---------------------------------------------------------------------------------------------------
def _case():
    n = 600
    y = np.zeros(n, int)
    y[400:] = 1
    return y, [FakeRule("A", rng(0, 199), n), FakeRule("B", rng(0, 189) + rng(200, 209), n),
               FakeRule("C", rng(300, 599), n)]


def _selector(min_rules):
    return make_selector(min_pass1_rules=min_rules, max_pass1_rules=8, min_union_npv_pass1=0.95,
                         min_union_support_pass1=125, max_union_leakage_rate_pass1=0.15)


def test_the_recorder_keeps_counts_and_states_and_diagnoses_an_infeasible_selection(monkeypatch):
    monkeypatch.setattr(ilp_mod, "SelectedRule", _StubSelected)
    y, rules = _case()
    rec = F.Recorder().install()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            with pytest.raises(SelectorInfeasibleError):
                _selector(2).select_rules(rules, y_val=y, passes=("pass1",))
            out = _selector(1).select_rules(rules, y_val=y, passes=("pass1",))
    finally:
        rec.uninstall()
    assert ilp_mod.ILPRuleSelector.select_rules is not None and len(out["pass1_rules"]) == 1
    bad, good = rec.selections
    assert bad["outcome"] == "infeasible" and bad["failing_pass"] == "pass1" and bad["proven"]
    assert (bad["rows"], bad["positives"]) == (600, 200)
    assert bad["constraints"]["min_pass1_rules"] == 2 and bad["constraints"]["min_union_npv_pass1"] == 0.95
    # the two overlapping clean rules cannot both keep 20% unique rows; one rule alone meets every obligation
    assert {k: v["feasible"] for k, v in bad["relaxations"].items()} == {
        "min_rules_1": True, "novelty_floor_off": True, "union_npv_off": False, "union_leakage_off": False,
        "union_support_off": False}
    assert good["outcome"] == "feasible" and good["selected"] == {"pass1": 1, "pass2": 0}
    rep = good["reports"]["pass1"]
    assert rep["candidates_after_merge"] == 3 and len(rep["phases"]) == 2
    assert all(p["state"] for p in rep["phases"])
    assert set(rep) <= set(F.REPORT_KEYS) | {"phases"}          # counts and solver states only


def test_the_recorder_is_removed_after_use():
    from stage2_crossfit import evidence as E
    before = (ilp_mod.ILPRuleSelector.select_rules, E.glass_fold_evidence)
    F.Recorder().install().uninstall()
    assert (ilp_mod.ILPRuleSelector.select_rules, E.glass_fold_evidence) == before


# ---------------------------------------------------------------------------------------------------
# 2. acceptance
# ---------------------------------------------------------------------------------------------------
EXPECTED = {"pass1": {"min_pass1_rules": 1, "max_pass1_rules": 8, "min_novelty_ratio_pass1": 0.2,
                      "min_union_npv_pass1": 0.95, "max_union_leakage_rate_pass1": 0.15,
                      "min_union_support_pass1": 125},
            "pass2": {"min_pass2_rules": 2, "max_pass2_rules": 8, "min_novelty_ratio_pass2": 0.25,
                      "min_union_precision_pass2": 0.3, "min_union_support_pass2": 75, "pass2_union_objective": "rows"}}


def _selection(name):
    p = "pass2" if name.startswith("pass2") else "pass1"
    return {"passes": [p], "rows": 1000, "positives": 100, "constraints": dict(EXPECTED[p]),
            "novelty_constraints": True, "outcome": "feasible", "selected": {p: 2},
            "reports": {p: {"phases": [{"state": "proven"}, {"state": "proven"}]}}}


def _evidence():
    return {"fold": 0, "pathway": F.PATHWAY, "inner_folds": 5,
            "isolation": {"held_out_rows_in_fit": 0, "inner_features_match_the_fit": True, "remainder_held_out_rows": 0,
                          "inner_rankers_fitted_on_their_inner_train_rows": [True] * 5}}


def _body(fits=(1, 1)):
    steps = []
    for (label, fold), n in zip(F.STEPS, fits):
        steps.append({"step": label, "fold": fold, "status": "valid_unproven_documented" if n == 2 else "valid_optimal",
                      "accepted": True, "m3": {"unproven_selections": ["x"]} if n == 2 else None,
                      "selections": [_selection(s) for _ in range(n) for s in F.SELECTIONS],
                      "evidence": [_evidence() for _ in range(F.evidence_records(fold, n))]})
    return {"steps": steps}


def test_a_complete_feasible_validation_is_accepted_with_or_without_an_m3_repeat():
    assert F.acceptance(_body(), EXPECTED) == {"accepted": True, "problems": []}
    for fits in ((2, 1), (1, 2), (2, 2)):
        assert F.acceptance(_body(fits), EXPECTED)["accepted"], fits
    # the router step evidences its M3 refit; a cross-fit fold evidences its original fit only
    body = _body((2, 2))
    assert [len(s["evidence"]) for s in body["steps"]] == [2, 1]
    body["steps"][1]["evidence"].append(_evidence())
    assert not F.acceptance(body, EXPECTED)["accepted"]


@pytest.mark.parametrize("edit, needle", [
    (lambda b: b["steps"][0]["selections"][3].update(outcome="infeasible", message="Pass 1: no rule set"), "infeasible"),
    (lambda b: b["steps"][1].update(status="failed", accepted=False), "not accepted"),
    (lambda b: b["steps"][0]["selections"][0]["constraints"].update(min_pass1_rules=2), "other constraints"),
    (lambda b: b["steps"][0]["selections"][6]["constraints"].update(min_pass2_rules=1), "other constraints"),
    (lambda b: b["steps"][0]["selections"][2]["reports"]["pass1"]["phases"].pop(), "CBC phase"),
    (lambda b: b["steps"][1]["selections"].pop(), "selections recorded"),
    (lambda b: b["steps"][0].update(m3={"unproven_selections": ["x"]}), "selections recorded"),
    (lambda b: b["steps"][0]["selections"][6].update(passes=["pass1"]), "passes"),
    (lambda b: b["steps"][0]["evidence"][0].update(pathway="outer_bins"), "pathway"),
    (lambda b: b["steps"][1]["evidence"][0]["isolation"].update(remainder_held_out_rows=3), "isolation"),
    (lambda b: b["steps"].pop(), "no record"),
])
def test_validation_problems_are_never_accepted(edit, needle):
    body = _body()
    edit(body)
    acc = F.acceptance(body, EXPECTED)
    assert not acc["accepted"] and any(needle in p for p in acc["problems"]), acc["problems"]


def test_the_registered_constraints_are_the_amended_corrected_ones():
    assert F.expected_constraints() == EXPECTED


# ---------------------------------------------------------------------------------------------------
# 3. repeat rules
# ---------------------------------------------------------------------------------------------------
def test_repeat_rules_and_separate_counting(tmp_path):
    assert F.may_validate([])[0]
    assert F.may_validate([{"run_id": "c3_a", "complete": False, "accepted": False}])[0]
    assert not F.may_validate([{"run_id": "c3_a", "complete": True, "accepted": False}])[0]
    assert not F.may_validate([{"run_id": "c3_a", "complete": False}, {"run_id": "c3_b", "complete": False}])[0]
    assert GC.may_continue([])[0] and GC.may_continue([{"run_id": "c3_a", "sufficient": False}])[0]
    assert not GC.may_continue([{"run_id": "c3_a", "sufficient": True}])[0]
    for name in (F.RECORD, GC.RECORD):
        (tmp_path / f"c3_{name}").mkdir()
        (tmp_path / f"c3_{name}" / f"{name}.json").write_text("{}", encoding="utf-8")
    assert P.prior_profiles(tmp_path) == [] and P.may_profile([])[0]       # the base repeat is untouched
    assert len(F.prior(tmp_path)) == 1 and len(GC.prior(tmp_path)) == 1


# ---------------------------------------------------------------------------------------------------
# 4-5. composition, reconciliation and the decision
# ---------------------------------------------------------------------------------------------------
OK_CODE = {"reconciled": True, "profiled_code_sha256": GC.BASE["code_sha256"], "base_code_sha256": GC.BASE["code_sha256"],
           "current_code_sha256": CURRENT["code_sha256"], "changed": sorted(GC.CHANGED), "added": list(GC.ADDED)}
OK_SETTINGS = {"reconciled": True, "differ": [], "carry_amendment": ["glass_crossfit", "glass_router", "rf_crossfit",
                                                                     "rf_router"]}


def _records():
    """The same observations as one profile (``full``), and as a failed base plus a continuation."""
    full = _profile(workers=W)
    base = copy.deepcopy(full)
    for s in base["steps"]:
        if (s["step"], s["kind"]) in (("P2", "glass_router"), ("P2", "glass_crossfit")):
            for k in ("seconds", "meter", "m3"):
                s.pop(k, None)
            s.update(status="failed", error="SelectorInfeasibleError: Pass 1 (NOT_SUBSCRIBE): no rule set")
        if (s["step"], s["kind"]) == ("P3", "glass"):
            s.clear()
            s.update(step="P3", kind="glass", status="skipped", expected_copies=W, completed_copies=0)
    base.update(registration=GC.BASE["registration"], code_sha256=GC.BASE["code_sha256"], hardware=dict(HW),
                run={"run_id": GC.BASE["run_id"]}, content_sha256=GC.BASE["content_sha256"])
    cont = {"procedure": GC.PROCEDURE, "registration": CURRENT["registration"], "code_sha256": CURRENT["code_sha256"],
            "base": {"run_id": GC.BASE["run_id"], "content_sha256": GC.BASE["content_sha256"]},
            "validation": {"run_id": "c3_v", "content_sha256": "v" * 64}, "superseded": [list(s) for s in GC.SUPERSEDED],
            "context": P.PROFILE_CONTEXT, "configuration": copy.deepcopy(base["configuration"]),
            "limits": dict(P.LIMITS), "glass_step_fits": P.GLASS_STEP_FITS, "permitted": list(P.PERMITTED),
            "meter_details": list(P.METER_DETAILS), "node_environment": CURRENT["node_environment"],
            "population": CURRENT["population"], "hardware": {**HW, "memory_available_bytes": 7 * 2 ** 30},
            "steps": copy.deepcopy([s for s in full["steps"] if (s["step"], s["kind"]) in GC.SUPERSEDED]),
            "attempt": {"status": "complete", "complete": True}, "complete": True,
            "run": {"run_id": "c3_cont"}, "content_sha256": "k" * 64}
    return full, base, cont


def _gdecide(base, cont, hours=200, workers=W, code=OK_CODE, settings=OK_SETTINGS):
    return GC.decide(base, cont, allocation_hours=hours, workers=workers, current=CURRENT, code=code,
                     settings=settings)


def test_composition_keeps_the_base_steps_and_replaces_only_the_glass_steps():
    full, base, cont = _records()
    composed = GC.compose(base, cont)
    key = lambda s: (s["step"], s.get("kind"), s.get("context"))                 # noqa: E731
    assert sorted(map(key, composed["steps"])) == sorted(map(key, full["steps"]))
    for s in composed["steps"]:
        src = cont if (s["step"], s["kind"]) in GC.SUPERSEDED else base
        assert s in src["steps"]
    assert composed["composition"]["retained"] == len(base["steps"]) - 3
    assert (composed["registration"], composed["code_sha256"]) == (GC.BASE["registration"], GC.BASE["code_sha256"])
    assert not P.sufficiency(base)["sufficient"] and P.sufficiency(composed)["sufficient"]


def test_the_composed_decision_equals_the_decision_on_the_same_observations():
    full, base, cont = _records()
    one = P.decide(full, allocation_hours=200, workers=W, current=CURRENT)
    got = _gdecide(base, cont)
    assert got["reconciliation"]["authenticated"], got["reconciliation"]["failures"]
    assert got["design"] == one["design"] is not None
    for k in ("projections", "policy", "slowdown", "request_seconds", "deadline_seconds"):
        assert got[k] == one[k], k


@pytest.mark.parametrize("edit, needle", [
    (lambda b, c: b.update(content_sha256="0" * 64), "base record is not the registered one"),
    (lambda b, c: b.update(registration=CURRENT["registration"]), "base record is not the registered one"),
    (lambda b, c: b.update(limits={**P.LIMITS, "total": 1}), "base: other limits"),
    (lambda b, c: c.update(registration="0" * 64), "another registration"),
    (lambda b, c: c.update(code_sha256="0" * 64), "other code"),
    (lambda b, c: c.update(procedure=P.PROCEDURE), "continuation procedure"),
    (lambda b, c: c.update(base={"run_id": "c3_x", "content_sha256": "0" * 64}), "another base record"),
    (lambda b, c: c["configuration"].update(workers=3), "another configuration"),
    (lambda b, c: c["hardware"].update(logical_cores=8), "other hardware"),
    (lambda b, c: c.update(population={**CURRENT["population"], "rows": 1}), "another population"),
    (lambda b, c: c.update(node_environment={"python": "3.13"}), "another environment"),
    (lambda b, c: c.update(limits={**P.LIMITS, "glass_fit": 1}), "other limits"),
    (lambda b, c: c.update(validation=None), "no feasibility validation"),
    (lambda b, c: c.update(superseded=[["P2", "glass_router"]]), "other superseded steps"),
])
def test_a_composition_that_does_not_reconcile_never_decides(edit, needle):
    _, base, cont = _records()
    edit(base, cont)
    got = _gdecide(base, cont)
    assert got["design"] is None and any(needle in f for f in got["reconciliation"]["failures"]), got["reconciliation"]


def test_unreconciled_code_or_settings_never_decide():
    _, base, cont = _records()
    assert _gdecide(base, cont, code={**OK_CODE, "reconciled": False})["design"] is None
    assert _gdecide(base, cont, settings={**OK_SETTINGS, "reconciled": False, "differ": ["lr"]})["design"] is None


def test_the_composed_profile_keeps_the_profiled_w_bound():
    _, base, cont = _records()
    assert _gdecide(base, cont, workers=W + 1)["design"] is None


# ---------------------------------------------------------------------------------------------------
# 6. this tree
# ---------------------------------------------------------------------------------------------------
def test_this_code_differs_from_the_profiled_code_only_in_the_registered_files(monkeypatch):
    from corrected_cascade import design as D
    got = GC.code_reconciliation()
    layered = not got["reconciled"]               # Step 3B: through its registered files to the decided code first
    if layered:
        got = D.continuation_code()
        assert got["decided_code_sha256"] == D.DECIDED["code_sha256"]
    else:
        assert all(got["changed_files_differ"].values())
    assert got["reconciled"] and got["profiled_code_sha256"] == GC.BASE["code_sha256"] != got["current_code_sha256"]
    assert {"corrected_cascade/profiling.py", "corrected_cascade/execution.py", "corrected_cascade/graph.py"}.isdisjoint(
        set(GC.CHANGED) | set(GC.ADDED))                                     # the profile harness is unchanged
    monkeypatch.setitem(GC.CHANGED, "corrected_cascade/stage2.py", "0" * 64)
    if layered and D.code_reconciliation()["recovery"]["present"]:
        with pytest.raises(D.DesignError, match="the recovery layer does not reconcile to the executed code"):
            D.continuation_code()
    else:
        assert not (D.continuation_code() if layered else GC.code_reconciliation())["reconciled"]


def test_every_retained_settings_section_is_the_profiled_one():
    got = GC.settings_reconciliation()
    assert got["reconciled"], got["differ"]
    assert got["carry_amendment"] == ["glass_crossfit", "glass_router", "rf_crossfit", "rf_router"]
    assert set(GC.RETAINED_SECTIONS) == set(GC.retained_kinds())
    from corrected_cascade import execution as EX
    d = copy.deepcopy(EX.registered_settings().describe)
    d["lr"]["lr"]["params"] = {**d["lr"]["lr"]["params"], "C": 123.0}
    assert GC.settings_reconciliation(d)["differ"] == ["lr"]


# ---------------------------------------------------------------------------------------------------
# 7. the spawned, supervised runs on fixtures (executability only: no fixture number is a result)
# ---------------------------------------------------------------------------------------------------
@pytest.fixture
def _fixture_env(monkeypatch):
    from tests.support import graph_world as GW
    for name in (GW.SCRIPT_ENV, GW.FAIL_ENV, GW.SLOW_ENV, GW.PREDICTOR_ENV):
        monkeypatch.delenv(name, raising=False)
    yield GW
    GW.restore()


def _left():
    import multiprocessing
    return [p for p in multiprocessing.active_children()
            if getattr(p, "_target", None) in (F._worker, GC._glass_worker, P._probe_worker)]


def test_the_fixture_validation_runs_both_steps_supervised_and_writes_its_record(tmp_path, _fixture_env):
    GW = _fixture_env
    from feature_research import research_records as records
    root = tmp_path / "logs"
    body = F.run(root=root, source=GW.SOURCE, settings_spec=GW.PROVIDER)
    rec = records.read_run_record(body["run_id"], F.RECORD, root=root)
    assert rec["attempt"]["status"] == "complete" and [s["step"] for s in rec["steps"]] == [s for s, _ in F.STEPS]
    assert all(s["status"] in P._accepted() and s["accepted"] for s in rec["steps"])
    assert all(e["pathway"] == F.PATHWAY and e["inner_folds"] == 5 for s in rec["steps"] for e in s["evidence"])
    # the fixture's scripted search makes no ILP selection: the registered acceptance refuses the record
    assert not rec["acceptance"]["accepted"] and any("selections recorded" in p for p in rec["acceptance"]["problems"])
    assert not F.may_validate(F.prior(root))[0] and not _left()


def test_the_fixture_continuation_replaces_only_glass_and_the_composition_decides(tmp_path, monkeypatch, _fixture_env):
    GW = _fixture_env
    from feature_research import research_records as records
    root = tmp_path / "logs"
    base_body = P.run(workers=2, root=root, source=GW.SOURCE, settings_spec=GW.PROVIDER, write=True)
    base = records.read_run_record(base_body["run_id"], P.RECORD, root=root)
    pin = {"run_id": base["run"]["run_id"], "content_sha256": base["content_sha256"], "procedure": base["procedure"],
           "registration": base["registration"], "code_sha256": base["code_sha256"]}
    monkeypatch.setattr(GC, "BASE", pin)
    validation = {"run_id": "c3_fixture_validation", "content_sha256": "f" * 64}
    body = GC.run(root=root, source=GW.SOURCE, settings_spec=GW.PROVIDER, validation=validation)
    cont = records.read_run_record(body["run_id"], GC.RECORD, root=root)
    assert cont["attempt"]["status"] == "complete" and cont["configuration"] == base["configuration"]
    assert [(s["step"], s["kind"]) for s in cont["steps"]] == list(GC.SUPERSEDED)
    assert cont["sufficiency"]["sufficient"] and not _left()
    for s in cont["steps"]:
        assert set(s) <= set(P.PERMITTED)
    current = P.current_identity(GW.SOURCE, GW.PROVIDER)
    GW.restore()
    d = GC.decide(base, cont, allocation_hours=500, workers=2, current=current, code=OK_CODE, settings=OK_SETTINGS)
    assert d["reconciliation"]["authenticated"], d["reconciliation"]["failures"]
    assert d["design"] == "excluded_block" and d["composition"]["retained"] == len(base["steps"]) - 3
    # the base repeat is untouched and the continuation's own repeat rule counts it
    assert len(P.prior_profiles(root)) == 1 and not GC.may_continue(GC.prior(root))[0]
