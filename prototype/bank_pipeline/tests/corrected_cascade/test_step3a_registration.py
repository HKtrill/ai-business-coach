"""
PR 47 Step 3A: both registrations load only under their pinned digests and
agree with the code and the governing PR 45/46 records; the registered
comparison procedures and the decision rule behave as registered, and the
decision reads timings only.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from corrected_cascade import comparisons as C
from corrected_cascade import execution as EX
from corrected_cascade import graph as G
from corrected_cascade import profiling as P
from corrected_cascade import step3a


def test_both_registrations_authenticate_and_agree_with_the_code_and_records():
    checks = step3a.verify()
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]
    assert len(checks) >= 25


def test_a_changed_registration_is_refused(tmp_path, monkeypatch):
    value = json.loads(step3a.EXECUTION.read_text(encoding="utf-8"))
    value["decision"]["recovery_share"] = 0.1
    p = tmp_path / step3a.EXECUTION.name
    p.write_text(json.dumps(value), encoding="utf-8")
    monkeypatch.setattr(step3a, "EXECUTION", p)
    with pytest.raises(step3a.RegistrationError):
        step3a.load(p)


def test_the_registrations_carry_the_pending_design_and_the_commit1_disposition():
    ex = step3a.load(step3a.EXECUTION)
    assert "pending" in ex["status"] and ex["decision"]["record"].startswith("a write-once step3a_design")
    pending = [d for d in ex["commit1_disposition"] if d["status"].startswith("pending")]
    assert [d["item"] for d in pending] == ["Windows time limits, allocation and the executed partition design"]
    cmp = step3a.load(step3a.COMPARISONS)
    assert cmp["scope"]["test_side"].startswith("none") and cmp["family"]["m"] == 8


def test_control_selection_uses_fitting_ap_and_the_registered_tie_order():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 0])
    good, flat = np.linspace(0, 1, 8) * (1 + y), np.zeros(8)
    out = C.select_control("glass", {"stage3_raw": good, "stage3_calibrated": good, "stage1": flat}, y)
    assert out["choice"] == "stage3_raw"                                    # tie -> registered order
    out = C.select_control("opaque", {"stage3_raw": flat, "stage3_calibrated": flat, "stage1": good}, y)
    assert out["choice"] == "stage1"
    with pytest.raises(ValueError):
        C.select_control("glass", {"stage3_raw": good}, y)


def test_the_resampling_identity_binds_rows_folds_classes_seed_and_replicates():
    ids, fold, y = np.arange(6), np.array([0, 0, 1, 1, 2, 2]), np.array([0, 1, 0, 1, 0, 1])
    base = C.resampling_identity(ids, fold, y)
    assert base == C.resampling_identity(ids, fold, y, seed=4506, replicates=12000)
    assert base != C.resampling_identity(ids[::-1], fold, y)
    assert base != C.resampling_identity(ids, fold, y, seed=1)
    assert base != C.resampling_identity(ids, fold[::-1], y)


#: The identity a synthetic profile is authenticated against (decide's ``current``).
CURRENT = {"registration": step3a.EXECUTION_SHA256, "code_sha256": "c" * 64,
           "node_environment": {"python": "3.14.3", "packages": {"pulp": "3.3.2"}, "cbc_sha256": "b" * 64},
           "population": {"rows": 32950, "positives": 3712, "inputs_sha256": "d" * 64},
           "source": EX.PRODUCTION_SOURCE, "settings": EX.PRODUCTION_SETTINGS}
SECS = {"pool": 5, "stage3_block": 40, "lr": 400, "mlp": 600, "rf_crossfit": 400, "rf_router": 80,
        "glass_router": 600, "glass_crossfit": 500, "ebm_lock": 200, "xgb_lock": 90, "ebm_producer": 5,
        "xgb_producer": 3}


def _glass(seconds, status="valid_optimal", m3=None, fits=1, phases=14, rules="r"):
    """A GLASS step's evidence: complete (7 selections and 14 CBC phases per fit, as registered) by default."""
    return {"seconds": float(seconds), "status": status, "m3": m3,
            "meter": {"calls": {"glass_fits": fits, "rule_selections": 7 * fits, "cbc_phases": phases * fits},
                      "seconds": {},
                      "details": {"glass_rules": [f"{rules}{i}" * 32 for i in range(fits)],
                                  "glass_selections": [7] * fits,
                                  "cbc": [{"state": "optimal" if j % 7 else "feasible_unproven"}
                                          for j in range(phases * fits)]}}}


def _profile(*, serial_status="valid_optimal", m3=None, fits=1, workers=4, copies=None, p3_status="complete",
             lr_probe=True, complete=True, phases=14, drop=()):
    steps = [{"step": "P1", "context": c, "kind": "pool", "status": "completed", "seconds": 5.0,
              "fitting_rows": 19000 if c.startswith("pair") else
              (25600 if c.startswith("outer") else (12500 if c.startswith("upstream") else 32033))}
             for c in {**G.build("excluded_block").contexts, **G.build("economical").contexts}]
    for k, v in SECS.items():
        if k in drop:
            continue
        if k in P.GLASS_KINDS:
            e = _glass(v, serial_status, m3, fits, phases)
        else:
            e = {"seconds": float(v), "status": "completed"}
        if k == "lr":
            e["meter"] = {"calls": {"feature_states": 112}, "seconds": {"feature_state_computations": 224.0},
                          "details": {}}
        steps.append({"step": "P2", "kind": k, "context": P.PROFILE_CONTEXT, **e})
    if copies is None:
        copies = [dict(_glass(660, serial_status, m3, fits, phases), copy=i) for i in range(workers)]
    steps.append({"step": "P3", "kind": "glass", "status": p3_status, "expected_copies": workers,
                  "completed_copies": sum(1 for c in copies if not c.get("partial")), "copies": copies})
    if lr_probe:
        steps.append({"step": "P3", "kind": "lr", "status": "complete", "expected_copies": workers,
                      "completed_copies": workers,
                      "copies": [{"copy": i, "seconds": 480.0, "status": "completed"} for i in range(workers)]})
    return {"procedure": P.PROCEDURE, "registration": CURRENT["registration"], "context": P.PROFILE_CONTEXT,
            "configuration": {"workers": workers, "worker_env": dict(EX.WORKER_ENV), "start_method": "spawn",
                              "source": CURRENT["source"], "settings": CURRENT["settings"]},
            "limits": dict(P.LIMITS), "glass_step_fits": P.GLASS_STEP_FITS, "permitted": list(P.PERMITTED),
            "meter_details": list(P.METER_DETAILS), "code_sha256": CURRENT["code_sha256"],
            "node_environment": CURRENT["node_environment"], "population": CURRENT["population"],
            "steps": steps, "attempt": {"status": "complete" if complete else "stopped", "complete": complete},
            "complete": complete}


def _decide(prof, hours=500, workers=4):
    return P.decide(prof, allocation_hours=hours, workers=workers, current=CURRENT)


def test_the_decision_selects_by_projected_makespan_against_the_upstream_budget():
    prof = _profile()
    big = _decide(prof, 200)
    assert big["design"] == "excluded_block" and big["policy"]["solver_workers"] == 4
    e, x = big["projections"]["economical"], big["projections"]["excluded_block"]
    assert e["makespan_hours"] < x["makespan_hours"] and e["cpu_hours"] < x["cpu_hours"]
    mid = (e["with_recovery_hours"] + x["with_recovery_hours"]) / 2 + big["reserved_hours"]
    assert _decide(prof, mid)["design"] == "economical"
    none = _decide(prof, big["reserved_hours"] + 0.5)
    assert none["design"] is None and "stop" in none["reason"]
    # requests take the registered allowance from the LR node's measured state seconds (2 s per state)
    assert big["request_seconds"] == 4.0 * 3 * 2.0 + 60.0


def test_the_solver_policy_follows_the_concurrency_evidence_and_stops_on_an_unaccepted_fit():
    serial_only = _decide(_profile(copies=[dict(_glass(660, rules="x"), copy=i) for i in range(4)]))
    assert serial_only["policy"]["solver_workers"] == 1 and not serial_only["policy"]["parallel_glass"]
    stop = _decide(_profile(serial_status="valid_unproven_undocumented"))
    assert stop["design"] is None and "did not produce an accepted fit" in stop["reason"]


def test_a_profiled_worker_count_never_authorizes_more_concurrency():
    prof = _profile(workers=2)
    more = _decide(prof, workers=6)
    assert more["design"] is None and "outside the profiled configuration" in more["reason"]
    assert _decide(prof, workers=2)["policy"]["solver_workers"] == 2
    fewer = _decide(_profile(workers=4), workers=2)                       # registered conservative rule
    assert fewer["design"] and fewer["policy"]["solver_workers"] == 1 and not fewer["policy"]["parallel_glass"]
    assert any("is not the profiled W" in r for r in fewer["policy"]["clearance"]["reasons"])


def test_empty_or_partial_phase_evidence_never_clears_parallel_glass():
    empty = _decide(_profile(phases=0))
    assert empty["policy"]["parallel_glass"] is False
    assert {"the serial CBC phase-state evidence is empty"} <= set(empty["policy"]["clearance"]["reasons"])
    prefix = [dict(_glass(660), copy=i) for i in range(4)]
    prefix[2]["meter"]["details"]["cbc"] = prefix[2]["meter"]["details"]["cbc"][:9]      # a prefix of the serial
    got = _decide(_profile(copies=prefix))
    assert got["policy"]["parallel_glass"] is False
    assert any(r.startswith("copy 2: CBC phase-state sequence differs") for r in got["policy"]["clearance"]["reasons"])
    no_rules = [dict(_glass(660), copy=i) for i in range(4)]
    for c in no_rules:
        c["meter"]["details"]["glass_rules"] = []
    assert _decide(_profile(copies=no_rules))["policy"]["parallel_glass"] is False


def test_failed_incomplete_or_timed_out_probes_never_clear_parallel_glass():
    failed = [dict(_glass(660), copy=i) for i in range(4)]
    failed[1] = {"copy": 1, "status": "failed", "partial": True, "error": "BrokenBarrierError"}
    assert _decide(_profile(copies=failed, p3_status="failed"))["policy"]["parallel_glass"] is False
    three = [dict(_glass(660), copy=i) for i in range(3)]
    assert _decide(_profile(copies=three))["policy"]["parallel_glass"] is False                  # 3 of 4 copies
    timed = [dict(_glass(660), copy=i) for i in range(4)]
    timed[3].update(partial=True, status="timed_out")
    got = _decide(_profile(copies=timed, p3_status="timed_out", complete=False))
    # a stopped attempt that is still sufficient decides with the registered serial fallback
    assert got["design"] and got["policy"]["parallel_glass"] is False


def test_the_original_fit_and_its_m3_repeat_are_compared_together():
    m3 = {"unproven_selections": ["pass2"], "rerun_error": False, "documented": True}
    both = _profile(serial_status="valid_unproven_documented", m3=m3, fits=2)
    assert _decide(both)["policy"]["parallel_glass"]                                   # every copy repeated too
    one = [dict(_glass(660, "valid_unproven_documented", m3, 1), copy=i) for i in range(4)]
    got = _decide(_profile(serial_status="valid_unproven_documented", m3=m3, fits=2, copies=one))
    assert got["policy"]["parallel_glass"] is False
    assert any("rule-digest sequence differs" in r for r in got["policy"]["clearance"]["reasons"])


def test_valid_complete_evidence_clears_the_profiled_concurrency_only():
    got = _decide(_profile())
    assert got["policy"] == {**got["policy"], "feasible": True, "solver_workers": 4, "parallel_glass": True}
    assert got["policy"]["clearance"]["cleared"] and got["slowdown"]["solver"] == 660 / 600
    assert got["slowdown"]["other"] == 480 / 400


def test_a_missing_lr_probe_takes_the_registered_no_gain_fallback():
    got = _decide(_profile(lr_probe=False))
    assert got["slowdown"]["other"] == 4.0 and "fallback" in got["slowdown"]["basis"]["other"]


def test_the_profile_must_authenticate_before_any_rule_applies():
    for change in ({"procedure": "pr47-step3a-profiling 1.0.0"}, {"code_sha256": "e" * 64},
                   {"node_environment": {"python": "3.14.2"}}, {"population": {"rows": 32949}},
                   {"registration": "f" * 64}, {"limits": {**P.LIMITS, "total": 99999}}):
        prof = {**_profile(), **change}
        got = _decide(prof)
        assert got["design"] is None and not got["authentication"]["authenticated"], change
    prof = _profile()
    prof["configuration"] = {**prof["configuration"], "source": "tests.support.graph_world:population"}
    assert _decide(prof)["design"] is None


def test_an_insufficient_profile_stops_with_its_disposition_never_a_missing_key():
    for drop in (("ebm_lock",), ("glass_crossfit",), ("pool",)):
        got = _decide(_profile(drop=drop))
        assert got["design"] is None and got["reason"].startswith("stop: the profile lacks"), drop
    prof = _profile()
    lr = next(s for s in prof["steps"] if s["step"] == "P2" and s["kind"] == "lr")
    lr.update(status="timed_out", partial=True)
    assert _decide(prof)["sufficiency"]["problems"] == ["P2 lr: no valid timing observation (status 'timed_out')"]
    prof = _profile()
    next(s for s in prof["steps"] if s["step"] == "P2" and s["kind"] == "glass_crossfit")["status"] = "proven_infeasible"
    got = _decide(prof)
    assert got["design"] is None and "did not produce an accepted fit" in got["reason"]
    prof = _profile()
    next(s for s in prof["steps"] if s["step"] == "P2" and s["kind"] == "lr").pop("meter")
    assert "request allowance" in _decide(prof)["sufficiency"]["problems"][0]


def test_an_observed_m3_repeat_raises_the_glass_projection():
    plain = _decide(_profile())
    m3 = _decide(_profile(serial_status="valid_unproven_documented", fits=2,
                          m3={"unproven_selections": ["pass2"], "rerun_error": False, "documented": True}))
    # the timed step then included its repeat: per-fit seconds halve, the factor rises from 1.8 to 2.0
    assert m3["projections"]["excluded_block"]["cpu_hours"] < plain["projections"]["excluded_block"]["cpu_hours"]


def test_the_decision_ignores_any_outcome_field():
    prof = _profile()
    leaked = copy.deepcopy(prof)
    for s in leaked["steps"]:
        s["ap"], s["threshold"], s["lock"] = 0.9, 0.3, "zero"
    assert _decide(prof, 100) == _decide(leaked, 100)


def test_the_stage4_reserve_covers_the_preliminary_conservative_expansion():
    s4 = G.stage4_preliminary()
    assert s4["fits"] == 2 * 6 * sum(G.STAGE4_PER_SITE.values()) == 2604 and s4["conditional_fits"] == 30
    assert G.STAGE4_FACTORS["fit_seconds"] >= G.STAGE4_MEASURED["largest_fit"]
    assert P.RESERVES["stage4_and_reliability"] >= s4["serial_hours"]


def test_permitted_fields_filter_every_non_timing_key():
    entry = {"step": "P2", "kind": "lr", "seconds": 1.0, "threshold": 0.3, "ap": 0.5,
             "meter": {"calls": {"lr_fits": 1}, "seconds": {}, "details": {"mlp_epochs": [], "secret": [1]}}}
    out = P._permitted(entry)
    assert "threshold" not in out and "ap" not in out and "secret" not in out["meter"]["details"]


def test_parallel_glass_needs_complete_evidence_not_just_equal_sequences():
    one = _profile(phases=1, copies=[dict(_glass(660, phases=1), copy=i) for i in range(4)])     # one phase each
    got = _decide(one)
    assert got["policy"]["parallel_glass"] is False
    assert any("1 metered CBC phase(s), 1 recorded; 14 registered" in r for r in got["policy"]["clearance"]["reasons"])
    lying = [dict(_glass(660), copy=i) for i in range(4)]
    lying[1]["meter"]["calls"]["cbc_phases"] = 13                         # metered and recorded disagree
    got = _decide(_profile(copies=lying))
    assert got["policy"]["parallel_glass"] is False
    assert any(r.startswith("copy 1: 13 metered CBC phase(s)") for r in got["policy"]["clearance"]["reasons"])
    no_selections = [dict(_glass(660), copy=i) for i in range(4)]
    no_selections[0]["meter"]["details"]["glass_selections"] = []
    assert _decide(_profile(copies=no_selections))["policy"]["parallel_glass"] is False
    m3 = {"unproven_selections": ["pass2"], "rerun_error": False, "documented": True}
    unrepeated = _profile(serial_status="valid_unproven_documented", m3=m3, fits=1,
                          copies=[dict(_glass(660, "valid_unproven_documented", m3, 1), copy=i) for i in range(4)])
    got = _decide(unrepeated)                                            # an M3 outcome without its repeat fit
    assert got["policy"]["parallel_glass"] is False
    assert any("1 metered GLASS fit(s), 2 expected" in r for r in got["policy"]["clearance"]["reasons"])


def test_concurrent_copies_must_be_distinct_and_exactly_the_profiled_ones():
    twice = [dict(_glass(660), copy=i) for i in (0, 0, 2, 3)]
    got = _decide(_profile(copies=twice))
    assert got["policy"]["parallel_glass"] is False
    assert any("each once" in r for r in got["policy"]["clearance"]["reasons"])
    shifted = [dict(_glass(660), copy=i) for i in (1, 2, 3, 4)]
    assert _decide(_profile(copies=shifted))["policy"]["parallel_glass"] is False
    assert _decide(_profile())["policy"]["parallel_glass"]                 # copies 0 to 3, each once


def test_the_lane_rule_keeps_glass_beside_glass_only():
    def admit(lane, running, others=()):
        return EX.admit(lane, list(running), list(others), workers=4, solver_workers=2)
    assert admit("solver", []) == "start" and admit("solver", ["solver"]) == "start"
    assert admit("solver", ["solver", "solver"]) == "skip"                  # solver_workers
    assert admit("solver", ["parallel"]) == "skip" and admit("parallel", ["solver"]) == "skip"
    assert admit("parallel", ["parallel"]) == "start"
    assert admit("exclusive", []) == "start" and admit("exclusive", [], ["parallel"]) == "skip"
    assert admit("parallel", ["exclusive"]) == "stop" and admit("solver", ["parallel"] * 4) == "stop"


def test_the_simulated_makespan_follows_the_executor_lane_rule():
    g = G.build("excluded_block")
    solver = {n for n in g.nodes if g.nodes[n].lane == "solver"}
    secs = {n: (10.0 if n in solver else 1.0) for n in g.order()}

    def overlap(x, y):
        return x[0] < y[1] and y[0] < x[1]
    for cap in (4, 1):
        trace = []
        P.simulate(g, secs, workers=4, solver_workers=cap, trace=trace)
        s = [(a, b) for a, b, n in trace if n in solver]
        o = [(a, b) for a, b, n in trace if n not in solver]
        assert len(trace) == len(secs) and not any(overlap(x, y) for x in s for y in o)   # never beside other work
        concurrent = any(overlap(x, y) for i, x in enumerate(s) for y in s[i + 1:])
        assert concurrent == (cap > 1)                                     # parallel GLASS kept when cleared
    assert P.simulate(g, secs, workers=4, solver_workers=1) > P.simulate(g, secs, workers=4, solver_workers=4)
