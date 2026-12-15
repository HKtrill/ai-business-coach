"""
PR 47 Step 3B: the design record, the run driver and the stream seal.

Contract
1. Code: this tree is the decided code plus the registered Step 3B files, and
   through the revision 4 substitutions the profiled code; any other change
   fails the reconciliation and the decision is not re-derived.
2. Design record (the actual Windows base, feasibility and continuation
   records, when present): the decision re-derives the approved values
   exactly; it is written once, a second call verifies it; anything but the
   approval is refused; a tampered record does not read.
3. Driver (fixtures, six bundles inline): one run; sessions journalled with
   their wall seconds; failures isolated to their descendants; resume reuses
   completed nodes; an interrupted session and an unclosed one are charged;
   a spent allocation and changed code are refused.
4. Seal: complete or partial with root causes, blocked and unrun nodes; usable
   sites only where every stream authenticates; reload fidelity exact on
   fixtures; the full-training replay identical across reloads; no label read;
   written once; the reader authenticates every array and serves Stage 4
   tables in the historical names; fitting labels never include outer rows.
"""

from __future__ import annotations

import contextlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from corrected_cascade import design as D
from corrected_cascade import execution as EX
from corrected_cascade import graph as G
from corrected_cascade import step3b, streams
from corrected_cascade.step3b import Step3BError
from tests.support import graph_world as GW

LOGS = Path(__file__).resolve().parents[2] / "research_logs" / "pr47"
RECORDS = (D.CONTINUATION["run_id"], D.FEASIBILITY["run_id"], "c3_20261210_160315")
BUNDLES = ("full", "outer_0", "pair_0_1", "pair_0_2", "pair_0_3", "pair_0_4")
RUN = "c3_20261210_110000"


# ---------------------------------------------------------------------------------------------------
# 1. code
# ---------------------------------------------------------------------------------------------------
def test_this_code_reconciles_to_the_decided_and_profiled_code(monkeypatch):
    got = D.code_reconciliation()
    assert got["reconciled"], got
    assert got["decided_code_sha256"] == D.DECIDED["code_sha256"] != got["current_code_sha256"]
    assert got["profiled_code_sha256"] == D.PROFILED["code_sha256"]
    assert {"corrected_cascade/profiling.py", "corrected_cascade/execution.py", "corrected_cascade/graph.py",
            "corrected_cascade/store.py"}.isdisjoint({*D.CHANGED, *D.ADDED})        # the harness is unchanged
    monkeypatch.setitem(D.CHANGED, "corrected_cascade/__main__.py", "0" * 64)
    assert not D.code_reconciliation()["reconciled"]


def test_the_registration_records_the_approval_and_identities():
    reg = step3b.registration()
    a = reg["approval"]["decision"]
    assert (a["design"], a["allocation_hours"], a["upstream_budget_hours"], a["reserved_hours"], a["workers"],
            a["solver_workers"], a["parallel_glass"]) == ("excluded_block", 60.0, 55.0, 5.0, 2, 2, True)
    assert (a["makespan_hours"], a["with_recovery_hours"]) == (40.450882911211714, 50.563603639014644)
    assert a["deadline_seconds"]["glass_crossfit"] == 72508.47315035848 and len(a["deadline_seconds"]) == 13
    assert reg["approval"]["graph"] == {"design": "excluded_block", "bundles_per_arm": {"glass": 16, "opaque": 16},
                                        "nodes": 192, "requests": 50}
    assert reg["identities"]["decided"] == D.DECIDED and reg["identities"]["profiled"] == D.PROFILED
    assert reg["identities"]["executed"]["changed_since_decided"] == D.CHANGED


# ---------------------------------------------------------------------------------------------------
# 2. the design record on the actual Windows records
# ---------------------------------------------------------------------------------------------------
@pytest.fixture
def records_root(tmp_path):
    if not all((LOGS / r).is_dir() for r in RECORDS):
        pytest.skip("the Windows base, feasibility and continuation records are not in research_logs/pr47")
    for r in RECORDS:
        shutil.copytree(LOGS / r, tmp_path / r)
    return tmp_path


def _recorded_identity(root):
    from feature_research import research_records as records
    c = records.read_run_record(D.CONTINUATION["run_id"], "step3a_glass_continuation", root=root)
    return {"registration": c["registration"], "code_sha256": c["code_sha256"], "node_environment": c["node_environment"],
            "population": c["population"], "source": c["configuration"]["source"],
            "settings": c["configuration"]["settings"]}


def test_the_decision_re_derives_the_approved_values_exactly(records_root):
    cur = _recorded_identity(records_root)
    d = D.decide(records_root, allocation_hours=60, workers=2, current=cur)
    assert D.against_approval(d, step3b.registration()["approval"]) == []
    assert d["reconciliation"]["reconciled_identity"] == D.PROFILED
    ids = d["identities"]
    assert ids["profiled"]["code_sha256"] != ids["decided"]["code_sha256"] != ids["executed"]["code_sha256"]


def test_the_design_record_is_written_once_and_verified(records_root):
    cur = _recorded_identity(records_root)
    with pytest.raises(D.DesignError, match="not the registered approval"):
        D.seal(records_root, design="economical", allocation_hours=60, workers=2, current=cur)
    with pytest.raises(D.DesignError, match="not the registered approval"):
        D.seal(records_root, design="excluded_block", allocation_hours=70, workers=2, current=cur)
    first = D.seal(records_root, design="excluded_block", allocation_hours=60, workers=2, current=cur)
    assert first["written"] and D.existing(records_root) == [first["run_id"]]
    again = D.seal(records_root, design="excluded_block", allocation_hours=60, workers=2, current=cur)
    assert again == {**again, "written": False, "already_sealed": True, "run_id": first["run_id"]}
    rec = D.read(records_root, current=cur)
    assert (rec["design"], rec["workers"], rec["graph"]["nodes"], rec["graph"]["requests"]) == ("excluded_block", 2, 192, 50)
    assert rec["allocation"] == {**rec["allocation"], "total_hours": 60.0, "upstream_hours": 55.0,
                                 "downstream_reserve_hours": 5.0}
    assert rec["solver_policy"]["parallel_glass"] and rec["solver_policy"]["solver_workers"] == 2
    lim = D.limits(rec)
    assert (lim.workers, lim.solver_workers, lim.allocation_seconds) == (2, 2, None)
    assert lim.deadline_seconds == step3b.registration()["approval"]["decision"]["deadline_seconds"]
    # tampering: the sidecar no longer matches
    p = records_root / first["run_id"] / f"{D.RECORD}.json"
    p.write_text(p.read_text(encoding="utf-8").replace('"workers": 2', '"workers": 3', 1), encoding="utf-8")
    with pytest.raises(Exception):
        D.read(records_root, current=cur)


def test_a_code_change_outside_the_registered_files_stops_the_decision(records_root, monkeypatch):
    monkeypatch.setitem(D.CHANGED, "corrected_cascade/__main__.py", "0" * 64)
    with pytest.raises(D.DesignError, match="not the decided code"):
        D.decide(records_root, allocation_hours=60, workers=2, current=_recorded_identity(records_root))


# ---------------------------------------------------------------------------------------------------
# 3-4. the driver and the seal on fixtures
# ---------------------------------------------------------------------------------------------------
def fixture_design(budget: float = 3600.0):
    return {"run": {"run_id": "c3_20261210_090000"}, "content_sha256": "d" * 64, "design": "excluded_block",
            "decision_sha256": "e" * 64, "graph": D.graph_counts("excluded_block"),
            "limits": {"workers": 0, "solver_workers": 1,
                       "deadline_seconds": {k: 3600.0 for k in [*G.KINDS, "request"]},
                       "upstream_allocation_seconds": budget},
            "identities": {"fixture": True}, "projection": {"makespan_hours": 0.1}}


def _names():
    return [n for n in G.build("excluded_block").order() if n.split(".")[0] in BUNDLES]


@contextlib.contextmanager
def fixture_ledger():
    """Module-scoped runs: the fixture shape and scripted search, restored afterwards."""
    saved = step3b.LEDGER_SHAPE, step3b.SCRIPTED_SEARCH
    step3b.LEDGER_SHAPE, step3b.SCRIPTED_SEARCH = G.Shape(cv_folds=3, rf_eligibility_folds=2), True
    try:
        yield
    finally:
        step3b.LEDGER_SHAPE, step3b.SCRIPTED_SEARCH = saved
        GW.restore()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in (GW.SCRIPT_ENV, GW.FAIL_ENV, GW.SLOW_ENV, GW.PREDICTOR_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(step3b, "LEDGER_SHAPE", G.Shape(cv_folds=3, rf_eligibility_folds=2))
    monkeypatch.setattr(step3b, "SCRIPTED_SEARCH", True)
    yield
    GW.restore()


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("step3b")
    code = D.code_reconciliation()
    with fixture_ledger():
        out = step3b.launch(root, run_id=RUN, source=GW.SOURCE, settings=GW.PROVIDER, names=_names(),
                            design_rec=fixture_design(), code=code, heartbeat=0.5, every=3600)
    return root, code, out


def kw(code, **extra):
    return dict(design_rec=fixture_design(), code=code, **extra)


def test_the_first_session_isolates_failures_and_journals_its_time(run):
    root, code, out = run
    assert out["planned"] and out["session"] == 1 and out["outcome"] == "failures" and not out["complete"]
    failed = out["failed"]
    assert set(failed) == {"pair_0_3.glass_crossfit", "pair_0_4.glass_crossfit"}          # fixture M4 stops
    assert all(v["cause"] == "not_accepted" for v in failed.values())
    assert set(out["blocked_by"]["pair_0_3.glass_crossfit"]) == {"pair_0_3.ebm_lock", "pair_0_3.ebm_producer",
                                                                 "pair_0_3.glass.score_b0", "pair_0_3.glass.score_b3"}
    p = step3b.progress(root, RUN)
    assert p["counts"]["completed"] == 80 and p["counts"]["failed"] == 2 and p["counts"]["blocked"] == 8
    assert not any(".opaque." in n or n.endswith(("mlp", "rf_crossfit", "xgb_lock")) for b in p["blocked_by"].values()
                   for n in b)                                    # the other arm is never blocked by a GLASS failure
    j = step3b.journal(root, RUN)
    assert [e["session"] for e in j] == [1] and j[0]["outcome"] == "failures" and j[0]["wall_seconds"] > 0
    assert p["allocation"]["used_seconds"] == pytest.approx(j[0]["wall_seconds"], abs=0.2)
    hb = json.loads((root / RUN / step3b.PROGRESS).read_text(encoding="utf-8"))
    assert hb["final"] == "failures" and hb["session"] == 1
    assert p["realized"]["outside_ledger"] == {}
    assert p["next"]["action"] == "resume"                    # the other bundles' nodes are still pending


def test_next_step_reads_counts_and_allocation():
    snap = lambda counts, left=10.0: {"counts": counts, "total": sum(counts.values()),
                                      "allocation": {"remaining_seconds": left}}
    assert step3b.next_step(snap({"completed": 5}), running=True)["action"] == "wait"
    assert step3b.next_step(snap({"completed": 5}), running=False)["action"] == "seal"
    assert step3b.next_step(snap({"completed": 3, "retry": 1, "blocked": 1}), False)["action"] == "resume"
    assert step3b.next_step(snap({"completed": 3, "interrupted": 2}), False)["action"] == "resume"
    assert step3b.next_step(snap({"completed": 3, "pending": 2}, left=0.0), False)["action"] == "review"
    assert step3b.next_step(snap({"completed": 3, "failed": 1, "blocked": 1}), False)["action"] == "review"


def test_a_second_run_is_refused_and_a_resume_reuses_completed_work(run):
    root, code, _ = run
    with pytest.raises(Step3BError, match="already exists"):
        step3b.launch(root, source=GW.SOURCE, settings=GW.PROVIDER, names=_names(), **kw(code))
    out = step3b.session(root, RUN, names=_names(), **kw(code, heartbeat=0.5, every=3600))
    GW.restore()
    assert out["session"] == 2 and out["outcome"] == "failures" and out["counts"]["completed"] == 80
    j = step3b.journal(root, RUN)
    assert j[1]["summary"]["completed"] == [] and len(j[1]["summary"]["cache_hits"]) == 80
    assert out["allocation_used_seconds"] == pytest.approx(j[0]["wall_seconds"] + j[1]["wall_seconds"], abs=0.2)


def test_interrupted_and_unclosed_sessions_are_charged(run, monkeypatch):
    root, code, _ = run
    before = step3b.used_seconds(step3b.journal(root, RUN))

    def interrupted(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(EX, "run_graph", interrupted)
    with pytest.raises(KeyboardInterrupt):
        step3b.session(root, RUN, names=_names(), **kw(code, heartbeat=0.5, every=3600))
    j = step3b.journal(root, RUN)
    assert j[-1]["outcome"] == "interrupted"
    k = j[-1]["session"] + 1
    hb = {"session": k, "pid": 2 ** 22 + 7, "session_started_utc": "2026-12-11T00:00:00+00:00",
          "heartbeat_utc": "2026-12-11T00:10:00+00:00", "session_elapsed_seconds": 600.0}
    (root / RUN / step3b.PROGRESS).write_text(json.dumps(hb), encoding="utf-8")
    monkeypatch.setattr(EX, "run_graph", lambda *a, **k: {"complete": False, "not_run": [], "failed": {"x": "y"}})
    step3b.session(root, RUN, names=_names(), **kw(code, heartbeat=0.5, every=3600))
    j = step3b.journal(root, RUN)
    unclosed = [e for e in j if e["outcome"] == "unclosed"]
    assert len(unclosed) == 1 and unclosed[0]["session"] == k
    assert unclosed[0]["wall_seconds"] == 600.0 + step3b.HEARTBEAT_SECONDS
    assert step3b.used_seconds(j) > before + 600


def test_a_spent_allocation_and_changed_code_are_refused(run, monkeypatch):
    root, code, _ = run
    with pytest.raises(Step3BError, match="aggregate allocation is not the design record's"):
        step3b.session(root, RUN, design_rec={**fixture_design(), "limits": {**fixture_design()["limits"],
                                                                            "upstream_allocation_seconds": 1.0}},
                       code=code)
    monkeypatch.setattr(step3b, "journal", lambda *a: [{"session": 1, "wall_seconds": 4000.0}])
    with pytest.raises(Step3BError, match="allocation is spent"):
        step3b.session(root, RUN, **kw(code))
    with pytest.raises(Step3BError, match="code the run was planned with"):
        step3b.session(root, RUN, design_rec=fixture_design(), code={**code, "current_code_sha256": "0" * 64})


@pytest.fixture(scope="module")
def sealed(run):
    """The six fixture bundles are the run's whole scope: the other bundles' nodes count as out of scope."""
    root, code, _ = run
    with pytest.raises(Step3BError, match=r"not settled: \d+ nodes can still run"):
        streams.seal(root, RUN, design_rec=fixture_design(), code=code)
    real = step3b.next_step
    step3b.next_step = lambda snap, running: {"action": "review", "reason": "fixture scope"}
    folder = root / RUN
    # leftovers of an earlier interrupted attempt (an archive without a record, a partial file)
    (folder / streams.ARCHIVE).write_bytes(b"orphan archive")
    (folder / f"{streams.ARCHIVE}.99999.partial").write_bytes(b"partial")
    attempts = {q.relative_to(folder).as_posix(): q.stat().st_mtime_ns for q in folder.rglob("attempt_*.json")}
    receipts = {q.name: q.read_bytes() for q in folder.glob("node_*.json")}
    real_savez = np.savez_compressed

    def interrupted(fh, **arrays):                       # dies half-way through writing the archive
        fh.write(b"PK\x03\x04 half")
        raise KeyboardInterrupt
    try:
        with fixture_ledger():
            np.savez_compressed = interrupted
            with pytest.raises(KeyboardInterrupt):
                streams.seal(root, RUN, design_rec=fixture_design(), code=code)
            np.savez_compressed = real_savez
            assert not step3b.sealed(root, RUN) and (folder / streams.ARCHIVE).read_bytes() == b"orphan archive"
            out = streams.seal(root, RUN, design_rec=fixture_design(), code=code)
    finally:
        np.savez_compressed = real_savez
        step3b.next_step = real
    out["leftovers_before"] = ["orphan archive", "partial"]
    out["attempts_unchanged"] = attempts == {q.relative_to(folder).as_posix(): q.stat().st_mtime_ns
                                             for q in folder.rglob("attempt_*.json")}
    out["receipts_unchanged"] = receipts == {q.name: q.read_bytes() for q in folder.glob("node_*.json")}
    return root, code, out


def test_the_seal_is_partial_with_root_causes_and_usable_sites(sealed):
    root, code, out = sealed
    assert out["disposition"] == "partial"
    assert out["failed_nodes"] == {"pair_0_3.glass_crossfit": "not_accepted", "pair_0_4.glass_crossfit": "not_accepted"}
    rec = streams.Streams(root, RUN).record
    assert rec["sites"]["opaque.fold0"]["usable"] and not rec["sites"]["glass.fold0"]["usable"]
    assert set(rec["sites"]["glass.fold0"]["unusable_streams"]) == {"pair_0_3.glass.score_b3", "pair_0_4.glass.score_b4"}
    assert rec["nodes"]["pair_0_3.glass.score_b0"]["state"] == "blocked"
    assert rec["nodes"]["pair_0_3.glass.score_b0"]["blocked_by"] == ["pair_0_3.glass_crossfit"]
    assert rec["nodes"]["outer_1.lr"]["state"] == "not_run"
    assert rec["acceptance"]["ledger_within_bounds"] and not rec["acceptance"]["all_nodes_completed"]
    usable = [s for s in rec["streams"].values() if s["usable"]]
    assert len(usable) == 14 and all(s["fidelity"]["passed"] and s["fidelity"]["rows"] > 0 for s in usable)
    assert all(max(s["fidelity"]["max_abs_diff"].values()) == 0.0 for s in usable)       # exact on fixtures
    assert all(v["usable"] for v in rec["full"].values())
    assert all(v["usable"] for v in rec["oof"].values())
    roles = [v["role"] for v in rec["oof"].values()]
    assert len(roles) - roles.count(streams.ROLES["stage3"]) == 24 - 2      # Stage 1 and router OOF of six bundles
    assert not any("label" in k or k.endswith("/y") for k in rec["archive"]["arrays"])        # no label stored
    with pytest.raises(Step3BError, match="already has a stream seal"):
        streams.seal(root, RUN, design_rec=fixture_design(), code=code)


def test_an_interrupted_seal_is_retried_from_the_same_outputs_and_a_sealed_run_is_closed(sealed):
    root, code, out = sealed
    folder = root / RUN
    assert step3b.sealed(root, RUN) and out["attempts_unchanged"] and out["receipts_unchanged"]
    assert not list(folder.glob(f"{streams.ARCHIVE}.*.partial"))
    rec = streams.Streams(root, RUN).record                     # the archive authenticates: the orphan was replaced
    left = rec["reports"]["replaced_leftovers"]          # the orphan archive and the interrupted attempt's partial
    assert streams.ARCHIVE in left and any(x.endswith(".partial") for x in left)
    with pytest.raises(Step3BError, match="is sealed"):
        step3b.session(root, RUN, names=_names(), **kw(code))
    assert step3b.progress(root, RUN, ledger=False)["next"]["action"] == "sealed"


def test_the_seal_holds_one_bundle_of_objects_at_a_time(sealed):
    root, _, _ = sealed
    mem = streams.Streams(root, RUN).record["reports"]["memory"]
    # per bundle at most: pool, two Stage 1 stages, two routers, the block, two locks, two producers
    assert 0 < mem["peak_cached_objects"] <= 10 and mem["repeated_loads"] == []
    assert mem["object_loads"] == mem["objects"] and mem["independent_replay_reloads"] == 6


def test_stage3_selection_oof_is_exposed_with_its_provenance(sealed):
    root, _, _ = sealed
    s = streams.Streams(root, RUN)
    st3 = {n: v for n, v in s.record["oof"].items() if v["role"] == streams.ROLES["stage3"]}
    assert set(st3) == {f"{b}.xgb_lock" for b in BUNDLES} | {f"{b}.ebm_lock" for b in BUNDLES[:4]}
    assert all(v["usable"] and v["failing"] == [] for v in st3.values())
    got = s.stage3_oof("outer_0", "opaque")
    assert set(got) == {"rows", "raw", "tune_fold", "provenance", "role"}
    from corrected_cascade.store import NodeStore
    from feature_research import research_records as records
    plan = records.read_run_record(RUN, "plan", root=root)
    store = NodeStore(root, RUN)
    with fixture_ledger():
        EX.load_callable(plan["settings"]["provider"])()             # installs the fixture provider's classes
        lock = store.load_object("outer_0.xgb_lock", "lock", plan["contracts"]["outer_0.xgb_lock"])
        prod = store.load_object("outer_0.xgb_producer", "producer", plan["contracts"]["outer_0.xgb_producer"])
    sel = lock["lock"]
    np.testing.assert_array_equal(got["raw"], np.asarray(lock["streams"][sel]["raw"], dtype=float))   # never refitted
    assert got["provenance"]["selected"] == sel == prod.weighting
    assert got["provenance"]["stream_identity"] == prod.identity["calibration_source"]
    assert got["provenance"]["producer"]["raw_cut"] == prod.identity["cut"]
    np.testing.assert_array_equal(got["rows"], s.oof("outer_0.mlp")["rows"])          # the pool's fitting rows
    assert sorted(set(got["tune_fold"])) == [0, 1, 2]
    assert not any("lock" in r for v in s.record["sites"].values() for r in [*v["fit"], v.get("outer", "")])


def test_fitting_labels_authenticate_membership_against_the_population(sealed):
    root, _, _ = sealed
    s = streams.Streams(root, RUN)
    pop = GW.population()
    fit, outer = s.site("opaque", "fold0")["fit"], s.site("opaque", "fold0")["outer"]
    y = s.fitting_labels("opaque", "fold0", pop)
    assert y.index.equals(fit.index) and (y.to_numpy() == pop.y.loc[fit.index].to_numpy()).all()
    relabelled = outer.iloc[:3].assign(block=1)                                     # outer rows posing as block 1
    with pytest.raises(streams.StreamError, match="not their outer block"):
        streams.fitting_labels(relabelled, pop, fitting_blocks=[1, 2, 3, 4])
    with pytest.raises(streams.StreamError, match="not their outer block"):
        streams.fitting_labels(pd.concat([fit, relabelled]), pop, fitting_blocks=[1, 2, 3, 4])
    with pytest.raises(streams.StreamError, match="duplicate"):
        streams.fitting_labels(pd.concat([fit, fit.iloc[:1]]), pop, fitting_blocks=[1, 2, 3, 4])
    unknown = fit.iloc[:2].copy()
    unknown.index = pd.Index([10 ** 9, 10 ** 9 + 1], name="row")
    with pytest.raises(streams.StreamError, match="not training-population rows"):
        streams.fitting_labels(unknown, pop, fitting_blocks=[1, 2, 3, 4])
    with pytest.raises(streams.StreamError, match="no block column"):
        streams.fitting_labels(fit.drop(columns="block"), pop, fitting_blocks=[1, 2, 3, 4])
    with pytest.raises(streams.StreamError, match="not fitting rows"):
        streams.fitting_labels(fit, pop, fitting_blocks=[1, 2, 3])


def test_the_executed_files_are_authenticated(monkeypatch):
    got = D.code_reconciliation()
    ex = got["executed"]
    assert got["reconciled"] and ex["authenticated"] and ex["failures"] == []
    assert set(ex["files"]) == (set(D.CHANGED) | set(D.ADDED)) - {step3b.PIN_FILE}
    real = step3b.registration()
    tampered = json.loads(json.dumps(real))
    tampered["identities"]["executed"]["files"]["corrected_cascade/streams.py"] = "0" * 64
    monkeypatch.setattr(step3b, "registration", lambda *a, **k: tampered)
    bad = D.code_reconciliation()
    assert not bad["reconciled"] and bad["executed"]["failures"] == [
        "corrected_cascade/streams.py is not the registered executed file"]
    assert bad["decided_code_sha256"] == D.DECIDED["code_sha256"]          # the historical layers alone still pass
    monkeypatch.setattr(step3b, "registration", lambda *a, **k: real)
    monkeypatch.setattr(step3b, "pin_text", lambda d: "SHA256 = '" + d + "'\n")
    assert "not the canonical text" in D.code_reconciliation()["executed"]["failures"][0]


def test_the_reader_authenticates_and_serves_stage4_tables(sealed):
    root, _, _ = sealed
    s = streams.Streams(root, RUN)
    pop = GW.population()
    site = s.site("opaque", "fold0")
    fit, outer = site["fit"], site["outer"]
    assert set(np.unique(fit["block"])) == {1, 2, 3, 4} and set(np.unique(outer["block"])) == {0}
    assert not set(fit.index) & set(outer.index)
    assert set(outer.index) | set(s.refused("outer_0.opaque.score_b0")) == set(pop.X.index[pop.fold == 0])
    y = streams.fitting_labels(fit, pop, fitting_blocks=[1, 2, 3, 4])
    assert y.index.equals(fit.index)
    with pytest.raises(streams.StreamError, match="not fitting rows"):
        streams.fitting_labels(outer, pop, fitting_blocks=[1, 2, 3, 4])
    with pytest.raises(streams.StreamError, match="not usable"):
        s.site("glass", "fold0")
    hist = s.historical_view(fit)
    assert list(hist.columns) == list(streams.HISTORICAL)
    np.testing.assert_allclose(hist.router_score, streams.route_transform(fit.stage2_decision, fit.stage2_confidence,
                                                                         fit.router_base_rate), rtol=0, atol=0)
    # the historical GLASS formula reads the corrected table's columns unchanged (schema compatibility only)
    from glass_pipeline.glass_arbiter.arbiter import meta_arbiter
    pred, prob, _ = meta_arbiter(hist.stage1_proba.to_numpy(), hist.stage3_proba.to_numpy(),
                                 hist.router_score.to_numpy(), (hist.route == "pass1").to_numpy(),
                                 (hist.route == "pass2").to_numpy(), 0.3, 0.3, {"lr": 1.0, "ebm": 1.0, "glass": 1.0},
                                 glass_base_rate=hist.router_base_rate.to_numpy())
    assert len(pred) == len(hist) and np.isfinite(prob).all()
    # the existing Stage 4 contract (shared.stage4): StageStreams in the black-box slots, label-free checks
    st, chk = s.stage4_streams("opaque", "fold0")
    assert chk.failing == [] and s.record["sites"]["opaque.fold0"]["stage4"]["failing"] == []
    assert [(x.name, x.stage) for x in st] == [("mlp", "stage1"), ("rf_router", "stage2"), ("xgb", "stage3")]
    assert all(len(x.train_proba) == len(fit) and len(x.test_proba) == len(outer) and x.y_train is None for x in st)
    assert sorted(set(st[0].train_fold_id)) == [0, 1, 2, 3]
    assert set(st[1].train_decisions) <= {"pass1", "pass2", "abstain"}
    np.testing.assert_array_equal(st[1].train_defined, fit.stage2_decision.to_numpy() != "uncertain")
    from shared.stage4.upstream import stream_fingerprint, upstream_checks
    assert len({stream_fingerprint(x) for x in st}) == 3
    assert not all(fn() for *_, fn, _ in upstream_checks(st, "glass"))       # another arm's slots are refused
    assert set(s.full_replay("glass")) >= {"rows", "stage1_proba", "stage2_decision", "stage3_raw"}
    assert set(s.oof("pair_0_1.glass_crossfit")) == set(streams.OOF_COLUMNS["glass_crossfit"])


def test_a_tampered_archive_does_not_open(sealed, tmp_path):
    root, _, _ = sealed
    copy = tmp_path / "copy"
    shutil.copytree(root / RUN, copy / RUN, ignore=shutil.ignore_patterns("nodes"))
    p = copy / RUN / streams.ARCHIVE
    data = bytearray(p.read_bytes())
    data[len(data) // 2] ^= 0xFF
    p.write_bytes(bytes(data))
    with pytest.raises(streams.StreamError, match="SHA-256"):
        streams.Streams(copy, RUN)


def test_profiling_commands_are_closed_once_the_design_is_sealed(tmp_path, monkeypatch, capsys):
    from corrected_cascade import __main__ as M
    monkeypatch.setattr(D, "existing", lambda root: ["c3_20261210_214604"])
    for argv in (["--profile", "--workers", "2"], ["--feasibility"], ["--profile-glass"]):
        assert M.main([*argv, "--root", str(tmp_path)]) == 1
        assert "profiling is closed" in capsys.readouterr().out


def test_pid_and_scan_helpers(run):
    import os
    root, _, _ = run
    assert not step3b.pid_alive(None) and not step3b.pid_alive(os.getpid())
    assert not step3b.pid_alive(2 ** 22 + 7)
    with step3b.KeepAwake() as k:
        assert k.active in (True, False)
    from feature_research import research_records as records
    plan = records.read_run_record(RUN, "plan", root=root)
    s = step3b.scan(root, RUN, plan)
    assert s["total"] == 242 and s["counts"]["completed"] == 80
