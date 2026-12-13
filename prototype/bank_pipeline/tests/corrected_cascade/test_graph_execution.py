"""
PR 47 Step 3A on fixtures: one bundle (pair_0_1, both arms, both scoring
directions) through the executor. The serial reference runs inline; the same
nodes in spawned workers, after an interruption, under injected failures,
scripted M3/M4 router outcomes, flipped evaluation labels, corrupted or stale
state, and requests with non-canonical contact days. Executability, isolation
and recovery only: no fixture number is a result.
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from corrected_cascade import execution as EX
from corrected_cascade import graph as G
from corrected_cascade import profiling as P
from corrected_cascade.store import NodeStore, StateError
from tests.support import graph_world as GW

BUNDLE = "pair_0_1"
FIXTURE_SHAPE = G.Shape(cv_folds=3, rf_eligibility_folds=2)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in (GW.SCRIPT_ENV, GW.FAIL_ENV, GW.SLOW_ENV, GW.PREDICTOR_ENV):
        monkeypatch.delenv(name, raising=False)
    yield
    GW.restore()


def _names(graph, prefix=BUNDLE):
    return [n for n in graph.order() if n.startswith(prefix + ".")]


def _run(root, run_id, *, workers=0, source=GW.SOURCE, names=None, stop_after=None, plan=True):
    g = G.build("excluded_block")
    if plan:
        EX.plan_run(g, root=root, run_id=run_id, source=source, settings=GW.PROVIDER,
                    limits=EX.Limits(workers=workers))
    try:
        return EX.run_graph(g, root=root, run_id=run_id, names=names or _names(g), stop_after=stop_after)
    finally:
        GW.restore()


def _streams(root, run_id):
    out = {}
    for p in (root / run_id).glob("node_*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        out[d["node"]] = ({k: v["sha256"] for k, v in d["streams"].items()}, d["contract_sha256"])
    return out


@pytest.fixture(scope="module")
def serial(tmp_path_factory):
    root = tmp_path_factory.mktemp("serial")
    summary = _run(root, "c3_20261210_100000")
    GW.restore()
    return root, "c3_20261210_100000", summary


def test_the_bundle_completes_and_every_node_reconciles_with_the_ledger(serial):
    root, run_id, summary = serial
    assert summary["complete"] and len(summary["completed"]) == 16 and not summary["failed"]
    session = json.loads((root / run_id / "session_1.json").read_text(encoding="utf-8"))
    assert sorted(session["receipts"]) == sorted(summary["completed"])
    for p in (root / run_id).glob("node_*.json"):
        rec = json.loads(p.read_text(encoding="utf-8"))["record"]
        assert G.reconcile(rec["kind"], rec["meter"], FIXTURE_SHAPE, scripted_search=True) == {}, rec["kind"]
        assert rec["worker"]["name"] == "inline"


def test_requests_score_eligible_rows_once_and_refuse_the_rest(serial):
    root, run_id, _ = serial
    store = NodeStore(root, run_id)
    plan = store.plan()
    pop = GW.population()
    for block in (0, 1):
        for arm in G.ARMS:
            name = f"{BUNDLE}.{arm}.score_b{block}"
            a = store.load_arrays(name, plan["contracts"][name])
            ids = pop.X.index[pop.fold == block]
            assert set(a["rows"]).isdisjoint(a["refused_rows"])
            assert sorted([*a["rows"], *a["refused_rows"]]) == sorted(ids)
            assert all(len(v) == len(a["rows"]) for k, v in a.items() if k != "refused_rows")
            assert not np.isin(a["rows"], pop.X.index[G.contexts_for(BUNDLE).mask(pop.fold)]).any()


def test_parallel_workers_reproduce_the_serial_reference(serial, tmp_path, monkeypatch):
    root, run_id, _ = serial
    starts, real = [], EX.admit

    def recording(lane, running, others, **kwargs):
        verdict = real(lane, running, others, **kwargs)
        if verdict == "start":
            starts.append((lane, tuple(running)))
        return verdict
    monkeypatch.setattr(EX, "admit", recording)
    summary = _run(tmp_path, "c3_20261210_100001", workers=2)
    # solver-only concurrency: no GLASS fit started beside other work and nothing started beside a GLASS fit
    assert sum(lane == "solver" for lane, _ in starts) == 2
    assert all(set(r) <= {"solver"} for lane, r in starts if lane == "solver")
    assert all("solver" not in r for lane, r in starts if lane != "solver")
    assert summary["complete"]
    assert _streams(tmp_path, "c3_20261210_100001") == _streams(root, run_id)
    rec = json.loads(next((tmp_path / "c3_20261210_100001").glob("node_*__pool.json")).read_text(encoding="utf-8"))
    assert rec["record"]["worker"]["name"].startswith("w") and rec["record"]["worker"]["pythonhashseed"] == "0"


def test_a_resumed_run_reuses_verified_nodes_and_reexecutes_an_interrupted_one(serial, tmp_path):
    root, run_id, _ = serial
    rid = "c3_20261210_100002"
    first = _run(tmp_path, rid, stop_after=4)
    assert not first["complete"] and len(first["completed"]) == 4
    store = NodeStore(tmp_path, rid)
    plan = store.reopen()
    pending = next(n for n in _names(G.build("excluded_block")) if n not in first["completed"]
                   and all(p in first["completed"] for p in G.build("excluded_block").parents(n)))
    contract = json.loads(json.dumps(EX.plan_contracts(G.build("excluded_block"), GW.population(),
                                                       GW.fixture_settings())[pending]))
    GW.restore()
    store.begin(pending, contract, plan["contracts"][pending], worker="crashed")   # started, never finished
    resumed = _run(tmp_path, rid, plan=False)
    assert resumed["complete"] and sorted(resumed["cache_hits"]) == sorted(first["completed"])
    assert pending in resumed["retried"]
    assert (store.node_dir(pending) / "attempt_2.json").is_file()
    assert not (store.node_dir(pending) / "attempt_1.failed.json").exists()
    assert _streams(tmp_path, rid) == _streams(root, run_id)
    again = _run(tmp_path, rid, plan=False)
    assert again["complete"] and len(again["cache_hits"]) == 16 and not again["completed"]


def test_a_session_that_stops_abnormally_stops_its_workers_and_the_node_resumes(tmp_path, monkeypatch):
    rid = "c3_20261210_100008"
    assert _run(tmp_path, rid, names=[f"{BUNDLE}.pool"])["complete"]
    attempt = NodeStore(tmp_path, rid).node_dir(f"{BUNDLE}.lr") / "attempt_1.json"
    real_sleep = EX.time.sleep

    def interrupt(seconds):                       # the operator stops the session while the LR node runs
        real_sleep(seconds)
        if attempt.is_file():
            raise KeyboardInterrupt
    monkeypatch.setattr(EX.time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        EX.run_graph(G.build("excluded_block"), root=tmp_path, run_id=rid, names=[f"{BUNDLE}.lr"],
                     limits=EX.Limits(workers=1))
    monkeypatch.setattr(EX.time, "sleep", real_sleep)
    failed = json.loads((attempt.parent / "attempt_1.failed.json").read_text(encoding="utf-8"))
    assert failed["cause"] == "interrupted" and not NodeStore(tmp_path, rid).receipt_path(f"{BUNDLE}.lr").exists()
    resumed = _run(tmp_path, rid, names=[f"{BUNDLE}.lr"], plan=False)
    assert resumed["complete"] and resumed["retried"] == [f"{BUNDLE}.lr"]
    assert (attempt.parent / "attempt_2.json").is_file()


def test_a_failure_blocks_its_descendants_only_and_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setenv(GW.FAIL_ENV, "mlp")
    rid = "c3_20261210_100003"
    s = _run(tmp_path, rid)
    assert s["failed"] == {f"{BUNDLE}.mlp": "exception"}
    assert sorted(s["blocked"]) == sorted([f"{BUNDLE}.xgb_lock", f"{BUNDLE}.xgb_producer",
                                           f"{BUNDLE}.opaque.score_b0", f"{BUNDLE}.opaque.score_b1"])
    assert {f"{BUNDLE}.glass.score_b0", f"{BUNDLE}.glass.score_b1", f"{BUNDLE}.rf_router"} <= set(s["completed"])
    again = _run(tmp_path, rid, plan=False)
    assert again["failed"] == s["failed"] and not again["completed"]
    assert not (NodeStore(tmp_path, rid).node_dir(f"{BUNDLE}.mlp") / "attempt_2.json").exists()


def test_an_unproven_glass_fit_is_documented_by_the_m3_repeat(tmp_path, monkeypatch):
    monkeypatch.setenv(GW.SCRIPT_ENV, json.dumps({"pass2": "time_limited"}))
    rid = "c3_20261210_100004"
    s = _run(tmp_path, rid, names=[f"{BUNDLE}.glass_router"])
    assert s["complete"]
    rec = json.loads((tmp_path / rid / f"node_{BUNDLE}__glass_router.json").read_text(encoding="utf-8"))["record"]
    assert rec["status"]["status"] == "valid_unproven_documented" and rec["meter"]["calls"]["glass_fits"] == 2
    m3 = rec["evidence"]["m3_reproduction"] if "m3_reproduction" in rec["evidence"] else None
    assert m3 is None or m3.get("error") is None


def test_an_unproven_fit_without_its_solver_gap_stays_undocumented_and_is_not_scored(tmp_path, monkeypatch):
    monkeypatch.setenv(GW.SCRIPT_ENV, json.dumps({"7": "unproven"}))
    rid = "c3_20261210_100007"
    s = _run(tmp_path, rid, names=[f"{BUNDLE}.glass_router"])
    assert s["failed"] == {f"{BUNDLE}.glass_router": "not_accepted"}
    failed = json.loads((NodeStore(tmp_path, rid).node_dir(f"{BUNDLE}.glass_router") / "attempt_1.failed.json")
                        .read_text(encoding="utf-8"))
    assert "valid_unproven_undocumented" in failed["error"]


def test_an_unaccepted_router_fit_is_never_scored(tmp_path, monkeypatch):
    monkeypatch.setenv(GW.SCRIPT_ENV, json.dumps({"1": "infeasible"}))
    rid = "c3_20261210_100005"
    s = _run(tmp_path, rid, names=[f"{BUNDLE}.glass.score_b0"])
    assert s["failed"][f"{BUNDLE}.glass_router"] == "not_accepted"            # and the cross-fit's folds
    assert set(s["failed"]) <= {f"{BUNDLE}.glass_router", f"{BUNDLE}.glass_crossfit"}
    assert f"{BUNDLE}.glass.score_b0" in s["blocked"] and f"{BUNDLE}.glass.score_b0" not in s["completed"]
    failed = json.loads((NodeStore(tmp_path, rid).node_dir(f"{BUNDLE}.glass_router") / "attempt_1.failed.json")
                        .read_text(encoding="utf-8"))
    assert failed["record"]["evidence"][0]["stop"]["fit_status"] == "proven_infeasible"


def test_flipping_the_labels_of_the_excluded_blocks_changes_nothing_the_bundle_fits_or_scores(serial, tmp_path):
    root, run_id, _ = serial
    rid = "c3_20261210_100006"
    s = _run(tmp_path, rid, source=GW.PERTURBED)
    assert s["complete"]
    ref = NodeStore(root, run_id).plan()
    got = NodeStore(tmp_path, rid).plan()
    assert got["population"]["labels_sha256"] != ref["population"]["labels_sha256"]
    assert {n: got["contracts"][n] for n in _names(G.build("excluded_block"))} == \
        {n: ref["contracts"][n] for n in _names(G.build("excluded_block"))}
    assert _streams(tmp_path, rid) == _streams(root, run_id)      # inputs, states, locks, cuts and scores


def test_corrupted_or_stale_state_stops_the_run(serial, tmp_path):
    root, run_id, _ = serial
    shutil.copytree(root / run_id, tmp_path / run_id)
    out = NodeStore(tmp_path, run_id).node_dir(f"{BUNDLE}.lr") / "outputs" / "streams.npz"
    good = out.read_bytes()
    out.write_bytes(good[:-8] + b"tampered")
    with pytest.raises(StateError, match="corrupted"):
        _run(tmp_path, run_id, plan=False)
    out.write_bytes(good)
    c = NodeStore(tmp_path, run_id).node_dir(f"{BUNDLE}.mlp") / "contract.json"
    body = json.loads(c.read_text(encoding="utf-8"))
    body["digest"] = "0" * 64
    c.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(StateError):
        _run(tmp_path, run_id, plan=False)


def test_a_changed_predictor_refuses_every_cache_hit_of_the_run(tmp_path, monkeypatch):
    rid = "c3_20261210_100009"
    first = _run(tmp_path, rid, names=[f"{BUNDLE}.pool", f"{BUNDLE}.lr"])
    assert first["complete"] and len(first["completed"]) == 2
    monkeypatch.setenv(GW.PREDICTOR_ENV, json.dumps({"block": 2, "column": "age", "delta": 1}))   # a fitting row
    with pytest.raises(StateError, match="inputs_sha256"):
        _run(tmp_path, rid, plan=False)
    monkeypatch.delenv(GW.PREDICTOR_ENV)
    again = _run(tmp_path, rid, names=[f"{BUNDLE}.pool", f"{BUNDLE}.lr"], plan=False)
    assert again["complete"] and sorted(again["cache_hits"]) == sorted(first["completed"])


def test_requests_refuse_rows_off_their_canonical_contact_day(serial):
    from shared.features.asof import AsOfError
    root, run_id, _ = serial
    store = NodeStore(root, run_id)
    plan = store.plan()
    pop = GW.population()
    shifted = pop.X.copy()
    m = pop.fold == 0
    shifted.loc[m, "contact_day"] = shifted.loc[m, "contact_day"] + 1
    bad = EX.Population(shifted, pop.y, pop.fold, pop.timeline, pop.identity)
    g = G.build("excluded_block")
    job = EX.Job(f"{BUNDLE}.glass.score_b0", g.requests[f"{BUNDLE}.glass.score_b0"], bad, GW.fixture_settings(),
                 store, plan["contracts"])
    with pytest.raises(AsOfError):
        EX.run_request(job)


def test_the_profiling_procedure_records_permitted_timing_fields_only(tmp_path):
    pop = GW.population()
    events = []
    steps = P.serial_bundle(pop, GW.fixture_settings(), BUNDLE, emit=events.append)
    GW.restore()
    assert [s["kind"] for s in steps][:3] == ["pool", "stage3_block", "lr"] and len(steps) == 12
    for s in steps:
        assert set(s) <= set(P.PERMITTED), s
        assert set(s.get("meter", {}).get("details", {})) <= set(P.METER_DETAILS)
    assert {s["kind"]: s.get("status") for s in steps}["glass_router"] == "valid_optimal"
    assert [e["kind"] for e in events if e["event"] == "start"] == list(P.P2_ORDER)
    for e in events:                                   # what a worker sends: permitted fields only
        if e["event"] not in ("entry", "progress"):
            continue
        body = e["entry"] if e["event"] == "entry" else {"meter": e["meter"]}
        assert set(body) <= set(P.PERMITTED) and set((body.get("meter") or {}).get("details", {})) <= set(P.METER_DETAILS)
