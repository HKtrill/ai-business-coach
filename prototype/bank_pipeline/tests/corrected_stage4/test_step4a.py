"""
PR 47 Commit 4, Step 4A (``corrected_stage4.step4a``): the contracts Step 4A adds on top of the reused PR 45/46
procedures, on a small deterministic two-arm fixture with the sealed streams' column names, and fit-free checks of
the registration, its pins and the accepted Step 3B identity. No test fits anything on the real streams.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from corrected_stage4 import step4a as S4
from feature_research import research_records as records
from feature_research import stage_value as SV

LOGS = Path(__file__).resolve().parents[2] / "research_logs" / "pr47"
REPLICATES = 400                                    # fixture draws (the registered 12,000 are a run constant)


# ------------------------------------------------------------------------------------------------ fixture
def _arm_table(rng, ids, z, block, arm, base):
    n = len(ids)
    shift = 0.15 if arm == "opaque" else 0.0
    p1 = expit(-2.3 + 1.2 * z + rng.normal(0, 0.8, n) + shift)
    raw = expit(-2.0 + 1.5 * z + rng.normal(0, 0.7, n) - shift)
    proba = np.clip(raw ** 1.15 + 0.01 * rng.random(n), 1e-6, 1 - 1e-6)
    lat = z + rng.normal(0, 0.9, n)
    route = np.where(lat > 1.0, "pass2", np.where(lat < -0.4, "pass1", "uncertain"))
    conf = np.where(route == "uncertain", 0.0, np.clip(np.abs(lat) / 3, 0.05, 0.95))
    b = np.full(n, base)
    score = np.where(route == "pass1", b * (1 - conf), np.where(route == "pass2", b + (1 - b) * conf, b))
    return pd.DataFrame(dict(stage1_proba=p1, route=route, router_confidence=conf, router_score=score,
                             router_base_rate=b, stage3_raw=raw, stage3_proba=proba, block=block,
                             stage1_flag=p1 >= 0.2, stage3_flag=raw >= 0.3), index=pd.Index(ids, name="row"))


def synthetic(rows_per_block=700, seed=7, proposals=2, population_y=None):
    """Five blocks; fold k fits on blocks != k (fresh per-fold, per-arm stream noise: other producers) and is scored
    on block k. Both arms share rows and labels. ``population_y`` replaces the labels behind the guard only."""
    rng = np.random.default_rng(seed)
    N = 5 * rows_per_block
    ids = np.arange(1000, 1000 + N)
    block = np.repeat(np.arange(5), rows_per_block)
    z = rng.normal(0, 1, N)
    y = (rng.random(N) < expit(-2.4 + 1.6 * z)).astype(np.int8)
    tables, ys = {a: {} for a in S4.ARMS}, {}
    for k in S4.FOLDS:
        fit_rows = block != k
        for arm in S4.ARMS:
            sub = np.random.default_rng(seed * 100 + k * 10 + (arm == "opaque"))
            fit = _arm_table(sub, ids[fit_rows], z[fit_rows], block[fit_rows], arm, 0.115 + .001 * k)
            tables[arm][k] = dict(fit=fit, outer=_arm_table(sub, ids[~fit_rows], z[~fit_rows], block[~fit_rows],
                                                            arm, .116))
        ys[k] = y[fit_rows]
    pop_y = pd.Series(y if population_y is None else population_y, index=ids)
    truth = pd.Series(y, index=ids)
    labels = S4.Labels(lambda arm, k: truth.loc[tables[arm][k]["fit"].index].to_numpy(), pop_y)
    from blackbox_pipeline.models.meta_xgb.estimator import MetaXGBEstimator
    from feature_research import stage4_nested as n
    props = [p for p in n.draw_proposals(MetaXGBEstimator(random_state=42, n_jobs=1))[0]
             if p["n_estimators"] <= 150][:proposals]
    data = dict(tables=tables, labels=labels, y=ys, inner={k: S4.inner_folds(ys[k], k) for k in S4.FOLDS},
                checks=[], proposals=props, seal=dict(run_id="fixture", content_sha256="0" * 64, npz_sha256="0" * 64))
    tree = dict(glass=dict(classifier_selection=4, classifier_subfits=3, fusion=14, reliability=11),
                opaque=dict(classifier_selection=3 * len(props) + 1, classifier_subfits=3, fusion=14, reliability=11))
    reg = dict(ledger=dict(tree=tree, caps=dict(classifier_selection=118, classifier_subfits=9, fusion=30,
                                                reliability=60),
                           seconds=dict(step4a_total=3600.0, evaluation=1800.0), projection={}),
               parents=dict(files={}), populations=dict(folds={}, outer_rows=N), handoff=dict(step4b=dict(n="f")))
    return data, reg, dict(y=y, ids=ids, block=block)


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    """One complete fixture run (plan, locks, scores, evaluation, handoff)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(SV, "REPLICATES", REPLICATES)
        data, reg, truth = synthetic()
        root = tmp_path_factory.mktemp("step4a")
        status = S4.run(root, data=data, reg=reg, log=lambda m: None)
        yield dict(root=root, status=status, data=data, reg=reg, truth=truth)


def _rec(c, name):
    return records.read_run_record(c["status"]["run_id"], name, root=c["root"])


# ------------------------------------------------------------------------------------------------ registration
def test_the_registration_and_every_pinned_file_authenticate():
    reg = S4.registration()
    assert (reg["id"], reg["version"]) == (S4.ID, S4.VERSION)
    assert (Path(S4.__file__).parent / "pin.py").read_text(encoding="utf-8").replace("\r\n", "\n") == \
        S4.pin_text(S4.SHA256)
    code = S4.code_check(reg)
    assert code["authenticated"], code["failures"]
    assert S4.historical_pins(reg)["authenticated"]
    assert reg["parents"]["seal"]["content_sha256"] == S4.SEAL["content_sha256"]
    assert reg["parents"]["seal"]["npz_sha256"] == S4.SEAL["npz_sha256"]
    tree, caps = reg["ledger"]["tree"], reg["ledger"]["caps"]
    assert all(tree[a][c] <= caps[c] for a in S4.ARMS for c in caps)
    assert reg["ledger"]["seconds"]["step4a_total"] <= 2.5 * 3600 - 1800          # 0.5 h stays for Step 4B
    bad = copy.deepcopy(reg)
    bad["identities"]["files"]["corrected_stage4/step4a.py"] = "0" * 64
    assert not S4.code_check(bad)["authenticated"]


def test_step4a_leaves_the_accepted_step3b_code_identity_intact():
    from corrected_cascade import design
    assert design.code_reconciliation()["reconciled"]                 # nothing added under its hashed roots


def test_the_check_is_fit_free_and_passes():
    if not (LOGS / S4.SEAL["run_id"] / "step3b_streams.npz").is_file():
        pytest.skip("the sealed Step 3B archive is local (Git-ignored) and absent here")
    out = S4.check()
    assert out["passed"], out["failing"]


# ------------------------------------------------------------------------------------------------ units
def test_the_formula_margin_rebuilds_the_vote_exactly_and_u_reconstructs_it():
    from glass_pipeline.glass_arbiter.arbiter import meta_arbiter
    rng = np.random.default_rng(3)
    n = 4000
    lr, ebm, c = rng.random(n), rng.random(n), rng.random(n)
    route = rng.choice(["pass1", "pass2", "uncertain"], n)
    gl = np.where(route == "pass1", .11 * (1 - c), np.where(route == "pass2", .11 + .89 * c, .11))
    lr[:50] = 0.4 + 1e-17 * rng.random(50)                          # near-ties at the vote boundary
    trace = np.empty((n, 3, 2))
    d, *_ = meta_arbiter(lr, ebm, gl, route == "pass1", route == "pass2", 0.4, 0.5,
                         dict(lr=0.4, ebm=0.35, glass=0.25), allow_abstain=False, return_confidence=True,
                         glass_base_rate=np.full(n, .11), contribution_trace=trace)
    m, dd, u, ok = S4.formula_margin(dict(terms=trace[:, :, 0], decision=d))
    assert ok["vote_differs_from_margin"] == 0
    assert np.array_equal(dd, (m > 0).astype(np.int8))
    assert np.array_equal(dd, (u >= S4.CUT_U).astype(np.int8)) and u.min() >= 0 and u.max() <= 1


def test_the_ledger_charges_refuses_and_stops_as_registered(tmp_path):
    tree = dict(glass=dict(fusion=2), opaque=dict(fusion=2))
    led = S4.Ledger(tree, dict(fusion=1), 3600., 0., journal=tmp_path / "j.jsonl", session="s")
    assert led.call("glass", 0, "fusion", "a", lambda: 1, identity="x") == 1
    assert led.call("glass", 0, "fusion", "a again", lambda: 2, identity="x") == 1        # reuse: not charged
    with pytest.raises(S4.Stopped):                                                       # per-site cap 1
        led.call("glass", 0, "fusion", "b", lambda: 3)
    led2 = S4.Ledger(tree, dict(fusion=5), 3600., 0.)
    assert led2.call("glass", 0, "fusion", "f", lambda: 1 / 0) is None                    # failure: charged
    assert led2.events[-1]["status"] == "failed" and "ZeroDivisionError" in led2.reason()
    led2.call("glass", 0, "fusion", "g", lambda: 1)
    with pytest.raises(S4.Step4AError, match="beyond the registered tree"):
        led2.call("glass", 0, "fusion", "h", lambda: 1)
    led3 = S4.Ledger(tree, dict(fusion=5), 10., 10.5)                                     # earlier sessions spent
    with pytest.raises(S4.Stopped, match="time cap"):
        led3.call("glass", 0, "fusion", "i", lambda: 1)
    lines = [json.loads(x) for x in (tmp_path / "j.jsonl").read_text().splitlines()]
    assert [e["status"] for e in lines] == ["completed", "cache hit"] and all(e["session"] == "s" for e in lines)


def test_outer_labels_are_refused_before_release():
    data, _, truth = synthetic(rows_per_block=200)
    with pytest.raises(S4.LabelIsolation):
        data["labels"].outer(truth["ids"][:3])
    with pytest.raises(S4.Step4AError):
        data["labels"].release({"step4a_locks": "x"})                                    # scores digest missing
    data["labels"].release({"step4a_locks": "x", "step4a_scores": "y"})
    assert np.array_equal(data["labels"].outer(truth["ids"][:3]), truth["y"][:3])


# ------------------------------------------------------------------------------------------------ the fixture run
def test_a_run_locks_and_scores_before_any_outer_label_and_binds_the_release(completed):
    st = completed["status"]
    assert st["status"] == "complete"
    plan, locks, scores, ev, hand = (_rec(completed, n) for n in S4.RECORDS)
    assert locks["complete"] and locks["labels"]["released"] is None
    assert plan["run"]["finished_utc"] <= locks["run"]["finished_utc"] <= scores["run"]["finished_utc"] <= \
        ev["run"]["finished_utc"]
    assert scores["locks"] == locks["content_sha256"]
    assert ev["release"] == {"step4a_locks": locks["content_sha256"], "step4a_scores": scores["content_sha256"]}
    assert ev["bootstrap"]["rows"] == len(completed["truth"]["ids"]) and ev["complete"]
    assert hand["locks"] == locks["content_sha256"] and hand["evaluation"] == ev["content_sha256"]
    auth = S4.authenticate(st["run_id"], completed["root"], data=completed["data"])
    assert auth["passed"] and auth["replayed"], auth["failing"]


def test_every_site_is_fitted_on_its_own_fitting_rows_with_the_registered_tree(completed):
    locks = _rec(completed, "step4a_locks")
    tree = completed["reg"]["ledger"]["tree"]
    for arm in S4.ARMS:
        for k in S4.FOLDS:
            part = locks["sites"][arm][str(k)]
            assert part["status"] == "locked"
            assert part["rows"]["blocks"] == [b for b in range(5) if b != k]
            charged = locks["ledger"]["sites"][arm][str(k)]
            opened = arm == "glass" or part["branch"] == "activated"
            outer_regions = opened and part["reliability"]["regions"]["kappa"] != "inf"
            want = dict(tree[arm], reliability=(10 + outer_regions) if opened else 4)
            assert charged == want
    fusion_hits = [e for e in locks["events"] if e["status"] == "cache hit"]
    assert len(fusion_hits) == 2 * 5 * 3 and all(e["key"].startswith("F.inner") for e in fusion_hits)
    g = locks["sites"]["glass"]["0"]
    assert all(i == dict(u_held_at_boundary=0, vote_differs_from_margin=0) for i in g["reference"]["integrity"])
    assert g["target"]["T"] == g["controls"]["B"]["matching"]["target"]
    assert g["fusion"]["C"]["matching"]["target"] == g["target"]["T"]
    assert g["controls"]["P3P4"]["chosen"] in S4.CONTROL_CANDIDATES


def test_fold_locks_do_not_depend_on_that_fold_s_outer_labels(tmp_path):
    """Flipping block k's labels behind the guard changes no fold-k lock (they are other folds' fitting labels)."""
    base, reg, truth = synthetic(rows_per_block=300)
    flipped = truth["y"].copy()
    flipped[truth["block"] == 2] ^= 1
    other, _, _ = synthetic(rows_per_block=300, population_y=flipped)
    led = [S4.Ledger(reg["ledger"]["tree"], reg["ledger"]["caps"], 3600., 0.) for _ in range(2)]
    for arm in S4.ARMS:
        a, _, _ = S4.lock_site(arm, 2, base, led[0])
        b, _, _ = S4.lock_site(arm, 2, other, led[1])
        assert json.dumps(S4._jsonable(a), sort_keys=True) == json.dumps(S4._jsonable(b), sort_keys=True)


def test_review_is_locked_on_the_four_stage_calls_and_replays_exactly(completed):
    locks, scores = _rec(completed, "step4a_locks"), _rec(completed, "step4a_scores")
    for arm in S4.ARMS:
        for k in S4.FOLDS:
            pol = locks["sites"][arm][str(k)]["policies"]
            assert set(pol) == set(S4.POLICIES)
            assert all(p["available"] for p in pol.values())
            info = scores["sites"][arm][str(k)]
            assert all(info[f"policy.{n}.trace"]["exact"] for n in S4.POLICIES)
            assert info["C.trace"]["exact"] and info["F.trace"]["exact"]
            part = locks["sites"][arm][str(k)]
            assert part["native"]["cut"] == (S4.CUT_U if arm == "glass" else part["reference"]["cut"])


def test_the_dispositions_keep_the_four_stage_classifier_and_separate_the_sources(completed):
    ev = _rec(completed, "step4a_evaluation")
    assert ev["families"]["predictive"]["m"] == 8 and ev["families"]["reliability"]["m"] == 4
    for arm in S4.ARMS:
        a = ev["arms"][arm]
        assert a["research"]["four_stage"].startswith("retained")
        assert set(a["sources"]) == {"classifier", "recalibration", "ordering", "review"}
        assert a["operating"]["policy"] in ("review", "full_coverage")
        if a["operating"]["policy"] == "review":
            assert a["reliability"]["labels"]["review_value"] and a["reliability"]["safeguards"]["passed"]
        assert set(a["contrasts"]) >= {"A.ap", "A.loss", "B.ap", "B.loss", "C vs F (ap)", "C vs B (loss)"}
        r = a["reliability"]
        assert set(r["ladder"]) == {"control vs surrogate"} and r["ladder"]["control vs surrogate"]["role"].startswith(
            "diagnostic")
        assert "surrogate" in r["estimates"] and "raw" not in r["estimates"]
        assert r["estimates"]["surrogate"]["role"] == S4.SURROGATE
        steps = [s_["test"] for s_ in r["chains"][f"{arm}.reliability"]]
        assert steps == [f"{arm}.reliability", f"{arm}.reliability_matched", f"{arm}.reliability_operational"]
        assert set(r["labels"]) == {"review_value", "reliability_incremental_value",
                                    "ordering_value_at_matched_burden", "operational_reliability_value"}
        assert r["burden"]["equal"] and "control_matched" in r["policies"]


def test_the_opaque_challenger_opens_only_in_screened_folds(tmp_path, monkeypatch):
    """Forced H3 outcomes: E3 positive in folds 1 and 3 only. Those folds fit the regions on the RF route; the
    others take the control (no regions fit); the slot compares the conditional estimate with the control."""
    real = SV.band_screen

    def forced(data, stream, d, s, group):
        out, band = real(data, stream, d, s, group)
        if stream.startswith(("opaque.fold1.", "opaque.fold3.")):
            out["items"]["E3_router_support"]["screen"] = "positive"
        return out, band
    monkeypatch.setattr(SV, "band_screen", forced)
    monkeypatch.setattr(SV, "REPLICATES", REPLICATES)
    data, reg, _ = synthetic(rows_per_block=400)
    st = S4.run(tmp_path, data=data, reg=reg, log=lambda m: None)
    locks = records.read_run_record(st["run_id"], "step4a_locks", root=tmp_path)
    branches = {k: locks["sites"]["opaque"][str(k)]["branch"] for k in S4.FOLDS}
    assert branches == {0: "fallback", 1: "activated", 2: "fallback", 3: "activated", 4: "fallback"}
    for k in S4.FOLDS:
        rel = locks["sites"]["opaque"][str(k)]["reliability"]
        assert ("regions" in rel) == (branches[k] == "activated")
        fitted = 4 if branches[k] == "fallback" else 10 + (rel["regions"]["kappa"] != "inf")
        assert locks["ledger"]["sites"]["opaque"][str(k)]["reliability"] == fitted
    ev = records.read_run_record(st["run_id"], "step4a_evaluation", root=tmp_path)
    assert ev["arms"]["opaque"]["reliability"]["open_folds"] == [1, 3]
    assert ev["arms"]["opaque"]["reliability"]["contrasts"]["opaque.reliability"]["available"]


def test_no_activation_leaves_the_opaque_slot_inconclusive(completed):
    ev = _rec(completed, "step4a_evaluation")
    locks = _rec(completed, "step4a_locks")
    if any(locks["sites"]["opaque"][str(k)]["branch"] == "activated" for k in S4.FOLDS):
        pytest.skip("the fixture's screen opened a fold")
    c = ev["arms"]["opaque"]["reliability"]["contrasts"]["opaque.reliability"]
    assert not c["available"] and c["family"]["verdict"] == "inconclusive: unavailable"


def test_matched_burden_reviews_the_same_rows_per_fold_and_issued_class():
    rng = np.random.default_rng(5)
    n = 600
    d, fold = rng.integers(0, 2, n), np.repeat(np.arange(5), n // 5)
    q_primary, q_control = rng.random(n), rng.random(n)
    target = np.zeros(n, bool)
    for k in range(5):
        for c in (0, 1):
            at = np.flatnonzero((fold == k) & (d == c))
            target[at[np.argsort(-q_primary[at])[: (k + c) % 4]]] = True
    got = S4.matched_burden(q_control, d, fold, target)
    assert S4.burden_match(d, fold, target, got)["equal"]
    for k in range(5):
        for c in (0, 1):
            at = (fold == k) & (d == c)
            if got[at].any():
                assert q_control[got & at].min() >= q_control[at & ~got].max()
    assert np.array_equal(S4.matched_burden(q_primary, d, fold, target), target)     # same ordering: same rows


def test_a_stopped_bootstrap_is_kept_as_evidence_but_never_complete(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "REPLICATES", REPLICATES)
    data, reg, _ = synthetic(rows_per_block=300)
    reg["ledger"]["seconds"]["evaluation"] = 0.0
    st = S4.run(tmp_path, data=data, reg=reg, log=lambda m: None)
    assert st["status"] == "incomplete" and not st["readiness"]["ready"]
    ev = records.read_run_record(st["run_id"], "step4a_evaluation", root=tmp_path)
    hand = records.read_run_record(st["run_id"], "step4a_handoff", root=tmp_path)
    assert not ev["complete"] and ev["stops"] and not hand["readiness"]["ready"]
    assert S4.status_of(st["run_id"], tmp_path)["next"].startswith("incomplete")
    auth = S4.authenticate(st["run_id"], tmp_path, data=data)
    assert auth["authentic"] and not auth["passed"] and "evaluation complete (bootstrap not stopped)" in auth["failing"]
    assert S4.main(["--status", st["run_id"], "--root", str(tmp_path)]) == 0
    assert S4.main(["--authenticate", st["run_id"], "--root", str(tmp_path), "--no-replay"]) == 1


def test_a_missing_four_stage_classifier_blocks_readiness_but_an_optional_failure_does_not(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "REPLICATES", REPLICATES)
    real_formula, real_fusion = S4.fit_formula, S4.fit_fusion

    def no_formula(arm, k, *a):
        if k == 3:
            return dict(available=False, reason="injected inner fit failure"), None
        return real_formula(arm, k, *a)

    def no_fusion(arm, k, *a):
        entry, kept = real_fusion(arm, k, *a)
        if (arm, k) == ("opaque", 1):
            entry["C"], kept = dict(available=False, reason="injected outer refit failure"), {
                c: v for c, v in kept.items() if c != "C"}
        return entry, kept
    monkeypatch.setattr(S4, "fit_fusion", no_fusion)
    data, reg, _ = synthetic(rows_per_block=300)
    st = S4.run(tmp_path / "optional", data=data, reg=reg, log=lambda m: None)
    fails = st["readiness"]["optional_failures"]
    assert st["status"] == "complete" and [f for f in fails if ".fusion." in f] == ["opaque.fold1.fusion.C"]
    assert S4.authenticate(st["run_id"], tmp_path / "optional", data=data)["passed"]
    monkeypatch.setattr(S4, "fit_formula", no_formula)
    data, reg, _ = synthetic(rows_per_block=300)
    st = S4.run(tmp_path / "mandatory", data=data, reg=reg, log=lambda m: None)
    assert st["status"] == "incomplete"
    assert any("glass.fold3" in r for r in st["readiness"]["reasons"])
    locks = records.read_run_record(st["run_id"], "step4a_locks", root=tmp_path / "mandatory")
    assert locks["mandatory"] == dict(ok=False, unavailable=["glass.fold3"], rule=locks["mandatory"]["rule"])
    auth = S4.authenticate(st["run_id"], tmp_path / "mandatory", data=data)
    assert auth["authentic"] and not auth["passed"]
    assert "mandatory four-stage classifiers locked and scored in all ten sites" in auth["failing"]


# ------------------------------------------------------------------------------------------------ continuation
def test_a_stopped_locks_phase_is_charged_and_needs_a_new_run(tmp_path):
    data, reg, _ = synthetic(rows_per_block=300)
    reg["ledger"]["seconds"]["step4a_total"] = 0.5
    st = S4.run(tmp_path, data=data, reg=reg, log=lambda m: None)
    assert st["status"] == "stopped"
    assert S4.status_of(st["run_id"], tmp_path)["next"] == "stopped: a new run is required"
    spent = S4.expenditure(tmp_path)
    assert spent["seconds"] > 0 and spent["sessions"][0]["run_id"] == st["run_id"]
    with pytest.raises(S4.Step4AError, match="new run is required"):
        S4.run(tmp_path, resume=st["run_id"], data=data, reg=reg, log=lambda m: None)
    time.sleep(1.1)                                                                  # run ids are per second
    st2 = S4.run(tmp_path, data=data, reg=reg, log=lambda m: None)                  # charged: stops at once
    assert st2["status"] == "stopped"


def test_a_run_resumes_from_its_sealed_locks_without_refitting(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "REPLICATES", REPLICATES)
    data, reg, _ = synthetic(rows_per_block=300)

    class Crash(Exception):
        pass

    def crash(*a, **k):
        raise Crash()
    real = S4.score_phase
    monkeypatch.setattr(S4, "score_phase", crash)
    with pytest.raises(Crash):
        S4.run(tmp_path, data=data, reg=reg, log=lambda m: None)
    (run_id,) = S4.runs(tmp_path)
    journal = (tmp_path / run_id / S4.JOURNAL).read_text().splitlines()
    locks = records.read_run_record(run_id, "step4a_locks", root=tmp_path)
    monkeypatch.setattr(S4, "score_phase", real)
    st = S4.run(tmp_path, resume=run_id, data=data, reg=reg, log=lambda m: None)
    assert st["status"] == "complete" and st["resumed"]
    after = (tmp_path / run_id / S4.JOURNAL).read_text().splitlines()
    assert after[:len(journal)] == journal
    assert all(json.loads(x)["status"] == "marker" for x in after[len(journal):])       # no fit in the resume
    assert records.read_run_record(run_id, "step4a_locks", root=tmp_path)["content_sha256"] == \
        locks["content_sha256"]
    assert S4.authenticate(run_id, tmp_path, data=data)["passed"]


def test_an_interrupted_locks_phase_restarts_in_the_same_run_and_is_charged(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "REPLICATES", REPLICATES)
    data, reg, _ = synthetic(rows_per_block=300)
    real = S4.lock_site

    class PowerLoss(BaseException):
        pass

    def interrupted(arm, k, d, ledger):
        if (arm, k) == ("opaque", 2):
            raise PowerLoss()
        return real(arm, k, d, ledger)
    monkeypatch.setattr(S4, "lock_site", interrupted)
    with pytest.raises(PowerLoss):
        S4.run(tmp_path, data=data, reg=reg, log=lambda m: None)
    (run_id,) = S4.runs(tmp_path)
    assert S4.status_of(run_id, tmp_path)["next"].startswith("resume (the interrupted locks phase restarts")
    with open(tmp_path / run_id / S4.JOURNAL, "a", encoding="utf-8") as fh:
        fh.write('{"arm": "opaque", "torn')                                             # a write cut by the loss
    first = S4.expenditure(tmp_path)
    assert len(first["sessions"]) == 1 and first["seconds"] > 0
    assert first["lower_bound"] and first["sessions"][0]["accounting"].startswith("lower bound")
    monkeypatch.setattr(S4, "lock_site", real)
    st = S4.run(tmp_path, resume=run_id, data=data, reg=reg, log=lambda m: None)
    assert st["status"] == "complete"
    events = S4._journal(tmp_path / run_id / S4.JOURNAL)
    assert len({e["session"] for e in events if "torn" not in e}) == 2
    spent = S4.expenditure(tmp_path)
    assert len(spent["sessions"]) == 2 and spent["torn_journal_lines"] == 1
    assert [x["accounting"] == "complete" for x in spent["sessions"]].count(True) == 1    # the resumed session
    assert S4.authenticate(run_id, tmp_path, data=data)["passed"]


def test_authentication_rejects_altered_archives_and_lineage(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "REPLICATES", REPLICATES)
    data, reg, _ = synthetic(rows_per_block=300)
    st = S4.run(tmp_path, data=data, reg=reg, log=lambda m: None)
    folder = tmp_path / st["run_id"]
    with np.load(folder / S4.OUTER_ARCHIVE) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["glass.R.decision"] = arrays["glass.R.decision"].copy()
    arrays["glass.R.decision"][0] ^= 1
    (folder / S4.OUTER_ARCHIVE).unlink()
    np.savez_compressed(folder / S4.OUTER_ARCHIVE, **arrays)
    out = S4.authenticate(st["run_id"], tmp_path, data=data)
    assert not out["passed"] and "outer archive per-array digests" in out["failing"]
    with open(folder / S4.MODELS, "ab") as fh:
        fh.write(b"x")
    out = S4.authenticate(st["run_id"], tmp_path, data=data, replay=False)
    assert "models archive SHA-256" in out["failing"]


def test_inputs_with_invalid_lineage_are_refused():
    """``assemble`` on a stand-in seal: overlapping rows, a foreign population and wrong counts are refused."""
    data, reg, truth = synthetic(rows_per_block=200)

    class Seal:
        def __init__(self, tables, pop_identity="pop"):
            self.tables = tables
            self.record = dict(disposition="complete", acceptance=dict(a=True), plan=dict(population="pop"))
            self.pop_identity = pop_identity

        def usable(self, site):
            return True

        def site(self, arm, site):
            t = self.tables[arm][int(site[-1])]
            return dict(fit=t["fit"].rename(columns=dict(route="stage2_decision", router_confidence=
                                                         "stage2_confidence", stage3_proba="stage3_calibrated")),
                        outer=t["outer"].rename(columns=dict(route="stage2_decision", router_confidence=
                                                             "stage2_confidence", stage3_proba="stage3_calibrated")))

        def historical_view(self, table):
            from corrected_cascade.streams import HISTORICAL
            return pd.DataFrame({new: table[old] for new, old in HISTORICAL.items()}, index=table.index)

        def stage4_streams(self, arm, site):
            from corrected_cascade.streams import Checks
            return [], Checks()

        def fitting_labels(self, arm, site, pop):
            return pd.Series(truth["y"], index=truth["ids"]).loc[self.site(arm, site)["fit"].index]

    class Pop:
        identity = "pop"
        y = truth["y"]
        X = pd.DataFrame(index=truth["ids"])
    folds = {str(k): dict(fit_rows=len(data["tables"]["glass"][k]["fit"]), outer=len(data["tables"]["glass"][k]
                                                                                       ["outer"]),
                          fit_positives=int(data["y"][k].sum())) for k in S4.FOLDS}
    good = dict(populations=dict(folds=folds, outer_rows=len(truth["ids"])))
    assert not [c for c in S4.assemble(Seal(data["tables"]), Pop, good)["checks"] if not c["passed"]]
    bad_counts = copy.deepcopy(good)
    bad_counts["populations"]["folds"]["3"]["fit_rows"] += 1
    with pytest.raises(S4.Step4AError, match="registered row counts"):
        S4.assemble(Seal(data["tables"]), Pop, bad_counts)
    overlap = copy.deepcopy(data["tables"])
    for arm in S4.ARMS:
        o = overlap[arm][1]["outer"]
        overlap[arm][1]["outer"] = pd.concat([o.iloc[1:], overlap[arm][1]["fit"].iloc[:1]])
    with pytest.raises(S4.Step4AError, match="disjoint"):
        S4.assemble(Seal(overlap), Pop, good)

    class Foreign(Pop):
        identity = "another population"
    with pytest.raises(S4.Step4AError, match="population identity"):
        S4.assemble(Seal(data["tables"]), Foreign, good)


@pytest.mark.realdata
def test_the_real_seal_preflight_reads_no_outer_label_and_fits_nothing():
    if not (LOGS / S4.SEAL["run_id"] / "step3b_streams.npz").is_file():
        pytest.skip("the sealed Step 3B archive is local (Git-ignored) and absent here")
    out = S4.preflight()
    assert out["passed"], out["failing"]
    assert out["estimator_fits"] == 0
