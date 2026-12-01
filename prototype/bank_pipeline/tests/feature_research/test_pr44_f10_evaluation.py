from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from feature_research import f10_evaluation as ev, f10_registration as f10, stage4_nested as nested
from feature_research.stage1_screens import _summary
from shared.stage3.data import FoldPlan

REPLICATES = 200


def _protocol():
    p = f10.protocol()
    return {**p, "uncertainty": {**p["uncertainty"], "replicates": REPLICATES}}


@pytest.fixture(scope="module")
def committed():
    """Authenticated committed Stage 3 streams and the accepted registration's Stage 3 settings."""
    with np.load(f10.ROOT / f10.SOURCES["stage3"][0] / "stage3_outer_oof.npz", allow_pickle=False) as z:
        y = pd.Series(z["y"], index=z["row_id"], name="y")
    stage3 = f10._record("stage3")
    return f10._stage3_archive(stage3, y), stage3


def test_stage3_contrasts_reproduce_the_accepted_xgboost_endpoint_exactly(committed):
    a, stage3 = committed
    p = _protocol()
    comparisons = {c: (v["reference"], v["candidate"]) for c, v in p["comparisons"].items() if isinstance(v, dict)}
    accepted = {k: stage3["endpoints"]["XGB"][k] for k in ("benefit", "fold_benefit_sd")}
    ctx = {"protocol": p, "frozen_cut": 0.5, "stage3_endpoint": accepted}
    out = ev._stage3(a, ctx, comparisons, a["XGB_deferred"].astype(bool))
    assert out["identity"]["exact"] and accepted["benefit"] == -0.0001895608743517352
    c = out["comparisons"]
    assert {r["rows"] for r in c.values()} == {10839} and {r["positive"] for r in c.values()} == {686}
    # means are additive along the attribution chain; flip counts are not
    assert c["C3_total"]["benefit"] == pytest.approx(c["C1_producer_drift"]["benefit"] + accepted["benefit"], abs=1e-15)
    for r in c.values():
        i = r["intervals"]["calibrated_log_loss_benefit"]
        assert i["point"] == pytest.approx(r["benefit"], abs=1e-15) and i["lower"] <= i["point"] <= i["upper"]
        assert (i["replicates"], i["seed"], i["level"], i["strata"]) == (REPLICATES, 4402, .95, 10)
    with pytest.raises(ValueError, match="does not reproduce the accepted"):
        ev._stage3(a, {**ctx, "stage3_endpoint": {**accepted, "benefit": accepted["benefit"] + 1e-15}},
                   comparisons, a["XGB_deferred"].astype(bool))


# ----------------------------------------------------------------------
# a synthetic PR 43 world: run_nested produces the locks, stored scores and registered outcomes
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def world():
    rng, n = np.random.default_rng(3), 1000
    y = (rng.random(n) < .2).astype(int)
    route = rng.choice(["pass1", "pass2", "uncertain"], n, p=[.4, .3, .3])
    noisy = lambda s: np.clip(.15 + .5 * y + rng.normal(0, s, n), 0, 1)  # noqa: E731
    score = np.where(route == "pass1", rng.uniform(0, .2, n), np.where(route == "pass2", rng.uniform(.2, 1, n), .2))
    row_id = np.arange(500, 500 + n)
    table = pd.DataFrame({"y": y, "stage1_proba": noisy(.25), "stage3_proba": noisy(.2), "router_score": score,
                          "route": route, "router_base_rate": np.full(n, .2)}, index=row_id)
    outer = FoldPlan.build(y, 5, 42).fold_id
    _, inner = nested.nested_folds({"blackbox": table.assign(stage3_fold=outer)})
    policy = ev.stage4_policy.load_policy()
    proposals = nested.draw_proposals(nested.MetaXGBEstimator(random_state=42, n_jobs=1), unique=2, attempts=4)[0]
    _, formula, _, _ = nested.run_nested(nested.Formula(), table, outer, inner, policy)
    _, meta, _, stored = nested.run_nested(nested.MetaXGB(proposals), table, outer, inner, policy)
    rules = {name: f10.records._canonical(e["rules"]["registered"]) for name, e in (("glass_formula", formula),
                                                                                    ("meta_xgb", meta))}
    assert all(all(r["folds"]["feasible"]) for r in rules.values())
    controls = f10.records._canonical({
        "glass_formula": {"configuration": formula["configuration"], "deferral_cut": rules["glass_formula"]["folds"]["cut"]},
        "meta_xgb": {"candidates": proposals, "chosen": [c["candidate"] for c in meta["configuration"]],
                     "class_threshold": rules["meta_xgb"]["folds"]["threshold"],
                     "deferral_cut": rules["meta_xgb"]["folds"]["cut"]}})
    frozen = table.stage3_proba.to_numpy()
    ref = np.clip(frozen + rng.normal(0, .02, n), 0, 1)
    new = np.clip(ref + rng.normal(0, .03, n), 0, 1)
    new[np.flatnonzero(y == 1)[:3]], new[np.flatnonzero(y == 0)[:2]] = 0.0, 1.0   # wrong-label saturation
    a = {"row_id": row_id, "y": y, "fold": outer, "XGB_deferred": route == "uncertain",
         "XGB_historical_calibrated": frozen, "XGB_historical_raw": frozen}
    for side, p, cut in (("ref", ref, .5), ("new", new, .45)):
        a.update({f"XGB_calibrated_{side}": p, f"XGB_raw_{side}": p, f"XGB_cut_{side}": np.full(n, cut),
                  f"XGB_flag_{side}": p >= cut, f"XGB_margin_{side}": p - cut})
    m = a["XGB_deferred"]
    frame = pd.DataFrame({"y": y[m], "fold": outer[m], "raw_ref": ref[m], "raw_new": new[m],
                          "calibrated_ref": ref[m], "calibrated_new": new[m]})
    folds = [-_summary(part)["calibrated"]["delta"]["log_loss"] for _, part in frame.groupby("fold")]
    common = f10._population(m, y)
    ctx = {"stage3": a, "rules": rules, "controls": controls, "policy": policy, "protocol": _protocol(),
           "stage3_endpoint": {"benefit": -_summary(frame)["calibrated"]["delta"]["log_loss"],
                               "fold_benefit_sd": float(np.std(folds, ddof=1))},
           "populations": {"common_frozen_deferral": {"blackbox": common},
                           "actual_router_deferral": {"blackbox": {**common, "equals_frozen": True}}},
           "frozen_cut": 0.5, "transfer_cost": f10.accounting(5)["transfer"], "transfer_control": f10.transfer_control()}
    reg = {"accounting": f10.accounting(5), "inventory": {"stage4_controls": controls}}
    return SimpleNamespace(table=table, outer=outer, inner=inner, proposals=proposals, ctx=ctx, reg=reg,
                           stored=stored["outer.ranking"])


@pytest.fixture
def windows(world, tmp_path, monkeypatch):
    """Patch only the Windows-only parents; everything else runs the real code."""
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    monkeypatch.setattr(ev, "registration_record", lambda **_: world.reg)
    monkeypatch.setattr(ev, "context", lambda reg, y: world.ctx)
    monkeypatch.setattr(ev, "draw_training_side", lambda **_: SimpleNamespace(y_train=world.table.y))
    monkeypatch.setattr(nested, "draw_proposals", lambda *_, **__: (deepcopy(world.proposals), 2))
    tables = ({"blackbox": world.table}, None, None, None, {"content_sha256": f10.SOURCES["nested"][2]},
              {"blackbox.meta_xgb.outer.ranking": world.stored}, world.outer, world.inner)
    monkeypatch.setattr(ev.voters, "verified_tables", lambda: tables)
    return tmp_path


def test_evaluation_reproduces_pr43_and_replays_without_fitting(world, windows, monkeypatch):
    path = ev.evaluate()
    with pytest.raises(RuntimeError, match="already evaluated"):
        ev.evaluate()
    calls = []
    original = f10.meta_control
    monkeypatch.setattr(f10, "meta_control", lambda *a, **k: calls.append(1) or original(*a, **k))
    rec = ev.read(path.parent.name)
    assert not calls  # verification never re-creates the models
    assert rec["execution"]["meta_xgb"] == {"available": True, "reason": None, "max_abs_difference": 0.0, "fits": 5}
    assert rec["execution"]["meta_models_reused_for"] == list(f10.ROLES)
    assert set(rec["execution"]["router_transitions"].values()) == {0}
    s4 = rec["accounting"]["stage4_reproduction"]
    assert (s4["registration"], s4["this_execution"], s4["cumulative"], s4["verification"]) == (5, 5, 10, 0)
    assert rec["accounting"]["transfer"]["used"] == 0 and rec["accounting"]["formula_fits"] == 0
    for name in ev.ARBITERS:
        assert rec["whole_system"][name]["frozen"]["equals_pr43"]
        c = rec["contrasts"][name]
        assert c["C3_total"]["benefit"] == pytest.approx(c["C1_producer_drift"]["benefit"]
                                                         + c["C2_shortlisted_procedure"]["benefit"], abs=1e-12)
        for r in c.values():
            i = r["intervals"]["loss_benefit"]
            assert i["point"] == pytest.approx(r["benefit"], abs=1e-12) and len(r["fold_effects"]["loss_benefit"]["folds"]) == 5
            assert r["verdict"] in ("improved", "comparable", "rejected", "inconclusive")
            t = r["transitions"]["retention"]
            assert all(v["net"] == v["newly_retained"] - v["newly_deferred"] for v in t.values())
    sat = rec["saturation"]["counts"]["candidate"]["all_rows"]["calibrated"]
    assert (sat["wrong_label_zero"], sat["wrong_label_one"]) == (3, 2)
    assert rec["voters"]["counts"]["frozen"]["unique"] and rec["populations"]["actual_router_deferral"]["equals_frozen"]
    t = rec["transfer"]
    assert t["fits"] == t["authorized_fits"] == 0 and (t["approval_request"] is None) is (not t["candidate_specific"])
    assert set(t["deltas"]) == {f"{c}/{a}" for c in ("C2_shortlisted_procedure", "C3_total") for a in ev.ARBITERS}

    # an archive or evidence change is detected by the fit-free replay
    run = path.parent.name
    with np.load(path.parent / ev.ARCHIVE) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["formula_confidence_candidate"][0] += 1e-9
    (path.parent / ev.ARCHIVE).unlink()
    np.savez_compressed(path.parent / ev.ARCHIVE, **arrays)
    with pytest.raises(ValueError, match="archive differs"):
        ev.read(run)
    arrays["formula_confidence_candidate"][0] -= 1e-9
    (path.parent / ev.ARCHIVE).unlink()
    np.savez_compressed(path.parent / ev.ARCHIVE, **arrays)
    ev.read(run)
    changed = {**world.ctx, "protocol": {**world.ctx["protocol"], "uncertainty": {**world.ctx["protocol"]["uncertainty"],
                                                                                 "seed": 4403}}}
    monkeypatch.setattr(ev, "context", lambda reg, y: changed)
    with pytest.raises(ValueError, match=r"stage3\.comparisons"):
        ev.read(run)


def test_failed_executions_are_charged_and_locks_must_reproduce_pr43(world, windows, monkeypatch):
    bad = {**world.ctx, "stage3_endpoint": {**world.ctx["stage3_endpoint"], "benefit": 1.0}}
    monkeypatch.setattr(ev, "context", lambda reg, y: bad)
    with pytest.raises(ValueError, match="does not reproduce the accepted"):
        ev.evaluate()
    (failed,) = windows.glob(f"c6_*/{ev.INCOMPLETE}.json")
    assert ev.records.read_run_record(failed.parent.name, ev.INCOMPLETE, root=windows)["fits"] == 5
    monkeypatch.setattr(ev, "context", lambda reg, y: world.ctx)
    import time
    time.sleep(1.1)  # run ids have one-second resolution
    path = ev.evaluate()
    s4 = ev.read(path.parent.name)["accounting"]["stage4_reproduction"]
    assert s4["prior_incomplete"] == [{"run_id": failed.parent.name, "fits": 5, "upper_bound": 5}]
    assert (s4["this_execution"], s4["cumulative"]) == (5, 15)

    with np.load(path.parent / ev.ARCHIVE) as z:
        arrays = {k: z[k] for k in z.files}
    rules = deepcopy(world.ctx["rules"])
    rules["glass_formula"]["folds"]["cut"][2] += 1e-3
    with pytest.raises(ValueError, match="glass_formula.frozen_vs_pr43"):
        ev.evidence(arrays, {**world.ctx, "rules": rules})
    without_meta = {k: v for k, v in arrays.items() if not k.startswith("meta_")}
    out = ev.evidence(without_meta, world.ctx)
    assert set(out["contrasts"]) == {"glass_formula"} and all("meta_xgb" not in k for k in out["transfer"]["deltas"])


def test_archive_write_failure_after_meta_reproduction_is_charged_and_unpublished(world, windows, monkeypatch):
    import builtins
    import time

    def failing(path, *args, **kwargs):
        if str(path).endswith(ev.ARCHIVE):
            raise OSError("simulated archive write failure")
        return builtins.open(path, *args, **kwargs)
    monkeypatch.setattr(ev, "open", failing, raising=False)
    with pytest.raises(OSError, match="simulated archive write failure"):
        ev.evaluate()
    (folder,) = list(windows.iterdir())
    assert sorted(p.name for p in folder.iterdir() if p.suffix == ".json") == [
        f"{ev.INCOMPLETE}.json", f"{ev.PLAN}.json"]  # the completed record is never published without its archive
    failed = ev.records.read_run_record(folder.name, ev.INCOMPLETE, root=windows)
    assert failed["fits"] == 5 and failed["meta_xgb"]["available"] and failed["reason"].startswith("OSError")
    with pytest.raises(ValueError, match="incomplete"):
        ev.read(folder.name)
    monkeypatch.delattr(ev, "open")
    time.sleep(1.1)  # run ids have one-second resolution
    s4 = ev.read(ev.evaluate().parent.name)["accounting"]["stage4_reproduction"]
    assert s4["prior_incomplete"] == [{"run_id": folder.name, "fits": 5, "upper_bound": 5}] and s4["cumulative"] == 15


def test_transfer_attribution_separates_candidate_specific_crossings(world):
    names = ("C1_producer_drift", "C2_shortlisted_procedure", "C3_total")
    comparisons = {"C1_producer_drift": ("frozen", "matched_reference"),
                   "C2_shortlisted_procedure": ("matched_reference", "candidate"), "C3_total": ("frozen", "candidate")}

    def contrasts(c1, c2):
        zero = dict(coverage=0., positive_retention=0., negative_retention=0., loss=0.)
        return {"glass_formula": {n: {"delta": {**zero, "loss": v}} for n, v in zip(names, (c1, c2, c1 + c2))}}
    drift = ev._transfer(contrasts(.006, .001), comparisons, world.ctx)
    assert drift["fired"] and not drift["candidate_specific"] and drift["fits"] == drift["authorized_fits"] == 0
    (x,) = drift["crossings"]  # retained with its attribution, but no candidate-fitting request
    assert x["comparison"] == "C3_total" and x["attribution"]["C1_producer_drift"] == .006
    assert x["attribution_class"].startswith("explained by C1") and drift["approval_request"] is None
    assert drift["disposition"] == ev.DISPOSITION["drift"]
    joint = ev._transfer(contrasts(.003, .003), comparisons, world.ctx)
    assert joint["crossings"][0]["attribution_class"].startswith("joint") and joint["joint_review_required"]
    assert joint["approval_request"] is None and joint["disposition"] == ev.DISPOSITION["joint"]
    specific = ev._transfer(contrasts(0., .005), comparisons, world.ctx)
    assert specific["candidate_specific"] and {c["comparison"] for c in specific["crossings"]} == set(names[1:])
    request = specific["approval_request"]
    assert specific["disposition"] == ev.DISPOSITION["candidate"] and request["cost"]["fits"] == 62
    assert {c["comparison"] for c in request["crossings"]} == set(names[1:])
    # the conditional producer is the registered fixed configuration, not the fold-dependent shortlist
    assert request["producer"]["configuration"] == f10.transfer_control()["configuration"]
    assert "does not reproduce the fold-dependent PR 44 shortlist" in request["producer"]["identity"]
    assert "single fixed balanced jed_alone configuration" in request["pr45_decision"]
    assert "held-out predictions" in request["existing_evidence"] and "not by an average" in request["existing_evidence"]
    assert "No conditional transfer fitting is authorized" in request["status"]
    quiet = ev._transfer(contrasts(.002, -.002), comparisons, world.ctx)
    assert quiet["approval_request"] is None and quiet["disposition"] == ev.DISPOSITION["none"]


def test_notebook_cell_presents_a_representative_evaluation(world, windows, monkeypatch):
    import json
    import os
    rec = ev.records.read_run_record(ev.evaluate().parent.name, ev.NAME, root=windows)
    cells = json.loads((f10.records.BANK_ROOT / f10.NOTEBOOK).read_text(encoding="utf-8"))["cells"]
    (cell,) = [c for c in cells if c.get("id") == "pr44-f10-evaluation"]
    assert not cell["outputs"] and cell["execution_count"] is None
    monkeypatch.setattr(ev, "read", lambda run_id: rec)
    monkeypatch.setenv("PR44_F10_EVALUATION_RUN", "c6_20261130_000000")
    shown, printed = [], []
    exec("".join(cell["source"]), {"os": os, "pd": pd, "display": lambda *x: shown.extend(x),
                                   "print": lambda *x: printed.append(x)})
    assert [type(x) for x in shown] == [pd.DataFrame] * 4
    assert len(shown[0]) == 6 and set(shown[0].verdict) <= {"improved", "comparable", "rejected", "inconclusive"}
    assert list(shown[1].index) == ["C1_producer_drift", "C2_shortlisted_procedure", "C3_total"]
