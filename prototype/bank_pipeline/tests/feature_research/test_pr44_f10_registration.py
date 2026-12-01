from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from feature_research import f10_registration as f10, stage4_nested as nested


@pytest.fixture(scope="module")
def train():
    """Training labels in committed stream order; the population identities are Commit 2's."""
    with np.load(f10.ROOT / f10.SOURCES["stage3"][0] / "stage3_outer_oof.npz", allow_pickle=False) as z:
        y = pd.Series(z["y"], index=z["row_id"], name="y")
    return SimpleNamespace(y_train=y, identities=dict(f10.POPULATION))


@pytest.fixture(scope="module")
def inventory(train):
    return f10.inventory(train)


def test_protocol_binds_registered_values_and_attribution_chain():
    p = f10.protocol()
    assert p == f10.protocol() and p["policy"]["pr44"] == f10.registration.DIGEST
    c = p["comparisons"]
    assert (c["C1_producer_drift"]["candidate"] == c["C2_shortlisted_procedure"]["reference"] == "matched_reference"
            and c["C1_producer_drift"]["reference"] == c["C3_total"]["reference"] == "frozen"
            and c["C2_shortlisted_procedure"]["candidate"] == c["C3_total"]["candidate"] == "candidate")
    assert p["decision"]["margin"] == 0.005 and p["uncertainty"]["level"] == 0.95
    assert (p["uncertainty"]["replicates"], p["uncertainty"]["seed"]) == (10000, 4402)
    assert p["transfer"]["thresholds"] == {"coverage": .05, "positive_retention": .05,
                                           "negative_retention": .05, "loss": .005}
    assert p["transfer"]["conditional_producer"]["binding"].startswith("inventory.transfer_control")
    assert "without blocking the formula" in p["stage4"]["meta_xgb"] and "glass" in p["scope"]["excluded"]
    assert "single substitution" in p["scope"]["individual_equals_combined"]
    assert "cannot authorize an asymmetric production contract" in p["scope"]["shared_contract"]
    assert "No new clipping constant" in p["metrics"]["saturation"]["rules"]


def test_stale_fingerprints_and_missing_bindings_are_rejected():
    stored = {"a": {"sha256": "1" * 64, "cuts": [0.5, 0.13]}, "b": 1}
    f10.require_same(stored, deepcopy(stored), "x")
    for changed, path in (({"a": {"sha256": "2" * 64, "cuts": [0.5, 0.13]}, "b": 1}, "x.a.sha256"),
                          ({"a": {"sha256": "1" * 64, "cuts": [0.5, 0.14]}, "b": 1}, "x.a.cuts[1]"),
                          ({"a": {"sha256": "1" * 64, "cuts": [0.5, 0.13]}}, "x.b")):
        with pytest.raises(ValueError, match=path.replace("[", r"\[").replace("]", r"\]")):
            f10.require_same(stored, changed, "x")


def test_committed_streams_bind_rows_folds_score_spaces_and_populations(train, inventory):
    assert f10.inventory(train) == inventory
    spaces = inventory["stage3_streams"]["score_spaces"]
    assert {s["frozen"]["cut"] for s in spaces.values()} == {0.5}
    four = spaces["4"]
    assert (four["candidate"]["training_weights"], four["candidate"]["cut"]) == ("unit weights", 0.13)
    assert four["candidate"]["calibration"].startswith("identity") and four["matched_reference"]["cut"] == 0.55
    assert {s["candidate"]["contract_sha256"] for s in spaces.values()} == {f10.r5.contracts()["jed_alone"]["ordered_sha256"]}
    assert {s["matched_reference"]["contract_sha256"] for s in spaces.values()} == {s["frozen"]["contract_sha256"]
                                                                                 for s in spaces.values()}
    stage1 = inventory["stage1_companion"]
    assert stage1["producer_folds"] == "e4da0b4442f71ecf" != spaces["0"]["frozen"]["producer_folds"] == "8aea082fcaf371b7"
    pops = inventory["populations"]
    assert (pops["common_frozen_deferral"]["blackbox"]["rows"], pops["common_frozen_deferral"]["blackbox"]["positives"]) == (10839, 686)
    assert all(p["equals_frozen"] for p in pops["actual_router_deferral"].values())
    controls = inventory["stage4_controls"]
    assert len(controls["glass_formula"]["configuration"]) == len(controls["meta_xgb"]["chosen"]) == 5


def test_changed_shortlist_or_stale_stream_digest_is_rejected(train, monkeypatch):
    original = f10._record

    def changed(name, edit):
        def fake(n):
            rec = deepcopy(original(n))
            return edit(rec) if n == name else rec
        monkeypatch.setattr(f10, "_record", fake)

    changed("stage3", lambda r: {**r, "endpoints": {**r["endpoints"], "EBM": {**r["endpoints"]["EBM"], "disposition": "shortlist"}}})
    with pytest.raises(ValueError, match="Stage 3 dispositions"):
        f10.sources()
    changed("stage3", lambda r: {**r, "streams": {**r["streams"], "XGB_calibrated_new": "0" * 64}})
    with pytest.raises(ValueError, match="differ from the accepted record"):
        f10.inventory(train)
    monkeypatch.setattr(f10, "_record", original)
    shuffled = SimpleNamespace(y_train=train.y_train.iloc[::-1], identities=train.identities)
    with pytest.raises(ValueError, match="rows, labels, folds"):
        f10.inventory(shuffled)


def test_substitution_changes_only_the_consumed_stage3_probability():
    rows = pd.DataFrame({"y": [0, 1, 0], "stage1_proba": [.1, .8, .3], "stage3_raw": [.2, .9, .4],
                         "stage3_proba": [.05, .7, .2], "route": ["pass1", "pass2", "uncertain"],
                         "router_score": [.1, .9, .5], "router_base_rate": [.11, .11, .11]}, index=[7, 3, 9])
    new = f10.substitute(rows, [7, 3, 9], [0.0, 1.0, .5])
    assert new.drop(columns="stage3_proba").equals(rows.drop(columns="stage3_proba"))
    assert nested.meta_features(new).stage3_proba.tolist() == [0.0, 1.0, .5]
    for row_id, p in (([3, 7, 9], [.1, .2, .3]), ([7, 3, 9], [.1, np.nan, .3]), ([7, 3, 9], [.1, 1.2, .3])):
        with pytest.raises(ValueError):
            f10.substitute(rows, row_id, p)


def test_saturation_reports_both_boundaries_and_wrong_labels():
    assert f10.saturation([0, 1, 1, 0, 1], [0.0, 0.0, 1.0, 1.0, .4]) == {
        "exact_zero": 2, "exact_one": 2, "wrong_label_zero": 1, "wrong_label_one": 1}


@pytest.mark.parametrize("delta,fires", [({"coverage": .05}, True), ({"coverage": -.0499}, False),
                                         ({"negative_retention": -.05}, True), ({"loss": .005}, True),
                                         ({"loss": -.00499}, False)])
def test_transfer_trigger_uses_registered_inclusive_boundaries(delta, fires):
    base = dict(coverage=0., positive_retention=0., negative_retention=0., loss=0.)
    out = f10.transfer_trigger({"C2/glass_formula": {**base, **delta}, "C2/meta_xgb": base})
    assert out["expand"] is fires and not out["necessary_missing_rule_evidence"]


def _frozen_like(n=900, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .2).astype(int)
    route = rng.choice(["pass1", "pass2", "uncertain"], n, p=[.4, .3, .3])
    noisy = lambda s: np.clip(.15 + .5 * y + rng.normal(0, s, n), 0, 1)  # noqa: E731
    # Routed scores are rule blends of the base rate: Pass 1 at or below it, Pass 2 at or above it.
    score = np.where(route == "pass1", rng.uniform(0, .2, n), np.where(route == "pass2", rng.uniform(.2, 1, n), .2))
    return pd.DataFrame({"y": y, "stage1_proba": noisy(.25), "stage3_proba": noisy(.2),
                         "router_score": score, "route": route, "router_base_rate": np.full(n, .2)},
                        index=np.arange(100, 100 + n)), np.arange(n) % 5


def test_locked_stage4_controls_reproduce_exactly_and_detect_changes():
    table, outer = _frozen_like()
    arm = nested.Formula()
    configs = [arm.fit(nested.FORMULA, table[outer != k]) for k in range(5)]
    stored = {c: np.zeros(len(table)) for c in ("ranking", "decision", "confidence")}
    for k, cfg in enumerate(configs):
        s = arm.score(cfg, table[outer == k])
        for c in stored:
            stored[c][outer == k] = s[c]
    controls = {"configuration": configs}
    assert f10.reproduce_formula(table, outer, controls, stored) == {"exact": True, "max_abs_difference": 0.0, "fits": 0}
    stored["confidence"][3] += 1e-9
    assert not f10.reproduce_formula(table, outer, controls, stored)["exact"]

    proposals = nested.draw_proposals(nested.MetaXGBEstimator(random_state=42, n_jobs=1), unique=2, attempts=4)[0]
    chosen, meta, scores = [0, 1, 0, 1, 0], nested.MetaXGB(proposals), np.zeros(len(table))
    for k, i in enumerate(chosen):
        scores[outer == k] = meta.score(meta.fit(proposals[i], table[outer != k]), table[outer == k]).ranking
    controls = {"candidates": f10.records._canonical(proposals), "chosen": chosen}
    summary, models = f10.meta_control(table, outer, controls, scores, proposals)
    assert summary == {"available": True, "reason": None, "max_abs_difference": 0.0, "fits": 5} and len(models) == 5
    changed = scores.copy()
    changed[0] = 1 - changed[0]
    for c, stored, reason, fits in ((controls, changed, "did not reproduce exactly", 5),
                                    ({**controls, "candidates": controls["candidates"][::-1]}, scores, "proposal sequence", 0),
                                    ({**controls, "chosen": [0, 1, 7, 1, 0]}, scores, "IndexError", 3)):
        summary, models = f10.meta_control(table, outer, c, stored, proposals)
        assert not summary["available"] and reason in summary["reason"] and summary["fits"] == fits and models is None


def test_accounting_derives_audit_bounds_from_authenticated_allocations():
    cost = f10.accounting(5)
    for arm, (done, low, high) in {"EBM": (850, 994, 1066), "XGB": (610, 778, 862)}.items():
        c = cost["stage3"][arm]
        assert (c["completed_receipts"], c["lower_bound"], c["upper_bound"]) == (done, low, high)
        assert c["upper_bound"] + c["conservative_remaining"] == c["cap"]
    assert cost["interrupted"]["elapsed_upper_bound_seconds"] == 2443.0
    meta = cost["f10"]["stage4_reproduction"]
    assert (meta["this_execution"], meta["cumulative"], meta["verification"], cost["f10"]["producer_fits"]) == (5, 5, 0, 0)
    assert cost["transfer"]["used"] == 0 and "not the transfer allocation" in meta["charged_to"]


def test_transfer_control_binds_a_fixed_configuration_and_its_matched_control():
    control = f10.transfer_control()
    assert "does not reproduce the fold-dependent PR 44 shortlist" in control["identity"]
    contracts = f10.r5.contracts()
    assert control["configuration"]["features"] == contracts["jed_alone"]["ordered_sha256"]
    assert control["matched_control"]["features"] == contracts["baseline"]["ordered_sha256"]
    assert control["configuration"]["calibration"] == {"ece_bins": 10, "ece_threshold": 0.05, "force": False,
                                                       "method": "isotonic", "random_state": 42}
    # The PR 43 black-box producers ran on earlier code: reproducing them is part of the request.
    assert not all(control["matched_control"]["producer_code_matches_current"].values())
    assert control["allocation"] == {"reference_reproduction": 31, "candidate": 31}
    assert f10.accounting(0)["transfer"]["conditional_allocation"]["total"] == 62


def test_registration_is_written_once_and_reader_rejects_stale_bindings(tmp_path, monkeypatch, train):
    monkeypatch.setattr(f10, "ROOT", tmp_path)
    monkeypatch.setattr(f10, "draw_training_side", lambda **_: train)
    fixed = {"sources": {"records": {"stage3": "a" * 64}}, "inventory": {"routes": "b" * 64},
             "compatibility": {"checks": ["labels"], "meta_xgb": {"available": True, "fits": 5}}}
    executions = []

    def compatibility(_train, _inv, meta=True):
        executions.append(meta)
        out = deepcopy(fixed["compatibility"])
        return out if meta else {k: v for k, v in out.items() if k != "meta_xgb"}
    monkeypatch.setattr(f10, "sources", lambda: deepcopy(fixed["sources"]))
    monkeypatch.setattr(f10, "accounting", lambda fits: {"f10": {"stage4_reproduction": {"this_execution": fits}}})
    monkeypatch.setattr(f10, "inventory", lambda _train: deepcopy(fixed["inventory"]))
    monkeypatch.setattr(f10, "check_compatibility", compatibility)
    path = f10.register()
    with pytest.raises(RuntimeError, match="already registered"):
        f10.register()
    run_id = path.parent.name
    assert f10.read(run_id, compatibility=True)["accounting"]["f10"]["stage4_reproduction"]["this_execution"] == 5
    assert executions == [True, False]  # registration re-creates Meta once; verification never refits
    monkeypatch.setattr(f10, "inventory", lambda _train: {"routes": "c" * 64})
    with pytest.raises(ValueError, match="inventory.routes"):
        f10.read(run_id)
    original = f10.protocol
    monkeypatch.setattr(f10, "protocol", lambda: {**original(), "version": "1.0.1"})
    with pytest.raises(ValueError, match="protocol differs"):
        f10.read(run_id)


def test_notebook_cell_presents_a_representative_registration(monkeypatch, inventory):
    import json
    import os
    cells = json.loads((f10.records.BANK_ROOT / f10.NOTEBOOK).read_text(encoding="utf-8"))["cells"]
    (cell,) = [c for c in cells if c.get("id") == "pr44-f10-registration"]
    record = {"inventory": inventory, "accounting": f10.accounting(0), "compatibility": {
        "checks": ["labels"], "router_states_equal_frozen": True, "router_values_equal_frozen": {"router_score": True},
        "glass_formula": {"exact": True, "max_abs_difference": 0.0, "fits": 0},
        "meta_xgb": {"available": False, "reason": "PR 43 proposal sequence did not reproduce",
                     "max_abs_difference": None, "fits": 0},
        "simulated_split_archives": {"row_archive": "verified", "missing_files": 0}}}
    monkeypatch.setattr(f10, "read", lambda run_id: record)
    monkeypatch.setenv("PR44_F10_RUN", "c6_20261130_000000")
    shown = []
    exec("".join(cell["source"]), {"os": os, "pd": pd, "display": lambda *x: shown.extend(x)})
    assert [type(x) for x in shown] == [pd.DataFrame] * 4
    assert list(shown[2].columns) == ["glass_formula", "meta_xgb"] and shown[2].loc["fits"].tolist() == [0, 0]
