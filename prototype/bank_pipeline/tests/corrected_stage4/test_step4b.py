"""Integration tests only. Synthetic training-side rows and small fitted models."""
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from corrected_cascade import stage2, stage3
from corrected_stage4 import step4a as a, step4b as b
from corrected_stage4.inference import FORMAT, compare, infer, trace
from glass_pipeline.glass_router.pipeline.glass_router_pipeline import GlassRouterPipeline
from shared.features import schemas
from tests.corrected_stage4.test_step4a import synthetic
from tests.features.test_asof_contract import data, ref, enc, served


class First:
    optimal_threshold = .35

    def __init__(self, reference):
        self.feature_state_ = NS(serving_builder=schemas.Stage1AsOfEngineer().use_reference(reference))

    def transform_new_rows(self, X):
        return self.feature_state_.serving_builder.transform(X)

    transform_rows = transform_new_rows

    def predict_proba_new_rows(self, X):
        return self.transform_new_rows(X).iloc[:, 1]


class Glass:
    training_base_rate = .18
    is_fitted = True
    predict = GlassRouterPipeline.predict

    def __init__(self, col):
        self.pass1_rules = [NS(segment=((col, 1),))]
        self.pass2_rules = [NS(segment=((col, 0),))]

    def _get_rule_precision(self, rule):
        return .8


class RF:
    training_base_rate = .18
    thresholds_ = NS(t1=.25, t2=.6)
    fit_report_ = NS(bands={"pass1": .8, "pass2": .7})

    @property
    def bands_(self):
        return self

    def assign(self, routes):
        return np.where(routes == "pass1", .8, np.where(routes == "pass2", .7, 0.))

    def predict_with_proba(self, bins):
        from blackbox_pipeline.models.rf_router.router.base import apply_cuts
        p = bins.iloc[:, 0].to_numpy(float)
        q = np.where(p < .25, np.nan, .7)
        self.last_scores_ = dict(p1=p, p2=q)
        pred, route = apply_cuts(p, q, .25, .6)
        return pred, self.assign(route), route, None


@pytest.fixture(scope="module")
def final():
    d, reg, truth = synthetic(rows_per_block=400, proposals=1)

    class Seal:
        def site(self, arm, site):
            assert site == "final"
            return dict(fit=pd.concat([d["tables"][arm][k]["outer"] for k in a.FOLDS]))

        def historical_view(self, frame):
            return frame.copy()

        def fitting_labels(self, arm, site, pop):
            return pd.Series(truth["y"], index=truth["ids"])

    inputs = b.final_data(Seal(), None, d["proposals"])
    ledger = a.Ledger(reg["ledger"]["tree"], reg["ledger"]["caps"], 1800, 0)
    sites, models, arrays = b.fit(inputs, ledger)
    assert set(sites) == set(a.ARMS) and arrays
    assert all(e["site"] == b.FINAL for e in ledger.events)
    assert all(s["rows"]["blocks"] == list(a.FOLDS) and s["rows"]["outer"] == 0 for s in sites.values())
    assert not any(ledger.summary()["failed"].values())
    return sites, models


@pytest.mark.parametrize("arm", a.ARMS)
def test_ordinary_execution_and_artifact_boundary(arm, final, ref, served, tmp_path):
    sites, models = final
    X = served["ok"].iloc[:80]
    engineer = schemas.Stage2AsOfEngineer().use_reference(ref)
    router = Glass(engineer.transform(X).columns[0]) if arm == "glass" else RF()
    second = stage2.RouterFit("glass" if arm == "glass" else "rf", router, engineer, None, None, {}, {}, timeline=served["ok"].rename(columns={"contact_day": "day"}))
    serving = served["serving" if arm == "glass" else "xserving"]
    third = stage3.Stage3Producer("EBM" if arm == "glass" else "XGB", {}, "", serving, .4, False, engineer=NS(timeline=None, transform=serving.pipeline.transform))
    bundle = dict(arm=arm, contracts=schemas.schema_record(), format=FORMAT, registration=b.SHA256, policy="full_coverage", schema=list(X),
                  context="full", parents={}, upstream=(First(ref), second, third),
                  models=models[arm], B=sites[arm]["controls"]["B"])
    manifest = b.freeze(tmp_path, bundle, "test")
    out = infer(bundle, X)
    trace(bundle, X, out, training=True)
    loaded = b.reload_bundle(tmp_path, manifest)
    for idx in [np.arange(len(X)), np.arange(len(X))[::-3], [0]]:
        rows = X.iloc[idx]
        again = infer(loaded, rows)
        trace(loaded, rows, again)
        b.check_stream(arm, {k: v[idx] for k, v in out.items()}, again, batch=True)
    with pytest.raises(a.Step4AError):
        infer(dict(loaded, format="historical"), X)
    with pytest.raises(a.Step4AError):
        infer(loaded, X.assign(y=0))
    with pytest.raises(a.Step4AError):
        b.reload_bundle(tmp_path, dict(manifest, arm="other"))
    (tmp_path / manifest["file"]).write_bytes(b"bad")
    with pytest.raises(a.Step4AError, match="SHA-256"):
        b.reload_bundle(tmp_path, manifest)


def test_identity_and_scope():
    reg = b.registration()
    assert reg["seal"] == a.SEAL
    assert b.nodes("opaque", "outer_3") == ["outer_3.mlp", "outer_3.rf_router", "outer_3.xgb_producer"]
    assert reg["dispositions"]["opaque"]["research"]["classifier"] == "B"
    assert sum(sum(tree.values()) for tree in reg["tree"].values()) == 97
    if (b.ROOT / b.C4 / "step4a_handoff.json").exists():
        b.parents(reg)


def test_intermediate_drift_and_order_fail_even_with_unchanged_call():
    expected = dict(rows=np.array([1, 2]), stage3_raw=np.array([.21, .2]), action=np.zeros(2))
    for change in (dict(rows=[2, 1]), dict(stage3_raw=[.21001, .2]), dict(stage3_raw=[np.nan, .2])):
        with pytest.raises(ValueError):
            b.check_stream("opaque", expected, {**expected, **change})
    with pytest.raises(ValueError):
        compare("action", [0], [1])


def test_incomplete_run_never_authenticates(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "ROOT", tmp_path)
    monkeypatch.setattr(b, "CLAIM", tmp_path / "claim")
    monkeypatch.setattr(b, "registration", lambda: {})
    monkeypatch.setattr(b, "parents", lambda reg: {})
    with pytest.raises(FileNotFoundError):
        b.verify("c4_20261214_000000")
