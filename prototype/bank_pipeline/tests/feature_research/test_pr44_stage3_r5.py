"""R5-specific paired scoring and contract-lock checks on synthetic training data."""
from io import BytesIO
from time import perf_counter
import warnings

import joblib

import numpy as np
import pandas as pd
import pytest

from feature_research import stage3_r5 as r
from tests.support.synthetic_bank import make_bank_frame


@pytest.mark.parametrize("left,right,choice", [(True,True,"jed_alone"), (True,False,"baseline"),
                                               (False,True,"baseline"), (False,False,"baseline")])
def test_one_contract_requires_two_qualifying_learners(left,right,choice):
    cfg = r.contracts()
    decision = r.joint({"EBM":{"eligible":left},"XGB":{"eligible":right}},cfg)
    assert decision == {"name":choice,"ordered_sha256":cfg[choice]["ordered_sha256"]}


def test_paired_feature_screens_use_local_folds_and_weights():
    df = make_bank_frame(n=420,seed=44)
    X,y = df.drop(columns="y"),df.y
    cfg = r.contracts()
    block = r.make_block(X,y,cfg)
    for group in [block.tune_folds,*block.inner_folds]:
        for fold in group:
            np.testing.assert_array_equal(fold.w_tr,r.BalancedWeights.balanced(fold.y_tr).vector)
    settings = dict(config=dict(random_state=42,n_jobs=1,calibration_method="isotonic",force_calibration=True,
                                ece_threshold=.05,ece_bins=10,beta=2,threshold_low=.1,threshold_high=.9,
                                threshold_steps=81))
    for arm,params in [("EBM",dict(learning_rate=.05,max_rounds=3,max_bins=16,max_interaction_bins=8)),
                       ("XGB", dict(learning_rate=.05,n_estimators=3,max_depth=2,min_child_weight=1.,
                                    reg_lambda=1.,colsample_bytree=1.,subsample=1.))]:
        ledger = []
        for name in r.OPTIONS:
            out,meta = r.fit_option(block,arm,cfg[name],dict(settings,params=params),ledger,perf_counter()+300)
            np.testing.assert_array_equal(np.isnan(out["calibration_oof"]),block.inner_fold_ids()<0)
            assert out["raw"].shape == out["calibrated"].shape == (len(y),)
            assert meta["calibrated_maps"]==3
            if arm=="EBM":
                assert meta["max_raw_link_error"]<=1e-8
                shapes = []
                for frame in block.tune_folds:
                    model = joblib.load(BytesIO(out[f"shape_model_{frame.k}"]))
                    Xval = frame.X_val[cfg[name]["features"]]
                    np.testing.assert_array_equal(model.predict_proba(Xval)[:,1],out["raw"][frame.val_idx])
                    assert r.simp._terms_ok(model.term_names_,cfg[name])
                    shapes.append(model.eval_terms(block.X_train[cfg[name]["features"]]))
                assert np.isfinite(np.std(shapes, axis=0, ddof=1)).all()
            assert sum(key.startswith("shape_model_") for key in out) == (3 if arm=="EBM" else 0)
        assert len(ledger)==24
        assert [row["ids"] for row in ledger[:12]]==[row["ids"] for row in ledger[12:]]


def test_tied_loss_uses_jed_simplicity_and_paired_net_floor():
    y = np.tile([0,1],90)
    p = np.where(y,.99,.01)
    frame = pd.DataFrame(dict(y=y,fold=np.repeat(np.arange(3),60),deferred=True,lr_flag=False,
                              raw_ref=p,raw_new=p,calibrated_ref=p,calibrated_new=p,cut_ref=.5,cut_new=.5))
    policy = r.registration.policy()
    policy["uncertainty"]["replicates"]=24
    d = r.compare(frame,"EBM",policy)
    assert d["eligible"] and d["step5a"]["floor"]==90-.005*len(y)
    frame.loc[frame.fold==2,"deferred"]=False
    assert r.compare(frame,"EBM",policy)["status"]=="inconclusive"


def test_partition_reuse_rejects_a_different_block_and_modified_archive(tmp_path,monkeypatch):
    df = make_bank_frame(n=200,seed=44)
    cfg = r.contracts()
    block = r.make_block(df.drop(columns="y"),df.y,cfg)
    monkeypatch.setattr(r,"ROOT",tmp_path)
    run = r.records.start_run(commit=4,seeds={},root=tmp_path,code_files=r.FILES)
    folder = run.folder
    r.records.write_run_record(run,"r5_plan",{})
    path = folder/"r5_fold0.npz"
    np.savez(path,row_id=df.index,EBM_baseline_raw=np.full(len(df),.2))
    settings = {"params":{"max_rounds":3}}
    sections = dict(folds=[dict(outer=0,block_sha256=block.block_fingerprint)],
                  binding=dict(contracts=cfg,settings={"EBM":settings},
                               block_code=r.implementation_identity(r.EBMFeaturePipeline,r.Stage3Block)),
                  archives={path.name:r.sha256_file(path)})
    r.records.write_run_record(run,r.NAME,sections)
    result = r.records.read_run_record(run.run_id,r.NAME,root=tmp_path)
    assert (r.reuse_partition(result,0,"EBM","baseline",block,settings,contract=cfg["baseline"])["raw"]==.2).all()
    with pytest.raises(ValueError,match="Incompatible"):
        r.reuse_partition(result,0,"EBM","baseline",block,{"params":{"max_rounds":4}},contract=cfg["baseline"])
    changed = dict(cfg["baseline"], pairs=cfg["baseline"]["pairs"][:-1])
    result["binding"]["contracts"]["baseline"] = changed  # the verified receipt still owns the pair list
    with pytest.raises(ValueError,match="Incompatible"):
        r.reuse_partition(result,0,"EBM","baseline",block,settings,contract=changed)
    frame = block.inner_folds[0][0]
    saved_weights = frame.w_tr.copy()
    frame.w_tr[0] += 1
    with pytest.raises(ValueError,match="weights"):
        r.reuse_partition(result,0,"EBM","baseline",block,settings,contract=cfg["baseline"])
    frame.w_tr = saved_weights
    original = block.tune_folds[0].X_val.iloc[0,0]
    block.tune_folds[0].X_val.iloc[0,0] += 1
    with pytest.raises(ValueError,match="Incompatible"):
        r.reuse_partition(result,0,"EBM","baseline",block,settings,contract=cfg["baseline"])
    block.tune_folds[0].X_val.iloc[0,0] = original
    path.write_bytes(b"changed")
    with pytest.raises(ValueError,match="digest mismatch"):
        r.reuse_partition(result,0,"EBM","baseline",block,settings,contract=cfg["baseline"])


@pytest.mark.parametrize("phase", ["fit", "prediction", "calibration"])
def test_numerical_warning_blocks_completion_and_keeps_diagnostic(phase):
    entry = {}
    with pytest.raises(ArithmeticError, match="Unresolved numerical warning"):
        with r.numerical_warnings(entry, phase):
            warnings.warn("solver did not converge", r.ConvergenceWarning)
    assert entry["warnings"] == [dict(phase=phase, category="ConvergenceWarning",
                                      message="solver did not converge", numerical=True)]
    with r.numerical_warnings(entry, "other"):
        warnings.warn("deprecated parameter", FutureWarning)
    assert not entry["warnings"][-1]["numerical"]

def test_fit_warning_survives_on_its_producer_ledger(monkeypatch):
    contract = r.contracts()["baseline"]
    factory = r.EBMFactory(interactions=contract["pairs"])
    def warn_on_fit(*args, **kwargs):
        warnings.warn("unstable fit", RuntimeWarning)
        raise ValueError("fitter failed")
    monkeypatch.setattr(factory, "fit", warn_on_fit)
    context = dict(outer=2, arm="EBM", option="baseline")
    ledger = []
    meter = r.Meter(factory,contract,ledger,perf_counter()+10,context)
    X = pd.DataFrame([[0]*len(contract["features"])], columns=contract["features"])
    with pytest.raises(ValueError,match="fitter failed"):
        meter.fit({},X,pd.Series([0]),np.ones(1))
    assert ledger[0]["context"] == context and ledger[0]["fit_no"] == 0
    assert ledger[0]["warnings"][0]["message"] == "unstable fit"
