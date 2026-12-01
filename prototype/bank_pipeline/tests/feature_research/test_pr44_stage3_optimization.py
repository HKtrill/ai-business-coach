from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from feature_research import stage3_optimization as opt
from tests.support.synthetic_bank import make_bank_frame


@pytest.mark.parametrize("arm,proposal",[("EBM","outer_bags"),("XGB","early_stopping")])
def test_nested_proposals_and_matched_outer_mapping(arm,proposal):
    df = make_bank_frame(n=360,seed=44)
    raw,y = df.drop(columns="y"),df.y
    configs = opt.r5.contracts()
    block = opt.r5.make_block(raw,y,configs)
    contract = opt.wt.contract_for(arm,0)
    p = (dict(learning_rate=.05,max_rounds=3,max_bins=16,max_interaction_bins=8) if arm=="EBM" else
         dict(learning_rate=.05,n_estimators=3,max_depth=2,min_child_weight=1.,reg_lambda=1.,
              colsample_bytree=1.,subsample=1.))
    cfg = dict(calibration_method="isotonic",ece_threshold=.05,ece_bins=10,force_calibration=True,
               random_state=42,n_jobs=1,beta=2,threshold_low=.1,threshold_high=.9,threshold_steps=81)
    settings = dict(params=p,config=cfg)
    options = opt.proposals(arm,settings)
    assert len(options)==7 and options["control"]["params"]==p
    trial = options[proposal]
    ledger,probes = [],[]
    meter = opt.meter_for(arm,trial,contract,settings,raw,perf_counter()+120,ledger,probes,{"option":proposal})
    stream,gates = opt.screen(block,meter,trial,contract,cfg)
    assert len(ledger)==12 and gates==[True]*3 and stream["raw"].shape==(len(y),)
    if arm=="XGB":
        assert len(probes)==12
        frames = [*block.tune_folds,*(f for group in block.inner_folds for f in group)]
        for pr,e,frame in zip(probes,ledger,frames,strict=True):
            grad,stop = opt.train_test_split(np.arange(len(frame.y_tr)),test_size=.15,
                                            stratify=frame.y_tr,random_state=42)
            assert pr["fit_ids"]==opt.row_digest(frame.y_tr.index[grad])
            assert pr["stop_ids"]==opt.row_digest(frame.y_tr.index[stop])
            assert set(frame.X_val.index).isdisjoint(frame.y_tr.index)
            assert pr["fit_rows"]+pr["stop_rows"]==e["rows"] and pr["refit_ids"]==e["ids"]
            assert 1<=pr["selected"]==e["boosted_rounds"]<=6
    else:
        assert meter.factory.build(p).outer_bags==7 and meter.max_error<=1e-8


def test_metric_selection_keeps_order_and_excludes_failed_guards():
    trials = {k:dict(eligible=k!="failed",metrics=dict(f2_at_half=f,average_precision=a,log_loss=l),
                     loss=l,seconds=10.) for k,f,a,l in
              [("control",.8,.6,.32),("small",.7,.8,.31),("failed",.9,.9,.1)]}
    winners,selected = opt.inner_choice(trials,.002)
    assert winners==dict(f2_at_half="control",log_loss="small",average_precision="small")
    assert selected=="small"
    for t in trials.values():
        t["eligible"]=False
    assert opt.inner_choice(trials,.002)==(dict.fromkeys(opt.METRICS,None),"control")


def test_outer_endpoint_is_conditional_and_aligned():
    y = np.tile([0,1],250)
    rows = pd.DataFrame(dict(y=y,fold=np.repeat(np.arange(5),100),deferred=np.arange(500)%4!=0,upstream=False))
    for side in ("ref","new"):
        rows["raw_"+side] = np.where(y,.99,.01)
        rows["calibrated_"+side] = rows["raw_"+side]
        rows["cut_"+side] = .5
    paired = opt.assess(rows,"EBM")
    locks = [{"EBM":dict(choice="a",trials={"a":dict(loss=.1,eligible=True,original_reference=paired)})} for _ in range(5)]
    p = opt.r5.registration.policy()
    p["uncertainty"]["replicates"]=50
    e = opt.endpoint(rows,"EBM",locks,p)
    assert e["verdict"]=="comparable" and e["primary_ci"]==[0.,0.]
    assert e["paired"]["scopes"]["deferred"]["rows"]==375 and len(e["folds"])==5


@pytest.mark.parametrize("ebm,xgb", [
    ("shortlist","shortlist"), ("shortlist","retain reference"),
    ("retain reference","shortlist"), ("retain reference","retain reference"),
])
def test_shared_revision_requires_both_endpoints_and_leaves_deployment_open(ebm,xgb):
    endpoints = {"EBM":{"disposition":ebm}, "XGB":{"disposition":xgb}}
    handoff = opt.shared_contract_handoff(endpoints)
    both = ebm == xgb == "shortlist"
    assert handoff["both_outer_procedures_qualified"] is both
    assert handoff["disposition"] == ("eligible for full-training joint selection" if both else "defer shared revision")
    assert handoff["production_contract"] is None
    assert [endpoints[a]["disposition"] for a in ("EBM","XGB")] == [ebm,xgb]
