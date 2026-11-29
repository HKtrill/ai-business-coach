"""R6 selection, fitting and archived explanations on synthetic fixtures."""
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from feature_research import stage3_r6 as r
from tests.support.synthetic_bank import make_bank_frame


def test_lock_ranks_eligible_procedures_then_uses_registered_term_tie():
    results = {o:dict(eligible=True,deferred_loss=.299) for o in r.OPTIONS}
    results["zero"].update(eligible=False,deferred_loss=.10)
    results["top_two"]["deferred_loss"] = .298
    assert r.select(results,.002)=="campaign"
    results["auto_three"]["deferred_loss"] = .295
    assert r.select(results,.002)=="auto_three"
    assert r.select({o:dict(eligible=False) for o in r.OPTIONS},.002) is None


@pytest.mark.parametrize("option",["zero","campaign","top_one","top_two","auto_three"])
def test_producers_lock_features_fit_pairs_locally_and_replay_supported_shapes(option):
    data = make_bank_frame(n=360,seed=44)
    configs = r.r5.contracts()
    block = r.r5.make_block(data.drop(columns="y"),data.y,configs)
    contract = r.design(configs["jed_alone"],option)
    assert contract["ordered_sha256"] == configs["jed_alone"]["ordered_sha256"]
    settings = dict(params=dict(learning_rate=.05,max_rounds=3,max_bins=16,max_interaction_bins=8),
                    config=dict(calibration_method="isotonic",ece_threshold=.05,ece_bins=10,
                                force_calibration=True,random_state=42,n_jobs=1,beta=2,
                                threshold_low=.1,threshold_high=.9,threshold_steps=81))
    ledger = []
    out, meta = r.fit(block,option,contract,settings,ledger,perf_counter()+120,{"outer":0,"option":option})
    assert len(ledger)==meta["base_fits"]==12 and meta["calibrated_maps"]==3
    np.testing.assert_array_equal(np.isnan(out["calibration_oof"]),block.inner_fold_ids()<0)
    if "budget" in contract:
        assert all(len(s["selected"])==r.TERMS[option] for s in meta["selections"])
        assert len(meta["selections"])==12
    clock = pd.DataFrame(dict(year=np.where(np.arange(len(data))%2,2008,2009),
                              period=np.arange(len(data))%4),index=data.index)
    desc = r.describe(block,clock,contract,out)
    assert max(desc["raw_link_errors"])<=1e-8 and "joint_economic_decay" in desc["decay"]
    assert len(desc["ablations"])==3*r.TERMS[option]
    for pair in desc["pairs"].values():
        assert np.all(pair["counts"]>=r.shapes.PAIR_SPARSE_SHARE*len(data))
        assert (pair["sd"] is None)==(pair["producers"]==1)


def test_net_floor_uses_original_refit_while_loss_contrast_uses_locked_block():
    y = np.tile([0,1],120)
    rows = pd.DataFrame(dict(y=y,deferred=True,lr_flag=False,fold=np.repeat(np.arange(3),80)))
    p = np.where(y,.99,.01)
    ref = dict(raw=p,calibrated=p,cut=np.full(len(y),.5))
    original = dict(ref,cut=np.ones(len(y)))
    policy = r.r5.registration.policy()
    policy["uncertainty"]["replicates"]=12
    floor = -.005*len(y)
    out = r.evaluate(rows,ref,ref,original,floor,policy)
    assert out["net"]["reference_net"]==0 and out["net"]["net"]==120
    assert out["scopes"]["deferred"]["calibrated"]["delta"]["log_loss"]==0 and out["eligible"]
    with pytest.raises(ValueError, match="floor"):
        r.evaluate(rows,ref,ref,original,456.86,policy)
