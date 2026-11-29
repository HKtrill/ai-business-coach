from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from feature_research import stage3_weighting as w
from tests.support.synthetic_bank import make_bank_frame


@pytest.mark.parametrize("arm",["EBM","XGB"])
def test_unit_weight_all_twelve_fits_preserve_verified_block(monkeypatch,arm):
    df = make_bank_frame(n=300,seed=44)
    block = w.r5.make_block(df.drop(columns="y"),df.y,w.r5.contracts())
    unit = w.unit_weight_block(block)
    params = dict(learning_rate=.05,max_rounds=3,max_bins=16,max_interaction_bins=8) if arm=="EBM" else dict(
        learning_rate=.05,n_estimators=3,max_depth=2,min_child_weight=1.,reg_lambda=1.,colsample_bytree=1.,subsample=1.)
    settings = dict(params=params,config=dict(random_state=42,n_jobs=1,calibration_method="isotonic",
        force_calibration=True,ece_threshold=.05,ece_bins=10,beta=2,threshold_low=.1,threshold_high=.9,threshold_steps=81))
    cls = w.r5.EBMFactory if arm=="EBM" else w.r5.XGBEstimator
    original = cls.fit
    def checked(self,params,X,y,sample_weight):
        assert sample_weight is None
        return original(self,params,X,y,sample_weight)
    monkeypatch.setattr(cls,"fit",checked)
    ledger = []
    stream,meta = w.r5.fit_option(unit,arm,w.contract_for(arm,0),settings,ledger,perf_counter()+60)
    assert meta["base_fits"]==len(ledger)==12
    np.testing.assert_array_equal(np.isnan(stream["calibration_oof"]),block.inner_fold_ids()<0)
    for a,b in zip([block.tune_folds,*block.inner_folds],[unit.tune_folds,*unit.inner_folds]):
        for f,g in zip(a,b):
            assert f.X_tr is g.X_tr and g.w_tr is None
            np.testing.assert_array_equal(f.w_tr,w.r5.BalancedWeights.balanced(f.y_tr).vector)


@pytest.mark.parametrize("arm",["EBM","XGB"])
def test_loss_and_rankings_use_their_own_probability_spaces(arm):
    y = np.tile([0,1],120)
    rows = pd.DataFrame(dict(y=y,fold=np.repeat(np.arange(3),80),deferred=True,upstream=False))
    a = dict(raw=np.where(y,.4,.1),calibrated=np.where(y,.96,.04),cut=np.full(len(y),.3))
    b = dict(raw=np.where(y,.8,.2),calibrated=np.where(y,.99,.01),cut=np.full(len(y),.5))
    p = w.r5.registration.policy()
    p["uncertainty"]["replicates"]=12
    result = w.compare(arm,rows,a,b,p,a,120-.005*len(y))
    assert result["rankings"]["deferred"]["preferred"]==dict(f2_at_half="unweighted",log_loss="unweighted",average_precision="tie")
    assert result["choice"]=="unweighted" and result["decisions"]["deferred"]["gross_weighting_flips"]==0
    assert w.compare(arm,rows,a,a,p,a,120-.005*len(y))["choice"]=="balanced"


def test_weighting_time_tie_is_conditional_on_safeguards_and_margin():
    times = dict(balanced=100.,unweighted=80.)
    assert w.select({"guard":True},-.002,.002,times)[0]=="unweighted"
    assert w.select({"guard":True},-.00201,.002,times)[0]=="balanced"
    assert w.select({"guard":False},.003,.002,times)[0]=="balanced"
