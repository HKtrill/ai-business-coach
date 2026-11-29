"""Focused checks of the new fit boundaries, paired statistic and notebook presentation."""
import numpy as np
import pandas as pd
import optuna
import pytest
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import average_precision_score, roc_auc_score

from blackbox_pipeline.models.mlp import Stage1MLPClassifier, tune_stage1_mlp_auc
from feature_research import stage1_optimization as opt
from tests.stage1.test_blackbox_mlp_estimator import _data


@pytest.mark.parametrize("strategy", ["balanced", "unweighted"])
def test_imbalance_uses_only_gradient_rows(strategy, monkeypatch):
    X,y = _data()
    fit, _ = train_test_split(np.arange(len(y)),test_size=.15,random_state=42,stratify=y)
    original = MLPClassifier.partial_fit
    seen = []
    def capture(model, rows, labels, classes, **kwargs):
        np.testing.assert_array_equal(rows,X[fit])
        np.testing.assert_array_equal(labels,y[fit])
        if strategy == "balanced":
            np.testing.assert_array_equal(kwargs["sample_weight"],compute_sample_weight("balanced",y[fit]))
        else:
            assert "sample_weight" not in kwargs
        seen.append(len(rows))
        return original(model,rows,labels,classes=classes,**kwargs)
    monkeypatch.setattr(MLPClassifier,"partial_fit",capture)
    Stage1MLPClassifier(imbalance=strategy,random_state=43,split_seed=42,max_epochs=2).fit(X,y)
    assert seen == [len(fit)]*2


def test_tied_scores_use_registered_paired_draws():
    y = np.tile([0,0,1,1],5)
    fold = np.repeat(np.arange(5),4)
    a,b = np.tile([.1,.5,.8,.5],5),np.tile([.3,.3,.6,.6],5)
    frame = pd.DataFrame(dict(y=y,fold=fold,calibrated_ref=a,calibrated_new=b))
    ci, secondary = opt._bootstrap(frame,dict(seed=4402,replicates=24,family_alpha=.05,primary_intervals=8))
    effects=[]
    for w in opt.stratified_row_weights(y,fold,24,4402):
        ix=np.repeat(np.arange(len(y)),w)
        effects.append([opt.log_loss(y[ix],a[ix])-opt.log_loss(y[ix],b[ix]),
                        average_precision_score(y[ix],b[ix])-average_precision_score(y[ix],a[ix]),
                        roc_auc_score(y[ix],b[ix])-roc_auc_score(y[ix],a[ix])])
    np.testing.assert_allclose(ci,np.quantile(np.array(effects)[:,0],[.003125,.996875]))
    for i,key in enumerate(("pr_auc","roc_auc"),1):
        np.testing.assert_allclose(secondary[key],np.quantile(np.array(effects)[:,i],[.025,.975]))


def test_stage1_tuner_widget_switch_preserves_trial_trace(monkeypatch):
    X,y=_data(n=120)
    args=(X,y,StratifiedKFold(2,shuffle=True,random_state=42),6,
          dict(max_epochs=2,patience=1,val_fraction=.15,random_state=42),42)
    new = tune_stage1_mlp_auc(*args)
    original=optuna.study.Study.optimize
    def legacy(study,objective,**kwargs):
        assert kwargs["show_progress_bar"] is False
        kwargs["show_progress_bar"]=True
        return original(study,objective,**kwargs)
    monkeypatch.setattr(optuna.study.Study,"optimize",legacy)
    old = tune_stage1_mlp_auc(*args)
    assert new[:2] == old[:2]
    pd.testing.assert_frame_equal(new[2],old[2])


def test_weight_rescaling_preserves_balanced_penalized_solution():
    from glass_pipeline.lr.penalty import fit_balanced_saga, penalty_kwargs
    from sklearn.linear_model import LogisticRegression
    X,y = _data()
    model = LogisticRegression(solver="saga",class_weight="balanced",C=.1,tol=1e-10,
                               max_iter=5000,random_state=42,**penalty_kwargs("elasticnet",.3))
    stable = fit_balanced_saga(model,X,y)
    model.fit(X,y)
    np.testing.assert_allclose(stable.predict_proba(X),model.predict_proba(X),atol=1e-8)


def test_inner_seed_shortfall_does_not_reject_passing_outer_safeguards(monkeypatch):
    y = np.tile([0,1],100)
    p = np.where(y,.99,.01)
    frame = pd.DataFrame(dict(y=y, raw_ref=p, raw_new=p, calibrated_ref=p, calibrated_new=p,
                              fold=np.repeat(np.arange(5),40)))
    fold = dict(reference=0,finalist=1,diagnostic={},paired=opt.s._summary(frame))
    folds = [fold]*4 + [dict(fold,diagnostic={"second_seed_safeguard":"failed"})]
    monkeypatch.setattr(opt,"_bootstrap",lambda frame, policy: ([0.,0.],{}))
    result = opt._endpoint(frame,folds,[],dict(uncertainty={}),"mlp")
    assert result["verdict"] == "inconclusive" and result["disposition"] == "retain reference"
