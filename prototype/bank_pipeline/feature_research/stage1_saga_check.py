"""Focused PR 42 monthly-window numerical check after the PR 44 Step 3B ledger is available."""
import argparse
from time import perf_counter
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from feature_research import stage1_optimization as opt
from feature_research import stage1_screens as s
from feature_research.training_side import draw_training_side
from glass_pipeline.lr.penalty import fit_balanced_saga


def check(parent_id, *, prior_fits=0, prior_seconds=0):
    parent = opt.read(parent_id)
    train = draw_training_side(indices_only=True)
    X, y = train.X_train, train.y_train.to_numpy()
    T = s.audit.build_time_index(X)
    day = T.day.to_numpy()
    cellular = s.tv._quiet(s.LRFeatureEngineer()._add_cellular_downturn, X.copy()).cellular_downturn.to_numpy()
    bank = s.tv.StateBank(X, y, day, np.arange(len(y)))
    accepted = s.tv.accepted_settings()
    settings = accepted["lr_kwargs"]
    cost = parent["arms"]["lr"]
    budget = opt.reg.policy()["budgets"]["LR"]
    count = cost["cumulative_fits"] + prior_fits
    seconds = cost["cumulative_seconds"] + prior_seconds
    if prior_fits < 0 or prior_seconds < 0 or count+5 > budget["cap"]:
        raise ValueError("Insufficient LR budget for the five original monthly windows")
    start = perf_counter()
    run = opt.rr.start_run(commit=3, root=opt.reg.ROOT, notebook=opt.reg.NOTEBOOK, seeds={"lr":42},
                           code_files=("feature_research/stage1_saga_check.py","glass_pipeline/lr/penalty.py",
                                       "feature_research/temporal_validity.py","glass_pipeline/lr/lr_stage.py"))
    ledger = []
    rule = "past_monthly"
    with threadpool_limits(1):
        for i,window in enumerate(s.tv.chronological_windows(T)):
            cut = window["first_day"]
            tr = np.flatnonzero(day < cut)
            ev = np.flatnonzero(T.period_index.isin(window["period_indices"]))
            enc = s.tv.rule_states(bank,X,T,rule,tr)
            keep = enc["available"] & s.tv.known_at_cutoff(rule,cut,day[tr])
            query = s.tv.rule_states(bank,X,T,rule,ev)
            a,b = s.tv._scaled(s.tv._matrix(cellular,enc,tr)[keep],s.tv._matrix(cellular,query,ev))
            yy = y[tr][keep]
            prob, coef = {}, {}
            variants = [("historical",1,1e-4,False)]
            for name,mult,tol,scaled in variants:
                if (count+len(ledger)+1+(4-i)>budget["cap"] or
                        seconds+perf_counter()-start >= 3600*budget["hours_max"]):
                    break
                model = LogisticRegression(**dict(settings,max_iter=settings["max_iter"]*mult,tol=tol))
                tick = perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fitted = fit_balanced_saga(model,a,yy) if scaled else model.fit(a,yy)
                for warning in caught:
                    warnings.warn(f"{window['window']} {name}: {warning.message}",warning.category)
                prob[name] = fitted.predict_proba(b)[:,1]
                coef[name] = np.r_[fitted.intercept_,fitted.coef_.ravel()]
                anchor = "rescaled" if name.startswith("verify") else "historical"
                weights = compute_sample_weight("balanced", yy)
                p = fitted.predict_proba(a)[:,1]
                beta = fitted.coef_[0]
                ratio = accepted["lr_params"]["l1_ratio"]
                objective = log_loss(yy,p,sample_weight=weights) + (
                    ratio*np.abs(beta).sum()+(1-ratio)*np.dot(beta,beta)/2)/(settings["C"]*weights.sum())
                ledger.append(dict(window=window["window"], variant=name, rows=len(yy), positives=int(yy.sum()),
                                   max_weight=float(weights.max()), max_squared_norm=float((a*a).sum(axis=1).max()),
                                   seconds=perf_counter()-tick, iterations=int(fitted.n_iter_[0]), cap=model.max_iter,
                                   tolerance=tol, coefficients=coef[name].tolist(), objective=objective,
                                   max_coef_change=float(np.max(abs(coef[name]-coef[anchor]))),
                                   max_probability_change=float(np.max(abs(prob[name]-prob[anchor]))),
                                   log_loss=log_loss(y[ev],prob[name]),warnings=[str(w.message) for w in caught]))
                if name=="historical" and caught:
                    variants.extend([("double_cap",2,tol,False),("rescaled",1,tol,True),
                                     ("verify_double",2,tol,True),("verify_tighter",1,tol/10,True)])
    return opt.rr.write_run_record(run,"stage1_saga_check",dict(parent=parent_id,
            parent_digest=parent["content_sha256"], policy=opt.reg.DIGEST, rule=rule,diagnostics=ledger,
            prior_exploratory_fits=prior_fits, prior_exploratory_seconds=prior_seconds,
            cumulative_lr_fits=count+len(ledger), cumulative_lr_seconds=seconds+perf_counter()-start))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("parent")
    args = cli.parse_args()
    print(check(args.parent))
