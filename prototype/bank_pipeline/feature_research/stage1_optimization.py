"""PR 44 Step 3B. Nested fixed-proposal selection under the registered Stage 1 budgets."""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from feature_research import stage1_screens as s
from feature_research import upstream_registration as reg
from feature_research import research_records as rr
from glass_pipeline.lr.penalty import penalty_kwargs
from glass_pipeline.glass_arbiter.meta_stage import find_recall_threshold
from stage1_calibration.evidence import STAGE4_TARGET_RECALL, stratified_row_weights
from shared.pinned_artifacts import sha256_file

PARENT = "c3_20261128_145926"
NAME = "stage1_optimization"
ARCHIVE = "stage1_outer_predictions.npz"


def parent_receipt():
    design = reg.policy()
    screen, locks = s.read_screen(PARENT)
    registration = rr.read_run_record(s.REGISTRATION, "upstream_registration", root=reg.ROOT)
    if (screen["run"]["run_id"] != PARENT or locks["run"]["run_id"] != PARENT
            or registration["content_sha256"] != rr.content_digest(reg._receipt(reg.ROOT))
            or screen["parent"] != registration["content_sha256"]
            or screen["baseline"] != registration["baseline"]):
        raise ValueError("Incompatible Step 3A parent chain")
    for arm, expected in (("lr", 160), ("mlp", 280)):
        ledger, cost = screen["fits"][arm], screen["cost"][arm]
        if (len(ledger) != cost["base_fits"] or len(ledger) != expected
                or cost["calibration_maps"] != sum(e["calibration_fold"] == 3 for e in ledger)
                or not np.isclose(sum(e["seconds"] for e in ledger), cost["fit_seconds"])):
            raise ValueError("Step 3A ledger does not reconcile")
        gate = screen["gates"][arm]
        for k in range(5):
            decision = locks["decisions"][f"{arm}_R1_outer{k}"]
            if decision != "retain reference" and not (
                    decision == "eligible for Step 3B" and gate["status"] == "veto"):
                raise ValueError(f"Review accepted encoding disposition for {arm} fold {k}")
            if arm == "mlp" and locks["decisions"][f"mlp_R2_outer{k}"] != "eligible for Step 3B":
                raise ValueError(f"Isolated stopping lacks eligibility in fold {k}")
    return design, screen


def guard(metrics, control):
    return (metrics["pr_auc"] >= control["pr_auc"] - .010 and
            metrics["roc_auc"] >= control["roc_auc"] - .005 and
            metrics["brier"] <= control["brier"] + .002 and metrics["ece"] <= .05)


def choose(items, control):
    """All proposals in one family share the encoding, dimension and stopping boundary."""
    eligible = [i for i in items if i["stable"] and guard(i["calibrated"], control["calibrated"])]
    if not eligible:
        return control
    best = min(i["calibrated"]["log_loss"] for i in eligible)
    tied = [i for i in eligible if i["calibrated"]["log_loss"] <= best + .002]
    first = tied[0]
    faster = [i for i in tied if i["seconds"] <= .8 * first["seconds"]]
    return min(faster, key=lambda i: i["seconds"]) if faster else first


def _summary(frame, params, seconds, stable=True):
    return dict(params=params, seconds=seconds, stable=stable,
                raw=s._metrics(frame, "raw"), calibrated=s._metrics(frame, "calibrated"))


def _lr_families(base):
    regularization = [dict(C=base["C"]*factor) for factor in (.5, 2)]
    penalties = [dict(solver=solver, **penalty_kwargs(penalty, ratio))
                 for solver, penalty, ratio in (("lbfgs", "l2", None), ("saga", "l1", None),
                                                 ("saga", "elasticnet", .5))]
    return [regularization, penalties, [dict(class_weight=None)]]


def _config(base, change):
    values = dict(base)
    if "solver" in change:
        for key in ("penalty", "l1_ratio"):
            values.pop(key, None)
    return dict(values, **change)


def _check(frame, index, labels):
    if (not frame.index.is_unique or not frame.index.equals(index)
            or not np.array_equal(frame.y, labels)):
        raise ValueError("Prediction row order or label mismatch")
    p = frame.filter(regex=r"^(raw|calibrated)($|_)").to_numpy()
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid probability")


def _cached(archive, screen, arm, fold, splits, X, y, candidate):
    key = f"{arm}_R2_outer{fold}"
    side = "new" if candidate else "ref"
    frame = pd.DataFrame({col: archive[key+"__"+src] for col, src in
                         (("row_id","row_id"), ("inner","inner"), ("y","y"),
                          ("raw","raw_"+side), ("calibrated","calibrated_"+side))}).set_index("row_id")
    seconds = 0
    stable = True
    for k, (fit, ev) in enumerate(splits):
        sub = frame.loc[frame.inner == k]
        _check(sub, X.index[ev], y[ev])
        fits = [e for e in screen["fits"][arm] if e["context"] == key+f"_inner{k}"
                and e["candidate"] == candidate]
        ids = s.sha256(X.index[fit].to_numpy(dtype="<i8").tobytes()).hexdigest()
        if len(fits) != 4 or fits[-1]["fit_ids"] != ids:
            raise ValueError("Incompatible cached inner fit")
        seconds += sum(e["seconds"] for e in fits)
        stable &= not any(e["warnings"] for e in fits)
    return frame, seconds, stable


def _fold(arm, k, X, y, T, cellular, outer, settings, screen, archive, design, ledger, budget, reuse_controls=True):
    fit, ev = np.flatnonzero(outer != k), np.flatnonzero(outer == k)
    splits = s._folds(y, fit, 3)
    for tr, va in splits:
        reg.check_partition(fit, ev, tr, va)
    base = settings[arm+"_kwargs"]
    history, frames = [], []
    prior_trials = 2 if arm == "lr" else 4
    hard = design["budgets"][arm.upper()]
    started = perf_counter()

    def scores(tr, va, params, isolated, tag):
        cfg = {**settings, arm+"_kwargs": params}
        return s._scores(X, y, T, cellular, tr, va, arm, "R2", isolated, cfg, ledger, budget, tag)

    def add(params, frame, seconds, stable):
        result = _summary(frame, params, seconds, stable)
        result["id"] = len(history)
        history.append(result)
        frames.append(frame)
        return result

    def evaluate(params, label, isolated=True):
        for item in history:
            if item["params"] == params and item.get("role") != "historical":
                return item
        offset = len(ledger)
        pieces = [scores(tr, va, params, isolated, f"{arm}/{k}/{label}/{j}") for j,(tr,va) in enumerate(splits)]
        result = add(params, pd.concat(pieces), sum(e["seconds"] for e in ledger[offset:]),
                     not any(e["warnings"] for e in ledger[offset:]))
        return result

    if arm == "lr":
        ref = selection = evaluate(base, "control")
        for n, family in enumerate(_lr_families(base)):
            proposals = [selection] + [evaluate(_config(selection["params"], change), f"family{n}_{i}")
                                       for i, change in enumerate(family)]
            selection = choose(proposals, ref)
        # Compare the retained SAGA solution on identical inner rows before looking at outer labels.
        diagnostic = {}
        if selection["params"]["solver"] == "saga":
            doubled = evaluate(dict(selection["params"], max_iter=2*base["max_iter"]), "double_cap")
            shift = float((frames[doubled["id"]].raw-frames[selection["id"]].raw).abs().max())
            diagnostic = dict(doubled=doubled["id"], max_probability_change=shift)
            if not doubled["stable"] or not selection["stable"] or shift > .001:
                diagnostic["unstable_finalist"] = True
                selection = ref
    else:
        cached = []
        for isolated in (False, True):
            if reuse_controls:
                frame, seconds, stable = _cached(archive, screen, arm, k, splits, X, y, isolated)
                item = add(base, frame, seconds, stable)
            else:
                item = evaluate(base, "isolated_control" if isolated else "historical_control", isolated)
            item["role"] = "isolated" if isolated else "historical"
            cached.append(item)
        ref, control = cached
        strategies = [control] + [evaluate(dict(base, imbalance=strategy), strategy)
                                  for strategy in ("balanced","unweighted")]
        selection = choose(strategies, control)
        def second(p, label):
            return evaluate(dict(p, random_state=43, split_seed=42), label)
        repeat = second(selection["params"], "seed43")
        spread = abs(repeat["calibrated"]["log_loss"]-selection["calibrated"]["log_loss"])
        capped = any(e.get("epochs") == base["max_epochs"] for e in ledger
                     if e["context"].startswith(f"{arm}/{k}/"))
        capped |= any(e.get("epochs") == base["max_epochs"] for e in screen["fits"]["mlp"]
                      if e["candidate"] and e["context"].startswith(f"mlp_R2_outer{k}_"))
        diagnostic = dict(seed42=selection["id"], seed43=repeat["id"], seed_range=spread, reached_cap=capped)
        if spread > .002 or capped:
            alternative = evaluate(dict(selection["params"], hidden_layer_sizes=[8]), "width8")
            chosen = choose([selection, alternative], control)
            if chosen is alternative:
                repeat = second(chosen["params"], "width8_seed43")
            selection = chosen
        if not repeat["stable"] or not guard(repeat["calibrated"], ref["calibrated"]):
            diagnostic["second_seed_safeguard"] = "failed"
    trials = prior_trials+len(history)-(2 if arm == "mlp" else 0)
    if trials > hard["trials"]:
        raise RuntimeError("Registered proposal count exceeded")
    out = {}
    for role, item in (("ref", ref), ("new", selection)):
        inner = frames[item["id"]]
        cut = float(find_recall_threshold(inner.y, inner.calibrated, STAGE4_TARGET_RECALL))
        frame = scores(fit, ev, item["params"], arm == "mlp" and role=="new", f"{arm}/{k}/outer/{role}")
        _check(frame, X.index[ev], y[ev])
        out[role] = frame.assign(cut=cut, margin=frame.calibrated-cut)
    result = out["ref"].join(out["new"].drop(columns="y"), lsuffix="_ref", rsuffix="_new").assign(fold=k)
    fold = dict(outer=k, fitting_rows=len(fit), eval_rows=len(ev), trials=trials, history=history,
                reference=ref["id"], finalist=selection["id"], diagnostic=diagnostic,
                inner_minus_outer=selection["calibrated"]["log_loss"]-log_loss(result.y,result.calibrated_new),
                seconds=perf_counter()-started, paired=s._summary(result))
    return fold, result


def _bootstrap(frame, policy):
    """Tie-aware weighted AP/AUC and equal-width ECE on the same paired bootstrap draws."""
    y = frame.y.to_numpy()
    n = len(y)
    plans = []
    for side in ("ref", "new"):
        p = frame["calibrated_"+side].to_numpy()
        order = np.argsort(-p, kind="stable")
        ends = np.r_[np.flatnonzero(np.diff(p[order])), n-1]
        bins = np.searchsorted(np.linspace(0, 1, 11)[1:], p, side="left")
        q = np.clip(p, np.finfo(float).eps, 1-np.finfo(float).eps)
        plans.append((order, ends, bins, y-p, -np.where(y,np.log(q),np.log1p(-q))))
    draws = []
    for w in stratified_row_weights(y, frame.fold.to_numpy(), policy["replicates"], policy["seed"]):
        row = []
        for order, ends, bins, residual, loss in plans:
            total = np.cumsum(w[order])[ends]
            tp = np.cumsum((w*y)[order])[ends]
            fp = total-tp
            dtp = np.diff(np.r_[0,tp])
            ap = np.dot(dtp, tp/np.maximum(total,1))/tp[-1]
            auc = np.dot(np.diff(np.r_[0,fp]), tp-.5*dtp)/(float(tp[-1])*fp[-1])
            ece = np.abs(np.bincount(bins,weights=w*residual)).sum()/n
            row.append(np.array([w@loss/n, ap, auc, w@(residual**2)/n, ece]))
        draws.append(row[0]-row[1])
    alpha = policy["family_alpha"]/policy["primary_intervals"]
    draws = np.asarray(draws)
    ci = np.quantile(draws[:,0], [alpha/2,1-alpha/2]).tolist()
    secondary = dict(zip(["pr_auc","roc_auc","brier","ece"],
                         np.quantile(-draws[:,1:], [.025,.975], axis=0).T.tolist()))
    return ci, secondary


def _trace_lr(X, y, T, cellular, settings, budget, ledger):
    """Replay only the original PR 42 window LR designs; compare cap at fixed tolerance."""
    import warnings
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
    rows = np.arange(len(y))
    bank = s.tv.StateBank(X,y,T.day.to_numpy(),rows)
    base = settings["lr_kwargs"]
    results = []
    for win in s.tv.chronological_windows(T):
        fit = rows[T.day.to_numpy() < win["first_day"]]
        ev = rows[T.period_index.isin(win["period_indices"])]
        acc, acc_query = s.tv._accepted_encode(X,y,fit,fit,ev)
        past = s.tv.rule_states(bank,X,T,s.tv.PRIMARY,fit)
        frozen = s.tv._frozen(bank,X,win["first_day"],ev)
        for name, enc, query, keep in (("accepted_window",acc,acc_query,np.ones(len(fit),bool)),
                                       ("past_frozen",past,frozen,past["available"])):
            a,b = s.tv._scaled(s.tv._matrix(cellular,enc,fit)[keep],s.tv._matrix(cellular,query,ev))
            outcomes, models, probabilities = [], [], []
            configs = [(base["max_iter"],1e-4),(2*base["max_iter"],1e-4)]
            for cap,tol in configs:
                elapsed = sum(e["seconds"] for e in ledger)
                if len(ledger)>=budget["cap"] or elapsed>=budget["hours_max"]*3600:
                    raise RuntimeError("LR diagnosis budget exhausted")
                tick = perf_counter()
                model = LogisticRegression(**dict(base,max_iter=cap,tol=tol))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(a,y[fit][keep])
                for warning in caught:
                    warnings.warn(str(warning.message),warning.category)
                p = model.predict_proba(b)[:,1]
                info = dict(context=win["window"]+"/"+name, cap=cap, tolerance=tol,
                            condition=float(np.linalg.cond(a)) if np.linalg.matrix_rank(a)==a.shape[1] else None,
                            iterations=int(model.n_iter_[0]), coefficients=model.coef_[0].tolist(),
                            warnings=[str(w.message) for w in caught], log_loss=log_loss(y[ev],p),
                            seconds=perf_counter()-tick)
                ledger.append(info)
                outcomes.append(info)
                models.append(model.coef_[0])
                probabilities.append(p)
                if len(outcomes)==2 and any(issubclass(w.category,ConvergenceWarning) for w in caught):
                    configs.append((cap,2*tol))
            results.append(dict(fits=outcomes, max_coefficient_shift=float(np.max(abs(models[0]-models[1]))),
                                max_probability_shift=float(np.max(abs(probabilities[0]-probabilities[1])))))
    return results


def _endpoint(frame, folds, ledger, policy, arm):
    summary = s._summary(frame)
    ci, secondary = _bootstrap(frame,policy["uncertainty"])
    m = summary["calibrated"]
    stable = not any(e.get("warnings") for e in ledger if "/outer/new" in e["context"])
    stable &= not any(f["diagnostic"].get("unstable_finalist") for f in folds)
    seeds_supported = not any(f["diagnostic"].get("second_seed_safeguard") == "failed" for f in folds)
    supports = pd.crosstab(frame.fold,frame.y)
    verdict = reg.verdict(ci,.002,safeguards=stable and guard(m["candidate"],m["reference"]),
                          supported=seeds_supported and supports.shape==(5,2) and supports.min().min()>=20)
    times = {side:sum(e["seconds"] for e in ledger if "/outer/"+side in e["context"])
             for side in ("ref","new")}
    changed = any(f["reference"] != f["finalist"] for f in folds)
    prefer = changed and (arm=="mlp" or times["new"] <= .8*times["ref"])
    fold_benefits = [-f["paired"]["calibrated"]["delta"]["log_loss"] for f in folds]
    return dict(paired=summary, benefit=-m["delta"]["log_loss"], primary_interval=ci,
                secondary_candidate_minus_reference_95=secondary, verdict=verdict,
                fold_benefits=fold_benefits, fold_sd=float(np.std(fold_benefits,ddof=1)),
                matched_seconds=times, disposition="shortlist" if verdict=="improved" or
                (verdict=="comparable" and prefer) else "retain reference")


def run(train):
    start = perf_counter()
    design, screen = parent_receipt()
    X, labels = train.X_train, train.y_train
    if not X.index.is_unique or not X.index.equals(labels.index) or dict(train.identities) != screen["population"]:
        raise ValueError("Training population mismatch")
    y = labels.to_numpy(dtype=int)
    outer = s.FoldPlan.build(y,5,42).fold_id
    if s.fold_fingerprint(outer) != screen["population"]["shared_fold_fingerprint"]:
        raise ValueError("Outer fold fingerprint mismatch")
    T = s.audit.build_time_index(X)
    s.audit.require(s.audit.time_index_checks(X,T),"contact-day index")
    cellular = s.tv._quiet(s.LRFeatureEngineer()._add_cellular_downturn,X.copy()).cellular_downturn.to_numpy()
    settings = s.tv.accepted_settings()
    if rr.content_digest(settings) != rr.content_digest(screen["settings"]):
        raise ValueError("Accepted learner settings differ")
    run_id = rr.start_run(commit=3, root=reg.ROOT, notebook=reg.NOTEBOOK,
                          seeds={"split":42,"initialization_repeat":43,"bootstrap":4402},
                          code_files=(reg.NOTEBOOK,"feature_research/stage1_optimization.py",
                                      "feature_research/stage1_screens.py","blackbox_pipeline/models/mlp/estimator.py"))
    # Worst case per fold: LR seven proposals, one cap repeat and two outer maps;
    # MLP two new imbalance proposals, one seed repeat, one conditional width and repeat.
    # Imported Step 3A decisions are authoritative. Prediction and runtime reuse
    # additionally requires a matching numerical environment for the timing tie-break.
    def runtime_identity(env):
        return (env["platform"], env["python"], env["executable"],
                *(env["packages"][k] for k in ("numpy","scikit-learn","scipy")))
    reuse_controls = runtime_identity(screen["environment"]) == runtime_identity(run_id.environment)
    maximum = {"lr":5*(8*12+8)+30, "mlp":5*(5*12+8)+(0 if reuse_controls else 120)}
    for arm in maximum:
        hard = design["budgets"][arm.upper()]
        cost = screen["cost"][arm]
        if not reg.within_budget(hard,trials=10,fits=cost["base_fits"]+maximum[arm],
                                 hours=cost["fit_seconds"]/3600):
            raise RuntimeError("Mandatory work and outer reserve exceed budget")
    rr.write_run_record(run_id,"stage1_plan",dict(parent=PARENT,digest=screen["content_sha256"],
                        policy=reg.DIGEST,prior=screen["cost"],maximum_new_fits=maximum,reuse_step3a_controls=reuse_controls))
    historical = json.loads((rr.BANK_ROOT/settings["source"]).read_text(encoding="utf-8"))
    cuts = {arm: historical["evidence"][name]["stage4"]["sigmoid"]["threshold"]
            for arm,name in (("lr","glass_lr"),("mlp","blackbox_mlp"))}
    output, arms = dict(row_id=X.index.to_numpy(),y=y,fold=outer), {}
    with np.load(reg.ROOT/PARENT/screen["archive"]["file"],allow_pickle=False) as archive, threadpool_limits(1):
        for arm in ("lr","mlp"):
            prior = screen["cost"][arm]
            ledger, folds, tables = [], [], []
            budget = dict(design["budgets"][arm.upper()])
            budget["cap"] -= prior["base_fits"]
            hours_left = budget["hours_max"] - prior["fit_seconds"]/3600
            arm_start = perf_counter()
            for k in range(5):
                print(f"{arm.upper()}: outer fold {k+1}/5",flush=True)
                budget["hours_max"] = hours_left-(perf_counter()-arm_start-sum(e["seconds"] for e in ledger))/3600
                fold,table = _fold(arm,k,X,y,T,cellular,outer,settings,screen,archive,design,ledger,budget,reuse_controls)
                folds.append(fold)
                tables.append(table)
            pooled = pd.concat(tables).loc[X.index]
            _check(pooled,X.index,y)
            if not np.array_equal(pooled.fold,outer):
                raise ValueError("Producing folds differ")
            for side in ("ref","new"):
                pooled["frozen_margin_"+side] = pooled["calibrated_"+side]-cuts[arm]
            for col in pooled.columns.difference(["y","fold"]):
                output[arm+"_"+col] = pooled[col].to_numpy()
            endpoint = _endpoint(pooled,folds,ledger,design,arm)
            diagnostics = []
            if arm=="lr":
                budget["hours_max"] = hours_left-(perf_counter()-arm_start-sum(e["seconds"] for e in ledger))/3600
                diagnostics = _trace_lr(X,y,T,cellular,settings,budget,ledger)
            seconds = perf_counter()-arm_start
            if seconds>hours_left*3600:
                endpoint.update(verdict="inconclusive",disposition="retain reference")
            arms[arm] = dict(endpoint=endpoint, folds=folds, fits=ledger, pr42_window_checks=diagnostics,
                             cumulative_fits=prior["base_fits"]+len(ledger),
                             cumulative_maps=prior["calibration_maps"]+sum(e.get("calibration_fold")==3 for e in ledger),
                             cumulative_seconds=prior["fit_seconds"]+seconds)
    path = run_id.folder/ARCHIVE
    with path.open("xb") as file:
        np.savez_compressed(file,**output)
    return rr.write_run_record(run_id,NAME,dict(parent=PARENT,parent_digest=screen["content_sha256"],
               registration=screen["parent"],policy=reg.DIGEST,population=screen["population"],
               contract=screen["contract"]["accepted_contract"],screen_decisions=screen["random"],
               chronological_gates=screen["gates"],settings=settings,frozen_voter_cuts=cuts,arms=arms,archive_sha256=sha256_file(path),
               elapsed_seconds=perf_counter()-start,
               semantics="Ordered research outer OOF P(y=1). Sigmoid calibrated. Signed margin = calibrated "
                         "probability minus training-local inner OOF recall-0.70 cut. Historical ten-fold "
                         "predictions have different producers. No deployment settings selected."))


def read(run_id):
    report = rr.read_run_record(run_id,NAME,root=reg.ROOT)
    _, parent = parent_receipt()
    path = reg.ROOT/run_id/ARCHIVE
    if (report["parent"]!=PARENT or report["parent_digest"]!=parent["content_sha256"]
            or report["policy"]!=reg.DIGEST or sha256_file(path)!=report["archive_sha256"]):
        raise ValueError("Stage 1 optimization provenance mismatch")
    with np.load(path,allow_pickle=False) as arrays:
        idx = pd.Index(arrays["row_id"])
        y = arrays["y"]
        fold = s.FoldPlan.build(y,5,42).fold_id
        if (not np.array_equal(fold,arrays["fold"]) or
                s.fold_fingerprint(fold)!=report["population"]["shared_fold_fingerprint"]):
            raise ValueError("Archive fold mismatch")
        for arm in ("lr","mlp"):
            for side in ("ref","new"):
                def field(name):
                    return arrays[f"{arm}_{name}_{side}"]
                _check(pd.DataFrame(dict(raw=field("raw"),calibrated=field("calibrated"),y=y),index=idx),idx,y)
                if (not np.array_equal(field("margin"),field("calibrated")-field("cut")) or
                        not np.array_equal(field("frozen_margin"),field("calibrated")-report["frozen_voter_cuts"][arm])):
                    raise ValueError("Archive signed margin mismatch")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",metavar="RUN_ID")
    args = parser.parse_args()
    if args.verify:
        print(read(args.verify)["content_sha256"])
    else:
        from feature_research.training_side import draw_training_side
        print(run(draw_training_side(indices_only=True)))
