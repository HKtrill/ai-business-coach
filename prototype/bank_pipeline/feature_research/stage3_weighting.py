"""PR 44 Step 4B.1: matched balanced and unweighted Stage 3 training."""
import argparse
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, fbeta_score, log_loss, precision_score, recall_score

from feature_research import stage3_r5 as r5, stage3_r6 as r6
from upstream_regeneration.records import environment

R6_ID = "c4_20261128_223746"
R6_DIGEST = "191fa4f1942259f49018086f46267091fb235e2bffa6f5968b4c8addacd93d54"
LOCKS = ("campaign", "zero", "zero", "campaign", "zero")
NAME = "stage3_weighting"
FILES = (*r6.FILES, "feature_research/stage3_weighting.py", "shared/stage3/tuning.py")
MODES = ("balanced", "unweighted")
STREAMS = ("raw", "calibrated", "cut", "calibration_oof")


def check_environment(expected, actual):
    packages = ("numpy","pandas","scipy","scikit-learn","interpret","xgboost","joblib")
    if (any(actual[k] != expected[k] for k in ("python","os"))
            or any(actual["packages"][p] != expected["packages"][p] for p in packages)):
        raise ValueError("Numerical environment differs from the accepted control")


def parents():
    six = r6.read(R6_ID)  # includes R5, its five archives, frozen tables and all R6 locks
    five = r5.records.read_run_record(r6.PARENT,r5.NAME,root=r5.ROOT)
    if (six["content_sha256"] != R6_DIGEST or five["content_sha256"] != r6.DIGEST
            or tuple(f["choice"] for f in six["folds"]) != LOCKS
            or not all(f["results"][f["choice"]]["eligible"] for f in six["folds"])):
        raise ValueError("Step 4A evidence or interaction lock differs")
    for record in (five,six):
        check_environment(record["environment"],environment())
    return five,six


def contract_for(arm,k):
    shared = r5.contracts()["jed_alone"]
    return r6.design(shared, LOCKS[k]) if arm=="EBM" else shared


def control(five,k,arm,block,contract,settings):
    if arm=="EBM":
        return r6.reuse_locked(R6_ID,k,block,contract,settings)
    return r5.reuse_partition(five,k,arm,"jed_alone",block,settings,contract=contract)


def unit_weight_block(block):
    """Share the fitted features and row plans. Each estimator receives sample_weight=None."""
    return replace(block,tune_folds=[replace(f,w_tr=None) for f in block.tune_folds],
                   inner_folds=[[replace(f,w_tr=None) for f in group] for group in block.require_inner_folds()])


def score_metrics(rows, streams):
    """Mean of inner-validation fold scores, with genuine labels and common rows for each option."""
    reports = {}
    for scope, group in (("all",rows),("deferred",rows.loc[rows.deferred])):
        scores = {}
        for mode, stream in streams.items():
            by_fold = []
            for j, fold in group.groupby("fold",sort=True):
                y = fold.y.to_numpy()
                if np.unique(y).size != 2:
                    raise ValueError("Selection score requires both classes")
                p = stream["raw"][fold.index]
                by_fold.append(dict(fold=int(j), rows=len(y), positive=int(y.sum()),
                                    f2_at_half=fbeta_score(y,p>=.5,beta=2), log_loss=log_loss(y,p),
                                    average_precision=average_precision_score(y,p)))
            scores[mode] = dict(folds=by_fold, mean={m:np.mean([f[m] for f in by_fold]) for m in
                                                    ("f2_at_half","log_loss","average_precision")})
        order = {}
        for metric in scores["balanced"]["mean"]:
            a,b = [scores[m]["mean"][metric] for m in MODES]
            order[metric] = "tie" if a==b else MODES[int(b<a if metric=="log_loss" else b>a)]
        reports[scope] = dict(scores=scores, preferred=order)
    return reports


def decisions(rows, streams):
    flags = {m:s["raw"]>=s["cut"] for m,s in streams.items()}
    report = {}
    for scope, df in (("all",rows),("deferred",rows.loc[rows.deferred])):
        y, base, ix = df.y.to_numpy(), df.upstream.to_numpy(), df.index
        d = {}
        for mode in MODES:
            pred = flags[mode][ix]
            fixed = int(((base!=y)&(pred==y)).sum())
            broken = int(((base==y)&(pred!=y)).sum())
            s = streams[mode]
            d[mode] = dict(f2=fbeta_score(y,pred,beta=2), precision=precision_score(y,pred,zero_division=0),
                           recall=recall_score(y,pred), corrected=fixed, regressed=broken, net=fixed-broken,
                           raw_mean=s["raw"][ix].mean(),calibrated_mean=s["calibrated"][ix].mean(),
                           mean_absolute_calibration_shift=np.abs(s["calibrated"][ix]-s["raw"][ix]).mean())
        d["gross_weighting_flips"] = int(np.count_nonzero(flags["balanced"][ix]!=flags["unweighted"][ix]))
        report[scope] = d
    return report


def select(guards, benefit, margin, fit_times):
    if benefit is None:
        return "balanced", "inconclusive support"
    if not all(guards.values()):
        return "balanced", "safeguard failure"
    if benefit > margin:
        return "unweighted", "deferred-loss improvement"
    if benefit >= -margin and fit_times and fit_times["unweighted"] <= .8*fit_times["balanced"]:
        return "unweighted", "within margin and at least 20% lower matched fitting wall time"
    return "balanced", "retain reference at the registered margin"


def compare(arm, rows, balanced, unweighted, policy, original=None, floor=None, fit_times=None):
    streams = dict(balanced=balanced, unweighted=unweighted)
    if arm=="EBM":
        evidence = r6.evaluate(rows.rename(columns={"upstream":"lr_flag"}),balanced,unweighted,original,floor,policy)
    else:
        frame = rows.copy()
        for side,s in (("ref",balanced),("new",unweighted)):
            for field in ("raw","calibrated","cut"):
                frame[field+"_"+side] = s[field]
        evidence = r5.compare(frame,"XGB",policy)
    # R5's simplicity decision was for the feature replacement. Weighting keeps every term.
    if "scopes" in evidence:
        benefit = -evidence["scopes"]["deferred"]["calibrated"]["delta"]["log_loss"]
        for scope in evidence["scopes"].values():
            scope["inner_delta_sd"] = {space:{metric:float(np.std(
                [fold[space]["delta"][metric] for fold in scope["by_inner_fold"]],ddof=1))
                for metric in scope[space]["delta"]} for space in ("raw","calibrated")}
    else:
        benefit = None
    choice,reason = select(evidence.get("guards",{}), benefit, policy["rules"]["loss3"]["margin"],fit_times)
    for key in ("eligible","status","benefit"):
        evidence.pop(key,None)
    return dict(choice=choice,reason=reason,loss_benefit=benefit,evidence=evidence,matched_fit_seconds=fit_times,
                rankings=score_metrics(rows,streams) if "scopes" in evidence else None,
                decisions=decisions(rows,streams))


def shape_delta(reference, candidate):
    """Differences on identical supported grids, in centred raw log-odds units."""
    mains, pairs = {}, {}
    for term,a in reference["main"].items():
        b = candidate["main"][term]
        if not np.array_equal(a["grid"],b["grid"]):
            raise ValueError("Supported grid differs between weightings")
        if b["supported_points"]:
            mains[term] = dict(points=b["supported_points"],
                max_abs_mean_change=float(np.max(np.abs(np.subtract(b["mean"],a["mean"])))),
                mean_fold_sd_change=float(np.mean(np.subtract(b["sd"],a["sd"]))))
        else:
            mains[term] = dict(points=0)
    if set(reference["pairs"])!=set(candidate["pairs"]):
        raise ValueError("Interaction identity differs between weightings")
    for term,a in reference["pairs"].items():
        b = candidate["pairs"][term]
        if not np.array_equal(a["cells"],b["cells"]) or not np.array_equal(a["counts"],b["counts"]):
            raise ValueError("Supported pair cells differ")
        pairs[term] = dict(cells=len(b["counts"]),
                           max_abs_mean_change=np.max(np.abs(np.subtract(b["mean"],a["mean"]))) if len(b["counts"]) else None,
                           ablations={m:[e for e in obj["ablations"] if e["term"]==term]
                                      for m,obj in zip(MODES,(reference,candidate))})
    return dict(main=mains, pairs=pairs, decay={m:obj["decay"] for m,obj in zip(MODES,(reference,candidate))},
                raw_link_errors={m:obj["raw_link_errors"] for m,obj in zip(MODES,(reference,candidate))})


def run():
    start = perf_counter()
    five,six = parents()
    policy = r5.registration.policy()
    settings = five["binding"]["settings"]
    train = r5.draw_training_side(indices_only=True)
    X,y = train.X_train,train.y_train
    receipt = r5.parents()["upstream_baselines"]
    tables,_ = r5.historical(train,receipt)
    frozen = r5.baseline.inputs.baseline_records.require_passed(receipt["upstream_run"],"run_record")
    upstream = {arm:tables[arm].stage1_proba.to_numpy()>=frozen["evidence"]["stage1"][role]["threshold"]
                for arm,role in (("EBM","stage1.lr"),("XGB","stage1.mlp"))}
    clock = r6.audit.build_time_index(X)
    initial = {"EBM":(six["cumulative_ebm_fits"],six["cumulative_ebm_seconds"]),
               "XGB":(five["cost"]["XGB"]["base_fits"],five["cost"]["XGB"]["seconds"])}
    seconds = dict.fromkeys(r5.ARMS,(perf_counter()-start)/2)
    if list(r5.ROOT.glob("c4_*/weighting_plan.json")):
        raise RuntimeError("Previous weighting attempt found; reconcile its costs before repeating fits")
    plan = dict(policy=r5.registration.DIGEST,r5=r6.DIGEST,r6=R6_DIGEST,initial=initial,settings=settings,
                fits_per_arm=60,balanced="n_fit/(2*n_class) on each fit",unweighted="sample_weight=None",
                objectives={"EBM":"log_loss","XGB":"binary:logistic"},inner_metric_space="raw, unweighted validation",
                primary="calibrated deferred log-loss",cut="raw nested F2 cut from calibration subfolds")
    rid = r5.records.start_run(commit=4,root=r5.ROOT,notebook=r5.registration.NOTEBOOK,code_files=FILES,
                               seeds=dict(split=42,bootstrap=policy["uncertainty"]["seed"]))
    r5.records.write_run_record(rid,"weighting_plan",plan)
    ledgers = {arm:[] for arm in r5.ARMS}
    folds, archives = [], {}
    try:
        for k,(pool,_) in enumerate(r5.FoldPlan.build(y,5,42)):
            tick = perf_counter()
            block = r5.make_block(X.iloc[pool],y.iloc[pool],r5.contracts())
            unit = unit_weight_block(block)
            shared_seconds = (perf_counter()-tick)/2
            arms, arrays = {}, dict(row_id=X.index[pool].to_numpy())
            for arm in r5.ARMS:
                tick = perf_counter()
                seconds[arm] += shared_seconds
                budget = policy["budgets"][arm]
                reserve = (budget["expected"]-initial[arm][0]-60)*budget["hours_estimate"]*3600/budget["expected"]
                deadline = tick + 3600*budget["hours_max"]-initial[arm][1]-seconds[arm]-reserve
                try:
                    c = contract_for(arm,k)
                    base = control(five,k,arm,block,c,settings[arm])
                    if len(ledgers[arm])+12>60 or initial[arm][0]+60+40>budget["cap"]:
                        raise RuntimeError("Insufficient weighting budget")
                    print(f"Weighting partition {k+1}/5: {arm}, twelve unweighted fits", flush=True)
                    new,meta = r5.fit_option(unit,arm,c,settings[arm],ledgers[arm],deadline,
                                             context=dict(outer=k,arm=arm,weighting="unweighted"))
                    rows = pd.DataFrame(dict(y=y.iloc[pool].to_numpy(),fold=block.tune_plan.fold_id,
                        deferred=tables[arm].route.iloc[pool].eq("uncertain").to_numpy(),upstream=upstream[arm][pool]))
                    original = None
                    floor = None
                    if arm=="EBM":
                        original = r5.reuse_partition(five,k,arm,"baseline",block,settings[arm],contract=r5.contracts()["baseline"])
                        floor = five["folds"][k]["arms"][arm]["step5a"]["floor"]
                    parent_meta = (six["folds"][k]["metadata"][LOCKS[k]] if arm=="EBM"
                                   else five["folds"][k]["metadata"]["XGB_jed_alone"])
                    parent_ledger = six["ledger"] if arm=="EBM" else five["ledger"]["XGB"]
                    offset = parent_meta["first_ledger_index"]
                    prior = parent_ledger[offset:offset+12]
                    current = ledgers[arm][-12:]
                    if len(prior)!=12 or any(a["ids"]!=b["ids"] or a["rows"]!=b["rows"]
                                             for a,b in zip(prior,current,strict=True)):
                        raise ValueError("Balanced and unweighted producer rows differ")
                    timing = {m:sum(e["seconds"] for e in entries) for m,entries in zip(MODES,(prior,current))}
                    result = compare(arm,rows,base,new,policy,original,floor,timing)
                    if arm=="EBM":
                        result["shapes"] = shape_delta(six["folds"][k]["shapes"][LOCKS[k]],
                                                       r6.describe(block,clock.iloc[pool],c,new))
                    result.update(contract=c,balanced_gates=parent_meta["gate"],unweighted_fit=meta)
                    arms[arm] = result
                    arrays.update({arm+"_"+field:v for field,v in new.items()})
                    if perf_counter()>=deadline:
                        raise RuntimeError("Weighting time allowance exhausted")
                finally:
                    seconds[arm] += perf_counter()-tick
            path = rid.folder/f"weighting_fold{k}.npz"
            with path.open("xb") as f:
                np.savez_compressed(f,**arrays)
            archives[path.name] = r5.sha256_file(path)
            folds.append(dict(outer=k,block_sha256=block.block_fingerprint,arms=arms))
    except (Exception,KeyboardInterrupt) as exc:
        r5.records.write_run_record(rid,"weighting_incomplete",dict(reason=str(exc),ledgers=ledgers,
                                    seconds=seconds,archives=archives,initial=initial))
        raise
    cost = {a:dict(fits=len(ledgers[a]),seconds=seconds[a],cumulative_fits=initial[a][0]+len(ledgers[a]),
                   cumulative_seconds=initial[a][1]+seconds[a],remaining_fits=policy["budgets"][a]["cap"]-initial[a][0]-len(ledgers[a]),
                   remaining_seconds=3600*policy["budgets"][a]["hours_max"]-initial[a][1]-seconds[a]) for a in r5.ARMS}
    return r5.records.write_run_record(rid,NAME,dict(plan=r5.records.content_digest(plan),folds=folds,
                                       cost=cost,ledgers=ledgers,archives=archives))


def read(run_id):
    five,six = parents()
    plan = r5.records.read_run_record(run_id,"weighting_plan",root=r5.ROOT)
    result = r5.records.read_run_record(run_id,NAME,root=r5.ROOT)
    check_environment(result["environment"],environment())
    if (plan["policy"]!=r5.registration.DIGEST or plan["r5"]!=r6.DIGEST or plan["r6"]!=R6_DIGEST
            or plan["settings"]!=five["binding"]["settings"] or result["plan"]!=plan["content_sha256"]
            or len(result["folds"])!=5 or result["code"]["files_sha256_lf"]!=plan["code"]["files_sha256_lf"]):
        raise ValueError("Weighting plan or producer identity differs")
    policy = r5.registration.policy()
    for arm in r5.ARMS:
        spent = result["cost"][arm]
        prior = six["cumulative_ebm_fits"] if arm=="EBM" else five["cost"][arm]["base_fits"]
        if (len(result["ledgers"][arm])!=60 or spent["fits"]!=60 or spent["cumulative_fits"]!=prior+60
                or spent["remaining_fits"]!=policy["budgets"][arm]["cap"]-prior-60):
            raise ValueError("Weighting fit accounting differs")
    for k,f in enumerate(result["folds"]):
        path = r5.ROOT/run_id/f"weighting_fold{k}.npz"
        if (f["outer"]!=k or f["block_sha256"]!=five["folds"][k]["block_sha256"]
                or r5.sha256_file(path)!=result["archives"][path.name]):
            raise ValueError("Weighting fold or archive mismatch")
        with np.load(path,allow_pickle=False) as new, np.load(r5.ROOT/r6.PARENT/f"r5_fold{k}.npz",allow_pickle=False) as base:
            if not np.array_equal(new["row_id"],base["row_id"]):
                raise ValueError("Weighting row identity mismatch")
            if set(f["arms"])!=set(r5.ARMS):
                raise ValueError("Incomplete weighting arms")
            for arm,d in f["arms"].items():
                expected = select(d["evidence"].get("guards",{}),d["loss_benefit"],
                                  policy["rules"]["loss3"]["margin"],d["matched_fit_seconds"])
                if (d["choice"],d["reason"])!=expected:
                    raise ValueError("Weighting selection did not reproduce")
                if d["contract"]!=r5.records._canonical(contract_for(arm,k)) or d["choice"] not in MODES:
                    raise ValueError("Unexpected weighting contract or selection")
                entries = result["ledgers"][arm][12*k:12*(k+1)]
                if any(e["fit_no"]!=j or e["context"]!=dict(outer=k,arm=arm,weighting="unweighted")
                       or any(w["numerical"] for w in e["warnings"]) for j,e in enumerate(entries)):
                    raise ValueError("Invalid unweighted producer ledger")
                for key in STREAMS:
                    v = new[arm+"_"+key]
                    mask = base["calibration_fold"]>=0 if key=="calibration_oof" else np.ones(len(base["y"]),bool)
                    if (v.shape!=mask.shape or not np.array_equal(np.isnan(v),~mask)
                            or not np.isfinite(v[mask]).all() or (v[mask]<0).any() or (v[mask]>1).any()):
                        raise ValueError("Invalid unweighted OOF stream")
    return result


def reuse(run_id,k,arm,block,contract,settings,weighting):
    """Return a verified fixed-setting stream, with its exact weighting supplied by the caller."""
    if weighting not in MODES:
        raise ValueError("Unknown weighting")
    result = read(run_id)
    for path in FILES:
        if path!=r5.registration.NOTEBOOK and r5.file_sha256_lf(r5.baseline.inputs.BANK_ROOT/path)!=result["code"]["files_sha256_lf"][path]:
            raise ValueError(f"Weighting implementation changed: {path}")
    five = r5.records.read_run_record(r6.PARENT,r5.NAME,root=r5.ROOT)
    balanced = control(five,k,arm,block,contract,settings)
    if weighting=="balanced":
        return balanced
    path = r5.ROOT/run_id/f"weighting_fold{k}.npz"
    with np.load(path,allow_pickle=False) as archive:
        return {key[len(arm)+1:]:archive[key] for key in archive.files if key.startswith(arm+"_")}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",metavar="RUN_ID")
    args = parser.parse_args()
    if args.verify:
        report = read(args.verify)
        print(report["content_sha256"],report["cost"])
        for f in report["folds"]:
            print(f["outer"],{a:d["choice"] for a,d in f["arms"].items()})
    else:
        print(run())
