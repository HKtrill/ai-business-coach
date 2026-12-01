"""PR 44 Step 4B.2. Registered Stage 3 proposal screens and locked outer endpoints."""
import argparse
from contextlib import contextmanager
from math import ceil
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from feature_research import stage3_weighting as wt
from feature_research.stage3_weighting import r5, r6
from shared.stage3.data import FeatureCleaner
from upstream_regeneration.records import file_sha256_lf

NAME = "stage3_optimization"
PARENT = "c4_20261129_091953"
DIGEST = "40d141469643e385af409bc10f464b3a8608bdf0d79fa12325ec7a978c3ff2d8"
FILES = (*wt.FILES, "feature_research/stage3_optimization.py")
METRICS = ("f2_at_half", "log_loss", "average_precision")


def parents():
    weighting = wt.read(PARENT)
    if weighting["content_sha256"] != DIGEST:
        raise ValueError("Unaccepted weighting receipt")
    five = r5.records.read_run_record(r6.PARENT,r5.NAME,root=r5.ROOT)
    for k,f in enumerate(weighting["folds"]):
        for arm,d in f["arms"].items():
            expected = "unweighted" if arm=="XGB" and k==4 else "balanced"
            if d["choice"]!=expected or d["contract"]!=r5.records._canonical(wt.contract_for(arm,k)):
                raise ValueError("Unexpected Stage 3 fitting-local lock")
    return five,weighting


def proposals(arm,settings):
    p = settings["params"]
    if arm=="EBM":
        defaults = r5.EBMFactory([]).build(p).get_params()
        changes = [("learning_rate",p["learning_rate"]/2),("max_rounds",p["max_rounds"]*2),
                   ("outer_bags",ceil(defaults["outer_bags"]/2)),("max_bins",ceil(p["max_bins"]/2)),
                   ("min_samples_leaf",defaults["min_samples_leaf"]*2),
                   ("smoothing_rounds",ceil(defaults["smoothing_rounds"]/2))]
    else:
        changes = [("early_stopping",True),("max_depth",max(1,p["max_depth"]-1)),
                   ("learning_rate",p["learning_rate"]/2),("subsample",.8),("colsample_bytree",.8),
                   ("reg_lambda",p["reg_lambda"]*2)]
    result = {}
    for key,value in [("control",None),*changes]:
        params,extra = dict(p),{}
        if key in p:
            params[key] = value
        elif key not in ("control","early_stopping"):
            extra[key] = value
        result[key] = dict(params=params,extra=extra,stop=key=="early_stopping")
    return result


def row_digest(index):
    return r5.baseline.nested._digest(index.to_frame(index=False))


def encode(raw, y, query, features):
    pipeline = r5.EBMFeaturePipeline(features=features)
    cleaner = FeatureCleaner(True,True)
    train = cleaner.fit_transform(pipeline.fit_transform(raw.copy(),y))
    ev = cleaner.transform(pipeline.transform(query.copy()))
    if not train.index.equals(raw.index) or not ev.index.equals(query.index):
        raise ValueError("Feature row order changed")
    return train,ev


class StoppedXGB(r5.XGBEstimator):
    """Select a count on an independently engineered 15% split, then use the family refitter."""
    def __init__(self,raw,deadline,probes,context,**fixed):
        super().__init__(**fixed)
        self.raw,self.deadline,self.probes,self.context = raw,deadline,probes,context

    def fit(self,params,X,y,sample_weight=None):
        from xgboost import XGBClassifier
        from xgboost.callback import TrainingCallback

        deadline = self.deadline
        class Deadline(TrainingCallback):
            def after_iteration(self,model,epoch,evals_log):
                if perf_counter()>=deadline:
                    raise TimeoutError("Stopping-probe deadline")
                return False
        tr,va = train_test_split(np.arange(len(y)),test_size=.15,stratify=y,random_state=self.random_state)
        source = self.raw.loc[X.index]
        a,b = encode(source.iloc[tr],y.iloc[tr],source.iloc[va],list(X))
        cap = 2*params["n_estimators"]
        probe = XGBClassifier(**dict(self.normalize_params(params),n_estimators=cap),objective="binary:logistic",
                              tree_method="hist",eval_metric="logloss",early_stopping_rounds=20,callbacks=[Deadline()],
                              random_state=self.random_state,n_jobs=self.n_jobs)
        entry = dict(context=self.context,fit_rows=len(tr),stop_rows=len(va),stop_positive=int(y.iloc[va].sum()),
                     fit_ids=row_digest(a.index),stop_ids=row_digest(b.index),refit_ids=row_digest(X.index),cap=cap)
        if perf_counter()>=self.deadline:
            raise TimeoutError("Stopping-probe deadline")
        self.probes.append(entry)
        with r5.numerical_warnings(entry,"stopping"):
            probe.fit(a,y.iloc[tr],sample_weight=None if sample_weight is None else
                      r5.BalancedWeights.balanced(y.iloc[tr]).vector,eval_set=[(b,y.iloc[va])],verbose=False)
        count = int(probe.best_iteration)+1
        entry.update(selected=count,observed=probe.get_booster().num_boosted_rounds(),stop_loss=float(probe.best_score))
        if perf_counter()>=self.deadline:
            raise TimeoutError("Locked-count refit deadline")
        model = super().fit(dict(params,n_estimators=count),X,y,sample_weight)
        if model.get_booster().num_boosted_rounds()!=count:
            raise ValueError("XGBoost refit differs from selected count")
        return model


def meter_for(arm,proposal,contract,settings,raw,deadline,ledger,probes,context):
    fixed = {k:settings["config"][k] for k in ("random_state","n_jobs")}
    if arm=="EBM":
        factory = r5.EBMFactory(contract["pairs"],extra_params=proposal["extra"],**fixed)
    elif proposal["stop"]:
        factory = StoppedXGB(raw,deadline,probes,context,**fixed)
    else:
        factory = r5.XGBEstimator(**fixed)
    return r5.Meter(factory,contract,ledger,deadline,context)


def mapping(cfg,s,y,raw):
    cal = r5.Stage3Calibrator(cfg["calibration_method"],cfg["ece_threshold"],cfg["ece_bins"],
                              cfg["force_calibration"],cfg["random_state"])
    gate = bool(cal.force or r5.calculate_ece(y,s,cal.ece_bins)>cal.ece_threshold)
    mapped = cal._apply(cal._fit_mapper(s,y),raw) if gate else raw.copy()
    if not np.isfinite(mapped).all() or (mapped<0).any() or (mapped>1).any():
        raise ValueError("Invalid calibrated probability")
    return mapped,gate


def selector(cfg):
    return r5.F2ThresholdSelector(beta=cfg["beta"],low=cfg["threshold_low"],high=cfg["threshold_high"],
                                  steps=cfg["threshold_steps"])


def screen(block,meter,proposal,contract,cfg):
    names,params = contract["features"],proposal["params"]
    gen = r5.OOFGenerator(meter,block.tune_plan)
    raw = gen.generate(r5.simp._subset(block.tune_folds,names),params,score_test=False).proba
    inner,_ = gen.generate_inner([r5.simp._subset(g,names) for g in block.inner_folds],params)
    mapped,gates = raw.copy(),[]
    for j,(tr,va) in enumerate(block.tune_plan):
        with r5.numerical_warnings(meter.ledger[j],"calibration"):
            mapped[va],gate = mapping(cfg,inner[j,tr],block.y_train.iloc[tr],raw[va])
        gates.append(gate)
    cuts = selector(cfg).select_nested(block.y_train,raw,block.tune_plan,inner)["per_row"]
    return dict(raw=raw,calibrated=mapped,cut=cuts,**meter.shape_models),gates


def comparison(rows,ref,new):
    frame = rows.copy()
    for side,stream in (("ref",ref),("new",new)):
        for key in ("raw","calibrated","cut"):
            frame[key+"_"+side] = stream[key]
    return frame


def assess(frame,arm):
    summaries = {s:r5._summary(rows) for s,rows in (("all",frame),("deferred",frame.loc[frame.deferred]))}
    guards = {}
    for scope,m in summaries.items():
        d = m["calibrated"]["delta"]
        guards[scope] = bool(d["pr_auc"]>=-.01 and d["brier"]<=.002 and m["calibrated"]["candidate"]["ece"]<=.05
                             and (scope!="all" or d["roc_auc"]>=-.005))
    streams = {m:{field:frame[field+"_"+side].to_numpy() for field in ("raw","calibrated","cut")}
               for m,side in zip(wt.MODES,("ref","new"))}
    decisions = wt.decisions(frame.reset_index(drop=True),streams)
    feature = {}
    if arm=="EBM":
        tol = r5.simp.TOL
        net = decisions["deferred"]
        floor = net["balanced"]["net"]+tol["net_abstain_share"]*summaries["deferred"]["rows"]
        lower = r5.temporal.delong_paired(frame.y.to_numpy(),frame.raw_ref.to_numpy(),frame.raw_new.to_numpy())["ci_low"]
        d = summaries["all"]["raw"]["delta"]
        f2delta = decisions["all"]["unweighted"]["f2"]-decisions["all"]["balanced"]["f2"]
        guards["feature"] = bool(lower>=tol["roc_auc_lower"] and d["roc_auc"]>=tol["roc_auc"] and
                                 d["pr_auc"]>=tol["pr_auc"] and f2delta>=tol["nested_f2"] and net["unweighted"]["net"]>=floor)
        feature = dict(net_floor=floor,raw_auc_lower=lower,nested_f2_delta=f2delta)
    for d in decisions.values():
        d["reference"],d["candidate"] = d.pop("balanced"),d.pop("unweighted")
        d["gross_flips"] = d.pop("gross_weighting_flips")
    return dict(scopes=summaries,guards=guards,feature=feature,decisions=decisions)


def inner_choice(trials,margin):
    eligible = [name for name,t in trials.items() if t["eligible"]]
    if not eligible:
        # Preserve the inherited design for the matched endpoint, but bar promotion.
        return dict.fromkeys(METRICS,None),"control"
    winners = {m:min(eligible,key=lambda n:trials[n]["metrics"][m]*(1 if m=="log_loss" else -1)) for m in METRICS}
    candidates = [n for n in trials if n in eligible and (n=="control" or n in winners.values())]
    best = min(trials[n]["loss"] for n in candidates)
    tied = [n for n in candidates if trials[n]["loss"]<=best+margin]
    # Features/terms are identical here. A 20% measured saving breaks a practical tie.
    first = min(tied,key=list(trials).index)
    fast = min(tied,key=lambda n:trials[n]["seconds"])
    choice = fast if trials[fast]["seconds"]<=.8*trials[first]["seconds"] else first
    return winners,choice


def populations(train):
    receipt = r5.parents()["upstream_baselines"]
    tables,_ = r5.historical(train,receipt)
    upstream = r5.baseline.inputs.baseline_records.require_passed(receipt["upstream_run"],"run_record")["evidence"]["stage1"]
    roles = {"EBM":"stage1.lr","XGB":"stage1.mlp"}
    return {arm:pd.DataFrame(dict(y=table.y, deferred=table.route.eq("uncertain"),
                upstream=table.stage1_proba>=upstream[roles[arm]]["threshold"],historical_raw=table.stage3_raw,
                historical_calibrated=table.stage3_proba)) for arm,table in tables.items()}


def supported(rows,nfolds):
    counts = pd.crosstab(rows.fold,rows.y).reindex(index=range(nfolds),columns=[0,1],fill_value=0)
    return bool(counts.min().min()>=20)


def endpoint(frame,arm,locks,policy):
    paired = assess(frame,arm)
    served = frame.loc[frame.deferred]
    enough = supported(served,5)
    ci = secondary = None
    if enough:
        with threadpool_limits(1,user_api="blas"):
            ci,secondary = r5._bootstrap(served,policy["uncertainty"])
    inner_pass = all(t[arm]["trials"][t[arm]["choice"]]["eligible"] for t in locks)
    verdict = r5.registration.verdict(ci,policy["rules"]["loss3"]["margin"],
        safeguards=inner_pass and all(paired["guards"].values()),supported=enough)
    folds = []
    for k,part in frame.groupby("fold"):
        s = r5._summary(part.loc[part.deferred])
        t = locks[k][arm]
        selected = t["trials"][t["choice"]]
        inner = selected["loss"]
        outer_all = r5._summary(part)
        gaps = {scope:{space:{m:selected["original_reference"]["scopes"][scope][space]["candidate"][m]-v
                              for m,v in outer[space]["candidate"].items()} for space in ("raw","calibrated")}
                for scope,outer in (("all",outer_all),("deferred",s))}
        folds.append(dict(fold=int(k),all_rows=outer_all,deferred=s,metric_gaps=gaps,
                          inner_minus_outer=inner-s["calibrated"]["candidate"]["log_loss"],
                          benefit=-s["calibrated"]["delta"]["log_loss"]))
    # Both candidate arms remove the historical NSD dependency on the shared feature block.
    with threadpool_limits(1,user_api="blas"):
        all_ci,all_secondary = r5._bootstrap(frame,dict(policy["uncertainty"],primary_intervals=1))
    return dict(paired=paired,folds=folds,all_row_loss_ci95=all_ci,all_row_secondary_ci95=all_secondary,fold_benefit_sd=np.std([f["benefit"] for f in folds],ddof=1),
                benefit=-paired["scopes"]["deferred"]["calibrated"]["delta"]["log_loss"],primary_ci=ci,
                secondary_delta_ci95=secondary,supported=enough,inner_safeguards=inner_pass,verdict=verdict,
                disposition="shortlist" if verdict in ("improved","comparable") else "retain reference")


def shared_contract_handoff(endpoints):
    """Apply the outer prerequisite; full-training joint selection belongs to the later handoff."""
    both = all(endpoints[arm]["disposition"] == "shortlist" for arm in r5.ARMS)
    return dict(revision="jed_alone", both_outer_procedures_qualified=both,
                disposition=("eligible for full-training joint selection" if both else "defer shared revision"),
                production_contract=None)


def run():
    preflight = perf_counter()
    policy = r5.registration.policy()
    five,weighting = parents()
    train = r5.draw_training_side(indices_only=True)
    X,y = train.X_train,train.y_train
    tables = populations(train)
    clock = r6.audit.build_time_index(X)
    split = r5.FoldPlan.build(y,5,42)
    configs = r5.contracts()
    settings = five["binding"]["settings"]
    designs = {a:proposals(a,s) for a,s in settings.items()}
    prior = weighting["cost"]
    if list(r5.ROOT.glob("c4_*/optimization_plan.json")):
        raise RuntimeError("Existing optimization attempt: verify its receipt or reconcile its costs before refitting")
    plan = dict(policy=r5.registration.DIGEST,settings=settings,parents=[r6.DIGEST,wt.R6_DIGEST,DIGEST],proposals=designs,
                order={a:list(d) for a,d in designs.items()},seed=42,locks=[{
                    a:dict(contract=wt.contract_for(a,k),weighting=f["arms"][a]["choice"]) for a in r5.ARMS}
                    for k,f in enumerate(weighting["folds"])],prior=prior,
                metrics=list(METRICS), directions=["maximize","minimize","maximize"],
                ranking="Mean raw metric across three inner frozen-deferral folds, registered order on exact ties. "
                        "Among eligible metric winners and control use calibrated deferred loss, margin, matched time, order.",
                stopping=dict(fraction=.15,patience=20,cap_multiplier=2,metric="unweighted validation logloss"),
                screening_fits={"EBM":360,"XGB":420},outer_reserved_each=40,
                outer_new={"EBM":[10,10],"XGB":[10,15]},outer_calibration="Reuse exact three-producer OOF scores",
                unsupported_search="If no proposal passes, evaluate the inherited lock and retain the reference.",
                outer_fold_fp=r5.simp._fold_fp(split.fold_id),row_ids=row_digest(X.index))
    if plan["outer_fold_fp"]!=r5.parents()["upstream_baselines"]["population"]["shared_fold_fingerprint"]:
        raise ValueError("Unexpected outer folds")
    for arm in r5.ARMS:
        if prior[arm]["cumulative_fits"]+plan["screening_fits"][arm]+40+5>policy["budgets"][arm]["expected"]:
            raise ValueError("Planned fits exceed registered expectation")
    rid = r5.records.start_run(commit=4,root=r5.ROOT,notebook=r5.registration.NOTEBOOK,code_files=FILES,
                               seeds={"split":42,"bootstrap":policy["uncertainty"]["seed"]})
    r5.records.write_run_record(rid,"optimization_plan",plan)
    ledgers = {a:[] for a in r5.ARMS}
    probes = []
    seconds = dict.fromkeys(r5.ARMS,(perf_counter()-preflight)/2)
    locks,hashes = [],{}
    @contextmanager
    def allowance(arm,outer=False):
        tick = perf_counter()
        b = policy["budgets"][arm]
        reserved = 0 if outer else 40*b["hours_estimate"]*3600/b["expected"]
        deadline = tick+b["hours_max"]*3600-prior[arm]["cumulative_seconds"]-seconds[arm]-reserved
        try:
            if tick>=deadline:
                raise TimeoutError("Registered time exhausted")
            yield deadline
            if perf_counter()>=deadline:
                raise TimeoutError("Registered time exhausted")
        finally:
            seconds[arm] += perf_counter()-tick
    try:
        for k,(pool,_) in enumerate(split):
            tick = perf_counter()
            local = X.iloc[pool]
            block = r5.make_block(local,y.iloc[pool],configs)
            shared = (perf_counter()-tick)/2
            fold,arrays = {},dict(row_id=local.index.to_numpy())
            for arm in r5.ARMS:
                seconds[arm] += shared
                with allowance(arm) as deadline:
                    lock = plan["locks"][k][arm]
                    c,mode = lock["contract"],lock["weighting"]
                    base = wt.reuse(PARENT,k,arm,block,c,settings[arm],mode)
                    original = r5.reuse_partition(five,k,arm,"baseline",block,settings[arm],contract=configs["baseline"])
                    use = block if mode=="balanced" else wt.unit_weight_block(block)
                    rows = tables[arm].iloc[pool].reset_index(drop=True).assign(fold=block.tune_plan.fold_id)
                    if not supported(rows.loc[rows.deferred],3):
                        raise ValueError("Insufficient fitting-local deferral support")
                    trials,streams = {},{}
                    for name,proposal in designs[arm].items():
                        if name=="control":
                            out = base
                            timing = weighting["folds"][k]["arms"][arm]["matched_fit_seconds"][mode]
                            gates = weighting["folds"][k]["arms"][arm]
                            gates = gates["balanced_gates"] if mode=="balanced" else gates["unweighted_fit"]["gate"]
                        else:
                            print(f"Partition {k+1}/5 {arm}: {name}",flush=True)
                            charged = len(ledgers[arm]) + (len(probes) if arm=="XGB" else 0)
                            cost = 24 if proposal["stop"] else 12
                            if charged+cost>plan["screening_fits"][arm]:
                                raise RuntimeError("Screen exceeds reserved fit allowance")
                            ledger = []
                            context = dict(phase="inner",fold=k,option=name,arm=arm)
                            meter = meter_for(arm,proposal,c,settings[arm],local,deadline,ledger,probes,context)
                            try:
                                out,gates = screen(use,meter,proposal,c,settings[arm]["config"])
                            finally:
                                ledgers[arm].extend(ledger)
                            if len(ledger)!=12:
                                raise ValueError("Unmatched proposal fitting cost")
                            timing = sum(e["seconds"] for e in ledger)
                        result = assess(comparison(rows,original,out),arm)
                        same = assess(comparison(rows,base,out),arm)
                        ranks = wt.score_metrics(rows,dict(balanced=base,unweighted=out))
                        trials[name] = dict(metrics=ranks["deferred"]["scores"]["unweighted"]["mean"],
                            raw_scores={s:v["scores"]["unweighted"] for s,v in ranks.items()},
                            eligible=all(result["guards"].values()) and all(same["guards"][s] for s in ("all","deferred")),
                            loss=result["scopes"]["deferred"]["calibrated"]["candidate"]["log_loss"],
                            original_reference=result,locked_control=same,gates=gates,seconds=timing)
                        streams[name] = out
                    winners,choice = inner_choice(trials,policy["rules"]["loss3"]["margin"])
                    fold[arm] = dict(winners=winners,choice=choice,trials=trials,contract=c,weighting=mode,
                                     fit_ids=row_digest(local.index),feature_block=block.block_fingerprint)
                    survivors = [n for n in trials if n in ("control",choice,*winners.values())]
                    for name in survivors:
                        pair = comparison(rows,base,streams[name])
                        with threadpool_limits(1,user_api="blas"):
                            ci,other = r5._bootstrap(pair.loc[pair.deferred],
                                                     dict(policy["uncertainty"],primary_intervals=1))
                        trials[name]["locked_control_deferred_ci95"] = dict(loss_benefit=ci,
                                                                            secondary_delta=other)
                    if arm=="EBM":
                        fold[arm]["shapes"] = {name:r6.describe(block,clock.iloc[pool],c,streams[name])
                                               for name in survivors}
                    # These three-fold raw OOF scores belong to exactly this pool, design and seed.
                    for side,out in (("ref",original),("new",streams[choice])):
                        arrays[arm+"_"+side] = out["raw"]
            path = rid.folder/f"stage3_lock{k}.npz"
            with path.open("xb") as f:
                np.savez_compressed(f,**arrays)
            hashes[path.name] = r5.sha256_file(path)
            locks.append(fold)
        lock_record = dict(parent=DIGEST,plan=r5.records.content_digest(plan),locks=locks,archives=hashes.copy())
        r5.records.write_run_record(rid,"stage3_finalists",lock_record)
        outputs = {a:df.assign(fold=split.fold_id) for a,df in tables.items()}
        seen = np.zeros(len(y),dtype=int)
        outer_meta = []
        for k,(pool,held) in enumerate(split):
            local,target = X.iloc[pool],y.iloc[pool]
            if len(np.intersect1d(pool,held)):
                raise ValueError("Outer row overlap")
            seen[held] += 1
            path = rid.folder/f"stage3_lock{k}.npz"
            if r5.sha256_file(path)!=hashes[path.name]:
                raise ValueError("Locked calibration archive changed")
            with np.load(path,allow_pickle=False) as archive:
                if not np.array_equal(archive["row_id"],local.index):
                    raise ValueError("Outer calibration rows differ")
                for arm in r5.ARMS:
                    with allowance(arm,outer=True) as deadline:
                        locked = locks[k][arm]
                        if locked["contract"]["features"]!=configs["jed_alone"]["features"]:
                            raise ValueError("Independent outer shared contract mismatch")
                        for side in ("ref","new"):
                            ref = side=="ref"
                            c = configs["baseline"] if ref else locked["contract"]
                            name = "control" if ref else locked["choice"]
                            proposal = designs[arm][name]
                            cfg = settings[arm]["config"]
                            mode = "balanced" if ref else locked["weighting"]
                            # Use the identical full-pool feature pipeline as make_block, including its column order.
                            union = list(dict.fromkeys(v for design in configs.values() for v in design["features"]))
                            a,b = encode(local,target,X.iloc[held],union)
                            a,b = a[c["features"]],b[c["features"]]
                            charged = len(ledgers[arm])+(len(probes) if arm=="XGB" else 0)
                            if prior[arm]["cumulative_fits"]+charged+1+int(proposal["stop"])>policy["budgets"][arm]["cap"]:
                                raise RuntimeError("Registered outer fit cap exhausted")
                            ledger = []
                            context = dict(phase="outer",fold=k,arm=arm,side=side,option=name)
                            meter = meter_for(arm,proposal,c,settings[arm],local,deadline,ledger,probes,context)
                            try:
                                model = meter.fit(proposal["params"],a,target,
                                    None if mode=="unweighted" else r5.BalancedWeights.balanced(target).vector)
                                raw = meter.positive_proba(model,b)
                                calibration = archive[arm+"_"+side]
                                with r5.numerical_warnings(ledger[0],"outer calibration"):
                                    mapped,gate = mapping(cfg,calibration,target,raw)
                                    cut = selector(cfg).select(target,calibration,keep_sweep=False).threshold
                            finally:
                                ledgers[arm].extend(ledger)
                            outer_meta.append(dict(**context,fit_ids=row_digest(local.index),eval_ids=row_digest(b.index),
                                calibration_sha=r5.baseline.nested._array_digest(calibration),gate=gate,cut=cut,
                                terms=list(model.term_names_) if arm=="EBM" else None,raw_link_error=meter.max_error))
                            for key,v in (("raw",raw),("calibrated",mapped),("cut",cut),("flag",raw>=cut),
                                          ("margin",raw-cut)):
                                outputs[arm].loc[b.index,key+"_"+side] = v
        if not np.all(seen==1):
            raise ValueError("Incomplete or duplicated outer predictions")
        arrays = dict(row_id=y.index.to_numpy(),y=y.to_numpy(),fold=split.fold_id)
        endpoints = {}
        for arm,df in outputs.items():
            with allowance(arm,outer=True):
                if df.isna().any().any():
                    raise ValueError("Missing outer scores")
                endpoints[arm] = endpoint(df.reset_index(drop=True),arm,locks,policy)
                for field in df.columns.difference(["y","fold"]):
                    arrays[arm+"_"+field] = df[field].to_numpy(dtype=bool if field.startswith("flag_") else None)
        path = rid.folder/"stage3_outer_oof.npz"
        with path.open("xb") as f:
            np.savez_compressed(f,**arrays)
        hashes[path.name] = r5.sha256_file(path)
    except (Exception,KeyboardInterrupt) as exc:
        r5.records.write_run_record(rid,"optimization_incomplete",dict(status="inconclusive",reason=str(exc),
                                    ledgers=ledgers,stopping=probes,seconds=seconds,archives=hashes))
        raise
    cost = {}
    for a in r5.ARMS:
        count = len(ledgers[a])+(len(probes) if a=="XGB" else 0)
        cost[a] = dict(incremental=count,cumulative=prior[a]["cumulative_fits"]+count,seconds=seconds[a],
                       cumulative_seconds=prior[a]["cumulative_seconds"]+seconds[a])
    return r5.records.write_run_record(rid,NAME,dict(plan=r5.records.content_digest(plan),
        finalists=r5.records.content_digest(lock_record),outer=outer_meta,endpoints=endpoints,cost=cost,
        ledgers=ledgers,stopping=probes,archives=hashes,streams={k:r5.baseline.nested._array_digest(v)
        for k,v in arrays.items()},shared_contract=shared_contract_handoff(endpoints),
        full_training=policy["nesting"]["handoff"]))


def read(run_id):
    five,weighting = parents()
    plan,locks,result = [r5.records.read_run_record(run_id,name,root=r5.ROOT) for name in
                         ("optimization_plan","stage3_finalists",NAME)]
    policy = r5.registration.policy()
    wt.check_environment(result["environment"],wt.environment())
    if (plan["parents"]!=[r6.DIGEST,wt.R6_DIGEST,DIGEST] or plan["policy"]!=r5.registration.DIGEST
            or plan["content_sha256"]!=result["plan"] or locks["plan"]!=result["plan"]
            or locks["content_sha256"]!=result["finalists"] or len(locks["locks"])!=5
            or plan["code"]["files_sha256_lf"]!=result["code"]["files_sha256_lf"]):
        raise ValueError("Stage 3 plan or lock identity differs")
    for filename in FILES:
        if filename!=r5.registration.NOTEBOOK and file_sha256_lf(r5.baseline.inputs.BANK_ROOT/filename)!=result["code"]["files_sha256_lf"][filename]:
            raise ValueError(f"Stage 3 implementation differs: {filename}")
    train = r5.draw_training_side(indices_only=True)
    tables = populations(train)
    y = train.y_train
    splits = r5.FoldPlan.build(y,5,42)
    path = r5.ROOT/run_id
    for filename,digest in result["archives"].items():
        if r5.sha256_file(path/filename)!=digest:
            raise ValueError(f"Changed archive: {filename}")
    with np.load(path/"stage3_outer_oof.npz",allow_pickle=False) as a:
        if ({key:r5.baseline.nested._array_digest(a[key]) for key in a.files}!=result["streams"]
                or not np.array_equal(a["row_id"],y.index) or not np.array_equal(a["y"],y)
                or not np.array_equal(a["fold"],splits.fold_id)):
            raise ValueError("Outer stream identity mismatch")
        for arm in r5.ARMS:
            designs = proposals(arm,five["binding"]["settings"][arm])
            if designs!=plan["proposals"][arm] or list(designs)!=plan["order"][arm]:
                raise ValueError("Changed registered proposals")
            for key,col in (("deferred","deferred"),("upstream","upstream"),("historical_raw","historical_raw"),
                            ("historical_calibrated","historical_calibrated")):
                if not np.array_equal(a[arm+"_"+key],tables[arm][col]):
                    raise ValueError("Frozen upstream stream mismatch")
            ledger = result["ledgers"][arm]
            actual = len(ledger)+(len(result["stopping"]) if arm=="XGB" else 0)
            if (len(ledger)!=370 or result["cost"][arm]["incremental"]!=actual
                    or result["cost"][arm]["cumulative"]!=weighting["cost"][arm]["cumulative_fits"]+actual
                    or any(w["numerical"] for e in ledger for w in e["warnings"])):
                raise ValueError("Invalid fit accounting or unresolved warning")
            probes = result["stopping"] if arm=="XGB" else []
            expected_probes = (60+sum(f[arm]["choice"]=="early_stopping" for f in locks["locks"])) if arm=="XGB" else 0
            if (len(probes)!=expected_probes or any(not 1<=p["selected"]<=p["observed"]<=p["cap"]
                    or any(w["numerical"] for w in p["warnings"]) for p in probes)):
                raise ValueError("Stopping accounting or iteration mismatch")
            for k,(pool,held) in enumerate(splits):
                lock = locks["locks"][k][arm]
                # Record JSON sorts dictionary keys. Restore registered list order for ties.
                trials = {key:lock["trials"][key] for key in plan["order"][arm]}
                winners,choice = inner_choice(trials,policy["rules"]["loss3"]["margin"])
                if (winners!=lock["winners"] or choice!=lock["choice"] or
                        lock["weighting"]!=weighting["folds"][k]["arms"][arm]["choice"] or
                        lock["contract"]!=r5.records._canonical(wt.contract_for(arm,k))):
                    raise ValueError("Stage 3 finalist did not reproduce")
                filename = f"stage3_lock{k}.npz"
                if result["archives"][filename]!=locks["archives"][filename]:
                    raise ValueError("Finalist archive binding differs")
                with np.load(path/filename,allow_pickle=False) as inner:
                    if not np.array_equal(inner["row_id"],y.index[pool]):
                        raise ValueError("Calibration pool differs")
                    for side in ("ref","new"):
                        meta, = [m for m in result["outer"] if m["arm"]==arm and m["fold"]==k and m["side"]==side]
                        raw,cal,cut,flag,signed = (a[f"{arm}_{field}_{side}"][held] for field in
                                                  ("raw","calibrated","cut","flag","margin"))
                        source = inner[arm+"_"+side]
                        cfg = five["binding"]["settings"][arm]["config"]
                        mapped,gate = mapping(cfg,source,y.iloc[pool],raw)
                        threshold = selector(cfg).select(y.iloc[pool],source,keep_sweep=False).threshold
                        expected_c = r5.contracts()["baseline"] if side=="ref" else lock["contract"]
                        if arm=="EBM" and (not r5.simp._terms_ok(meta["terms"],expected_c) or meta["raw_link_error"]>1e-8):
                            raise ValueError("Outer EBM explanations differ")
                        if (meta["eval_ids"]!=row_digest(y.index[held]) or meta["fit_ids"]!=row_digest(y.index[pool])
                                or meta["calibration_sha"]!=r5.baseline.nested._array_digest(source)
                                or not np.array_equal(mapped,cal) or gate!=meta["gate"] or not np.all(cut==threshold)
                                or not np.array_equal(raw-cut,signed) or not np.array_equal(raw>=cut,flag)):
                            raise ValueError("Outer mapping, operating point or fit boundary differs")
            fields = {key[len(arm)+1:]:a[key] for key in a.files if key.startswith(arm+"_")}
            replay = endpoint(pd.DataFrame(dict(fields,y=a["y"],fold=a["fold"])),arm,locks["locks"],policy)
            if r5.records.content_digest(replay)!=r5.records.content_digest(result["endpoints"][arm]):
                raise ValueError("Independent outer statistics or disposition did not reproduce")
    if (result["shared_contract"] != shared_contract_handoff(result["endpoints"])
            or result["full_training"] != policy["nesting"]["handoff"]):
        raise ValueError("Shared feature-contract handoff differs from the registered joint rule")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",metavar="RUN_ID")
    args = parser.parse_args()
    if args.verify:
        report = read(args.verify)
        print(report["content_sha256"],report["cost"])
        for arm,e in report["endpoints"].items():
            print(arm,e["benefit"],e["primary_ci"],e["verdict"],e["disposition"])
        print("Shared jed_alone revision:", report["shared_contract"]["disposition"])
    else:
        print(run())
