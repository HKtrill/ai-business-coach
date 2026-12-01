"""PR 44 Step 5B.1: score the two locked reference procedures on training-side outer folds."""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from multiprocessing import get_context
import os
import subprocess
from time import perf_counter
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd

from feature_research import holdout_producers as producers, router_r4 as r4
from feature_research import research_records as records, upstream_registration as reg
from glass_pipeline.glass_router.pipeline.glass_router_pipeline import ILPRuleSelector, RuleGenerator
from shared.pinned_artifacts import sha256_file
from shared.stage2.obligations import RoutingCounts, observe_routing, pool_counts
from sklearn.ensemble import RandomForestClassifier
from stage1_calibration.evidence import stratified_row_weights
from stage2_crossfit import runner, evidence as E

R4_RUN = "c5_20261129_152711"
R3_DIGEST = "18ae7c40e27c9138910c0b35385581db2b705a5cf623debf94710e14ef01abc0"
R4_DIGEST = "13b061be5177f1dfbb7dfc72f03fbb338852904fde4c98f1421afd0b77e1d8d1"
NAME = "router_outer"
FILES = (*r4.FILES, "feature_research/router_outer.py", "feature_research/holdout_producers.py",
         "stage2_crossfit/evidence.py", "shared/stage2/obligations.py")


def get(run_id, name):
    result = records.read_run_record(run_id, name, root=reg.ROOT)
    if result["run"]["run_id"] != run_id:
        raise ValueError("Mismatched receipt run")
    return result


def handoff(*, verify_files=False):
    summary = r4.read(R4_RUN)  # Includes R3 and the corrected per-attempt cost reconciliation.
    binding = summary["binding"]
    if (summary["content_sha256"] != R4_DIGEST or binding["parent"] != R3_DIGEST
            or binding["contract"] != r4.r3.bc.FROZEN_BINNING_SHA256
            or binding["settings"] != runner.settings_record(runner.primary_settings("fold_label_excluded"))):
        raise ValueError("Changed accepted R3/R4 handoff")
    base, _ = r4.r3.parents()
    src = r4.r3.baseline.inputs
    manifest = src.BANK_ROOT / src.PINS_FILE
    if sha256_file(manifest) != base["pr39"][src.PINS_FILE]:
        raise ValueError("Changed PR 39 manifest")
    pins = src.read_pins(manifest)["files"]
    if any(pins[key]["sha256"] != digest for key, digest in binding["pins"].items()):
        raise ValueError("Changed router artifact identity")
    if verify_files:
        for key in binding["pins"]:
            pin = pins[key]
            src.read_verified(src.PinnedFile(key,pin["path"],pin["sha256"],pin["bytes"]),src.BANK_ROOT)
    rf0 = get(R4_RUN, "r4_blackbox0")["result"]
    fold0 = {o["parameter"]: {p: o["counts"][p]["routed_rows"]-rf0["reference_counts"][p]["routed_rows"]
                              for p in ("pass1","pass2")} for o in rf0["options"]}
    return summary, base, fold0


def cost_limits(arm):
    return (dict(fits=2, selections=14, phases=28, forests=12) if arm == "glass"
            else dict(fits=1, selections=0, phases=0, forests=37))


def reserve(arm, used, prior):
    budget = prior["binding"]["prior_cost"][r4.r3.ARMS[r4.ARMS.index(arm)]]["policy"]
    limits = cost_limits(arm)
    old = prior["costs"][arm]
    caps = dict(fits=(old["complete_fits"], budget["cap"]))
    if arm == "glass":
        caps.update(selections=(old["selection_attempts"],budget["selection_attempt_cap"]),
                    phases=(old["cbc_phases"],budget["cbc_phase_cap"]))
    else:
        caps["forests"] = (old["forest_fits"],budget["forest_fit_cap"])
    remaining = budget["hours_max"]*3600-prior["seconds"][arm]-used["seconds"]
    if remaining <= 0 or any(base+used[key]+limits[key] > cap for key,(base,cap) in caps.items()):
        raise RuntimeError("Insufficient cumulative router budget")
    return dict(limits=limits, seconds=remaining)


def identities(rules):
    return [[r.rule_id, sorted(r.segment)] for r in rules]


def check_rule_routes(rules, masks, state):
    if masks.dtype != np.bool_ or masks.shape != (2 * len(rules), len(state)):
        raise ValueError("Invalid independent rule masks")
    issued = np.full(len(state), "uncertain", dtype="U9")
    seen = np.zeros(len(state), dtype=bool)
    for rule, matches, first in zip(rules, masks[::2], masks[1::2]):
        if not np.array_equal(first, matches & ~seen):
            raise ValueError("Invalid first-issued rule order")
        issued[first] = rule["route"]
        seen |= matches
    if not np.array_equal(issued, state):
        raise ValueError("Saved rule evidence differs from independent routes")


def fit_worker(run, tag, arm, k, X, y, target, start):
    if (not X.index.is_unique or not X.index.equals(y.index) or not target.index.is_unique
            or len(X.index.intersection(target.index)) or r4.r3.label_fingerprint(X.index,y) != start["fit_fp"]
            or list(target.index) != start["eval_ids"]):
        raise ValueError("Invalid fit/evaluation boundary")
    cfg = runner.primary_settings("fold_label_excluded")
    lock = start["lock"]
    if (lock["outer"] != k or lock["contract"] != r4.r3.bc.FROZEN_BINNING_SHA256
            or lock["glass"] != "unrestricted" or lock["rf"] != "PR35 reference" or lock["combined"]
            or records.content_digest(runner.settings_record(cfg)) != lock["settings_sha256"]):
        raise ValueError("Outer fit settings differ from lock")
    cost = Counter()
    events = []
    limits = start["limits"]

    def debit(key):
        if cost[key] >= limits[key]:
            raise RuntimeError(f"{tag}: {key} reservation exhausted")
        cost[key] += 1
        # Durable debit before entering a solver/forest, including on process timeout.
        with (run.folder/(tag+"_debits.bin")).open("ab") as stream:
            stream.write(key.encode("ascii")+b"\0")

    def record(suffix, **data):
        return records.write_run_record(run, tag+"_"+suffix, data)

    def watch(cls, name, key=None):
        original = getattr(cls, name)

        @wraps(original)
        def measured(obj, *args, **kwargs):
            if key:
                debit(key)
            event = dict(call=name, fit=cost["fits"])
            if name == "select_rules":
                pool = kwargs["evaluated_rules"]
                event.update(pool_size=len(pool), pool_sha256=records.content_digest(dict(rules=identities(pool))),
                             passes=kwargs["passes"])
            events.append(event)
            t = perf_counter()
            try:
                value = original(obj, *args, **kwargs)
                if name == "generate_candidates":
                    event.update(generated=len(value), beam_sha256=records.content_digest(dict(rules=identities(value))))
                if name == "_solve_phase":
                    event.update(state=value[0], solver=value[2])
                if name == "select_rules":
                    event["ordered"] = {p: identities(value[p+"_rules"]) for p in kwargs["passes"]}
                return value
            finally:
                event["seconds"] = perf_counter()-t
                if name == "select_rules":
                    # Each completed selector survives a later stalled or interrupted phase.
                    name_on_disk = f"selection{cost['selections']}"
                    record(name_on_disk, event=event, report=getattr(obj,"selection_report_",None))
                    event["receipt"] = name_on_disk
        return patch.object(cls, name, measured)

    def glass_fit():
        debit("fits")
        record(f"attempt{cost['fits']}", fit_fp=start["fit_fp"], lock=start["lock"])
        return runner.fit_glass_fold(X,y,target,cfg.glass_config,cfg.rf_params,random_state=42,
            glass_rf_model=cfg.ranker["glass_rf_model"],rule_logger=runner.RuleLogger(enabled=False),
            inner_features=cfg.glass_inner_features)

    audit, rules = {}, []
    details = {}
    with warnings.catch_warnings(record=True) as caught, ExitStack() as stack:
        warnings.simplefilter("always")
        try:
            stack.enter_context(watch(RandomForestClassifier if arm == "glass" else r4.ForestTrainer,"fit","forests"))
            if arm == "glass":
                stack.enter_context(watch(RuleGenerator,"generate_candidates"))
                stack.enter_context(watch(ILPRuleSelector,"select_rules","selections"))
                stack.enter_context(watch(ILPRuleSelector,"_solve_phase","phases"))
                fitted = glass_fit()
                model, score = fitted.glass, fitted.X_va_eng
                audit = E.glass_fold_evidence(model,fitted.X_tr_eng,y,fold=k,heldout_index=target.index,
                                              inner_features=fitted.inner_features)
                record("original", audit=audit)
                def reproduce():
                    repeat = glass_fit().glass
                    record("repeated", reports=repeat.selection_reports())
                    return repeat
                runner.document_unproven(audit, reproduce)
            else:
                debit("fits")
                record("attempt1", fit_fp=start["fit_fp"], lock=start["lock"])
                fit_bins, score = runner.engineer_features(X,target,y)
                model = runner.RFRouter(cfg.rf_config_factory())
                provider = runner._rf_fit(model,fit_bins,X,y,start["split_fp"],cfg)
                audit = E.rf_fold_evidence(model,fit_bins,y,fold=k,heldout_index=target.index,inner_features=provider)
            if list(score.columns) != r4.r3.RF_FEATURES_BINARY or not score.index.equals(target.index):
                raise ValueError("Changed ordered evaluation bins or rows")
            status = runner.fit_status(audit,cfg)
            details["status"] = status
            if not status["accepted"]:
                raise ValueError(f"Outer scoring blocked by fit status: {status}")
            gate = runner.preflight_checks({"arms":{audit["arm"]:{**audit,"fit_status":status}}},
                remainder_min_size=(cfg.glass_config.remainder_min_size if arm == "glass"
                                    else cfg.rf_config_factory().remainder_min_size), protocol=cfg.protocol)
            details["fit_checks"] = gate
            details["fit_obligations"] = {p:E._check(p,audit["counts"][p],cfg.contract).to_dict()
                                          for p in ("pass1","pass2")}
            if not gate["passed"] or not audit["isolation"]["inner_features_match_the_fit"]:
                raise ValueError("Invalid G13 fit boundary")
            _, conf, state = model.predict(score)
            frame = producers.routes(target.index,state,conf,model.training_base_rate)
            arrays = {key: frame[key].to_numpy(dtype=str if key=="route" else float) for key in frame}
            arrays["row"] = target.index.to_numpy(dtype=np.int64)
            if arm == "glass":
                rules, arrays["matches"] = producers.rules(model,fitted.X_tr_eng,y,score)
                for rule in rules:
                    rule["segment"] = sorted(rule["segment"])
                check_rule_routes(rules, arrays["matches"], state)
            path = run.folder/(tag+".npz")
            with path.open("xb") as stream:
                np.savez_compressed(stream, **arrays)
            details.update(status=status, rules=rules, streams=sha256_file(path),
                           eval_bins=r4.frame_fingerprint(score))
        except Exception as exc:
            if hasattr(exc, "partial_fold_fit"):
                details["partial_reports"] = exc.partial_fold_fit.glass.selection_reports()
            details["failure"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record("fit", audit=audit, debits=sha256_file(run.folder/(tag+"_debits.bin")), cost={k:cost[k] for k in limits}, events=events,
                   warnings=[dict(category=w.category.__name__, message=str(w.message)) for w in caught],
                   **details)


def metrics(counts, contract):
    report = observe_routing(counts,contract).to_dict()
    report["decisions_by_class"] = {
        state: {"positive":positive, "negative":rows-positive}
        for state,rows,positive in (("pass1",counts.pass1_rows,counts.pass1_positives),
                                    ("pass2",counts.pass2_rows,counts.pass2_positives),
                                    ("uncertain",counts.abstain_rows,counts.abstain_positives))}
    return report


def summarize(frame, contract, policy):
    groups = list(frame.groupby("fold",sort=True))
    if [k for k,_ in groups] != list(range(5)) or not frame.index.is_unique:
        raise ValueError("Incomplete paired outer folds")
    counts = [RoutingCounts.from_decisions(g.route,g.y) for _,g in groups]
    supported = all(min(c.positives,c.rows-c.positives)>=20 for c in counts)
    pooled = metrics(pool_counts(counts),contract)
    endpoints = {}
    u = policy["uncertainty"]
    # Reference and finalist alias the exact same issued stream. Their difference
    # is zero for every possible paired draw; resample once for absolute coverage.
    routes = frame.route.to_numpy()
    masks = [(routes==p) for p in ("pass1","pass2")]
    draws = [[w[m].sum()/len(w) for m in masks] for w in stratified_row_weights(
        frame.y.to_numpy(),frame.fold.to_numpy(),u["replicates"],u["seed"])] if supported else []
    guards = pooled["all_satisfied"] or None
    if any(r["status"] == "violated" for r in pooled["results"]):
        guards = False
    disposition = reg.verdict((0.,0.),policy["rules"]["route"]["margin"],safeguards=guards,supported=supported)
    for i,p in enumerate(("pass1","pass2")):
        endpoints[p] = dict(effect=0., per_fold_effect=[0.]*5, effect_sd=0.,
            paired_interval=[0.,0.] if supported else None, level=1-u["family_alpha"]/u["primary_intervals"],
            absolute_coverage_95=np.quantile(np.asarray(draws)[:,i],[.025,.975]).tolist() if supported else None,
            fold_coverage_sd=float(np.std([getattr(c,p+"_rows")/c.rows for c in counts],ddof=1)),
            margin=policy["rules"]["route"]["margin"], supported=supported,
            disposition=disposition)
    return dict(folds=[metrics(c,contract) for c in counts], pooled=pooled,endpoints=endpoints,new_fold_violations=0)


def stop(run, tag, elapsed, reason):
    evidence = {p.name:sha256_file(p) for p in run.folder.glob(tag+"_*") if p.is_file()}
    records.write_run_record(run,tag+"_stop",dict(elapsed=elapsed,reason=reason,evidence=evidence))


def terminate(job):
    if os.name == "nt":
        killed = subprocess.run(["taskkill","/PID",str(job.pid),"/T","/F"], check=False)
        if killed.returncode and job.is_alive():
            killed.check_returncode()
    else:
        job.terminate()
    job.join()


def run(train):
    prior, base, fold0 = handoff(verify_files=True)
    X,y = train.X_train,train.y_train
    side = r4.r3.bc.BD.stage2_side(X,y)
    pop = base["population"]
    if (dict(train.identities)!=pop or not X.index.is_unique or not X.index.equals(y.index)
            or r4.r3.label_fingerprint(X.index,y)!=pop["train_label_fingerprint"]
            or side.fold_fingerprint!=pop["shared_fold_fingerprint"]):
        raise ValueError("Changed training population or fold plan")
    run = records.start_run(commit=5,root=reg.ROOT,notebook=reg.NOTEBOOK,code_files=FILES,seeds={"split":42,"bootstrap":4402})
    guard = reg.ROOT/"router_outer_starting"
    with guard.open("x") as stream:
        stream.write(run.run_id)
    try:
        if list(reg.ROOT.glob("c5_*/outer_plan.json")):
            raise RuntimeError("An outer run already started; reconcile its reservations and attempts before recovery")
        records.write_run_record(run,"outer_plan",dict(parent=R4_DIGEST,r3=R3_DIGEST,policy=reg.DIGEST,
            population=pop,locks=prior["folds"],prior_cost=prior["costs"],prior_seconds=prior["seconds"],
            rf_fold0_deltas=fold0, eval_ids=[list(X.index[va]) for _,va in side.folds]))
    finally:
        guard.unlink()
    used = {a:dict.fromkeys((*cost_limits(a),"seconds"),0) for a in r4.ARMS}
    for k,(tr,va) in enumerate(side.folds):
        for arm in r4.ARMS:
            tag = f"outer_{arm}{k}"
            start = dict(**reserve(arm,used[arm],prior),lock=prior["folds"][k], fit_fp=r4.r3.label_fingerprint(X.index[tr],y.iloc[tr]),
                         eval_ids=list(X.index[va]),split_fp=pop["router_split_fingerprint"])
            records.write_run_record(run,tag+"_start",start)
            t = perf_counter()
            job = get_context("spawn").Process(target=fit_worker,args=(run,tag,arm,k,X.iloc[tr],y.iloc[tr],X.iloc[va],start))
            job.start()
            try:
                job.join(max(0.,start["seconds"]-(perf_counter()-t)))
            except KeyboardInterrupt:
                try:
                    if job.is_alive():
                        terminate(job)
                finally:
                    stop(run,tag,perf_counter()-t,"interrupted")
                raise
            if job.is_alive():
                try:
                    terminate(job)
                finally:
                    stop(run,tag,perf_counter()-t,"timeout")
                raise RuntimeError(f"{tag} timed out; retain the reservation")
            elapsed = perf_counter()-t
            if job.exitcode or elapsed>start["seconds"]:
                stop(run,tag,elapsed,f"exit {job.exitcode} or deadline exceeded")
                raise RuntimeError(f"{tag} stopped; retain attempt receipts for reconciliation")
            fit = get(run.run_id,tag+"_fit")
            for key,val in fit["cost"].items():
                used[arm][key] += val
            used[arm]["seconds"] += elapsed
            records.write_run_record(run,tag+"_finish",dict(fit=fit["content_sha256"],elapsed=elapsed))
    with (run.folder/"outer_labels.npz").open("xb") as stream:
        np.savez_compressed(stream,row=X.index.to_numpy(dtype=np.int64),y=y.to_numpy(dtype=int),fold=side.fold_id)
    labels = sha256_file(run.folder/"outer_labels.npz")
    frames, verified, sources = replay(run.run_id,prior,base,labels,fold0)
    if used != verified:
        raise ValueError("Outer accounting differs from attempts")
    return records.write_run_record(run,NAME,dict(**statistical_summary(frames),parent=R4_DIGEST,labels=labels,work=used,sources=sources,
        cumulative=cumulative(prior,used),
        procedure="reference and finalist share each verified outer producer",
        production=None, ablations="unavailable; no ablation producers fitted"))


def statistical_summary(frames):
    contract = runner.primary_settings("fold_label_excluded").contract
    summaries = {a:summarize(f,contract,reg.policy()) for a,f in frames.items()}
    matched = pd.crosstab(frames["glass"].route,frames["blackbox"].route).reindex(
        index=producers.STATES,columns=producers.STATES,fill_value=0)
    return dict(summaries=summaries, matched_route_counts=matched.to_dict(orient="index"))


def cumulative(prior, used):
    totals = {}
    for arm, work in used.items():
        total = dict(prior["costs"][arm])
        total["complete_fits"] += work["fits"]
        total["selection_attempts"] += work["selections"]
        total["cbc_phases"] += work["phases"]
        total["ranker_fits" if arm == "glass" else "forest_fits"] += work["forests"]
        total["m3_repeats"] += work["fits"] - 5
        total["seconds"] = prior["seconds"][arm] + work["seconds"]
        budget = reg.policy()["budgets"][r4.r3.ARMS[r4.ARMS.index(arm)]]
        total["remaining"] = dict(fits=budget["cap"]-total["complete_fits"],
                                  seconds=budget["hours_max"]*3600-total["seconds"])
        for count, limit in (("cbc_phases","cbc_phase_cap"),("selection_attempts","selection_attempt_cap"),
                             ("forest_fits","forest_fit_cap")):
            if limit in budget:
                total["remaining"][count] = budget[limit]-total[count]
        totals[arm] = total
    return totals


def replay(run_id, prior, base, labels, fold0):
    """Reconstruct the ordered OOF tables and ledger exclusively from verified receipts."""
    root = reg.ROOT/run_id
    sources = {}

    def receipt(name):
        data = get(run_id,name)
        sources[name] = data["content_sha256"]
        return data

    plan = receipt("outer_plan")
    pop = base["population"]
    if sha256_file(root/"outer_labels.npz") != labels:
        raise ValueError("Changed outer labels")
    with np.load(root/"outer_labels.npz",allow_pickle=False) as data:
        idx = pd.Index(data["row"])
        y = pd.Series(data["y"],index=idx)
        side = r4.r3.bc.BD.stage2_side(pd.DataFrame(index=idx),y)
        if (not idx.is_unique or not np.array_equal(data["fold"],side.fold_id)
                or r4.r3.label_fingerprint(idx,y) != pop["train_label_fingerprint"]
                or side.fold_fingerprint != pop["shared_fold_fingerprint"]):
            raise ValueError("Invalid recorded outer population")
    expected = dict(parent=R4_DIGEST,r3=R3_DIGEST,policy=reg.DIGEST,population=pop,locks=prior["folds"],
                    prior_cost=prior["costs"],prior_seconds=prior["seconds"],rf_fold0_deltas=fold0,
                    eval_ids=[list(idx[va]) for _,va in side.folds])
    if records.content_digest(expected) != plan["content_sha256"]:
        raise ValueError("Outer plan differs from accepted locks")
    cfg = runner.primary_settings("fold_label_excluded")
    frames = {}
    used = {}
    bins = {}
    for arm in r4.ARMS:
        work = dict.fromkeys((*cost_limits(arm),"seconds"),0)
        pieces = []
        for k,(tr,va) in enumerate(side.folds):
            tag = f"outer_{arm}{k}"
            lock = prior["folds"][k]
            fp = r4.r3.label_fingerprint(idx[tr],y.iloc[tr])
            start = receipt(tag+"_start")
            reserved = dict(**reserve(arm,work,prior),lock=lock,fit_fp=fp,eval_ids=list(idx[va]),
                            split_fp=pop["router_split_fingerprint"])
            if records.content_digest(reserved) != start["content_sha256"]:
                raise ValueError("Invalid outer reservation")
            fit, finish = receipt(tag+"_fit"), receipt(tag+"_finish")
            audit = fit["audit"]
            status = runner.fit_status(audit,cfg)
            if (not status["accepted"] or E.to_json_safe(status) != fit["status"] or "failure" in fit
                    or audit["train_label_fingerprint"] != fp or audit["fold"] != k
                    or audit["inner_feature_pathway"]["pathway"] != "fold_label_excluded"
                    or finish["fit"] != fit["content_sha256"] or not 0 <= finish["elapsed"] <= start["seconds"]):
                raise ValueError("Invalid outer fit or completion")
            if bins.setdefault(k,fit["eval_bins"]) != fit["eval_bins"]:
                raise ValueError("Arms scored different bins")
            repeat = False
            if arm == "glass":
                original = receipt(tag+"_original")["audit"]
                if original != {key:v for key,v in audit.items() if key != E.M3_KEY}:
                    raise ValueError("Original GLASS evidence differs")
                keys = E.unproven_selections(original)
                repeat = bool(keys)
                if repeat and E.m3_record(keys,receipt(tag+"_repeated")["reports"]) != audit[E.M3_KEY]:
                    raise ValueError("M3 evidence differs")
            for j in range(1,2+repeat):
                if receipt(tag+f"_attempt{j}")["content_sha256"] != records.content_digest(dict(fit_fp=fp,lock=lock)):
                    raise ValueError("Changed outer attempt")
            for event in fit["events"]:
                if event["call"] == "select_rules":
                    saved = receipt(tag+"_"+event["receipt"])
                    if saved["event"] != {key:v for key,v in event.items() if key != "receipt"}:
                        raise ValueError("Changed selection attempt")
            events = Counter(e["call"] for e in fit["events"])
            costs = dict(fits=1+repeat,forests=events["fit"],selections=events["select_rules"],phases=events["_solve_phase"])
            journal = root/(tag+"_debits.bin")
            if sha256_file(journal) != fit["debits"] or Counter(journal.read_bytes().decode("ascii").split("\0")[:-1]) != Counter(costs):
                raise ValueError("Changed debits")
            if costs != fit["cost"] or any(n > start["limits"][key] for key,n in costs.items()):
                raise ValueError("Changed outer work")
            for key,n in costs.items():
                work[key] += n
            work["seconds"] += finish["elapsed"]
            path = root/(tag+".npz")
            if sha256_file(path) != fit["streams"]:
                raise ValueError("Changed independent stream")
            with np.load(path,allow_pickle=False) as data:
                f = producers.routes(idx[va],data["route"],data["router_confidence"],y.iloc[tr].mean())
                if (not np.array_equal(data["row"],idx[va]) or
                        any(not np.array_equal(data[col],f[col]) for col in f)):
                    raise ValueError("Stream differs from fitted producer")
                if arm == "glass":
                    check_rule_routes(fit["rules"], data["matches"], f.route.to_numpy())
                pieces.append(f.assign(fold=k,y=y.iloc[va]))
        frames[arm] = pd.concat(pieces).loc[idx]
        used[arm] = work
    return frames,used,sources


def read(run_id):
    prior, base, fold0 = handoff()
    result = get(run_id,NAME)
    frames, work, sources = replay(run_id,prior,base,result["labels"],fold0)
    if (result["parent"] != R4_DIGEST or result["sources"] != sources or result["work"] != work
            or cumulative(prior,work) != result["cumulative"]):
        raise ValueError("Outer summary differs from producer receipts")
    for key, expected in statistical_summary(frames).items():
        if result[key] != expected:
            raise ValueError(f"Outer {key} differs from issued decisions")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", metavar="RUN_ID")
    args = parser.parse_args()
    print(read(args.verify)["content_sha256"] if args.verify else run(r4.r3.draw_training_side()))
