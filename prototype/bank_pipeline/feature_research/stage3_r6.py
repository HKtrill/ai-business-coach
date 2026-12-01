"""PR 44 R6. Interaction selection inside the accepted R5 fitting partitions."""
import argparse
from io import BytesIO
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import fbeta_score, log_loss

from feature_research import encoding_audit as audit, interaction_selection as interaction
from feature_research import stage3_r5 as r5
from feature_research import stage3_simplification as shapes

PARENT = "c4_20261128_213225"
DIGEST = "1ab618f622e4c1c9e4b9918e036a33e0f4ab765aae100deb932ed6eec7301e08"
NAME = "stage3_r6"
OPTIONS = ("zero", "campaign", "fixed_two", "top_one", "top_two", "auto_three")
TERMS = dict(zip(OPTIONS, (0, 1, 2, 1, 2, 3)))
FILES = (*r5.FILES, "feature_research/stage3_r6.py", "feature_research/interaction_selection.py")


def accepted():
    parent = r5.read(PARENT)
    if parent["content_sha256"] != DIGEST or any(
            f["shared"]["name"] != "jed_alone" for f in parent["folds"]):
        raise ValueError("R6 requires the accepted Windows R5 receipt and its five joint locks")
    return parent


def design(shared, option):
    if option not in OPTIONS:
        raise ValueError("Unregistered R6 procedure")
    pairs = shared["pairs"]
    if option == "zero":
        pairs = []
    elif option == "campaign":
        pairs = [p for p in pairs if "campaign" in p]
        if len(pairs) != 1:
            raise ValueError("Expected the single registered campaign pair")
    elif option != "fixed_two":
        return dict(shared, pairs=[], budget=TERMS[option])
    return dict(shared, pairs=pairs)


def fit(block, option, contract, settings, ledger, deadline, context):
    if "budget" not in contract:
        return r5.fit_option(block, "EBM", contract, settings, ledger, deadline, context)
    cfg, params = settings["config"], settings["params"]
    factory = interaction.ProceduralEBMFactory(contract["budget"], cfg["random_state"], cfg["n_jobs"])
    meter = r5.Meter(factory, contract, ledger, deadline, context)
    generator = r5.OOFGenerator(meter, block.tune_plan)
    names = contract["features"]
    raw = generator.generate(shapes._subset(block.tune_folds, names), params, score_test=False).proba
    inner, _ = generator.generate_inner([shapes._subset(g, names) for g in block.inner_folds], params)
    frames = [*block.tune_folds, *(f for group in block.inner_folds for f in group)]
    selections = []
    for frame, selected in zip(frames, factory.selections, strict=True):
        if not selected["selection_matches_fit"] or selected["index_sha256"] != interaction._index_sha(frame.X_tr.index):
            raise ValueError("Procedural pairs or FAST fitting rows differ")
        selections.append({k: selected[k] for k in ("selected", "fitted", "index_sha256", "rows", "bags")})
    cal = r5.Stage3Calibrator(cfg["calibration_method"], cfg["ece_threshold"], cfg["ece_bins"],
                              cfg["force_calibration"], cfg["random_state"])
    mapped, gates = raw.copy(), []
    for j, (tr, ev) in enumerate(block.tune_plan):
        s, y = inner[j, tr], block.y_train.iloc[tr]
        with r5.numerical_warnings(ledger[meter.start+j], "calibration"):
            gate = cal.force or r5.calculate_ece(y, s, cal.ece_bins) > cal.ece_threshold
            gates.append(bool(gate))
            if gate:
                mapped[ev] = cal._apply(cal._fit_mapper(s, y), raw[ev])
    if not np.isfinite(mapped).all():
        raise ValueError("Non-finite calibrated probabilities")
    cut = r5.F2ThresholdSelector(beta=cfg["beta"], low=cfg["threshold_low"], high=cfg["threshold_high"],
                                 steps=cfg["threshold_steps"]).select_nested(
                                     block.y_train, raw, block.tune_plan, inner)["per_row"]
    return dict(raw=raw, calibrated=mapped, cut=cut, calibration_oof=inner, **meter.shape_models), dict(
        selections=selections, gate=gates, calibrated_maps=sum(gates), max_raw_link_error=meter.max_error,
        first_ledger_index=meter.start, base_fits=len(ledger)-meter.start)


def describe(block, clock, contract, scores):
    """Describe three inner producers on one outer-training grid; score fidelity on their own validation rows."""
    X = block.X_train[contract["features"]]
    models = [joblib.load(BytesIO(scores[f"shape_model_{j}"])) for j in range(3)]
    errors, ablations, surfaces = [], [], {}
    for frame, model in zip(block.tune_folds, models, strict=True):
        val = frame.X_val[X.columns]
        terms = model.eval_terms(val)
        link = terms.sum(axis=1) + float(np.asarray(model.intercept_).item())
        err = float(np.max(np.abs(link-model.decision_function(val))))
        if (not np.isfinite(err) or err > 1e-8 or not shapes._terms_ok(model.term_names_, contract)
                or not np.array_equal(model.predict_proba(val)[:, 1], scores["raw"][frame.val_idx])):
            raise ValueError("Retained EBM term, raw-link or OOF replay mismatch")
        errors.append(err)
        # Remove one native term on held-out rows without refitting or recalibrating.
        original = log_loss(frame.y_val, expit(link))
        pairs = []
        for i, term in enumerate(model.term_names_[len(X.columns):], len(X.columns)):
            pairs.append(term.replace(" & ", " x "))
            ablations.append(dict(fold=frame.k, term=term,
                                  raw_loss_increase=log_loss(frame.y_val, expit(link-terms[:, i]))-original))
        for surface in interaction.surfaces({"producer":dict(features=list(X), full=model, folds=[])}, X, clock, pairs):
            surfaces.setdefault(surface["pair"], []).append(surface)

    main, curves = {}, {}
    shifts = [shapes._term_means(model, X) for model in models]
    late = clock.year.to_numpy() > 2008
    for name in X:
        grid = shapes.feature_grid(X[name].to_numpy())
        support = shapes.support(X, clock, name)
        b = np.clip(np.searchsorted(support.lo, grid, side="right")-1, 0, len(support)-1)
        dense = ~support["sparse"].to_numpy()[b]
        vals = np.array([shapes._eval_term(m, X.iloc[[0]], {name:grid}, name)-shift[name]
                         for m, shift in zip(models, shifts)])
        main[name] = dict(supported_points=int(dense.sum()), grid=grid[dense],
                          mean=vals[:,dense].mean(axis=0), sd=vals[:,dense].std(axis=0, ddof=1),
                          single_period=support.single_period.to_numpy()[b][dense])
        if name in ("decay_x_density", "joint_economic_decay"):
            steps = []
            for m in models:
                v = m.eval_terms(X)[:, list(m.term_names_).index(name)]
                steps.append(float(v[late].mean()-v[~late].mean()))
            curves[name] = dict(regime_steps=steps, regime_step_sd=np.std(steps, ddof=1),
                                supported_mean_sd=main[name]["sd"].mean() if dense.any() else None)
    pairs = {}
    for term, group in surfaces.items():
        s = group[0]
        h = s["support"]
        ok = h >= shapes.PAIR_SPARSE_SHARE * len(X)
        values = np.stack([g["surface"][ok] for g in group])
        pairs[term] = dict(axes=[s["labels_a"], s["labels_b"]], cells=np.argwhere(ok),
                           counts=h[ok], largest_period_share=s["period_share"][ok],
                           producers=len(group), mean=values.mean(axis=0),
                           sd=values.std(axis=0, ddof=1) if len(group)>1 else None)
    return dict(main=main, decay=curves, pairs=pairs, ablations=ablations, raw_link_errors=errors)


def evaluate(rows, reference, candidate, original, floor, policy):
    frame = rows.copy()
    for side, stream in (("ref",reference), ("new",candidate)):
        for key in ("raw","calibrated","cut"):
            frame[key+"_"+side] = stream[key]
    # Reuse R5's matched probability, DeLong, F2 and bootstrap calculations.
    result = r5.compare(frame, "EBM", policy)
    decisions = dict(baseline=original["raw"]>=original["cut"], candidate=candidate["raw"]>=candidate["cut"])
    screens = []
    for mask in [np.ones(len(frame), bool), *(frame.fold.to_numpy()==j for j in range(3))]:
        part = frame.loc[mask]
        comp = shapes.complementarity(part.y, part.lr_flag, part.deferred,
                                      {key:v[mask] for key,v in decisions.items()})["against_reference"]
        screens.append(comp.loc[comp.population=="Stage 2 abstentions"].iloc[0].to_dict())
    pooled = screens[0]
    if not np.isclose(floor, pooled["reference_net"] + shapes.TOL["net_abstain_share"]*pooled["rows"]):
        raise ValueError("Accepted R5 net floor did not reproduce")
    out = dict(net=pooled, net_by_fold=screens[1:], floor=floor, eligible=False,
               nested_f2={scope:fbeta_score(frame.y[m], decisions["candidate"][m], beta=2)
                          for scope,m in (("all",np.ones(len(frame),bool)),("deferred",frame.deferred))})
    if "scopes" not in result:
        return dict(out, status="inconclusive", support=result["support"])
    scopes, extra = result["scopes"], result["step5a"]
    # PR 42's cascade_screen applies the feature tolerances against the original paired
    # three-pair refit. Keep that composite contrast separate from the R6 interaction delta.
    combined = frame.copy()
    for key in ("raw","calibrated","cut"):
        combined[key+"_ref"] = original[key]
    cross = r5._summary(combined)
    raw = cross["raw"]["delta"]
    lower = r5.temporal.delong_paired(frame.y.to_numpy(), original["raw"], candidate["raw"])["ci_low"]
    delta_f2 = out["nested_f2"]["all"] - fbeta_score(frame.y, decisions["baseline"], beta=2)
    tol = shapes.TOL
    guards = dict(all_probability=result["guards"]["all"], deferred_probability=result["guards"]["deferred"],
                  original_raw_ranking=raw["roc_auc"]>=tol["roc_auc"] and raw["pr_auc"]>=tol["pr_auc"]
                                       and lower>=tol["roc_auc_lower"],
                  original_calibration=cross["calibrated"]["delta"]["brier"]<=tol["calibrated_brier"]
                                       and cross["calibrated"]["candidate"]["ece"]<=tol["ece_gate"],
                  original_nested_f2=delta_f2>=tol["nested_f2"], paired_net=pooled["net"]>=floor)
    return dict(out, scopes=scopes, guards=guards, eligible=all(guards.values()),
                original_three_composite=dict(all_rows=cross,raw_auc_lower=lower,nested_f2_delta=delta_f2),
                same_block_raw_auc_lower=extra["raw_auc_lower"], same_block_nested_f2_delta=extra["nested_f2_delta"],
                deferred_loss=scopes["deferred"]["calibrated"]["candidate"]["log_loss"])


def select(results, margin):
    eligible = [k for k in OPTIONS if results[k]["eligible"]]
    if not eligible:
        return None
    best = min(results[k]["deferred_loss"] for k in eligible)
    tied = [k for k in eligible if results[k]["deferred_loss"] <= best+margin]
    return min(tied, key=lambda k: (TERMS[k], OPTIONS.index(k)))


def run():
    parent = accepted()
    policy, configs = r5.registration.policy(), r5.contracts()
    settings = parent["binding"]["settings"]["EBM"]
    budget, used = policy["budgets"]["EBM"], parent["cost"]["EBM"]
    planned = 5 * (len(OPTIONS)-1) * 3 * 4
    remaining = budget["cap"]-used["base_fits"]-planned
    if remaining < 40 or list(r5.ROOT.glob("c4_*/r6_plan.json")):
        raise RuntimeError("Insufficient budget or a previous R6 attempt; reconcile its ledger before refitting")
    train = r5.draw_training_side(indices_only=True)
    X, y = train.X_train, train.y_train
    time = audit.build_time_index(X)
    audit.require(audit.time_index_checks(X, time), "R6 display calendar")
    run_id = r5.records.start_run(commit=4, root=r5.ROOT, notebook=r5.registration.NOTEBOOK,
                                  code_files=FILES, seeds={"split":42,"bootstrap":policy["uncertainty"]["seed"]})
    plan = dict(policy=r5.registration.DIGEST,parent=DIGEST, planned=planned, after=remaining,
                inherited=parent["cost"], settings=settings, designs={o:design(configs["jed_alone"],o) for o in OPTIONS})
    r5.records.write_run_record(run_id,"r6_plan",plan)
    start = perf_counter()
    reserve = remaining * budget["hours_estimate"]*3600/budget["expected"]
    deadline = start + budget["hours_max"]*3600-used["seconds"]-reserve
    folds, hashes, ledger = [], {}, []
    try:
        for k,(pool,_) in enumerate(r5.FoldPlan.build(y,5,42)):
            block = r5.make_block(X.iloc[pool],y.iloc[pool],configs)
            fixed = {name:r5.reuse_partition(parent,k,"EBM",name,block,settings,contract=cfg)
                     for name,cfg in configs.items()}
            with np.load(r5.ROOT/PARENT/f"r5_fold{k}.npz", allow_pickle=False) as src:
                rows = pd.DataFrame({key:src[field] for key,field in
                                    (("y","y"),("fold","inner"),("deferred","EBM_deferred"),("lr_flag","lr_flag"))},
                                    index=src["row_id"])
            floor = parent["folds"][k]["arms"]["EBM"]["step5a"]["floor"]
            results, metadata, arrays = {}, {}, {}
            diagnostics = {"original_three":describe(block,time.iloc[pool],configs["baseline"],fixed["baseline"])}
            for option in OPTIONS:
                contract = plan["designs"][option]
                if option=="fixed_two":
                    scores = fixed["jed_alone"]
                    metadata[option] = dict(source=PARENT, option="jed_alone", incremental_fits=0)
                else:
                    print(f"R6 partition {k+1}/5: {option}", flush=True)
                    current = []
                    try:
                        scores,meta = fit(block,option,contract,settings,current,deadline,dict(outer=k,option=option))
                    finally:
                        ledger.extend(current)
                    if len(current)!=12:
                        raise ValueError("R6 proposal must use exactly twelve fits")
                    metadata[option] = dict(meta, first_ledger_index=len(ledger)-12, incremental_fits=12)
                    arrays.update({option+"_"+key:v for key,v in scores.items()})
                diagnostics[option] = describe(block,time.iloc[pool],contract,scores)
                results[option] = evaluate(rows,fixed["jed_alone"],scores,fixed["baseline"],floor,policy)
                if perf_counter() >= deadline:
                    raise RuntimeError("R6 time allowance exhausted")
            choice = select(results,policy["rules"]["loss3"]["margin"])
            path = run_id.folder/f"r6_fold{k}.npz"
            with path.open("xb") as f:
                np.savez_compressed(f,row_id=rows.index.to_numpy(),**arrays)
            hashes[path.name] = r5.sha256_file(path)
            old = diagnostics["original_three"]["decay"]["decay_x_density"]
            new = diagnostics["fixed_two"]["decay"]["joint_economic_decay"]
            stability = dict(regime_step_sd_change=new["regime_step_sd"]-old["regime_step_sd"],
                             supported_curve_sd_change=(new["supported_mean_sd"]-old["supported_mean_sd"]
                                 if None not in (new["supported_mean_sd"],old["supported_mean_sd"]) else None))
            folds.append(dict(outer=k,decay_stability=stability, block_sha256=block.block_fingerprint, shared=parent["folds"][k]["shared"],
                              choice=choice, results=results, metadata=metadata, shapes=diagnostics))
    except (Exception, KeyboardInterrupt) as exc:
        r5.records.write_run_record(run_id,"r6_incomplete",dict(parent=DIGEST,status="inconclusive",
            reason=str(exc), ledger=ledger, seconds=perf_counter()-start, archives=hashes))
        raise
    seconds = perf_counter()-start
    return r5.records.write_run_record(run_id,NAME,dict(parent=DIGEST,plan=r5.records.content_digest(plan),
        folds=folds, archives=hashes, ledger=ledger, incremental_fits=len(ledger), seconds=seconds,
        cumulative_ebm_fits=used["base_fits"]+len(ledger), cumulative_ebm_seconds=used["seconds"]+seconds,
        remaining_ebm_fits=remaining, remaining_ebm_seconds=3600*budget["hours_max"]-used["seconds"]-seconds,
        incremental_xgb_fits=0))


def read(run_id):
    parent = accepted()
    plan = r5.records.read_run_record(run_id,"r6_plan",root=r5.ROOT)
    result = r5.records.read_run_record(run_id,NAME,root=r5.ROOT)
    shared = parent["binding"]["contracts"]["jed_alone"]
    if (result["parent"]!=DIGEST or plan["parent"]!=DIGEST or plan["policy"]!=r5.registration.DIGEST
            or result["plan"]!=plan["content_sha256"] or result["incremental_fits"]!=300
            or len(result["ledger"])!=300 or len(result["folds"])!=5
            or plan["settings"]!=parent["binding"]["settings"]["EBM"]
            or plan["designs"]!={o:design(shared,o) for o in OPTIONS}):
        raise ValueError("R6 registration, cost or parent mismatch")
    if (result["code"]["files_sha256_lf"] != plan["code"]["files_sha256_lf"]
            or result["cumulative_ebm_fits"] != 420 or result["remaining_ebm_fits"] != 700
            or result["incremental_xgb_fits"] != 0):
        raise ValueError("Inconsistent R6 ledger or source identity")
    for k,f in enumerate(result["folds"]):
        path = r5.ROOT/run_id/f"r6_fold{k}.npz"
        if (f["outer"]!=k or f["shared"]!=parent["folds"][k]["shared"]
                or f["block_sha256"]!=parent["folds"][k]["block_sha256"]
                or f["choice"]!=select(f["results"],r5.registration.policy()["rules"]["loss3"]["margin"])
                or r5.sha256_file(path)!=result["archives"][path.name]):
            raise ValueError(f"R6 partition {k} lock or archive mismatch")
        with np.load(path,allow_pickle=False) as archive, np.load(r5.ROOT/PARENT/f"r5_fold{k}.npz") as ref:
            if not np.array_equal(archive["row_id"],ref["row_id"]):
                raise ValueError("R6 archive row order differs")
            for option in OPTIONS:
                if option=="fixed_two":
                    continue
                metadata = f["metadata"][option]
                offset = metadata["first_ledger_index"]
                entries = result["ledger"][offset:offset+12]
                if (len(entries)!=12 or [e["fit_no"] for e in entries]!=list(range(12))
                        or any(e["context"]!={"outer":k,"option":option} for e in entries)
                        or any(w["numerical"] for e in entries for w in e["warnings"])):
                    raise ValueError("Invalid R6 producer ledger")
                for key in ("raw","calibrated","cut","calibration_oof"):
                    v = archive[option+"_"+key]
                    valid = ref["calibration_fold"]>=0 if key=="calibration_oof" else np.ones(len(ref["y"]),bool)
                    if (v.shape!=valid.shape or not np.array_equal(np.isfinite(v),valid)
                            or np.any((v[valid]<0)|(v[valid]>1))):
                        raise ValueError("Invalid R6 prediction or calibration coverage")
    return result


def reuse_locked(run_id, k, block, contract, settings):
    """Get the locked fitting-local control after checking the actual requested design."""
    result = read(run_id)
    for filename in FILES[-2:]:
        if r5.file_sha256_lf(r5.baseline.inputs.BANK_ROOT/filename) != result["code"]["files_sha256_lf"][filename]:
            raise ValueError("R6 procedure source differs")
    fold = result["folds"][k]
    plan = r5.records.read_run_record(run_id,"r6_plan",root=r5.ROOT)
    option = fold["choice"]
    if option is None or plan["designs"][option]!=r5.records._canonical(contract) or plan["settings"]!=r5.records._canonical(settings):
        raise ValueError("No compatible R6 control")
    parent = r5.records.read_run_record(PARENT,r5.NAME,root=r5.ROOT)
    # Reuse the R5 source, labels, weights, feature-block and settings validation for every control.
    reference = r5.reuse_partition(parent,k,"EBM","jed_alone",block,settings,contract=r5.contracts()["jed_alone"])
    if option=="fixed_two":
        return reference
    prefix = option+"_"
    with np.load(r5.ROOT/run_id/f"r6_fold{k}.npz",allow_pickle=False) as a:
        return {key[len(prefix):]:a[key] for key in a.files if key.startswith(prefix)}


def figure(fold):
    """Supported decay curves and the fixed campaign surface in the selected partition."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,3,figsize=(14,4),layout="constrained")
    for ax, option, feature in zip(axes, ("original_three","fixed_two"), ("decay_x_density","joint_economic_decay")):
        m = fold["shapes"][option]["main"][feature]
        x, avg, sd = (np.asarray(m[key]) for key in ("grid","mean","sd"))
        ax.errorbar(x,avg,yerr=sd,fmt=".",alpha=.8)
        ax.set(xlabel=feature,ylabel="Centred log-odds (mean ± fold SD)")
    term, s = next((t,s) for t,s in fold["shapes"]["fixed_two"]["pairs"].items() if "campaign" in t)
    cells = np.asarray(s["cells"],int)
    z = np.full(tuple(map(len,s["axes"])),np.nan)
    if len(cells):
        z[tuple(cells.T)] = s["mean"]
    im = axes[2].imshow(z.T,origin="lower",aspect="auto",cmap="coolwarm")
    a,b = term.split(" & ")
    shapes._cell_axes(axes[2],*s["axes"],xlabel=a,ylabel=b)
    fig.colorbar(im,ax=axes[2],label="Mean centred log-odds")
    fig.suptitle(f"Outer training partition {fold['outer']}: supported regions, three inner producers")
    return fig


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",metavar="RUN_ID")
    args = parser.parse_args()
    if args.verify:
        record = read(args.verify)
        print(record["content_sha256"], [f["choice"] for f in record["folds"]], record["cumulative_ebm_fits"])
    else:
        print(run())
