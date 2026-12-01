"""PR 44 R5. Lock a common Stage 3 contract using paired inner predictions only."""
import argparse
from contextlib import contextmanager
from io import BytesIO
import re
import warnings

import joblib
from sklearn.exceptions import ConvergenceWarning
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import fbeta_score

from blackbox_pipeline.models.xgb.shared_protocol import XGBEstimator
from feature_research import feature_inventory as inventory, research_records as records
from feature_research import stage3_simplification as simp, temporal_validity as temporal
from feature_research import upstream_baselines as baseline, upstream_registration as registration
from feature_research.frozen_references import names_sha256
from feature_research.stage1_optimization import _bootstrap
from feature_research.stage1_screens import _summary
from feature_research.training_side import draw_training_side
from glass_pipeline.ebm.estimator import EBMFactory
from upstream_regeneration.records import file_sha256_lf
from shared.pinned_artifacts import sha256_file
from shared.stage3.block_cache import implementation_identity
from shared.stage3.calibration import Stage3Calibrator, calculate_ece
from shared.stage3.data import BalancedWeights, FoldPlan, Stage3Block
from shared.stage3.evaluation import OOFGenerator
from shared.stage3.feature_engineering import EBMFeaturePipeline
from shared.stage3.thresholding import F2ThresholdSelector

ROOT = registration.ROOT
ARMS = {"EBM": "glass", "XGB": "blackbox"}
OPTIONS = ("baseline", "jed_alone")
NAME = "stage3_r5"
# These are accepted local executions, including the PR 42 fixed-pair and reselection evidence.
PARENTS = [
    (44,"c2_20261128_100705","upstream_baselines"),
    (44,"c2_20261128_103601","upstream_registration"),
    (44,"c3_20261128_145926","stage1_screens"),
    (44,"c3_20261128_160240","stage1_optimization"),
    (44,"c3_20261128_163341","stage1_saga_check"),
    (42,"c5_20261124_002645","stage3_simplification"),
    (42,"c5_20261124_122029","interaction_selection"),
]
FILES = (registration.NOTEBOOK, "feature_research/stage3_r5.py", "feature_research/stage3_simplification.py",
         "feature_research/stage1_screens.py","feature_research/stage1_optimization.py",
         "feature_research/training_inputs.py","feature_research/upstream_baselines.py",
         "shared/stage3/thresholding.py","shared/stage3/data.py","shared/stage3/feature_engineering.py","shared/stage3/calibration.py",
         "shared/stage3/evaluation.py","glass_pipeline/ebm/estimator.py",
         "blackbox_pipeline/models/xgb/shared_protocol.py")


def contracts():
    configs = simp.configurations()
    simp.require(simp.configuration_checks(configs), "PR 42 fixed pairs")
    if tuple(configs["baseline"]["features"]) != inventory.STAGE3_FEATURES:
        raise ValueError("Stage 3 inventory mismatch")
    return {k: dict(features=configs[k]["features"], pairs=configs[k]["pairs"],
                    version="PR39" if k=="baseline" else "PR42-R5-candidate",
                    ordered_sha256=names_sha256(configs[k]["features"])) for k in OPTIONS}


def parents():
    data = {name: records.read_run_record(run,name,root=ROOT.parent/f"pr{pr}")
            for pr,run,name in PARENTS}
    opt = data["stage1_optimization"]
    if (opt["policy"] != registration.DIGEST or opt["parent_digest"] != data["stage1_screens"]["content_sha256"]
            or data["upstream_registration"]["policy"]["digest"] != registration.DIGEST
            or data["stage1_screens"]["parent"] != data["upstream_registration"]["content_sha256"]
            or data["interaction_selection"]["accepted_5a"]["accepted"]["content_sha256"]
            != data["stage3_simplification"]["content_sha256"]
            or data["stage1_saga_check"]["parent_digest"] != opt["content_sha256"]
            or any(a["endpoint"]["disposition"] != "retain reference" for a in opt["arms"].values())
            or data["upstream_registration"]["baseline"]["content_sha256"] != data["upstream_baselines"]["content_sha256"]):
        raise ValueError("Stage 1 or policy receipt mismatch")
    return data


def historical(train, receipt):
    """Use the Step 2A extraction boundary and its exact ordered table checksums."""
    inputs = baseline.inputs
    pins_path = inputs.BANK_ROOT / inputs.PINS_FILE
    record_path = f"research_logs/pr39/{receipt['upstream_run']}/run_record.json"
    for path in (inputs.PINS_FILE, record_path):
        if sha256_file(inputs.BANK_ROOT / path) != receipt["pr39"][path]:
            raise ValueError(f"Frozen Step 2A dependency mismatch: {path}")
    pins = inputs.read_pins(pins_path)["files"]
    missing = [p["path"] for p in pins.values() if not (inputs.BANK_ROOT/p["path"]).is_file()]
    if missing:
        raise FileNotFoundError("Missing pinned Step 2A inputs:\n"+"\n".join(missing))
    pr39 = inputs.baseline_records.require_passed(receipt["upstream_run"],"run_record")
    tables, settings = {}, {}
    for learner, arm in ARMS.items():
        table, sources = inputs._arm_table(train,arm,pins,pr39["identities"]["population"],pr39["evidence"])
        baseline._quality(table,train.y_train,receipt["tables_sha256"][arm])
        role = "stage3."+learner.lower()
        pin = pins[role]
        artifact = inputs.joblib.load(inputs.BytesIO(inputs.read_verified(
            inputs.PinnedFile(role,pin["path"],pin["sha256"],pin["bytes"]), inputs.BANK_ROOT)))
        if tuple(artifact.features) != inventory.STAGE3_FEATURES:
            raise ValueError("Pinned Stage 3 order mismatch")
        settings[learner] = dict(params=artifact.best_params, config={k:artifact.config[k] for k in
            ("calibration_method","force_calibration","ece_threshold","ece_bins","random_state","n_jobs",
             "beta","threshold_low","threshold_high","threshold_steps")}, artifact_sha256=pin["sha256"])
        tables[learner] = table
        if learner == "EBM":
            cut = sources["stage1.lr"]["accepted_configuration"]["threshold"]
            settings[learner]["historical_lr_calibrated_cut"] = cut
    return tables, settings


def make_block(X, y, configs):
    names = list(dict.fromkeys(f for c in configs.values() for f in c["features"]))
    block = Stage3Block.build(X,y,X.iloc[:1],y.iloc[:1],lambda: EBMFeaturePipeline(features=names),
            n_tune_folds=3,n_eval_folds=3,random_state=42,expected_features=names,
            build_reporting_frames=False)
    # Production blocks slice population weights. R5 registers fitting-local class weights.
    for frames in [block.tune_folds,*block.require_inner_folds()]:
        for frame in frames:
            frame.w_tr = BalancedWeights.balanced(frame.y_tr).vector
    return block


@contextmanager
def numerical_warnings(entry, phase):
    """Keep warnings on the producing fit, including evidence from failed calls."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        finally:
            events = entry.setdefault("warnings", [])
            for w in caught:
                message = str(w.message)
                numerical = issubclass(w.category, (RuntimeWarning, ConvergenceWarning)) or bool(
                    re.search(r"converg|overflow|underflow|non[- ]?finite|instabil|numerical|\bnan\b",
                              message, re.IGNORECASE))
                events.append(dict(phase=phase, category=w.category.__name__, message=message,
                                   numerical=numerical))
    if any(e["phase"] == phase and e["numerical"] for e in events):
        raise ArithmeticError(f"Unresolved numerical warning during {phase}; see R5 fit ledger")


class Meter:
    """Count and time each base fit, including the calibration producers."""
    def __init__(self, factory, config, ledger, deadline, context):
        self.factory, self.config, self.ledger, self.deadline = factory, config, ledger, deadline
        self.context = context
        self.start = len(ledger)
        self.shape_models = {}
        self.max_error = 0.

    def fit(self, params, X, y, sample_weight):
        if perf_counter() >= self.deadline or len(self.ledger) >= 120:
            raise RuntimeError("R5 fit or time allowance exhausted")
        if list(X.columns) != self.config["features"] or not X.index.equals(y.index):
            raise ValueError("Feature order or fitting labels differ")
        fit_no = len(self.ledger) - self.start
        entry = dict(context=self.context, fit_no=fit_no, rows=len(X),ids=baseline.nested._digest(X.index.to_frame(index=False)))
        self.ledger.append(entry)
        start = perf_counter()
        try:
            with numerical_warnings(entry, "fit"):
                model = self.factory.fit(params,X,y,sample_weight=sample_weight)
                if isinstance(self.factory, EBMFactory):
                    entry["best_iteration"] = model.best_iteration_.tolist()
                    entry["max_rounds"] = params["max_rounds"]
                    # OOFGenerator emits the three evaluation producers before calibration subfits.
                    if fit_no < 3:
                        stream = BytesIO()
                        joblib.dump(model, stream)
                        self.shape_models[f"shape_model_{fit_no}"] = np.frombuffer(stream.getvalue(), np.uint8)
                else:
                    entry["boosted_rounds"] = model.get_booster().num_boosted_rounds()
                return model
        finally:
            entry["seconds"] = perf_counter()-start

    def positive_proba(self, model, X):
        with numerical_warnings(self.ledger[-1], "prediction"):
            if isinstance(self.factory,EBMFactory):
                if not simp._terms_ok(model.term_names_,self.config):
                    raise ValueError("EBM fixed terms differ")
                total = model.eval_terms(X).sum(axis=1) + np.asarray(model.intercept_).item()
                err = float(np.max(np.abs(total-model.decision_function(X))))
                if not np.isfinite(err) or err > 1e-8:
                    raise ValueError("EBM raw-link reconstruction failed")
                self.max_error = max(self.max_error,err)
            return self.factory.positive_proba(model,X)


def fit_option(block, arm, contract, settings, ledger, deadline, context=None):
    start_fit = len(ledger)
    cfg = settings["config"]
    fixed = dict(random_state=cfg["random_state"], n_jobs=cfg["n_jobs"])
    factory = EBMFactory(interactions=contract["pairs"],**fixed) if arm=="EBM" else XGBEstimator(**fixed)
    meter = Meter(factory,contract,ledger,deadline,context)
    generator = OOFGenerator(meter,block.tune_plan)
    names, params = contract["features"], settings["params"]
    raw = generator.generate(simp._subset(block.tune_folds,names),params,score_test=False).proba
    inner, _ = generator.generate_inner([simp._subset(frames,names) for frames in block.inner_folds],params)
    cal = Stage3Calibrator(cfg["calibration_method"],cfg["ece_threshold"],cfg["ece_bins"],
                           cfg["force_calibration"],cfg["random_state"])
    mapped = raw.copy()
    gates = []
    for k,(tr,ev) in enumerate(block.tune_plan):
        scores, labels = inner[k,tr], block.y_train.iloc[tr]
        gate = cal.force or calculate_ece(labels,scores,cal.ece_bins)>cal.ece_threshold
        gates.append(bool(gate))
        if gate:
            with numerical_warnings(ledger[start_fit+k], "calibration"):
                mapped[ev] = cal._apply(cal._fit_mapper(scores,labels),raw[ev])
                if not np.isfinite(mapped[ev]).all():
                    raise FloatingPointError("Non-finite calibrated probabilities")
    selector = F2ThresholdSelector(beta=cfg["beta"],low=cfg["threshold_low"],high=cfg["threshold_high"],
                                   steps=cfg["threshold_steps"])
    cuts = selector.select_nested(block.y_train,raw,block.tune_plan,inner)["per_row"]
    return dict(raw=raw,calibrated=mapped,cut=cuts,calibration_oof=inner,**meter.shape_models), dict(
        first_ledger_index=start_fit, base_fits=len(ledger)-start_fit,
        fit_seconds=sum(row["seconds"] for row in ledger[start_fit:]),
        gate=gates, calibrated_maps=sum(gates), max_raw_link_error=meter.max_error if arm=="EBM" else None)


def compare(frame, arm, policy):
    """All decisions use inner OOF rows of a single outer training partition."""
    sub = frame.loc[frame.deferred]
    sizes = pd.crosstab(sub.fold,sub.y).reindex(index=range(3),columns=[0,1],fill_value=0)
    if sizes.min().min()<20:
        return dict(eligible=False,status="inconclusive",support=sizes.to_numpy().tolist())
    guards, scopes = {}, {}
    for name, rows in (("all",frame),("deferred",sub)):
        m = _summary(rows)
        # Every R5 interval is descriptive, including the deferred loss interval.
        with threadpool_limits(1,user_api="blas"):
            ci, secondary = _bootstrap(rows,dict(policy["uncertainty"],primary_intervals=1))
        m.update(loss_benefit_ci95=ci,secondary_delta_ci95=secondary,
                 by_inner_fold=[_summary(part) for _,part in rows.groupby("fold")])
        scopes[name] = m
        d = m["calibrated"]["delta"]
        guards[name] = (d["pr_auc"] >= -.010 and d["brier"] <= .002
                        and m["calibrated"]["candidate"]["ece"] <= .05
                        and (name!="all" or d["roc_auc"] >= -.005))
    extra = {}
    if arm=="EBM":
        dec = {k:frame["raw_"+side]>=frame["cut_"+side] for k,side in zip(OPTIONS,("ref","new"))}
        comp = simp.complementarity(frame.y,frame.lr_flag,frame.deferred,dec)["against_reference"]
        r = comp.loc[comp.population=="Stage 2 abstentions"].iloc[0]
        floor = r.reference_net + simp.TOL["net_abstain_share"]*r.rows
        roc = temporal.delong_paired(frame.y.to_numpy(),frame.raw_ref.to_numpy(),frame.raw_new.to_numpy())
        delta_f2 = fbeta_score(frame.y,dec["jed_alone"],beta=2)-fbeta_score(frame.y,dec["baseline"],beta=2)
        raw = scopes["all"]["raw"]["delta"]
        extra = dict(net=int(r.net), ref_net=int(r.reference_net), floor=float(floor),
                     raw_auc_lower=roc["ci_low"],nested_f2_delta=delta_f2,
                     interpretability=simp.INTERPRETATION["jed_alone"])
        guards["step5a"] = (r.net>=floor and roc["ci_low"]>=-.010 and delta_f2>=-.010
                            and raw["roc_auc"]>=-.005 and raw["pr_auc"]>=-.010
                            and extra["interpretability"]["gain"])
    benefit = -scopes["deferred"]["calibrated"]["delta"]["log_loss"]
    # In the +/-0.002 tie band JED removes the fitted, target-dependent NSD factor.
    eligible = all(guards.values()) and benefit>=-policy["rules"]["loss3"]["margin"]
    return dict(eligible=bool(eligible),status="qualified" if eligible else "retain baseline",
                benefit=benefit,guards=guards,scopes=scopes,step5a=extra)


def joint(arms, configs):
    name = "jed_alone" if all(arms[a]["eligible"] for a in ARMS) else "baseline"
    return dict(name=name,ordered_sha256=configs[name]["ordered_sha256"])


def run(train):
    policy, data, configs = registration.policy(), parents(), contracts()
    receipt = data["upstream_baselines"]
    X,y = train.X_train,train.y_train
    if not X.index.is_unique or not X.index.equals(y.index) or dict(train.identities)!=receipt["population"]:
        raise ValueError("Training row identities differ")
    for check in (inventory.check_registries,inventory.check_call_sites,inventory.check_fit_protocols):
        inventory.require(check(),check.__name__)
    tables, settings = historical(train,receipt)
    outer = FoldPlan.build(y,5,42)
    if simp._fold_fp(outer.fold_id)!=receipt["population"]["shared_fold_fingerprint"]:
        raise ValueError("Research fold fingerprint mismatch")
    parent_ids = {run:data[name]["content_sha256"] for _,run,name in PARENTS}
    binding = dict(block_code=implementation_identity(EBMFeaturePipeline,Stage3Block),policy=registration.DIGEST,parents=parent_ids,contracts=configs,settings=settings,
                   X=baseline.nested._digest(X),y=baseline.nested._digest(y),tables=receipt["tables_sha256"])
    prior = sorted(ROOT.glob("c4_*/r5_plan.json"))
    if prior:
        raise RuntimeError(f"R5 already started in {prior[-1].parent.name}. Check its receipts "
                           "and reconcile cumulative costs before any further fits.")
    run_id = records.start_run(commit=4,root=ROOT,notebook=registration.NOTEBOOK,code_files=FILES,
                               seeds={"split":42,"bootstrap":4402})
    # Reserve the registered estimated cost of the remaining expected fits.
    reserved_seconds = {a:3600*b["hours_estimate"]*(b["expected"]-120)/b["expected"]
                        for a,b in policy["budgets"].items() if a in ARMS}
    records.write_run_record(run_id,"r5_plan",dict(binding=binding,base_fits_per_arm=120,reserved_seconds=reserved_seconds,
                            calibration_gates_per_arm=30,remaining_cap={"EBM":1000,"XGB":1400}))
    ledger = {a:[] for a in ARMS}
    seconds = dict.fromkeys(ARMS,0.)
    folds, archives = [], {}
    flags = tables["EBM"].stage1_proba.to_numpy()>=settings["EBM"]["historical_lr_calibrated_cut"]
    active_arm = None
    try:
        for k,(pool,held) in enumerate(outer):
            tick = perf_counter()
            block = make_block(X.iloc[pool],y.iloc[pool],configs)
            block_cost = (perf_counter()-tick)/2
            arrays = dict(row_id=X.index[pool].to_numpy(),y=y.iloc[pool].to_numpy(),inner=block.tune_plan.fold_id,
                          calibration_fold=block.inner_fold_ids(),lr_flag=flags[pool])
            decisions,metadata = {}, {}
            for arm in ARMS:
                active_arm = arm
                tick = perf_counter()
                seconds[arm] += block_cost
                deadline = tick + policy["budgets"][arm]["hours_max"]*3600-reserved_seconds[arm]-seconds[arm]
                table = tables[arm].iloc[pool]
                frame = pd.DataFrame(dict(y=arrays["y"],fold=arrays["inner"],lr_flag=arrays["lr_flag"],
                                          deferred=table.route.eq("uncertain")),index=table.index)
                arrays[arm+"_deferred"] = frame.deferred.to_numpy()
                for name,side in zip(OPTIONS,("ref","new")):
                    print(f"R5 partition {k+1}/5: {arm} {name}",flush=True)
                    scores,meta = fit_option(block,arm,configs[name],settings[arm],ledger[arm],deadline,
                                             context=dict(outer=k, arm=arm, option=name))
                    for field,v in scores.items():
                        arrays[f"{arm}_{name}_{field}"] = v
                        if field in ("raw", "calibrated", "cut"):
                            frame[field+"_"+side] = v
                    metadata[arm+"_"+name] = meta
                decisions[arm] = compare(frame,arm,policy)
                seconds[arm] += perf_counter()-tick
                active_arm = None
                if perf_counter()>=deadline:
                    raise RuntimeError(f"{arm} R5 wall-time cap exhausted")
            path = run_id.folder/f"r5_fold{k}.npz"
            with path.open("xb") as fh:
                np.savez_compressed(fh,**arrays)
            archives[path.name] = sha256_file(path)
            folds.append(dict(outer=k,held_rows=len(held),block_sha256=block.block_fingerprint,
                              metadata=metadata,arms=decisions,shared=joint(decisions,configs)))
    except (Exception, KeyboardInterrupt) as error:
        if active_arm is not None:
            seconds[active_arm] += perf_counter()-tick
        records.write_run_record(run_id, "r5_incomplete", dict(
            status="inconclusive", reason=str(error), ledger=ledger, seconds=seconds,
            completed_archives=archives))
        raise
    costs = {a:dict(base_fits=len(ledger[a]),seconds=seconds[a],remaining_fits=policy["budgets"][a]["cap"]-len(ledger[a]),
                    remaining_seconds=policy["budgets"][a]["hours_max"]*3600-seconds[a],
                    calibration_gates=30, fitted_maps=sum(f["metadata"][a+"_"+option]["calibrated_maps"]
                        for f in folds for option in OPTIONS)) for a in ARMS}
    return records.write_run_record(run_id,NAME,dict(binding=binding,folds=folds,archives=archives,
        ledger=ledger,cost=costs,frozen_reference=receipt["calibrated_oof"],
        full_training=policy["nesting"]["handoff"]))


def read(run_id):
    registration.policy()
    result = records.read_run_record(run_id,NAME,root=ROOT)
    plan = records.read_run_record(run_id,"r5_plan",root=ROOT)
    cfg = contracts()
    parents_now = parents()
    bound = result["binding"]
    if (records.content_digest(plan["binding"]) != records.content_digest(bound)
            or bound["policy"]!=registration.DIGEST or records.content_digest(cfg)!=records.content_digest(bound["contracts"])
            or bound["parents"]!={rid:parents_now[name]["content_sha256"] for _,rid,name in PARENTS}):
        raise ValueError("Stale R5 evidence binding")
    if (result["code"]["files_sha256_lf"] != plan["code"]["files_sha256_lf"]
            or any(result["cost"][a]["base_fits"]!=120 for a in ARMS)):
        raise ValueError("Inconsistent R5 plan or fit ledger")
    if len(result["folds"])!=5 or set(result["archives"])!={f"r5_fold{k}.npz" for k in range(5)}:
        raise ValueError("Incomplete R5 evidence")
    train = draw_training_side(indices_only=True)
    X,y = train.X_train,train.y_train
    tables,settings = historical(train,parents_now["upstream_baselines"])
    if (bound["X"]!=baseline.nested._digest(X) or bound["y"]!=baseline.nested._digest(y)
            or bound["tables"]!=parents_now["upstream_baselines"]["tables_sha256"]
            or bound["block_code"]!=implementation_identity(EBMFeaturePipeline,Stage3Block)
            or records.content_digest(settings)!=records.content_digest(bound["settings"])):
        raise ValueError("R5 feature, producer or population identity differs")
    outer = FoldPlan.build(y,5,42)
    for k,f in enumerate(result["folds"]):
        path = ROOT/run_id/f"r5_fold{k}.npz"
        if (f["outer"]!=k or joint(f["arms"],cfg)!=f["shared"]
                or sha256_file(path)!=result["archives"][path.name]):
            raise ValueError(f"R5 partition {k} archive or shared contract mismatch")
        pool, _ = outer.splits()[k]
        plan = FoldPlan.build(y.iloc[pool],3,42)
        with np.load(path,allow_pickle=False) as archive:
            expected = {"row_id":X.index[pool].to_numpy(),"y":y.iloc[pool].to_numpy(),"inner":plan.fold_id,
                        "lr_flag":tables["EBM"].stage1_proba.to_numpy()[pool]>=settings["EBM"]["historical_lr_calibrated_cut"]}
            assignment = np.full((3,len(pool)),-1,dtype=int)
            for j,(fit,_) in enumerate(plan):
                assignment[j,fit] = FoldPlan.build(y.iloc[pool[fit]],3,42).fold_id
            expected["calibration_fold"] = assignment
            for arm,table in tables.items():
                expected[arm+"_deferred"] = table.route.iloc[pool].eq("uncertain").to_numpy()
                for option in OPTIONS:
                    key = arm+"_"+option+"_"
                    if arm == "EBM":
                        for j in range(plan.n_splits):
                            blob = archive[key+f"shape_model_{j}"]
                            if blob.dtype != np.uint8 or blob.ndim != 1 or blob.size == 0:
                                raise ValueError("Invalid fixed EBM shape evidence")
                    for col in ("raw","calibrated","cut","calibration_oof"):
                        values = archive[key+col]
                        valid = values[assignment>=0] if col=="calibration_oof" else values
                        if ((col!="calibration_oof" and values.shape!=(len(pool),)) or
                                (col=="calibration_oof" and not np.array_equal(np.isnan(values),assignment<0))
                                or not np.isfinite(valid).all() or (valid<0).any() or (valid>1).any()):
                            raise ValueError("Invalid R5 prediction or calibration boundary")
            if any(not np.array_equal(archive[key],value) for key,value in expected.items()):
                raise ValueError("Incorrect R5 row order, labels, folds, masks or Stage 1 flags")
    return result


def reuse_partition(result, k, arm, option, block, settings, *, contract):
    """Reuse a read()-verified receipt only for the caller's exact requested fitting design.

    EBM shape_model_j holds joblib bytes from evaluation producer j in tune_plan order.
    Load only verified local evidence, e.g. joblib.load(BytesIO(streams["shape_model_0"])).
    Rebuild the identical block for row support and common-grid fold comparisons.
    """
    # Anchor reuse to the sidecar even if a consumer has mutated its read() result.
    result = records.read_run_record(result["run"]["run_id"], NAME, root=ROOT)
    for path in FILES:
        if path != registration.NOTEBOOK and (
                file_sha256_lf(baseline.inputs.BANK_ROOT / path) != result["code"]["files_sha256_lf"][path]):
            raise ValueError(f"Incompatible R5 implementation: {path}")
    fold = result["folds"][k]
    bound = result["binding"]
    for frames in [block.tune_folds, *block.require_inner_folds()]:
        for frame in frames:
            expected_y = block.y_train.loc[frame.X_tr.index]
            if not frame.y_tr.equals(expected_y) or not np.array_equal(
                    frame.w_tr, BalancedWeights.balanced(expected_y).vector):
                raise ValueError("Incompatible R5 fitting labels or weights")
    if (fold["outer"]!=k or fold["block_sha256"]!=block.compute_fingerprint()
            or bound["block_code"]!=implementation_identity(EBMFeaturePipeline,Stage3Block)
            or records.content_digest(dict(settings=settings, contract=contract)) !=
               records.content_digest(dict(settings=bound["settings"][arm], contract=bound["contracts"][option]))):
        raise ValueError("Incompatible R5 feature block, settings or feature order")
    path = ROOT/result["run"]["run_id"]/f"r5_fold{k}.npz"
    if sha256_file(path)!=result["archives"][path.name]:
        raise ValueError("R5 archive digest mismatch")
    with np.load(path,allow_pickle=False) as archive:
        if not np.array_equal(archive["row_id"],block.y_train.index):
            raise ValueError("R5 row order mismatch")
        prefix = arm+"_"+option+"_"
        return {key[len(prefix):]:archive[key] for key in archive.files if key.startswith(prefix)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",metavar="RUN_ID")
    args = parser.parse_args()
    if args.verify:
        result = read(args.verify)
        print(result["content_sha256"],[f["shared"]["name"] for f in result["folds"]],result["cost"])
    else:
        print(run(draw_training_side(indices_only=True)))
