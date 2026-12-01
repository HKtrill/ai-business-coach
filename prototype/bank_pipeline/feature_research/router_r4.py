"""PR 44 fitting-local R4 comparison on the pinned GLASS inner-OOF remainder."""
import argparse
from dataclasses import replace
from multiprocessing import get_context
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

from blackbox_pipeline.models.rf_router.forest import ForestTrainer
from feature_research import router_r3 as r3
from feature_research import research_records as records, upstream_registration as reg
from glass_pipeline.glass_router.contract import glass_fit_outcome, glass_record_reproduction
from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
from glass_pipeline.glass_router.pipeline.glass_router_pipeline import PASS2_REPORT_KEY
from glass_pipeline.glass_router.rf.feature_ranker import make_rf_feature_ranker_factory
from stage2_crossfit import evidence as E, runner
from stage2_crossfit.inner_features import FoldLabelExcludedFeatures, frame_fingerprint, plan_fingerprint

PARENT = "c5_20261129_123559"
NAME = "router_r4"
ARMS = ("glass", "blackbox")
FILES = (*r3.FILES, "feature_research/router_r4.py",
         "glass_pipeline/glass_router/pipeline/glass_router_pipeline.py",
         "glass_pipeline/glass_router/ilp_rule_selector/ilp_rule_selector.py",
         "blackbox_pipeline/models/rf_router/router/two_pass.py")


def inputs(train):
    parent = r3.read(PARENT)
    if (dict(train.identities) != parent["population"] or not train.X_train.index.equals(train.y_train.index)
            or not train.X_train.index.is_unique
            or r3.label_fingerprint(train.X_train.index, train.y_train) != parent["population"]["train_label_fingerprint"]):
        raise ValueError("Training rows or labels differ from R3")
    receipt, _ = r3.parents()
    src = r3.baseline.inputs
    path = src.BANK_ROOT / src.PINS_FILE
    if src.boundary.file_sha256(path) != receipt["pr39"][src.PINS_FILE]:
        raise ValueError("Changed PR 39 manifest")
    pins = src.read_pins(path)["files"]
    evidence = {}
    for arm, role in zip(ARMS, ("stage2.glass_router", "stage2.rf_router")):
        p = pins[role]
        raw = src.read_verified(src.PinnedFile(role, p["path"], p["sha256"], p["bytes"]), src.BANK_ROOT)
        artifact = src.joblib.load(src.BytesIO(raw))
        ev = (artifact if arm == "glass" else artifact["extra"])["pr38_evidence"]
        if (ev["role"] != "primary" or ev["run_id"] != "c3_20261112_153333"
                or ev["settings"] != parent["settings"] or [f["fold"] for f in ev["folds"]] != list(range(5))):
            raise ValueError(f"Incompatible pinned {arm} fit configuration")
        evidence[arm] = ev["folds"]
    return parent, evidence, {k: pins[k]["sha256"] for k in ("stage2.glass_router", "stage2.rf_router")}


def remainder(ev, bins, y, plan):
    path = ev["inner_feature_pathway"]
    idx = pd.Index(ev["remainder"]["index"])
    mask = bins.index.isin(idx)
    if (not bins.index.equals(y.index) or list(bins.columns) != r3.RF_FEATURES_BINARY
            or path["pathway"] != "fold_label_excluded" or not ev["isolation"]["inner_features_match_the_fit"]
            or ev["isolation"]["held_out_rows_in_fit"] != 0 or ev["isolation"]["remainder_held_out_rows"] != 0
            or path["plan_fingerprint"] != plan_fingerprint(plan)
            or path["base_bins_fingerprint"] != frame_fingerprint(bins)
            or not ev["fit_status"]["accepted"] or ev["n_train"] != len(y) or ev["train_positives"] != int(y.sum())
            or ev["train_label_fingerprint"] != r3.label_fingerprint(bins.index, y)
            or not bins.index[mask].equals(idx) or int(mask.sum()) != ev["remainder"]["rows"]
            or int(y[mask].sum()) != ev["remainder"]["positives"]):
        raise ValueError("Pinned G13 features, fitting population or ordered remainder differs")
    return mask


def restrict(rules, partners):
    """Only a selected PR 42 partner and its explicit warm-excluded variant are removed."""
    bare = {frozenset((n, 1) for n in p["literals"]) for p in partners}
    excluded = bare | {s | {(r3.bc.FILTER_BIN, 0)} for s in bare}
    return [r for r in rules if r.segment not in excluded]


def recount(rules, X, y):
    masks = [runner.GlassRouterPipeline._rules_mask([rule], X) for rule in rules]
    multiplicity = np.sum(masks, axis=0) if masks else np.zeros(len(X), int)
    issued = np.zeros(len(X), bool)
    rows = []
    for i, (rule, mask) in enumerate(zip(rules, masks)):
        fresh = mask & ~issued
        positives = int(y[mask].sum())
        rows.append(dict(rule_id=rule.rule_id, segment=sorted(rule.segment), matches=int(mask.sum()),
                         positives=positives, precision=positives/int(mask.sum()) if mask.any() else None,
                         unique=int((mask & (multiplicity == 1)).sum()), marginal=int(fresh.sum()),
                         marginal_correct=int(y[fresh].sum()), complexity=len(rule.segment),
                         jaccard_with_earlier=[r3.bc._jaccard(mask, m) for m in masks[:i]]))
        issued |= mask
    return rows, E._counts(len(y), int(y.sum()), issued, y)


def solve(glass, pool, X, y, contract):
    attempts = []

    def select():
        selector = glass._new_selector()
        start = perf_counter()
        try:
            chosen = selector.select_rules(pool, y_val=y, X_val=X, segment_builder=glass.segment_builder,
                                           passes=("pass2",))["pass2_rules"]
        except SelectorInfeasibleError:
            chosen = []
        report = selector.selection_report_[PASS2_REPORT_KEY]
        attempts.append(dict(report=report, seconds=perf_counter()-start,
                             cbc_phases=sum(k in report for k in ("phase1", "phase2"))))
        return chosen, report

    selected, report = select()
    rows, counts = recount(selected, X, y)
    checks = E._check("pass2", counts, contract)
    feasible = report["source"] in ("ilp", "greedy_fallback")
    if feasible and (not checks.all_satisfied or counts["routed_rows"] != report["union_rows"]
                     or counts["routed_positives"] != report["union_good"]):
        raise ValueError("Selected union disagrees with its independent fitting-remainder recount")
    outcome = glass_fit_outcome("pass2", report, checks if feasible else None)
    if report["source"] == "ilp" and report["lexicographic_guarantee"] != "proven":
        _, repeated = select()
        outcome = glass_record_reproduction(outcome, report, repeated)
    return dict(eligible_after_gates=report.get("candidates_after_gates"),
                after_equivalent_merge=report.get("candidates_after_merge"), selected=rows, counts=counts, obligations=checks.to_dict(), outcome=outcome.outcome,
                fit_eligible=outcome.primary_eligible, attempts=attempts)


def glass_screen(cfg, ev, provider, bins, y, plan, rem):
    frames = provider(bins, y, plan)
    if E.to_json_safe(provider.provenance(plan)) != ev["inner_feature_pathway"]:
        raise ValueError("GLASS G13 pathway differs")
    crossfit = pd.concat([f.iloc[np.flatnonzero(plan == j)] for j, f in frames.items()]).loc[bins.index]
    X, labels = bins.loc[rem], y.loc[rem]
    _, partners = r3.bc.select_partners(crossfit.loc[rem], labels.to_numpy())
    start = perf_counter()
    ranker = make_rf_feature_ranker_factory(cfg.rf_params, 42)(bins, y)
    glass = runner.GlassRouterPipeline(cfg.glass_config, rf_model=ranker, rule_logger=runner.RuleLogger(enabled=False))
    scale = labels.sum()/y.sum()
    generator = glass._new_generator(recall_scale=scale)
    generated = [r for r in generator.generate_candidates(X, labels) if r.predicted_class == 1]
    evaluated = glass._new_evaluator().evaluate_candidates(generated, X, labels)
    for r in evaluated:
        r.recall *= scale
        r.coverage *= len(X)/len(y)
    generation_seconds = perf_counter()-start
    filtered = restrict(evaluated, partners)
    control = solve(glass, evaluated, X, labels, cfg.contract)
    identical = len(filtered) == len(evaluated)
    candidate = control if identical else solve(glass, filtered, X, labels, cfg.contract)
    return dict(partners=partners, generated=len(generated), restricted_generated=len(restrict(generated, partners)),
                pool=[dict(id=r.rule_id, segment=sorted(r.segment), support=r.support, precision=r.precision)
                      for r in evaluated], restricted_ids=[r.rule_id for r in filtered],
                historical_pass2=ev["selection_reports"]["pass2"], reference=control, candidate=candidate,
                identical_pool_reused=identical, generation_and_ranker_seconds=generation_seconds,
                ranker_fits=1, selection_attempts=len(control["attempts"])+(0 if identical else len(candidate["attempts"])),
                cbc_phases=sum(a["cbc_phases"] for s in ([control] if identical else [control,candidate])
                               for a in s["attempts"]), independent_pass2=None)


def rf_trigger(rem, y, plan, strips):
    # The historical nested t1_j actually issued each held-out Pass 1 decision.
    # Reconstruct the frozen global-t1 OOF band using the F31 strips. Its OOF
    # fit-time threshold is descriptive. The nested eligibility population stays separate.
    folds = []
    for j in np.unique(plan):
        m = plan == j
        c = E._counts(int(m.sum()), int(y[m].sum()), ~rem[m], y[m])
        strip = strips[j]
        if strip["inner_fold"] != j:
            raise ValueError("Misaligned F31 strips")
        nested = c.copy()
        for field, key in (("routed_rows","rows"), ("routed_positives","positives")):
            c[field] += strip["strip_a"][key] - strip["strip_b"][key]
        n, p = c["routed_rows"], c["routed_positives"]
        if not 0 <= p <= n <= c["population_rows"]:
            raise ValueError("Invalid F31 band reconstruction")
        bad = bool(n and (100*(n-p) < 95*n or 100*p > 15*c["population_positives"]))
        folds.append(dict(inner=int(j), counts=c, nested_t1_counts=nested, rate_shortfall=bad))
    return folds, sum(row["rate_shortfall"] for row in folds) >= 2


def rf_screen(cfg, ev, provider, bins, y, plan, rem, split_fp):
    folds, trigger = rf_trigger(rem, y, plan, ev["r2_strips"]["per_inner_fold"])
    for key, total in ev["counts"]["pass1"].items():
        if sum(row["counts"][key] for row in folds) != total:
            raise ValueError("RF inner bands differ from the accepted PR 38 recount")
    options = []
    for key, value in ([("max_features", "sqrt"), ("class_weight", "balanced_subsample")] if trigger else []):
        base = cfg.rf_config_factory()
        if base.rf_params.get(key) == value:
            continue
        config = replace(base, rf_params={**base.rf_params, key: value})
        router = runner.RFRouter(config)
        start = perf_counter()
        # Count attempted forest fits, including the forest on which a fit stops.
        fit_forest = ForestTrainer.fit
        attempts = 0

        def counted(trainer, *args, **kwargs):
            nonlocal attempts
            if attempts >= 37:
                raise RuntimeError("RF forest allocation exhausted")
            attempts += 1
            return fit_forest(trainer, *args, **kwargs)

        with patch.object(ForestTrainer, "fit", counted):
            try:
                router.fit(bins, y, split_fp, inner_features=provider)
                result = E.rf_fold_evidence(router, bins, y, fold=ev["fold"], inner_features=provider)
                measured = dict(counts=result["counts"], thresholds=result["thresholds"], bands=result["r1_bands"],
                                status=runner.fit_status(result, cfg))
            except ValueError as exc:
                stopped = E.stop_evidence(E.ARM_RF, ev["fold"], exc)
                if stopped["stop"]["outcome"] is None:
                    raise
                measured = dict(stop=stopped["stop"])
            options.append(dict(parameter=key, value=value, forest_fits=attempts,
                                seconds=perf_counter()-start, **measured))
    return dict(reference_counts=ev["counts"], inner_pass1=folds, triggered=trigger, options=options,
                reference_bands=ev["r1_bands"], fits=len(options), forest_fits=sum(o["forest_fits"] for o in options),
                independent_pass2=None, pass2_trigger_evidence="per-inner issued Pass 2 counts unavailable")


def worker(run, k, arm, X, y, ev, split_fp):
    cfg = runner.primary_settings("fold_label_excluded")
    provider = FoldLabelExcludedFeatures(X, y)
    bins = provider.base_bins
    plan = r3.FoldPlan.build(y, cfg.glass_config.pass1_oof_folds if arm == "glass"
                             else cfg.rf_config_factory().n_oof_folds, 42).fold_id
    rem = remainder(ev, bins, y, plan)
    result = (glass_screen(cfg, ev, provider, bins, y, plan, rem) if arm == "glass" else
              rf_screen(cfg, ev, provider, bins, y, plan, rem, split_fp))
    records.write_run_record(run, f"r4_{arm}{k}", dict(outer=k, arm=arm, remainder=ev["remainder"],
        fit_fp=ev["train_label_fingerprint"], pathway=ev["inner_feature_pathway"], result=result))


def empty_costs():
    return {arm: dict(complete_fits=0, ranker_fits=0, selection_attempts=0,
                       m3_repeats=0, cbc_phases=0, forest_fits=0, failed_fits=0) for arm in ARMS}


def reservation(arm):
    if arm == "glass":
        return dict(max_complete_fits=0, max_forests=1, max_selection_attempts=4, max_cbc_phases=8)
    return dict(max_complete_fits=2, max_forests=74, max_selection_attempts=0, max_cbc_phases=0)


def charge(arm, result, start, totals):
    """Recount completed work from option and solver receipts against its pre-fit reservation."""
    limits = reservation(arm)
    if any(start[k] != v for k, v in limits.items()):
        raise ValueError("Changed R4 start reservation")
    if arm == "glass":
        if result["identical_pool_reused"] and result["candidate"] != result["reference"]:
            raise ValueError("Reused R4 solve differs from reference")
        attempts = repeats = phases = 0
        for key in (["reference"] if result["identical_pool_reused"] else ["reference", "candidate"]):
            log = result[key]["attempts"]
            first = log[0]["report"] if log else {}
            repeat = first.get("source") == "ilp" and first.get("lexicographic_guarantee") != "proven"
            if len(log) != 1 + repeat:
                raise ValueError("Incomplete R4 solve or M3 receipt")
            attempts += len(log)
            repeats += repeat
            for entry in log:
                count = sum(k in entry["report"] for k in ("phase1", "phase2"))
                if count != entry["cbc_phases"]:
                    raise ValueError("Inconsistent CBC phase count")
                phases += count
        if ((result["ranker_fits"], result["selection_attempts"], result["cbc_phases"]) != (1, attempts, phases)
                or attempts > limits["max_selection_attempts"] or phases > limits["max_cbc_phases"]):
            raise ValueError("Inconsistent GLASS work receipt")
        totals["ranker_fits"] += 1
        totals["selection_attempts"] += attempts
        totals["m3_repeats"] += repeats
        totals["cbc_phases"] += phases
    else:
        options = result["options"]
        forests = sum(o["forest_fits"] for o in options)
        if (len(options) != result["fits"] or forests != result["forest_fits"]
                or len(options) > limits["max_complete_fits"] or (options and not result["triggered"])
                or any(type(o["forest_fits"]) is not int or not 0 <= o["forest_fits"] <= 37 for o in options)
                or forests > limits["max_forests"]):
            raise ValueError("Inconsistent RF work receipt")
        totals["complete_fits"] += len(options)
        totals["forest_fits"] += forests
        totals["failed_fits"] += sum("stop" in o for o in options)


def run_screen(train):
    parent, sources, pins = inputs(train)
    side = r3.bc.BD.stage2_side(train.X_train, train.y_train)
    if side.fold_fingerprint != parent["population"]["shared_fold_fingerprint"]:
        raise ValueError("Changed outer fold assignment")
    if list(reg.ROOT.glob("c5_*/r4_plan.json")):
        raise RuntimeError("R4 previously started. Reconcile its immutable attempts before any rerun.")
    run = records.start_run(commit=5, root=reg.ROOT, notebook=reg.NOTEBOOK, code_files=FILES, seeds={"split":42})
    # One fixed start marker across processes. The winning run owns all Commit 5 R4 work.
    marker = reg.ROOT/"r4_started.txt"
    binding = dict(r3=PARENT, parent=parent["content_sha256"], pins=pins, settings=parent["settings"],
                   policy=reg.DIGEST, prior_cost=parent["cost"], contract=parent["base_contract"]["sha256"])
    with marker.open("x", encoding="ascii") as f:
        f.write(run.run_id+"\n")
    try:
        if list(reg.ROOT.glob("c5_*/r4_plan.json")):
            raise RuntimeError("R4 already has a plan")
        records.write_run_record(run, "r4_plan", binding)
    finally:
        marker.unlink()
    seconds = dict.fromkeys(ARMS, 0.)
    costs = empty_costs()
    settings_digest = records.content_digest(parent["settings"])
    locks = []
    for k, (tr, _) in enumerate(side.folds):
        digests = {}
        times = {}
        triggered = False
        for arm, policy_arm in zip(ARMS, r3.ARMS):
            budget = parent["cost"][policy_arm]["policy"]
            # Keep at least the outer ten fits' proportional share of the hard wall cap.
            limit = budget["hours_max"]*3600*(1-10/budget["cap"])-seconds[arm]
            if limit <= 0:
                raise RuntimeError("R4 allocation exhausted")
            name = f"r4_{arm}{k}"
            reserved = dict(arm=arm, outer=k, seconds_available=limit, **reservation(arm))
            records.write_run_record(run, name+"_start", reserved)
            start = perf_counter()
            job = get_context("spawn").Process(target=worker, args=(
                run,k,arm,side.X_train.iloc[tr],side.y_train.iloc[tr],sources[arm][k],
                parent["population"]["router_split_fingerprint"]))
            job.start()
            job.join(max(0., limit-(perf_counter()-start)))
            if job.is_alive():
                import os
                import subprocess
                if os.name == "nt":
                    subprocess.run(["taskkill","/PID",str(job.pid),"/T","/F"], check=True)
                else:
                    job.terminate()
                job.join()
                raise RuntimeError(f"{name} reached its time allocation")
            times[arm] = perf_counter()-start
            seconds[arm] += times[arm]
            if times[arm] > limit:
                raise RuntimeError(f"{arm} hard time cap reached")
            if job.exitcode:
                raise RuntimeError(f"{name} failed. Its start reservation is retained.")
            item = records.read_run_record(run.run_id, name, root=reg.ROOT)
            result = item["result"]
            charge(arm, result, reserved, costs[arm])
            if arm == "blackbox":
                triggered = result["triggered"]
            digests[arm] = item["content_sha256"]
        locks.append(dict(outer=k, records=digests, elapsed=times, contract=binding["contract"], glass="unrestricted",
                          rf="PR35 reference", settings_sha256=settings_digest,
                          rf_triggered=triggered, RF_reason=("triggered alternatives have no independent paired "
                          "Pass 2 evidence" if triggered else "no demonstrated repeated shortfall or changed contract"),
                          R4="inconclusive: fitting-remainder selection only",
                          combined=False, production=None))
    return records.write_run_record(run, NAME, dict(binding=binding, folds=locks, seconds=seconds, costs=costs,
                                                      outer_reserve_per_arm=10))


def read(run_id):
    def get(name):
        return records.read_run_record(run_id, name, root=reg.ROOT)
    r = get(NAME)
    p = get("r4_plan")
    parent = r3.read(PARENT)
    if (r["binding"]["settings"] != parent["settings"] or r["binding"]["prior_cost"] != parent["cost"]
            or r["binding"]["r3"] != PARENT or r["run"]["run_id"] != run_id
            or r["binding"]["parent"] != parent["content_sha256"] or r["binding"]["policy"] != reg.DIGEST
            or r["binding"]["contract"] != parent["base_contract"]["sha256"]
            or records.content_digest(r["binding"]) != p["content_sha256"]
            or [f["outer"] for f in r["folds"]] != list(range(5))):
        raise ValueError("Incompatible R4 parent or plan")
    costs = empty_costs()
    seconds = dict.fromkeys(ARMS, 0.)
    for f in r["folds"]:
        if (f["glass"], f["rf"], f["contract"], f["production"], f["combined"]) != (
                "unrestricted","PR35 reference",p["contract"],None,False):
            raise ValueError("Incompatible Step 5B procedure locks")
        for arm in ARMS:
            name = f"r4_{arm}{f['outer']}"
            started, item = get(name+"_start"), get(name)
            if (started["outer"] != f["outer"] or item["arm"] != arm
                    or item["outer"] != f["outer"] or started["arm"] != arm
                    or item["content_sha256"] != f["records"][arm]
                    or f["settings_sha256"] != records.content_digest(parent["settings"])
                    or (arm == "blackbox" and item["result"]["triggered"] != f["rf_triggered"])):

                raise ValueError("Incompatible fold receipt")
            prior = parent["cost"][r3.ARMS[ARMS.index(arm)]]
            budget = prior["policy"]
            reserve = prior["outer_control_and_finalist_reserve"]
            available = budget["hours_max"]*3600*(1-reserve/budget["cap"])-seconds[arm]
            elapsed = f["elapsed"][arm]
            if (reserve != r["outer_reserve_per_arm"] or started["seconds_available"] != available
                    or not 0 <= elapsed <= available):
                raise ValueError("Inconsistent R4 time or outer reserve")
            seconds[arm] += elapsed
            charge(arm, item["result"], started, costs[arm])
            if prior["attempts"] + costs[arm]["complete_fits"] + reserve > budget["cap"]:
                raise ValueError("R4 spent the outer fit reserve")
            if arm == "glass":
                if (prior["selection_attempts"] + costs[arm]["selection_attempts"] + 14*reserve
                        > budget["selection_attempt_cap"]
                        or prior["cbc_phases"] + costs[arm]["cbc_phases"] + 28*reserve > budget["cbc_phase_cap"]):
                    raise ValueError("R4 spent the outer GLASS solve reserve")
            elif prior["forest_fits"] + costs[arm]["forest_fits"] + 37*reserve > budget["forest_fit_cap"]:
                raise ValueError("R4 spent the outer RF forest reserve")
    if costs != r["costs"] or seconds != r["seconds"]:
        raise ValueError("R4 aggregate costs differ from fold receipts")
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", metavar="RUN_ID")
    args = parser.parse_args()
    print(read(args.verify)["content_sha256"] if args.verify else run_screen(r3.draw_training_side()))
