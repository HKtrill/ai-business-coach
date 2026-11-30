"""PR 44 R3. Screen shared NSD bin procedures on training-side partitions."""
import argparse
from time import perf_counter

import numpy as np

from feature_research import binning_candidates as bc, research_records as records
from feature_research import upstream_baselines as baseline, upstream_registration as reg
from feature_research.training_side import draw_training_side
from glass_pipeline.glass_router.core.segment_builder import BankSegmentBuilder
from shared.stage2.binning import BINNING_STRATEGY, RF_FEATURES_BINARY, binning_identity
from shared.stage2.feature_engineering import RFFeatureEngineer
from shared.stage3.data import FoldPlan
from shared.stage_io import label_fingerprint
from stage2_binning import evidence
from stage2_crossfit import g13, runner
from stage2_crossfit.inner_features import frame_fingerprint

NAME = "router_r3"
ARMS = ("GLASS_router", "RF_router")
NAMES = evidence.family_bins("NSD")
SOURCE = BINNING_STRATEGY["NSD"]["source"]
SCOPES = {"frozen": "historical control", "gap_placed": "registered full training",
          bc.SENSITIVITY["name"]: "current fitting rows"}
FILES = (reg.NOTEBOOK, "feature_research/router_r3.py", "feature_research/binning_candidates.py",
         "shared/stage2/feature_engineering.py", "shared/stage2/binning.py", "stage2_crossfit/g13.py",
         "stage2_crossfit/runner.py", "stage2_binning/evidence.py")


def parents():
    design = reg.policy()
    receipt = records.read_run_record(design["baseline_run"], "upstream_baselines", root=reg.ROOT)
    registration = records.read_run_record("c2_20261128_103601", "upstream_registration", root=reg.ROOT)
    if (registration["content_sha256"] != "cbff3028a7a89e22778ccc61de1d1641670665502556a15c07ef3736731f58c1"
            or registration["policy"]["digest"] != reg.DIGEST
            or registration["baseline"]["content_sha256"] != receipt["content_sha256"]):
        raise ValueError("Incompatible Step 2 baseline or registration")
    historical = {}
    for name in ("binning_drift", "binning_candidates"):
        parent = receipt["evidence"]["pr42_summary_records"][name]
        historical[name] = records.read_run_record(parent["run_id"], name, root=reg.ROOT.parent/"pr42")
        if historical[name]["content_sha256"] != parent["content_sha256"]:
            raise ValueError(f"Changed accepted PR 42 {name}")
    candidate = historical["binning_candidates"]
    if (candidate["registration"]["sha256"] != bc.registration_digest()
            or list(BankSegmentBuilder.SEGMENT_FEATURES) != RF_FEATURES_BINARY
            or binning_identity()["sha256"] != bc.FROZEN_BINNING_SHA256):
        raise ValueError("Changed R3 procedure or ordered frozen contract")
    return receipt, candidate


def fitted_bins(source, fit):
    """Both arms consume this same ordered frame. Only NSD can change."""
    frame = g13.bin_source(source)
    labels = bc.apply_fit(source[SOURCE], fit)
    for name in NAMES:
        frame[name] = (labels == name).astype("int64")
    if list(frame.columns) != RF_FEATURES_BINARY or not frame.index.equals(source.index):
        raise ValueError("Shared router contract or row order changed")
    return frame, labels


def partition(X, y, query, scoring_y):
    if (not X.index.is_unique or not query.index.is_unique or X.index.intersection(query.index).size
            or not X.index.equals(y.index) or not query.index.equals(scoring_y.index)):
        raise ValueError("Invalid R3 fitting or scoring rows")
    engineer = RFFeatureEngineer().fit(X, y)
    fit_source = engineer.transform(X)
    codes = X.groupby(list(bc.BD.MACRO_COLUMNS), sort=False).ngroup()
    blocks = bc.blocks(bc.state_rows(codes, fit_source[SOURCE], y, exact=True))
    fits = [bc.fit_frozen("NSD", blocks), bc.fit_gap_placed("NSD", blocks), bc.fit_fold_local("NSD", blocks)]
    score_source = engineer.transform(query)
    control = g13.bin_source(score_source)
    result = {}
    for fit in fits:
        procedure = fit["procedure"]
        item = result[procedure] = dict(fit=fit, reference_scope=SCOPES[procedure],
                                        independent_cut=procedure == bc.SENSITIVITY["name"] and fit["feasible"])
        if not fit["feasible"]:
            continue
        train_bins, _ = fitted_bins(fit_source, fit)
        valid_bins, labels = fitted_bins(score_source, fit)
        if procedure == "frozen" and not valid_bins.equals(control):
            raise ValueError("Frozen cut parity failed")
        item.update(contract_digest=records.content_digest(dict(base=binning_identity()["sha256"],
                    reference=SCOPES[procedure], procedure=procedure, cuts=fit["cuts"])),
                    fit_bins=frame_fingerprint(train_bins), evaluation_bins=frame_fingerprint(valid_bins),
                    migration={n: dict(entered=int(((valid_bins[n] == 1) & (control[n] == 0)).sum()),
                                       left=int(((valid_bins[n] == 0) & (control[n] == 1)).sum()))
                               for n in NAMES},
                    evaluation=evidence.bin_table(labels, scoring_y, np.zeros(len(query), int),
                                                  NAMES, 1, per_fold=False))
    return dict(fit_rows=len(X), evaluation_rows=len(query), fit_label_fp=label_fingerprint(X.index, y),
                eval_label_fp=label_fingerprint(query.index, scoring_y),
                fit_raw_sha256=baseline.nested._digest(X), eval_raw_sha256=baseline.nested._digest(query),
                raw_columns=list(X.columns), procedures=result)


def frozen_routes(train, receipt):
    """Descriptive first-issued controls only. Step 2A checks all ordered streams."""
    inputs = baseline.inputs
    for path in (inputs.PINS_FILE, f"research_logs/pr39/{receipt['upstream_run']}/run_record.json"):
        digest = receipt["pr39"][path]
        if inputs.boundary.file_sha256(inputs.BANK_ROOT/path) != digest:
            raise ValueError(f"Changed PR 39 input {path}")
    pins = inputs.read_pins(inputs.BANK_ROOT/inputs.PINS_FILE)["files"]
    parent = inputs.baseline_records.require_passed(receipt["upstream_run"], "run_record")
    counts = {}
    for arm in inputs.ARMS:
        table, _ = inputs._arm_table(train, arm, pins, parent["identities"]["population"], parent["evidence"])
        baseline._quality(table, train.y_train, receipt["tables_sha256"][arm])
        counts[arm] = []
        for (fold, route), rows in table.groupby(["stage2_fold", "route"]):
            counts[arm].append(dict(fold=int(fold), route=route, rows=len(rows), positives=int(rows.y.sum()),
                                    positive_rate=float(rows.y.mean())))
    return counts


def allocation(policy):
    # The GLASS inner cross-fit issues Pass 1 only. Its Pass 2 selector fits the
    # entire remainder. Independent paired two-pass screens cost 5 * 3 * 2.
    return {arm: dict(policy=policy["budgets"][arm], attempts=0, failed=0, repetitions=0,
                      recovery=0, router_seconds=0, selection_attempts=0, cbc_phases=0, forest_fits=0,
                      paired_inner_fits=policy["nesting"]["outer"]*policy["nesting"]["inner"]*2,
                      outer_control_and_finalist_reserve=policy["nesting"]["outer"]*2)
            for arm in ARMS}


def run(train):
    policy = reg.policy()
    receipt, candidate = parents()
    X, y = train.X_train, train.y_train
    side = bc.BD.stage2_side(X, y)
    if (dict(train.identities) != receipt["population"] or not X.index.is_unique
            or side.fold_fingerprint != train.identities["shared_fold_fingerprint"]
            or label_fingerprint(X.index, y) != train.identities["train_label_fingerprint"]):
        raise ValueError("R3 training or fold identity differs")
    controls = frozen_routes(train, receipt)
    settings = runner.settings_record(runner.primary_settings("fold_label_excluded"))
    budget = allocation(policy)
    start = perf_counter()
    folds = []
    for k, (outer, held) in enumerate(side.folds):
        inner = FoldPlan.build(y.iloc[outer], policy["nesting"]["inner"], bc.SEED)
        screens = []
        for j, (tr, va) in enumerate(inner):
            fit, valid = outer[tr], outer[va]
            reg.check_partition(X.index[outer], X.index[held], X.index[fit], X.index[valid])
            screens.append(dict(inner=j, **partition(X.iloc[fit], y.iloc[fit], X.iloc[valid], y.iloc[valid])))
        folds.append(dict(outer=k, screens=screens, contract="frozen", contract_sha256=binning_identity()["sha256"],
                          disposition="inconclusive",
                          arm_eligibility=dict.fromkeys(ARMS, "independent paired routes unavailable")))
    run_id = records.start_run(commit=5, root=reg.ROOT, notebook=reg.NOTEBOOK, code_files=FILES,
                               seeds={"fold": bc.SEED})
    return records.write_run_record(run_id, NAME, dict(policy=reg.DIGEST, population=dict(train.identities),
        baseline=receipt["content_sha256"], pr42=candidate["content_sha256"], settings=settings,
        tables=receipt["tables_sha256"], historical_routes=controls, historical_scope="descriptive only",
        historical_sensitivity=candidate["sensitivity"]["summary"], fold0=candidate["sensitivity"]["persists"],
        ordered_bins=RF_FEATURES_BINARY, base_contract=binning_identity(), folds=folds,
        registered_shares=bc.frozen_shares("NSD"), registered_halfwidths=bc.window_halfwidths("NSD"),
        cut_engineer_fits=sum(len(f["screens"]) for f in folds), cost=budget, screen_seconds=perf_counter()-start, production_contract=None,
        handoff=policy["nesting"]["handoff"], reason="GLASS inner Pass 2 rules are selected on the "
        "remainder. Independently issued paired two-pass routes require a new nested sweep."))


def read(run_id):
    receipt, candidate = parents()
    r = records.read_run_record(run_id, NAME, root=reg.ROOT)
    if (r["run"]["run_id"] != run_id or r["policy"] != reg.DIGEST or r["baseline"] != receipt["content_sha256"]
            or r["pr42"] != candidate["content_sha256"] or r["base_contract"] != binning_identity()
            or r["ordered_bins"] != RF_FEATURES_BINARY or r["cost"] != allocation(reg.policy())
            or r["settings"] != runner.settings_record(runner.primary_settings("fold_label_excluded"))
            or r["population"] != receipt["population"] or r["tables"] != receipt["tables_sha256"]
            or r["fold0"] != candidate["sensitivity"]["persists"]
            or r["historical_sensitivity"] != candidate["sensitivity"]["summary"]
            or r["production_contract"] is not None or len(r["folds"]) != 5):
        raise ValueError("Incompatible R3 receipt")
    for k, fold in enumerate(r["folds"]):
        if (fold["outer"] != k or fold["contract"] != "frozen" or fold["disposition"] != "inconclusive"
                or fold["contract_sha256"] != binning_identity()["sha256"]
                or fold["arm_eligibility"] != dict.fromkeys(ARMS, "independent paired routes unavailable")
                or [s["inner"] for s in fold["screens"]] != [0, 1, 2]):
            raise ValueError("Incomplete R3 inner screens or incompatible joint disposition")
        for screen in fold["screens"]:
            procedures = screen["procedures"]
            if set(procedures) != set(SCOPES):
                raise ValueError("Incomplete matched R3 comparison")
            for name, item in procedures.items():
                fit = item["fit"]
                local = name == bc.SENSITIVITY["name"]
                scope = SCOPES[name]
                if (item["reference_scope"] != scope or fit["procedure"] != name
                        or fit["fit_rows"] != screen["fit_rows"]
                        or item["independent_cut"] != (local and fit["feasible"])):
                    raise ValueError("Incompatible R3 cut provenance")
                if fit["feasible"] and item["contract_digest"] != records.content_digest(dict(
                        base=r["base_contract"]["sha256"], reference=scope, procedure=name, cuts=fit["cuts"])):
                    raise ValueError("Incompatible fitted R3 contract")
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", metavar="RUN_ID")
    args = parser.parse_args()
    if args.verify:
        print(read(args.verify)["content_sha256"])
    else:
        print(run(draw_training_side()))
