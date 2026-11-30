"""PR 44 Step 5B.2. Replay independent first-issued GLASS evidence."""
import argparse
from collections import defaultdict
from time import perf_counter

import numpy as np
import pandas as pd

from feature_research import router_outer as outer
from feature_research import research_records as records, upstream_registration as reg

PARENT = "c5_20261129_203014"
DIGEST = "b2c891d3cce8eafec89235a0e26765d4ec1fb1d4d11832fc8c91b0e0b072ec3f"
HISTORY = "c5_20261126_184203"
HIST_DIGEST = "971f8a374ad2ae4b4ddbb595c5fc5e63690e17b8c03991d78eec662e9f72fed3"
NAME = "router_rule_evidence"


def identity(route, segment):
    # The historical independent_evidence gate uses this pass and sorted literal tuple.
    return route, tuple(sorted(tuple(literal) for literal in segment))


def rate(n, d):
    return n / d if d else None


def support(mask, y):
    n, positive = int(mask.sum()), int(y[mask].sum())
    return dict(rows=n, positives=positive, negatives=n-positive)


def measure(k, labels, data, rules, producer):
    rows = data["row"]
    if not labels.index.is_unique or not np.array_equal(rows, labels.index):
        raise ValueError("Independent rule rows differ from ordered fold labels")
    y = labels.to_numpy()
    masks, routes = data["matches"], data["route"]
    outer.check_rule_routes(rules, masks, routes)
    raw = masks[::2]
    total = raw.sum(axis=0)
    remainder = routes != "pass1"
    result = []
    for i, rule in enumerate(rules):
        is_p2 = rule["route"] == "pass2"
        eligible = remainder if is_p2 else np.ones(len(y), dtype=bool)
        match, first = masks[2*i:2*i+2]
        population, issued = support(eligible,y), support(first,y)
        correct = issued["positives" if is_p2 else "negatives"]
        reliability = rate(correct, issued["rows"])
        prevalence = rate(population["positives"],population["rows"])
        class_rate = (prevalence if is_p2 else 1-prevalence) if prevalence is not None else None
        result.append(dict(fold=k, producer=producer, sequence=i, **rule,
            eligible=population, matched=support(match,y), eligible_matches=support(match & eligible,y),
            first_issued=issued, earlier_overlap=support(match & ~first,y),
            unique_stored_match=support(match & (total == 1),y),
            first_issued_also_matched_later=support(first & (total > 1),y),
            marginal_correct=correct, marginal_incorrect=issued["rows"]-correct,
            incremental_coverage=rate(issued["rows"],len(y)), eligible_positive_rate=prevalence,
            issued_reliability=reliability, issued_class_lift=rate(reliability,class_rate)
                if reliability is not None else None,
            issued_minus_fit_reliability=None if reliability is None else reliability-rule["precision"]))
    return result


def historical_targets(history, current):
    evidence = history["rule_evidence"]
    flagged = {identity(*r) for r in evidence["triggered_rules"]}
    unsupported = {identity(*r["rule"]):r["rows"] for r in evidence["unsupported"]}
    gates = {identity(*g["rule"]):g for g in evidence["inner_gate"]}
    targets = []
    for key in sorted(flagged | unsupported.keys()):
        previous = [r for r in evidence["producers"] if identity(r["route"],r["segment"]) == key]
        if not previous:
            raise ValueError("Missing historical producer")
        gate = gates.get(key)
        historical_support = bool(gate and sum(n >= 100 for n in gate["counts"]) >= 2)
        if gate and historical_support != gate["transfer_supported"]:
            raise ValueError("Historical inner support disagrees with the recorded gate")
        hits = current.get(key, [])
        targets.append(dict(route=key[0],segment=key[1],historical_producers=previous,
            historical_inner_gate=gate, historical_support=historical_support,
            historical_gap_flag=key in flagged, historical_unsupported_rows=unsupported.get(key),
            outer_occurrences=[dict(fold=r["fold"],sequence=r["sequence"],id=r["id"]) for r in hits],
            disposition="recurred; descriptive outer evidence" if hits else "absent from selected outer rules",
            current_confidence_transfer="unavailable"))
    return targets


def derive():
    parent = outer.read(PARENT)
    if parent["content_sha256"] != DIGEST:
        raise ValueError("Unexpected Step 5B.1 evidence")
    hist = records.read_run_record(HISTORY,"holdout_glass",root=reg.ROOT.parent/"pr43")
    settings = outer.runner.settings_record(outer.runner.primary_settings("fold_label_excluded"))
    if (hist["content_sha256"] != HIST_DIGEST or hist["run"]["run_id"] != HISTORY
            or hist["settings"]["stage2"] != settings):
        raise ValueError("Unexpected historical GLASS source or feature semantics")
    root = reg.ROOT/PARENT
    if outer.sha256_file(root/"outer_labels.npz") != parent["labels"]:
        raise ValueError("Changed independent label stream")
    with np.load(root/"outer_labels.npz",allow_pickle=False) as data:
        labels = pd.DataFrame(dict(y=data["y"],fold=data["fold"]),index=data["row"])
    observations = []
    grouped = defaultdict(list)
    for k in range(5):
        name = f"outer_glass{k}"
        fit = outer.get(PARENT,name+"_fit")
        producer = fit["content_sha256"]
        if producer != parent["sources"][name+"_fit"] or outer.sha256_file(root/(name+".npz")) != fit["streams"]:
            raise ValueError("Changed rule producer")
        with np.load(root/(name+".npz"),allow_pickle=False) as data:
            fold = measure(k,labels.loc[labels.fold == k,"y"],data,fit["rules"],producer)
        for row in fold:
            grouped[identity(row["route"],row["segment"])].append(row)
        observations.extend(fold)
    for rows in grouped.values():
        folds = sorted({r["fold"] for r in rows})
        for row in rows:
            row["recurring_folds"] = folds
    transitions = parent["matched_route_counts"]
    aliases = {}
    for arm,summary in parent["summaries"].items():
        counts = summary["pooled"]["counts"]
        diagonal = dict(pass1=counts["pass1_rows"],pass2=counts["pass2_rows"],
                        uncertain=summary["pooled"]["decisions_by_class"]["uncertain"]["positive"]
                        + summary["pooled"]["decisions_by_class"]["uncertain"]["negative"])
        aliases[arm] = {s:{t:n if s == t else 0 for t in diagonal} for s,n in diagonal.items()}
    return dict(parent=dict(run=PARENT,digest=DIGEST,r3=outer.R3_DIGEST,r4=outer.R4_DIGEST,policy=reg.DIGEST),
        historical=dict(run=HISTORY,digest=HIST_DIGEST,design="PR 43 simulated holdout; producer -1 is full fitting pool"),
        targets=historical_targets(hist,grouped),rule_observations=observations,
        definitions=dict(match="Stored producer mask; eligible_matches intersects the actual pass population.",
            unique_stored_match="Rows matched by only this rule among all stored masks.",
            incremental_coverage="First-issued count / all independent fold rows, in fitted order.",
            issued_class_lift="First-issued precision (Pass 2) or NPV (Pass 1) / eligible class rate.",
            order="First-issued rows also matched later describe attribution sensitive to order; no removal experiment."),
        transfer=dict(eligible=False,reason="No compatible PR 44 fitting-local ledger of rule-specific first issues "
            "in two inner folds with >=100 each. Inner Pass 1 selections and remainder or union counts do not "
            "identify those observations. PR 43 inner gates apply to its simulated fitting population only."),
        transitions=dict(glass_to_rf=transitions,reference_to_finalist=aliases,
            historical_to_current="unavailable; different producer fitting populations",
            refitted_ablation=parent["ablations"]), cumulative=parent["cumulative"],additional_fits=0,
        handoff="PR 45 retains frozen procedures. F10 uses the existing outer stream identities. "
            "PR 48: investigate unique correct votes, selective abstention, and downstream population changes "
            "with matched voters, fitting-local selection and independent evaluation.")


def run():
    start = perf_counter()
    evidence = derive()
    run = records.start_run(commit=5,root=reg.ROOT,notebook=reg.NOTEBOOK,
        code_files=(*outer.FILES,"feature_research/router_rule_evidence.py"),seeds={})
    return records.write_run_record(run,NAME,dict(evidence=evidence,replay_seconds=perf_counter()-start))


def read(run_id):
    record = outer.get(run_id,NAME)
    if records.content_digest(derive()) != records.content_digest(record["evidence"]):
        raise ValueError("Rule evidence differs from authenticated sources")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",metavar="RUN_ID")
    args = parser.parse_args()
    print(read(args.verify)["content_sha256"] if args.verify else run())
