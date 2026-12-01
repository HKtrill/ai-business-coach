"""
PR 44 Step 6A.2. Executes the accepted F10 registration (``f10_registration``, run c6_20261130_131706).

The registration's protocol, bindings, helpers and locked PR 43 controls are used as accepted; this
module applies them and adds nothing to the protocol. ``f10_registration.py`` stays unchanged because
the accepted record binds its digest. Only ``stage3_proba`` differs between the frozen, matched
reference and candidate streams. The GLASS formula re-applies the stored fold configurations (zero
fits). Meta-XGBoost scores all three streams with the five fold models that ``meta_control`` re-creates
once and proves exact. Each stream's whole-system outcome is PR 43's registered-rule accounting
(``stage4_nested._fold_row`` and ``_pooled``) at the stored locks, and the frozen stream must
reproduce the PR 43 record exactly.

``evaluate`` runs on Windows, where the pinned Step 2A tables and local PR 43 scores live. It writes a
plan record, the scoring archive and then the completed record; a failure after the plan is charged in an
incomplete record. ``read`` replays every statistic from the archive without fitting. Nothing here fits a
transfer producer: only a candidate-specific crossing carries an approval request.
"""
import argparse
from io import BytesIO
from itertools import combinations
import json

import numpy as np
import pandas as pd

from feature_research import f10_registration as f10, research_records as records, stage4_nested as nested
from feature_research import stage4_policy, upstream_registration as registration
from feature_research import voter_diagnostics as voters
from feature_research.stage1_screens import _summary
from feature_research.training_side import draw_training_side
from glass_pipeline.glass_arbiter.arbiter import meta_arbiter
from stage1_calibration.evidence import stratified_bootstrap_delta
from upstream_regeneration.records import file_sha256_lf

NAME = "f10_evaluation"
PLAN = "f10_evaluation_plan"
INCOMPLETE = "f10_evaluation_incomplete"
ARCHIVE = "f10_scores.npz"
ROOT = f10.ROOT
NOTEBOOK = f10.NOTEBOOK
REGISTRATION = {"run_id": "c6_20261130_131706",
                "content_sha256": "f443f0bf0b3a4e537a70bb99f0e28dd3b37271ee5e71f60f571efb8fa2078f67",
                "protocol_sha256": "0687dbae2a5016fbad33b2eb1bf17728af623b8d87759bf408ca08de012d5566"}
FILES = ("feature_research/f10_evaluation.py", *f10.FILES)
ARBITERS = ("glass_formula", "meta_xgb")
VOTER_SLOTS = {"lr": "Stage 1 MLP vote: stage1_proba >= fold lr cut",
               "ebm": "Stage 3 XGBoost vote: stage3_proba >= fold ebm cut",
               "router": "PR 35 RF vote: 1 on Pass 2, 0 on Pass 1, absent (never incorrect) when deferred"}
# Per-row means under the fold x class bootstrap (class counts are fixed in every replicate).
BOOTSTRAPPED = {"loss": "benefit", "loss_defer_0.1": "benefit", "loss_defer_0.5": "benefit",
                "coverage": "delta", "positive_retention": "delta", "negative_retention": "delta",
                "effective_recall": "delta"}
DELTAS = ("loss", "loss_defer_0.1", "loss_defer_0.5", "coverage", "positive_retention", "negative_retention",
          "effective_recall", "retained_prevalence", "f2", "risk", "kept", "tp", "fp", "tn", "fn",
          "deferred_positive", "deferred_negative")
EVIDENCE = ("populations", "stage3", "whole_system", "contrasts", "voters", "margins", "saturation",
            "transfer", "handoff")
HANDOFF = {  # registered handoff item -> where this record holds its F10 evidence
    "shared Stage 3 feature-contract decision": "stage3 and contrasts C2 (jed_alone under the deferred shared revision)",
    "calibration saturation and a prospectively specified remedy": "saturation (no remedy is evaluated here)",
    "conditional XGBoost shortlist": "contrasts C2 and C3, their descriptive verdicts and transfer",
    "retained Stage 1 and Stage 2 references": "execution.companions_unchanged and router_transitions",
    "unsupported symbolic confidence transfer": "transfer.symbolic (not applicable: no changed router stream)",
    "opt-in balanced SAGA correction and its activation conditions": "not evaluated by F10",
    "rebuild versus reuse dependencies for one coordinated production regeneration": "transfer and accounting",
}
APPROVAL = {  # candidate-specific crossings only; the producer is the registered transfer_control
    "status": "A costed PR 45 decision and explicit approval are required. No conditional transfer fitting is "
              "authorized and none has been performed.",
    "pr45_decision": "Whether PR 45's shared Stage 3 contract decision for the coordinated regeneration needs "
                     "evidence that the jed_alone contract keeps its Stage 4 movement when one full-training producer "
                     "replaces fold producers. The conditional producer is a single fixed balanced jed_alone "
                     "configuration (producer.configuration). It does not reproduce the fold-dependent shortlisted "
                     "procedure, and its results are not shortlist results.",
    "existing_evidence": "F10 streams are cross-fitted held-out predictions: each training row is scored by the fold "
                         "producer fitted without it, not by an average of producers. No full-training jed_alone "
                         "producer exists, and the PR 43 simulated-split shifts cover only the baseline producer, "
                         "whose producer code differs from the current files.",
    "expected_value": "T1 compares the fixed-configuration full-training jed_alone producer with the average of its "
                      "five fold producers on the 6,590 simulated-split rows at PR 43 locked actions; T2 compares the "
                      "matched baseline producer under the same configuration. Together they show whether the shared "
                      "contract adds a full-versus-fold shift beyond the baseline's. They neither confirm the C2 "
                      "movement of the shortlisted procedure nor confer adoption.",
}
DISPOSITION = {
    "candidate": "candidate-specific crossing: a costed PR 45 decision and explicit approval are required before "
                 "any conditional fit",
    "joint": "joint crossing: unresolved pending independent review; no fitting",
    "drift": "every crossing is explained by C1: crossings and attribution recorded; no candidate-fitting request",
    "none": "no crossing",
}


# ----------------------------------------------------------------------
# authenticated parents
# ----------------------------------------------------------------------
def registration_record(*, compatibility=False):
    """The accepted registration, its pinned digests and the implementation it bound (notebook excepted)."""
    reg = f10.read(REGISTRATION["run_id"], compatibility=compatibility)
    if {k: reg[k] for k in ("content_sha256", "protocol_sha256")} != {k: REGISTRATION[k] for k in
                                                                    ("content_sha256", "protocol_sha256")}:
        raise ValueError("F10 registration differs from the accepted record")
    changed = sorted(f for f, h in reg["code"]["files_sha256_lf"].items()
                     if f != NOTEBOOK and (h is None or file_sha256_lf(records.BANK_ROOT / f) != h))
    if changed:
        raise ValueError(f"Implementation differs from the accepted F10 registration: {changed}")
    return reg


def context(reg, y):
    """Authenticated Stage 3 streams, PR 43 registered-rule outcomes and the registered settings."""
    stage3, nest, inv = f10._record("stage3"), f10._record("nested"), reg["inventory"]
    rules = {arm: nest["procedures"]["blackbox"][arm]["rules"]["registered"] for arm in ARBITERS}
    controls = inv["stage4_controls"]
    if any(rules[arm]["folds"]["cut"] != controls[arm]["deferral_cut"] or not all(rules[arm]["folds"]["feasible"])
           or rules[arm]["folds"]["outer_fold"] != list(range(5)) for arm in ARBITERS):
        raise ValueError("PR 43 registered-rule locks differ from the registered controls")
    return {"stage3": f10._stage3_archive(stage3, y), "rules": rules, "controls": controls,
            "stage3_endpoint": {k: stage3["endpoints"]["XGB"][k] for k in ("benefit", "fold_benefit_sd")},
            "populations": inv["populations"],
            "frozen_cut": inv["stage3_streams"]["score_spaces"]["0"]["frozen"]["cut"],
            "transfer_cost": reg["accounting"]["transfer"], "transfer_control": inv["transfer_control"],
            "policy": stage4_policy.load_policy(),
            "protocol": reg["protocol"]}


def _binding():
    return {**REGISTRATION, "implementation": "every file bound by the registration is unchanged (notebook excepted)"}


# ----------------------------------------------------------------------
# scoring (Windows: pinned Step 2A tables)
# ----------------------------------------------------------------------
def _formula(arm, fitted, rows):
    """``Formula.score`` plus meta_arbiter's signed contributions (LR, Stage 3, router order)."""
    trace = np.empty((len(rows), 3, 2))
    d, rank, _, conf = meta_arbiter(*arm._voters(rows), fitted["lr"], fitted["ebm"], fitted["weights"],
                                    allow_abstain=False, return_confidence=True,
                                    glass_base_rate=rows.router_base_rate.to_numpy(), contribution_trace=trace)
    score = arm.score(fitted, rows)
    if not all(np.array_equal(score[c].to_numpy(), v) for c, v in
               (("ranking", rank), ("decision", d), ("confidence", conf))):
        raise ValueError("Contribution trace changed the locked formula scores")
    return score, trace[:, :, 0]


def score_streams(table, outer, row_id, controls, streams, models=None):
    """
    Locked PR 43 scores for each substitution: the stored fold configurations (zero formula fits) and,
    when given, the D1 Meta-XGBoost fold models (reused for every stream, never fitted here).
    """
    n, outer = len(table), np.asarray(outer)
    z = {"row_id": table.index.to_numpy(), "y": table.y.to_numpy(), "outer": outer,
         "route": table.route.to_numpy(dtype=str), "stage1_vote": np.zeros(n, bool)}
    formula, meta = nested.Formula(), nested.MetaXGB(controls["meta_xgb"]["candidates"])
    fixed, routes = table.drop(columns="stage3_proba"), {}
    for role, p in streams.items():
        rows = f10.substitute(table, row_id, p)
        if not rows.drop(columns="stage3_proba").equals(fixed):
            raise ValueError(f"{role}: a companion column changed")
        routes[role] = rows.route.to_numpy()
        out = {"ranking": np.full(n, np.nan), "decision": np.full(n, -1), "confidence": np.full(n, np.nan),
               "signed": np.full((n, 3), np.nan)}
        parts = []
        for k, fitted in enumerate(controls["glass_formula"]["configuration"]):
            at = outer == k
            score, signed = _formula(formula, fitted, rows[at])
            for c in ("ranking", "decision", "confidence"):
                out[c][at] = score[c].to_numpy()
            out["signed"][at] = signed
            z["stage1_vote"][at] = rows.stage1_proba.to_numpy()[at] >= fitted["lr"]
            if models is not None:
                parts.append((at, meta.score(models[k], rows[at]).ranking.to_numpy()))
        z.update({f"formula_{c}_{role}": v for c, v in out.items()})
        if parts:
            z[f"meta_ranking_{role}"] = np.full(n, np.nan, dtype=parts[0][1].dtype)
            for at, v in parts:
                z[f"meta_ranking_{role}"][at] = v
    return z, {"companions_unchanged": {role: True for role in streams},
               "router_transitions": {f"{a}/{b}": int(np.count_nonzero(routes[a] != routes[b]))
                                      for a, b in combinations(streams, 2)},
               "formula": {"fits": 0, "source": "stored PR 43 fold configurations"},
               "meta_models_reused_for": list(streams) if models is not None else []}


# ----------------------------------------------------------------------
# registered accounting at the stored locks
# ----------------------------------------------------------------------
def _locked(arm, y, outer, score, rule, policy):
    """``run_nested``'s registered-rule outer accounting for one stream at the stored PR 43 locks."""
    n, cost, f = len(y), policy["cost"], rule["folds"]
    frame = {"outer_fold": outer.copy(), "ranking": np.full(n, np.nan), "decision": np.full(n, -1),
             "confidence": np.full(n, np.nan), "cut": np.full(n, np.nan), "kept": np.zeros(n, bool)}
    rows = []
    for i, k in enumerate(f["outer_fold"]):
        at = outer == k
        locked = {"threshold": f["threshold"][i], "cut": f["cut"][i],
                  "inner": {key: f["inner_" + key][i] for key in nested.INNER_KEYS}}
        row, d, c, kept = nested._fold_row(arm, y[at], score[at], locked, policy)
        rows.append({"outer_fold": int(k), "rows": int(at.sum()), "feasible": True, **row})
        frame["ranking"][at], frame["decision"][at], frame["confidence"][at] = score.ranking.to_numpy()[at], d, c
        frame["cut"][at], frame["kept"][at] = locked["cut"], kept
    folds, out = pd.DataFrame(rows), pd.DataFrame(frame, index=score.index)
    d, kept = out.decision.to_numpy(), out.kept.to_numpy()
    out["row_loss"] = np.where(~kept, cost["defer"], np.where(d > y, cost["fp"], np.where(d < y, cost["fn"], 0.0)))
    result = {"folds": folds.to_dict("list"),
              "pooled": nested._pooled(folds, y, d, out.ranking.to_numpy(), kept, arm.probability, policy),
              "outer_predictions": {"rows": n, "columns": list(out.columns), "sha256": nested._digest(out)}}
    return records._canonical(result), out


def _score_frame(z, name, role):
    prefix, cols = ("formula", ("ranking", "decision", "confidence")) if name == "glass_formula" else ("meta", ("ranking",))
    return pd.DataFrame({c: z[f"{prefix}_{c}_{role}"] for c in cols}, index=pd.Index(z["row_id"]))


def _floors(folds, floors):
    ok = [cov >= floors["min_total"] and min(p, q) >= floors["min_each_class"]
          and min(pk, nk) >= floors["min_retained_each_class"]
          for cov, p, q, pk, nk in zip(*(folds["outer_" + k] for k in (
              "coverage", "positive_retention", "negative_retention", "positive_kept", "negative_kept")))]
    return {"compliant": ok, "all_folds": all(ok), "role": "descriptive (registered)"}


def _support(y, fold):
    counts = {str(k): {"positive": int(((fold == k) & (y == 1)).sum()), "negative": int(((fold == k) & (y == 0)).sum())}
              for k in range(5)}
    under = [k for k, c in counts.items() if min(c.values()) < 20]
    return {"folds": counts, "under_supported": under, "supported": not under}


def _row_terms(frame, y, cost):
    """Per-row quantities whose means are the registered whole-system outcomes."""
    d, kept, n, p = frame.decision.to_numpy(), frame.kept.to_numpy(), len(y), int(y.sum())

    def loss(defer):
        return np.where(~kept, defer, np.where(d > y, cost["fp"], np.where(d < y, cost["fn"], 0.0)))
    return {"loss": loss(cost["defer"]), **{f"loss_defer_{x:g}": loss(x) for x in cost["sensitivity_defer"]},
            "coverage": kept.astype(float), "positive_retention": (kept & (y == 1)) * (n / p),
            "negative_retention": (kept & (y == 0)) * (n / (n - p)),
            "effective_recall": (kept & (d == 1) & (y == 1)) * (n / p)}


def _interval(d, y, fold, u):
    return stratified_bootstrap_delta(d, y, fold, replicates=u["replicates"], seed=u["seed"], level=u["level"])


def _row_log_loss(y, p):
    """The registered per-row convention: machine-epsilon clipping (stage1_optimization._bootstrap)."""
    eps = np.finfo(float).eps
    q = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return -np.where(y == 1, np.log(q), np.log1p(-q))


def _saturated(y, *streams):
    edge = np.zeros(len(y), bool)
    wrong = np.zeros(len(y), bool)
    for p in streams:
        edge |= (p == 0) | (p == 1)
        wrong |= ((p == 0) & (y == 1)) | ((p == 1) & (y == 0))
    return {"saturated": edge, "wrong_label_saturated": wrong}


def _concentration(d, masks, row_id, top=10):
    """Contributions to a delta (candidate minus reference); shares of the net delta."""
    n, net = len(d), float(d.sum())
    share = lambda s: None if net == 0 else s / net  # noqa: E731
    out = {"net": net / n}
    for name, m in masks.items():
        s = float(d[m].sum())
        out[name] = {"rows": int(m.sum()), "contribution": s / n, "share": share(s)}
    order = np.argsort(-np.abs(d), kind="stable")[:top]
    s = float(d[order].sum())
    out["top10"] = {"contribution": s / n, "share": share(s),
                    "rows": [{"row_id": int(row_id[i]), "contribution": float(d[i]) / n} for i in order]}
    return out


def _flips(y, before, after, names=("to_positive", "to_negative")):
    """Gross and net flips of a binary state by true class (``net`` = first name minus second)."""
    out = {}
    for label, cls in (("negative", 0), ("positive", 1)):
        m = y == cls
        up, down = int((~before[m] & after[m]).sum()), int((before[m] & ~after[m]).sum())
        out[label] = {names[0]: up, names[1]: down, "gross": up + down, "net": up - down}
    return out


def _spread(x):
    x = np.asarray(x, dtype=float)
    if not x.size:
        return {"n": 0}
    q = np.quantile(x, [.05, .25, .5, .75, .95])
    return {"n": int(x.size), "mean": float(x.mean()), **{f"q{p:02d}": float(v) for p, v in zip((5, 25, 50, 75, 95), q)}}


def _mean(x):
    return float(x.mean()) if x.size else None


def _by_class(x, y):
    return {"negative": _spread(x[y == 0]), "positive": _spread(x[y == 1])}


# ----------------------------------------------------------------------
# the registered evidence (pure: replayed from the archive without fitting)
# ----------------------------------------------------------------------
def evidence(z, ctx):
    a, protocol, policy = ctx["stage3"], ctx["protocol"], ctx["policy"]
    y, outer, row_id = z["y"], z["outer"], z["row_id"]
    if not (np.array_equal(row_id, a["row_id"]) and np.array_equal(y, a["y"]) and np.array_equal(outer, a["fold"])):
        raise ValueError("Scoring archive rows, labels or folds differ from the authenticated Stage 3 streams")
    roles = tuple(f10.ROLES)
    comparisons = {c: (v["reference"], v["candidate"]) for c, v in protocol["comparisons"].items() if isinstance(v, dict)}
    p3 = {role: a[f10.ROLES[role]["calibrated"]] for role in roles}
    deferred = np.asarray(a["XGB_deferred"], dtype=bool)
    arbiters = [arm for arm in ARBITERS if arm == "glass_formula" or "meta_ranking_frozen" in z]
    ebm_cut = np.array([c["ebm"] for c in ctx["controls"]["glass_formula"]["configuration"]])[outer]
    stage3_vote = {role: p3[role] >= ebm_cut for role in roles}
    for role in roles:  # the archived formula contributions agree with the authenticated Stage 3 streams
        s = z[f"formula_signed_{role}"]
        for j, vote in ((0, z["stage1_vote"]), (1, stage3_vote[role])):
            if not np.array_equal((s[:, j] > 0)[s[:, j] != 0], vote[s[:, j] != 0]):
                raise ValueError(f"{role}: formula votes disagree with the archived streams")

    out = {"populations": _populations(z, ctx, deferred, arbiters),
           "stage3": _stage3(a, ctx, comparisons, deferred),
           "whole_system": {}, "contrasts": {}, "handoff": HANDOFF}
    if set(HANDOFF) != set(protocol["handoff"]):
        raise ValueError("Handoff items differ from the registered protocol")
    frames = {}
    for name in arbiters:
        arm = nested.Formula() if name == "glass_formula" else nested.MetaXGB(ctx["controls"]["meta_xgb"]["candidates"])
        out["whole_system"][name] = {}
        for role in roles:
            res, frames[name, role] = _locked(arm, y, outer, _score_frame(z, name, role), ctx["rules"][name], policy)
            out["whole_system"][name][role] = {**res, "class_floors": _floors(res["folds"], policy["coverage"])}
        stored = {k: ctx["rules"][name][k] for k in ("folds", "pooled", "outer_predictions")}
        f10.require_same(stored, {k: out["whole_system"][name]["frozen"][k] for k in stored}, f"{name}.frozen_vs_pr43")
        out["whole_system"][name]["frozen"]["equals_pr43"] = True
        out["contrasts"][name] = {c: _contrast(name, out["whole_system"][name], frames, r, k, z, ctx)
                                  for c, (r, k) in comparisons.items()}
    out["voters"] = _voters(z, comparisons, stage3_vote)
    out["margins"] = _margins(z, a, ctx, comparisons, frames, arbiters, deferred)
    out["saturation"] = {
        "convention": "exact 0 and 1 on each stream; contributions are per-row log-loss (machine-epsilon clipping) "
                      "or policy-loss differences, candidate minus reference, divided by population rows; shares are "
                      "of the net delta. Saturated rows stay in every registered evaluation.",
        "counts": {role: {pop: {space: f10.saturation(y[m], a[f10.ROLES[role][space]][m]) for space in ("calibrated", "raw")}
                          for pop, m in (("all_rows", np.ones(len(y), bool)), ("common_frozen_deferral", deferred))}
                   for role in roles},
        "stage3": {c: {space: _concentration(
                        _row_log_loss(y[deferred], a[f10.ROLES[k][space]][deferred])
                        - _row_log_loss(y[deferred], a[f10.ROLES[r][space]][deferred]),
                        _saturated(y[deferred], a[f10.ROLES[r][space]][deferred], a[f10.ROLES[k][space]][deferred]),
                        row_id[deferred]) for space in ("calibrated", "raw")}
                   for c, (r, k) in comparisons.items()},
        "policy_loss": {name: {c: _concentration(frames[name, k].row_loss.to_numpy() - frames[name, r].row_loss.to_numpy(),
                                                 _saturated(y, p3[r], p3[k]), row_id)
                               for c, (r, k) in comparisons.items()} for name in arbiters},
    }
    out["transfer"] = _transfer(out["contrasts"], comparisons, ctx)
    return records._canonical(out)


def _populations(z, ctx, deferred, arbiters):
    y, outer, pops = z["y"], z["outer"], ctx["populations"]
    common, actual = f10._population(deferred, y), pops["actual_router_deferral"]["blackbox"]
    if (common["mask_sha256"] != pops["common_frozen_deferral"]["blackbox"]["mask_sha256"]
            or not np.array_equal(deferred, z["route"] == "uncertain")):
        raise ValueError("Common frozen deferral differs from the registration or the archived routes")
    if not actual["equals_frozen"] or actual["mask_sha256"] != common["mask_sha256"]:
        raise ValueError("Actual router deferrals differ from the frozen mask; the registration requires a separate evaluation")
    finite = {f"{name}/{role}": float(np.isfinite(_score_frame(z, name, role).ranking.to_numpy()).mean())
              for name in arbiters for role in f10.ROLES}
    return {"all_rows": {**f10._population(np.ones(len(y), bool), y), "support": _support(y, outer)},
            "common_frozen_deferral": {**common, "support": _support(y[deferred], outer[deferred]),
                                       "router": "PR 35 RF, PR 38/39 cross-fit (Step 2A)",
                                       "stage3_producer": "XGBoost streams of stage3_optimization (black-box upstream)"},
            "actual_router_deferral": {"equals_frozen": True, "mask_sha256": actual["mask_sha256"],
                                       "results": "reused from common_frozen_deferral (identical mask)"},
            "prediction_coverage": finite}


def _stage3(a, ctx, comparisons, m):
    y, fold, u = a["y"], a["fold"], ctx["protocol"]["uncertainty"]

    def stream(role, field):
        if role == "frozen" and field == "flag":
            return a[f10.ROLES["frozen"]["raw"]] >= ctx["frozen_cut"]
        return a[f10.ROLES[role][field]]
    out = {}
    for c, (r, k) in comparisons.items():
        frame = pd.DataFrame({"y": y[m], "fold": fold[m], **{f"{space}_{side}": stream(role, space)[m]
                              for space in ("raw", "calibrated") for side, role in (("ref", r), ("new", k))}})
        s = _summary(frame)
        folds = [dict(fold=int(f), benefit=-v["calibrated"]["delta"]["log_loss"], calibrated=v["calibrated"]["delta"],
                      raw=v["raw"]["delta"]) for f, v in ((f, _summary(part)) for f, part in frame.groupby("fold"))]
        yy, ff = frame.y.to_numpy(), frame.fold.to_numpy()
        intervals = {f"{space}_log_loss_benefit": _interval(
                         _row_log_loss(yy, frame[f"{space}_ref"]) - _row_log_loss(yy, frame[f"{space}_new"]), yy, ff, u)
                     for space in ("calibrated", "raw")}
        intervals["brier_benefit"] = _interval((yy - frame.calibrated_ref) ** 2 - (yy - frame.calibrated_new) ** 2, yy, ff, u)
        out[c] = {"reference": r, "candidate": k, **s, "benefit": -s["calibrated"]["delta"]["log_loss"], "folds": folds,
                  "fold_benefit_sd": float(np.std([f["benefit"] for f in folds], ddof=1)), "intervals": intervals,
                  "interval_scope": "per-row additive quantities only; AP, ROC-AUC and ECE are point contrasts",
                  "flag_transitions": _flips(yy, stream(r, "flag")[m], stream(k, "flag")[m]),
                  "support": _support(yy, ff)}
    (c2,) = [c for c, rk in comparisons.items() if rk == ("matched_reference", "candidate")]
    accepted, observed = ctx["stage3_endpoint"], {"benefit": out[c2]["benefit"], "fold_benefit_sd": out[c2]["fold_benefit_sd"]}
    if observed != accepted:
        raise ValueError(f"{c2} does not reproduce the accepted Stage 3 XGBoost endpoint: {observed} != {accepted}")
    return {"population": "common_frozen_deferral (actual router deferral identical: reused)",
            "identity": {"comparison": c2, "accepted": accepted, "exact": True}, "comparisons": out}


def _contrast(name, results, frames, r, k, z, ctx):
    y, outer, policy, protocol = z["y"], z["outer"], ctx["policy"], ctx["protocol"]
    ref, cand, fr, fc = results[r], results[k], frames[name, r], frames[name, k]
    a, b = ref["pooled"]["outer"], cand["pooled"]["outer"]
    tr, tc = _row_terms(fr, y, policy["cost"]), _row_terms(fc, y, policy["cost"])
    intervals, effects = {}, {}
    for q, sense in BOOTSTRAPPED.items():
        sign = 1 if sense == "benefit" else -1      # benefit = reference - candidate; delta = candidate - reference
        intervals[f"{q}_{sense}"] = _interval(sign * (tr[q] - tc[q]), y, outer, protocol["uncertainty"])
        e = sign * (np.asarray(ref["folds"]["outer_" + q], float) - np.asarray(cand["folds"]["outer_" + q], float))
        effects[f"{q}_{sense}"] = {"folds": e.tolist(), "sd": float(np.std(e, ddof=1))}
    support = _support(y, outer)
    loss = intervals["loss_benefit"]
    matched = {}
    for g in policy["coverage"]["grid"]:
        key = f"{g:g}"
        per = [None if x is None or w is None else w - x
               for x, w in zip(ref["folds"][f"matched_{key}_risk"], cand["folds"][f"matched_{key}_risk"])]
        rw = (ref["pooled"]["matched_risk_row_weighted"][key], cand["pooled"]["matched_risk_row_weighted"][key])
        matched[key] = {"folds": per, "available_folds": sum(v is not None for v in per),
                        "brackets": {"reference": ref["folds"][f"matched_{key}_bracket"],
                                     "candidate": cand["folds"][f"matched_{key}_bracket"]},
                        "row_weighted_delta": None if None in rw else rw[1] - rw[0]}
    pa = (ref["pooled"]["partial_aurc_row_weighted"], cand["pooled"]["partial_aurc_row_weighted"])
    dr, dc = fr.decision.to_numpy() == 1, fc.decision.to_numpy() == 1
    kr, kc = fr.kept.to_numpy(), fc.kept.to_numpy()
    both = kr & kc
    return {
        "reference": r, "candidate": k,
        "delta": {q: None if a[q] is None or b[q] is None else b[q] - a[q] for q in DELTAS},
        "benefit": a["loss"] - b["loss"], "intervals": intervals, "fold_effects": effects, "support": support,
        "verdict": registration.verdict((loss["lower"], loss["upper"]), protocol["decision"]["margin"],
                                        safeguards=True, supported=support["supported"]),
        "verdict_role": "descriptive (upstream_registration.verdict on the 95% loss-benefit interval); cannot confer adoption",
        "partial_aurc_delta": None if None in pa else pa[1] - pa[0], "matched_risk": matched,
        "transitions": {"decisions": _flips(y, dr, dc), "retained_decisions": _flips(y[both], dr[both], dc[both]),
                        "retention": _flips(y, kr, kc, ("newly_retained", "newly_deferred")),
                        "router": 0, "router_basis": "one route array: companions unchanged (execution)"},
    }


def _voters(z, comparisons, stage3_vote):
    route, y = z["route"], z["y"]
    routed = route != "uncertain"
    router = np.where(routed, (route == "pass2").astype(float), np.nan)
    counts = {role: voters.vote_counts(pd.DataFrame({"route": route, "y": y, "lr": z["stage1_vote"], "ebm": v,
                                                     "router": router}))
              for role, v in stage3_vote.items()}
    return {"slots": VOTER_SLOTS, "counts": counts,
            "stage3_vote_transitions": {c: _flips(y, stage3_vote[r], stage3_vote[k]) for c, (r, k) in comparisons.items()},
            "interpretation": "agreement and sole-correct counts describe complementarity, not removal effects"}


def _margins(z, a, ctx, comparisons, frames, arbiters, m):
    y, outer, route = z["y"], z["outer"], z["route"]
    out = {"stage3_producer": {}, "scales": ctx["protocol"]["metrics"]["margins"]}
    for role in f10.ROLES:  # raw minus cut, per fold and per stream only
        margin = (a[f10.ROLES["frozen"]["raw"]] - ctx["frozen_cut"] if role == "frozen"
                  else a[f10.ROLES[role]["margin"]])
        out["stage3_producer"][role] = {str(k): _by_class(margin[m & (outer == k)], y[m & (outer == k)]) for k in range(5)}
    for name in arbiters:
        per, changes = {}, {}
        for role in f10.ROLES:
            f = frames[name, role]
            entry = {"confidence_minus_cut": _by_class(f.confidence.to_numpy() - f.cut.to_numpy(), y)}
            if name == "glass_formula":
                s = z[f"formula_signed_{role}"]
                entry["signed_mean"] = {v: {st: {lab: _mean(s[(route == st) & (y == c), j])
                                                 for lab, c in (("negative", 0), ("positive", 1))}
                                            for st in voters.STATES} for j, v in enumerate(voters.VOTERS)}
            else:
                threshold = np.array(ctx["rules"][name]["folds"]["threshold"])[outer]
                entry["p_minus_threshold"] = _by_class(f.ranking.to_numpy() - threshold, y)
            per[role] = entry
        for c, (r, k) in comparisons.items():
            fr, fk = frames[name, r], frames[name, k]
            changes[c] = {"confidence_minus_cut": _by_class(fk.confidence.to_numpy() - fr.confidence.to_numpy(), y)}
            if name == "glass_formula":
                changes[c]["stage3_signed"] = _by_class(z[f"formula_signed_{k}"][:, 1] - z[f"formula_signed_{r}"][:, 1], y)
            else:
                changes[c]["p"] = _by_class(fk.ranking.to_numpy() - fr.ranking.to_numpy(), y)
        out[name] = {"streams": per, "changes": changes}
    return out


def _transfer(contrasts, comparisons, ctx):
    t = ctx["protocol"]["transfer"]
    names = {rk: c for c, rk in comparisons.items()}
    c1, c2, c3 = (names[rk] for rk in (("frozen", "matched_reference"), ("matched_reference", "candidate"),
                                       ("frozen", "candidate")))
    movement = lambda c: {f"{c}/{arm}": {q: contrasts[arm][c]["delta"][q] for q in t["thresholds"]}  # noqa: E731
                          for arm in contrasts}
    deltas = {k: v for c in t["evaluated_on"] for k, v in movement(c).items()}
    trigger = f10.transfer_trigger(deltas)
    # attribution only: the same registered boundary applied to C1 tells whether producer drift crosses alone
    hits = {(name, q) for name, q, _ in trigger["numeric"]}
    drift = {(name, q) for name, q, _ in f10.transfer_trigger(movement(c1))["numeric"]}
    crossings = []
    for name, q, v in trigger["numeric"]:
        c, arm = name.split("/")
        kind = ("candidate-specific: C2 crosses" if (f"{c2}/{arm}", q) in hits else
                "explained by C1: producer drift crosses and C2 does not" if (f"{c1}/{arm}", q) in drift else
                "joint: neither C1 nor C2 crosses alone")
        crossings.append({"comparison": c, "arbiter": arm, "quantity": q, "delta": v, "attribution_class": kind,
                          "attribution": {k: contrasts[arm][k]["delta"][q] for k in (c1, c2, c3)},
                          "candidate_specific": kind.startswith("candidate")})
    fired, specific = trigger["expand"], any(x["candidate_specific"] for x in crossings)
    joint = any(x["attribution_class"].startswith("joint") for x in crossings)
    cost, control = ctx["transfer_cost"], ctx["transfer_control"]
    return {"trigger": trigger, "thresholds": t["thresholds"], "deltas": deltas, "crossings": crossings,
            "fired": fired, "candidate_specific": specific, "joint_review_required": joint,
            "disposition": DISPOSITION["candidate" if specific else "joint" if joint else "drift" if fired else "none"],
            "fits": 0, "authorized_fits": 0, "symbolic": t["symbolic"],
            "approval_request": None if not specific else {
                **APPROVAL, "rule": t["if_fired"],
                "crossings": [x for x in crossings if x["candidate_specific"]],
                "producer": {k: control[k] for k in ("identity", "configuration", "comparisons")},
                "cost": {"fits": cost["conditional_allocation"]["total"], "allocation": cost["conditional_allocation"],
                         "estimated_seconds": cost["estimated_seconds"], "cap": cost["cap"],
                         "hours_max": cost["hours_max"], "used": 0}}}


# ----------------------------------------------------------------------
# accounting, execution and authenticated replay
# ----------------------------------------------------------------------
def accounting(reg, meta, prior):
    """Stage 4 reproduction fits: registration, earlier incomplete executions and this one (failures included)."""
    base, chosen = reg["accounting"], reg["inventory"]["stage4_controls"]["meta_xgb"]["chosen"]
    s4 = base["f10"]["stage4_reproduction"]
    known = sum(p["fits"] for p in prior if p["fits"] is not None)
    return {"stage4_reproduction": {
                "registration": s4["cumulative"], "prior_incomplete": prior, "this_execution": meta["fits"],
                "expected_this_execution": len(chosen), "cumulative": s4["cumulative"] + known + meta["fits"],
                "unrecorded_upper_bound": sum(p["upper_bound"] for p in prior if p["fits"] is None),
                "verification": 0, "charged_to": s4["charged_to"]},
            "formula_fits": 0, "producer_fits": 0,
            "transfer": {**{k: base["transfer"][k] for k in ("cap", "hours_max", "conditional_allocation",
                                                              "estimated_seconds")}, "used": 0, "approved": False}}


def _prior(run_id):
    out = []
    for path in sorted(ROOT.glob(f"c6_*/{INCOMPLETE}.json")):
        if path.parent.name < run_id:
            r = records.read_run_record(path.parent.name, INCOMPLETE, root=ROOT)
            out.append({"run_id": path.parent.name, "fits": r["fits"], "upper_bound": r["upper_bound"]})
    return out


def _completed():
    """Published evaluations. A run whose completion failed carries an incomplete record instead."""
    return [p for p in ROOT.glob(f"c6_*/{NAME}.json") if not (p.parent / f"{INCOMPLETE}.json").exists()]


def evaluate():
    if _completed():
        raise RuntimeError("F10 is already evaluated; a repeat re-creates Meta-XGBoost again and needs approval")
    reg = registration_record(compatibility=True)      # zero-fit Windows checks of the registration
    ctx = context(reg, draw_training_side(indices_only=True).y_train)
    tables, _, _, _, reference, arrays, outer, _ = voters.verified_tables()
    if reference["content_sha256"] != f10.SOURCES["nested"][2]:
        raise ValueError("Verified PR 43 scores belong to another nested record")
    table, a, controls = tables["blackbox"], ctx["stage3"], ctx["controls"]
    streams = {role: a[fields["calibrated"]] for role, fields in f10.ROLES.items()}
    run = records.start_run(commit=6, seeds={"bootstrap": ctx["protocol"]["uncertainty"]["seed"], "meta_xgb": 42},
                            notebook=NOTEBOOK, root=ROOT, code_files=FILES)
    prior, meta = _prior(run.run_id), None
    # The run's first record creates its folder (plan, then archive, then result, as in stage1_optimization),
    # so the archive precedes the completed record and any later failure is charged in the same run.
    records.write_run_record(run, PLAN, {"registration": _binding(), "prior_incomplete": prior, "planned_fits": {
        "stage4_reproduction": len(controls["meta_xgb"]["chosen"]), "formula": 0, "producer": 0, "transfer": 0}})
    try:
        meta, models = f10.meta_control(table, outer, controls["meta_xgb"], arrays["blackbox.meta_xgb.outer.ranking"])
        z, execution = score_streams(table, outer, a["row_id"], controls, streams, models)
        sections = {"registration": _binding(), "execution": {**execution, "meta_xgb": meta},
                    "accounting": accounting(reg, meta, prior),
                    "archive": {"file": ARCHIVE, "arrays": {k: nested._array_digest(v) for k, v in z.items()}},
                    **evidence(z, ctx)}
        archive = BytesIO()
        np.savez_compressed(archive, **z)
        with open(run.folder / ARCHIVE, "xb") as fh:
            fh.write(archive.getvalue())
        return records.write_run_record(run, NAME, sections)
    except (Exception, KeyboardInterrupt) as exc:
        records.write_run_record(run, INCOMPLETE, {
            "registration": _binding(), "status": "incomplete", "reason": f"{type(exc).__name__}: {exc}",
            "meta_xgb": meta, "fits": None if meta is None else meta["fits"],
            "upper_bound": len(controls["meta_xgb"]["chosen"])})
        raise


def read(run_id, *, compatibility=False):
    """Authenticate the record and archive, then replay every statistic. Never fits."""
    if (ROOT / run_id / f"{INCOMPLETE}.json").exists():
        raise ValueError(f"{run_id} is an incomplete F10 evaluation")
    rec = records.read_run_record(run_id, NAME, root=ROOT)
    plan = records.read_run_record(run_id, PLAN, root=ROOT)
    reg = registration_record(compatibility=compatibility)
    f10.require_same(rec["registration"], _binding(), "registration")
    f10.require_same({"registration": plan["registration"], "prior_incomplete": plan["prior_incomplete"]},
                     {"registration": _binding(), "prior_incomplete": _prior(run_id)}, "plan")
    changed = [f for f in FILES if f != NOTEBOOK and rec["code"]["files_sha256_lf"].get(f) != file_sha256_lf(records.BANK_ROOT / f)]
    if changed:
        raise ValueError(f"F10 evaluation implementation differs: {changed}")
    with np.load(ROOT / run_id / ARCHIVE, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}
    if {k: nested._array_digest(v) for k, v in z.items()} != rec["archive"]["arrays"]:
        raise ValueError("F10 scoring archive differs from its record")
    ctx = context(reg, draw_training_side(indices_only=True).y_train)
    replay = evidence(z, ctx)
    for key in EVIDENCE:
        f10.require_same(rec[key], replay[key], key)
    f10.require_same(rec["accounting"], accounting(reg, rec["execution"]["meta_xgb"], _prior(run_id)), "accounting")
    if compatibility:  # zero fits: re-apply the stored formula configurations to the pinned tables
        tables, _, _, _, _, _, outer, _ = voters.verified_tables()
        a = ctx["stage3"]
        again, _ = score_streams(tables["blackbox"], outer, a["row_id"], ctx["controls"],
                                 {role: a[f["calibrated"]] for role, f in f10.ROLES.items()})
        bad = [k for k, v in again.items() if not np.array_equal(v, z[k])]
        if bad:
            raise ValueError(f"Archived formula scores differ from the pinned tables: {bad}")
    return rec


def report(rec):
    s4 = rec["accounting"]["stage4_reproduction"]
    print(rec["run"]["run_id"], rec["content_sha256"])
    print("Meta-XGBoost:", rec["execution"]["meta_xgb"], "| Stage 4 reproduction fits:", s4["this_execution"],
          "this execution,", s4["cumulative"], "cumulative")
    print("Stage 3 C2 identity:", rec["stage3"]["identity"])
    for arm, cs in rec["contrasts"].items():
        for c, r in cs.items():
            i = r["intervals"]["loss_benefit"]
            print(f"{arm:13s} {c:26s} benefit {r['benefit']:+.6f} [{i['lower']:+.6f}, {i['upper']:+.6f}] {r['verdict']}")
    t = rec["transfer"]
    print("Transfer trigger fired:", t["fired"], "|", t["disposition"])
    if t["fired"]:
        print(json.dumps({"crossings": t["crossings"], "approval_request": t["approval_request"]}, indent=1))
    if t["approval_request"] is not None:
        print("STOP. No conditional fit is authorized; a costed PR 45 decision and explicit approval are required.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--evaluate", action="store_true")
    group.add_argument("--verify", metavar="RUN_ID")
    parser.add_argument("--compatibility", action="store_true", help="also re-apply the formula to the pinned tables")
    args = parser.parse_args()
    if args.evaluate:
        path = evaluate()
        print(path)
        report(records.read_run_record(path.parent.name, NAME, root=ROOT))
    else:
        report(read(args.verify, compatibility=args.compatibility))
