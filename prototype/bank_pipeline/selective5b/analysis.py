"""PR 47 Step 5B analysis: fitting-local locks, then (after label release) every registered descriptive and family
quantity. Pure functions of an in-memory input bundle (``sources.load`` builds it from the authenticated archives;
the tests build synthetic bundles). Zero estimator fits: every lock is a threshold on existing scores."""
from fractions import Fraction
from math import ceil

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from corrected_stage4.step4a import require
from corrected_stage4.verify4b import differences
from feature_research import arbiter_landscape as land
from feature_research import predictive_arbitration as PA
from feature_research import reliability_execution as RE
from feature_research import review_reliability as RR
from feature_research import stage_value as S
from feature_research import stage_value_inputs as V
from upstream_regeneration.records import canonical
from . import selective as sel

ARMS = ("glass", "opaque")
OTHER = dict(glass="opaque", opaque="glass")
FOLDS = tuple(range(5))
MEMBERS = ("stage1", "stage3_raw", "stage3_calibrated", "c_mean", "c_logit")
STEP4A_CONTROL = dict(stage3_raw="r3", stage3_proba="p3", stage1_proba="p1")      # Step 4A control names -> channels
ANCHORS = ("C.cross_er", "C.cross_precision", "C.pr45_er")
G80 = Fraction(4, 5)


def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


def _diagnostic(requested: str) -> bool:
    """Below 0.50 requested coverage (either class for an independent pair) is the diagnostic region."""
    return any(sel.diagnostic(Fraction(part)) for part in requested.split("x"))


def curve_point(cnt, positives, rows) -> dict:
    """Point quantities of one exploratory curve row (tp, fp, fn, tn), abstentions by class included."""
    tp, fp, fn, tn = (int(v) for v in cnt)
    v = np.zeros(len(sel.COUNT_FIELDS), np.int64)
    v[:6] = (tp, fp, fn, tn, positives - tp - fn, rows - positives - fp - tn)
    return sel.from_counts(v, rows, positives)


def _member_scores(t) -> dict:
    """The registered fit-free members (predictive_arbitration.MEMBER formulas) of one row table."""
    from scipy.special import expit
    return dict(stage1=t["p1"], stage3_raw=t["r3"], stage3_calibrated=t["p3"], c_mean=(t["p1"] + t["p3"]) / 2,
                c_logit=expit((S.clipped_logit(t["p1"]) + S.clipped_logit(t["p3"])) / 2))


def _routed(route):
    route = np.asarray(route).astype(str)
    return route != "uncertain", (route == "pass2").astype(np.int8)


# =========================================================================== phase 1: locks (fitting rows only)
def natives(inp, labels) -> dict:
    """Each arm's fitting-local native quantities per fold (T_k and precision), checked against Step 4A."""
    out = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for k in FOLDS:
            F = inp["arms"][arm]["fit"][k]
            y = labels.fitting(k, F["rows"])
            T = RR.recall_target(F["d"], y, np.ones(len(y), bool))
            want = inp["arms"][arm]["step4a"][k]["T"]
            require(T == want, f"{arm}.fold{k}: fitting-local effective recall {T} is not Step 4A's {want}")
            out[arm][k] = dict(T=T, precision=sel.precision_of(F["d"], y), rows=len(y), positives=int(y.sum()),
                               issued_positive=int(np.sum(F["d"] == 1)))
    for k in FOLDS:
        require(np.array_equal(inp["arms"]["glass"]["fit"][k]["rows"], inp["arms"]["opaque"]["fit"][k]["rows"]),
                f"fold{k}: the arms' fitting rows differ")
    return out


def _confidences(F) -> dict:
    return dict(reliability=sel.reliability_confidence(F["eta"]["primary"]), margin=sel.margin_confidence(F["u"],
                                                                                                         F["cut"]))


def pr45_target(inp, arm, k, F, y) -> dict:
    """Commit 1 P1/P2 matching target: the effective recall of the PR 45 arm's sealed fitting-local decisions on
    the corrected Stage 4 fitting rows of fold k (review_reliability.recall_target)."""
    h = inp["pr45"]
    col = h["columns"][f"pr45.{arm}"]
    rows45 = h["inner_rows"][k]
    pos = np.searchsorted(rows45, F["rows"]) if np.all(np.diff(rows45) > 0) else None
    if pos is None:
        index = {r: i for i, r in enumerate(rows45)}
        pos = np.array([index.get(r, -1) for r in F["rows"]])
    require((pos >= 0).all() and (pos < len(rows45)).all() and np.array_equal(rows45[pos], F["rows"]),
            f"{arm}.fold{k}: corrected fitting rows are not PR 45 fitting rows")
    require(np.array_equal(h["inner_labels"][k][pos], y), f"{arm}.fold{k}: PR 45 and corrected fitting labels differ")
    d45 = col["inner"][k][pos]
    return dict(T=RR.recall_target(d45, y, np.ones(len(y), bool)), rows=int(len(y)),
                rule="effective recall of the PR 45 arm's sealed fitting-local decisions on the corrected Stage 4 "
                     "fitting rows (development_comparisons_v1 endpoints.matching.P1_P2)")


def lock_arm_fold(inp, labels, nat, arm, k) -> dict:
    F = inp["arms"][arm]["fit"][k]
    y = labels.fitting(k, F["rows"])
    T, other = nat[arm][k]["T"], nat[OTHER[arm]][k]
    c = _confidences(F)
    d, s = np.asarray(F["d"]), np.asarray(F["score"], float)
    out = dict(native=dict(T=T, precision=nat[arm][k]["precision"], cut=F["cut"]))
    for o in sel.ORDERINGS:
        out[f"F.shared.{o}"] = sel.shared_lock(c[o], sel.GRID)
        out[f"F.grid.{o}"] = sel.class_lock(c[o], d, sel.DECILES)
        for obj, w in sel.OBJECTIVES.items():
            out[f"F.split.{o}.{obj}"] = [sel.split_lock(y, d, c[o], g, w) for g in sel.GRID]
    for t in sel.ER_TARGETS:
        out[f"C.er.{sel.label(t)}"] = sel.recut_er(s, y, t)
    out["C.cross_er"] = dict(sel.recut_er(s, y, other["T"]), anchor=f"{OTHER[arm]} fitting-local native recall")
    out["C.cross_precision"] = dict(sel.recut_precision(s, y, other["precision"]),
                                    anchor=f"{OTHER[arm]} fitting-local native precision")
    t45 = pr45_target(inp, arm, k, F, y)
    out["C.pr45_er"] = dict(sel.recut_er(s, y, t45["T"]), anchor=t45)
    need = ceil(T * int(y.sum()) - 1e-9)
    for obj, (w, recall) in sel.JOINT.items():
        out[f"J.{obj}"] = [sel.joint_lock(s, y, g, w, need if recall else 0) for g in sel.GRID]
    # fit-free members and the Commit 1 P3/P4 control, matched to the four-stage classifier's T_k
    members = _member_scores(F)
    out["members"] = {m: sel.recut_er(v, y, T) for m, v in members.items()}
    routed, routed_d = _routed(F["route"])
    fixed = (int(np.sum(routed & (routed_d == 1) & (y == 1))), int(np.sum(routed & (y == 1))))
    out["members"]["c_gate"] = dict(V.matched_cut(np.asarray(F["p3"], float)[~routed], y[~routed], T, fixed=fixed),
                                    rule="routed rows keep the router call; only the uncertain-row Stage 3 "
                                         "calibrated cut moves (stage_value C_gate)")
    lock4a = inp["arms"][arm]["step4a"][k]["P3P4"]
    chosen = lock4a["chosen"]
    again = sel.recut_er(F[STEP4A_CONTROL[chosen]], y, T)
    diff = list(differences("P3P4.matching", canonical(lock4a["matching"]), canonical(again)))
    require(not diff, f"{arm}.fold{k}: the Step 4A P3/P4 control lock does not replay: {diff[:3]}")
    out["control"] = dict(chosen=chosen, matching=again, replayed=True)
    out["digests"] = {name: S.n._array_digest(np.ascontiguousarray(v)) for name, v in
                      (("rows", np.asarray(F["rows"])), ("y", y.astype(np.int8)), ("score", s), ("d", d.astype(np.int8)),
                       ("reliability", c["reliability"]), ("margin", c["margin"]))}
    return out


def lock_phase(inp, labels) -> dict:
    """Every Step 5B lock from fitting rows only (registration ``locks``). No outer label exists in this phase."""
    nat = natives(inp, labels)
    arms = {arm: {str(k): lock_arm_fold(inp, labels, nat, arm, k) for k in FOLDS} for arm in ARMS}
    return canonical(dict(natives={a: {str(k): v for k, v in nat[a].items()} for a in ARMS}, arms=arms))


# =========================================================================== phase 2: actions of every lock
class Policy:
    """One registered policy of one arm: per-fold locks and pooled outer actions."""

    def __init__(self, name, family, requested, actions, status, lock, note=None):
        self.name, self.family, self.requested, self.a = name, family, requested, actions
        self.status, self.lock, self.note = status, lock, note

    @property
    def available(self):
        return self.a is not None


def _pooled(fold, parts):
    """Pooled outer actions from per-fold actions; unavailable if any fold is (no fold is dropped or imputed)."""
    if any(p is None for p in parts.values()):
        return None
    out = np.empty(len(fold), np.int8)
    for k, v in parts.items():
        out[fold == k] = v
    return out


def policies(inp, locks, arm) -> list:
    """Every lock of one arm applied unchanged to its outer rows (label-free)."""
    A, fold = inp["arms"][arm], inp["fold"]
    L = locks["arms"][arm]
    at = {k: fold == k for k in FOLDS}
    d, s = np.asarray(A["d"]), np.asarray(A["score"], float)
    conf = dict(reliability=sel.reliability_confidence(A["eta"]["primary"]),
                margin=sel.margin_confidence(A["u"], A["cut"]))
    require(np.allclose(conf["margin"], A["confidence"], rtol=0, atol=0), f"{arm}: outer margin is not R.confidence")
    out = [Policy("native", "native", "1.00", d.astype(np.int8), "native", None)]
    for o in sel.ORDERINGS:
        for i, g in enumerate(sel.GRID):
            parts = {k: sel.apply_threshold(d[at[k]], conf[o][at[k]], L[str(k)][f"F.shared.{o}"][i]["threshold"])
                     for k in FOLDS}
            out.append(Policy(f"F.shared.{o}@{sel.label(g)}", f"F.shared.{o}", sel.label(g), _pooled(fold, parts),
                              "locked", [L[str(k)][f"F.shared.{o}"][i] for k in FOLDS]))
        for gp in sel.DECILES:
            for gn in sel.DECILES:
                ip, ineg = sel.DECILES.index(gp), sel.DECILES.index(gn)
                parts, locks_k = {}, []
                for k in FOLDS:
                    lp = L[str(k)][f"F.grid.{o}"]["positive"][ip]
                    ln = L[str(k)][f"F.grid.{o}"]["negative"][ineg]
                    locks_k.append(dict(positive=lp, negative=ln))
                    ok = (lp["threshold"] is not None or gp == 1) and (ln["threshold"] is not None or gn == 1)
                    parts[k] = sel.apply_class(d[at[k]], conf[o][at[k]], lp["threshold"] if lp["threshold"]
                                               is not None else 0., ln["threshold"] if ln["threshold"] is not None
                                               else 0.) if ok else None
                out.append(Policy(f"F.grid.{o}@{sel.label(gp)}x{sel.label(gn)}", f"F.grid.{o}",
                                  f"{sel.label(gp)}x{sel.label(gn)}", _pooled(fold, parts),
                                  "locked" if all(v is not None for v in parts.values()) else "infeasible", locks_k))
        for obj in sel.OBJECTIVES:
            fam = f"F.split.{o}.{obj}"
            for i, g in enumerate(sel.GRID):
                lk = [L[str(k)][fam][i] for k in FOLDS]
                parts = {k: (sel.apply_class(d[at[k]], conf[o][at[k]], lk[k]["t_pos"], lk[k]["t_neg"])
                             if lk[k]["status"] == "locked" else None) for k in FOLDS}
                a = _pooled(fold, parts)
                out.append(Policy(f"{fam}@{sel.label(g)}", fam, sel.label(g), a,
                                  "locked" if a is not None else "infeasible", lk))
    for name in [f"C.er.{sel.label(t)}" for t in sel.ER_TARGETS] + list(ANCHORS):
        lk = [L[str(k)][name] for k in FOLDS]
        parts = {k: sel.apply_recut(s[at[k]], lk[k]) for k in FOLDS}
        a = _pooled(fold, parts)
        out.append(Policy(name, "C", "1.00", None if a is None else a.astype(np.int8),
                          "locked" if a is not None else "infeasible", lk))
    for obj in sel.JOINT:
        fam = f"J.{obj}"
        for i, g in enumerate(sel.GRID):
            lk = [L[str(k)][fam][i] for k in FOLDS]
            parts = {k: (sel.apply_joint(s[at[k]], lk[k]["policy"]) if lk[k]["status"] == "locked" else None)
                     for k in FOLDS}
            a = _pooled(fold, parts)
            out.append(Policy(f"{fam}@{sel.label(g)}", fam, sel.label(g), a,
                              "locked" if a is not None else "infeasible", lk))
    return out


# =========================================================================== phase 3: point evaluation
def fold_counts(y, fold, a, d0) -> np.ndarray:
    """Count vectors (COUNT_FIELDS) per outer fold and pooled: shape (6, fields), pooled last."""
    return np.stack([sel.count_vector(y[fold == k], a[fold == k], d0[fold == k]) for k in FOLDS] +
                    [sel.count_vector(y, a, d0)])


def report(y, fold, a, d0) -> dict:
    """Pooled point quantities with native-call enrichment, plus each fold's key quantities and their spread."""
    nat = sel.count_vector(y, d0)[:4]
    pooled = sel.from_counts(sel.count_vector(y, a, d0), len(y), int(y.sum()), nat)
    per = []
    for k in FOLDS:
        m = fold == k
        per.append(sel.from_counts(sel.count_vector(y[m], a[m], d0[m]), int(m.sum()), int(y[m].sum()),
                                   sel.count_vector(y[m], d0[m])[:4]))
    keys = ("coverage", "precision", "npv", "effective_recall", "selective_accuracy", "selective_risk",
            "balanced_accuracy", "positive_retention", "negative_retention")
    folds = {key: [p[key] for p in per] for key in keys}
    spread = {key: (float(np.std([v for v in vals if v is not None], ddof=1))
                    if sum(v is not None for v in vals) > 1 else None) for key, vals in folds.items()}
    return dict(pooled=pooled, folds=folds, fold_sd=spread)


def evaluate_arm(inp, locks, arm, y, routes) -> tuple:
    """Every policy of one arm on outer rows: counts for the complete landscapes (archive) and full reports at the
    registered report points (record). Unavailable or infeasible locks stay in the record as such."""
    fold = inp["fold"]
    A = inp["arms"][arm]
    d0 = np.asarray(A["d"]).astype(np.int8)
    pols = policies(inp, locks, arm)
    counts, entries, acts = {}, {}, {}
    report_labels = {sel.label(g) for g in sel.DECILES}
    for p in pols:
        rec = dict(family=p.family, requested=p.requested, status=p.status, diagnostic=_diagnostic(p.requested))
        if p.available:
            counts[p.name] = fold_counts(y, fold, p.a, d0)
            pooled = sel.from_counts(counts[p.name][-1], len(y), int(y.sum()), counts["native"][-1][:4]
                                     if "native" in counts else sel.count_vector(y, d0)[:4])
            rec["achieved_coverage"] = pooled["coverage"]
            rec["fitting_coverage"] = ([lk.get("fitting_coverage") for lk in p.lock] if isinstance(p.lock, list)
                                       and p.lock and isinstance(p.lock[0], dict) else None)
            full = p.family in ("native", "C") or (p.requested in report_labels and not p.family.startswith("F.grid"))
            if full:
                rec.update(report(y, fold, p.a, d0))
                if p.family.startswith("F.") and "grid" not in p.family or p.family.startswith("J."):
                    rec["by_route"] = abstained_by_route(y, p.a, d0, routes)
            else:
                rec["pooled"] = {k: pooled[k] for k in ("coverage", "precision", "npv", "effective_recall",
                                                        "selective_accuracy", "selective_risk", "supported")}
            if p.requested in report_labels or p.family in ("native", "C"):
                acts[p.name] = p.a
        else:
            rec["reason"] = "a fold's lock is infeasible or unavailable: no pooled result (never imputed)"
        entries[p.name] = rec
    return entries, counts, acts


def abstained_by_route(y, a, d0, routes) -> dict:
    """Which native calls abstention removed, by router state (pass1 / pass2 / uncertain)."""
    out = {}
    for r in ("pass1", "pass2", "uncertain"):
        m = routes == r
        ab = m & (a == sel.ABSTAIN)
        out[r] = dict(rows=int(m.sum()), abstained=int(ab.sum()),
                      **{f"abstained_native_{c}": int(np.sum(ab & (d0 == dv) & (y == yv)))
                         for c, (dv, yv) in sel.CELLS.items()})
    return out


def exploratory(y, fold, arm_data) -> tuple:
    """Pooled outer curves chosen on the rows they describe (descriptive only, never a lock): fixed-call abstention
    curves per ordering, the oracle and analytic random references, and the full-coverage re-cut curve of the score;
    outer-matched points at the report coverages; threshold-free ordering quality."""
    d0 = np.asarray(arm_data["d"]).astype(np.int8)
    P, N = int(y.sum()), len(y)
    conf = dict(reliability=sel.reliability_confidence(arm_data["eta"]["primary"]),
                margin=sel.margin_confidence(arm_data["u"], arm_data["cut"]), oracle=sel.oracle_confidence(y, d0))
    arrays, rec = {}, {}
    for name, c in conf.items():
        cuts, cnt = sel.fixed_curve(y, d0, c)
        arrays[f"curve.{name}.cuts"], arrays[f"curve.{name}.counts"] = cuts, cnt
        pts = {}
        for g in sel.DECILES:
            i = sel.best_at(cnt, P, N, coverage=float(g))
            pts[sel.label(g)] = None if i is None else curve_point(cnt[i], P, N)
        rec[name] = dict(outer_matched=pts, rule="descriptive: the smallest pooled outer retained set reaching the "
                                                 "requested coverage, whole ties; never a lock")
        if name != "oracle":
            rec[name]["quality"] = land.quality(y, d0, c, fold)
    rnd = sel.random_counts(y, d0, sel.DECILES)
    rec["random"] = dict(points={sel.label(g): {key: float(v) for key, v in zip(("tp", "fp", "fn", "tn"), row)} |
                                 dict(precision=sel._ratio(row[0], row[0] + row[1]), npv=sel._ratio(row[3], row[2] + row[3]),
                                      effective_recall=float(row[0] / P), selective_accuracy=sel._ratio(
                                          row[0] + row[3], row.sum()), selective_risk=sel._ratio(row[1] + 2 * row[2],
                                                                                                 row.sum()))
                                 for g, row in zip(sel.DECILES, rnd)},
                         rule="analytic expectation of uniformly random abstention of the native calls (expected "
                              "counts; ratios of expectations)")
    cuts, cnt = sel.score_curve(y, arm_data["score"])
    arrays["curve.score.cuts"], arrays["curve.score.counts"] = cuts, cnt
    return rec, arrays


# =========================================================================== matched investigations (descriptive)
def investigations(y, arms_eval, curves, outer) -> dict:
    """GLASS vs OPAQUE at matched coverage, effective recall and precision; the 80% coverage investigation."""
    P, N = int(y.sum()), len(y)

    def at(arm, key, **target):
        cnt = curves[arm][f"curve.{key}.counts"]
        i = sel.best_at(cnt, P, N, **target)
        return None if i is None else curve_point(cnt[i], P, N)
    nat = {arm: arms_eval[arm]["native"]["pooled"] for arm in ARMS}
    out = dict(
        opaque_at_glass_recall=dict(
            target=nat["glass"]["effective_recall"],
            locked=arms_eval["opaque"].get("C.cross_er", {}).get("pooled"),
            exploratory_recut=at("opaque", "score", effective_recall=nat["glass"]["effective_recall"]),
            exploratory_abstention=None,
            note="locked: OPAQUE re-cut per fold to GLASS's fitting-local recall; exploratory: pooled outer re-cut "
                 "to GLASS's achieved outer recall (descriptive). Abstention alone cannot raise effective recall."),
        glass_at_opaque_precision=dict(
            target=nat["opaque"]["precision"],
            locked=arms_eval["glass"].get("C.cross_precision", {}).get("pooled"),
            exploratory_recut=at("glass", "score", precision=nat["opaque"]["precision"]),
            exploratory_abstention={o: at("glass", o, precision=nat["opaque"]["precision"])
                                    for o in sel.ORDERINGS},
            note="locked: GLASS re-cut per fold to OPAQUE's fitting-local precision; exploratory re-cut: largest "
                 "pooled outer recall at that precision; exploratory abstention: fixed GLASS calls, largest recall "
                 "then coverage at that precision (descriptive)"))
    out["matched_coverage"] = {
        sel.label(g): {arm: arms_eval[arm].get(f"F.shared.reliability@{sel.label(g)}", {}).get("pooled")
                       for arm in ARMS} for g in sel.DECILES}
    targets = dict(effective_recall=(.5, .6, .7), precision=(.3, .35, .4, .45, .5))
    out["matched_targets"] = {
        f"{kind}={t:g}": {arm: dict(recut=at(arm, "score", **{kind: t}),
                                    abstention={o: at(arm, o, **{kind: t}) for o in sel.ORDERINGS})
                          for arm in ARMS} for kind, ts in targets.items() for t in ts}
    g80 = {}
    for arm in ARMS:
        g80[arm] = {}
        for o in sel.ORDERINGS:
            e = arms_eval[arm].get(f"F.shared.{o}@0.80", {})
            p = e.get("pooled")
            g80[arm][o] = dict(locked=p, by_route=e.get("by_route"),
                               equivalent_recut=None if not p or p["precision"] is None else
                               at(arm, "score", precision=p["precision"]),
                               outer_matched=outer[arm][o]["outer_matched"].get("0.80"))
    out["coverage_0_80"] = dict(points=g80, question="does abstention at about 80% coverage raise precision, and "
                                                      "can a full-coverage re-cut reach the same precision with as "
                                                      "much recall and NPV?")
    return out


# =========================================================================== stagewise
def _cells(y, d):
    return {c: int(np.sum((d == dv) & (y == yv))) for c, (dv, yv) in sel.CELLS.items()}


def stagewise(y, fold, A, a_primary) -> dict:
    """Router states, per-stage calls, transitions, suppression, complementarity and error concentration (outer)."""
    route = np.asarray(A["route"]).astype(str)
    s1, s3, s4 = (np.asarray(A[k]).astype(np.int8) for k in ("s1flag", "s3flag", "d"))
    routed, routed_d = _routed(route)
    P = int(y.sum())
    out = dict(routes={})
    for r in ("pass1", "pass2", "uncertain"):
        m = route == r
        entry = dict(rows=int(m.sum()), positives=int(y[m].sum()), negatives=int(m.sum() - y[m].sum()),
                     positive_share=float(y[m].sum() / P) if P else None,
                     stage1=_cells(y[m], s1[m]), stage3=_cells(y[m], s3[m]), stage4=_cells(y[m], s4[m]),
                     stage4_error_rate=float(np.mean(s4[m] != y[m])) if m.any() else None)
        if r != "uncertain":
            entry["router_call"] = _cells(y[m], routed_d[m])
        out["routes"][r] = entry
    out["positive_leakage"] = dict(
        positives_routed_pass1=int(np.sum((route == "pass1") & (y == 1))),
        recovered_by_stage4=int(np.sum((route == "pass1") & (y == 1) & (s4 == 1))),
        recovered_by_stage3=int(np.sum((route == "pass1") & (y == 1) & (s3 == 1))),
        recovered_by_stage1=int(np.sum((route == "pass1") & (y == 1) & (s1 == 1))),
        note="Stage 2 never removes a row: every row reaches Stages 3 and 4; a Pass 1 route is evidence Stage 4 weighs")
    stages = dict(stage1=s1, stage3=s3, stage4=s4)
    out["stages"] = {k: dict(_cells(y, v), effective_recall=float(np.sum((v == 1) & (y == 1)) / P),
                             precision=sel.precision_of(v, y)) for k, v in stages.items()}
    trans = {}
    for a_name, b_name in (("stage1", "stage4"), ("stage3", "stage4"), ("stage1", "stage3")):
        a, b = stages[a_name], stages[b_name]
        ok_a, ok_b = a == y, b == y
        trans[f"{a_name}->{b_name}"] = {
            cls: dict(recoveries=int(np.sum((y == c) & ~ok_a & ok_b)), regressions=int(np.sum((y == c) & ok_a & ~ok_b)),
                      both_correct=int(np.sum((y == c) & ok_a & ok_b)), both_wrong=int(np.sum((y == c) & ~ok_a & ~ok_b)),
                      by_route={r: dict(recoveries=int(np.sum((route == r) & (y == c) & ~ok_a & ok_b)),
                                        regressions=int(np.sum((route == r) & (y == c) & ok_a & ~ok_b)))
                                for r in ("pass1", "pass2", "uncertain")})
            for cls, c in (("positive", 1), ("negative", 0))}
    out["transitions"] = trans
    upstream = (s1 == 1) | (s3 == 1)
    out["suppression"] = dict(
        upstream_positive_stage4_negative=dict(true_positives_lost=int(np.sum(upstream & (s4 == 0) & (y == 1))),
                                               false_positives_removed=int(np.sum(upstream & (s4 == 0) & (y == 0)))),
        upstream_negative_stage4_positive=dict(true_positives_gained=int(np.sum(~upstream & (s4 == 1) & (y == 1))),
                                               false_positives_added=int(np.sum(~upstream & (s4 == 1) & (y == 0)))),
        rule="upstream positive evidence: Stage 1 or Stage 3 flag at its native cut")
    pattern = (s1 == y).astype(int) * 4 + (s3 == y).astype(int) * 2 + (s4 == y).astype(int)
    out["complementarity"] = dict(
        patterns={f"s1{'+' if p & 4 else '-'}s3{'+' if p & 2 else '-'}s4{'+' if p & 1 else '-'}":
                  dict(positives=int(np.sum((pattern == p) & (y == 1))), negatives=int(np.sum((pattern == p) & (y == 0))))
                  for p in range(8)},
        any_stage_correct=float(np.mean(pattern > 0)), stage4_correct=float(np.mean(s4 == y)),
        stage1_stage3_disagree=dict(rows=int(np.sum(s1 != s3)),
                                    stage4_error_rate_disagree=_f(np.mean(s4[s1 != s3] != y[s1 != s3]))
                                    if np.any(s1 != s3) else None,
                                    stage4_error_rate_agree=_f(np.mean(s4[s1 == s3] != y[s1 == s3]))
                                    if np.any(s1 == s3) else None),
        rule="+ correct, - wrong at each stage's native call; any_stage_correct is the hard-selector oracle ceiling")
    errors = s4 != y
    out["error_concentration"] = {r: dict(share_of_stage4_errors=_f(np.sum(errors & (route == r)) / max(errors.sum(), 1)),
                                          share_of_rows=_f(np.mean(route == r))) for r in ("pass1", "pass2", "uncertain")}
    if a_primary is not None:
        out["primary_selective_by_route"] = {
            label: abstained_by_route(y, act, s4, route) for label, act in a_primary.items()}
    return out


# =========================================================================== system columns and statistics
def systems(inp, y) -> dict:
    """Every compared column on the common outer rows, with its registered identity fields."""
    cols = {}
    for arm in ARMS:
        A = inp["arms"][arm]
        ident = inp["identities"][arm]
        cols[f"corrected.{arm}"] = dict(ident, score=np.asarray(A["score"], float), d=np.asarray(A["d"]).astype(np.int8),
                                        probability=None, confidence=np.asarray(A["confidence"], float))
        cols[f"corrected.{arm}.B"] = dict(inp["identities"][f"{arm}.B"], score=np.asarray(A["B"]["score"], float),
                                          d=np.asarray(A["B"]["d"]).astype(np.int8), probability=None)
        for m in ("stage1", "stage3_raw", "stage3_calibrated"):
            ch = dict(stage1="p1", stage3_raw="r3", stage3_calibrated="p3")[m]
            native = A["s1flag"] if m == "stage1" else A["s3flag"] if m == "stage3_raw" else None
            cols[f"corrected.{arm}.{m}"] = dict(inp["identities"][f"{arm}.{m}"], score=np.asarray(A[ch], float),
                                                d=None if native is None else np.asarray(native).astype(np.int8),
                                                probability=None if m == "stage3_raw" else np.asarray(A[ch], float))
    for name, col in inp["pr45"]["common"].items():
        cols[name] = {k: v for k, v in col.items() if k != "inner"}
    for v in cols.values():
        for key in ("score", "d", "probability"):
            if v.get(key) is not None:
                require(len(v[key]) == len(y), "column length")
    return cols


def column_statistics(y, fold, col) -> dict:
    """Full-coverage statistics of one column: confusion and every point quantity with denominators (native calls,
    and matched calls where a column is locked to the corrected T_k), AP (sklearn average_precision_score, the
    step-wise PR-AUC convention) and ROC-AUC, pooled and per fold."""
    out = {k: v for k, v in col.items() if k not in ("score", "d", "probability", "confidence", "matched")}
    if col.get("score") is not None:
        s = col["score"]
        out["ranking"] = dict(pooled=dict(ap=float(average_precision_score(y, s)), roc_auc=float(roc_auc_score(y, s))),
                              folds=[dict(ap=float(average_precision_score(y[fold == k], s[fold == k])),
                                          roc_auc=float(roc_auc_score(y[fold == k], s[fold == k]))) for k in FOLDS])
    if col.get("d") is not None:
        out["full_coverage"] = report(y, fold, col["d"], col["d"])
    if col.get("matched") is not None:
        out["matched"] = report(y, fold, col["matched"], col["matched"])
    return out


def _stream(score, d, kind):
    return dict(score=score, d=d, available=True, kind=kind)


def contrast_groups(inp, cols, matched) -> dict:
    """The registered family (m = 8: P1-P4, Bonferroni) and the descriptive 95% contrasts, grouped so that each
    replicate AP function is registered once per group."""
    groups = {}
    for arm, (p_ext, p_ctrl) in dict(glass=("P1", "P3"), opaque=("P2", "P4")).items():
        c = cols[f"corrected.{arm}"]
        st = {"corrected": _stream(c["score"], c["d"], "corrected four-stage, native calls"),
              "corrected.pr45_er": _stream(c["score"], matched[arm]["C.pr45_er"],
                                           "corrected four-stage re-cut to the PR 45 arm's fitting-local recall"),
              "pr45": _stream(cols[f"pr45.{arm}"]["score"], cols[f"pr45.{arm}"]["d"], "PR 45 adopted native"),
              "control": _stream(matched[arm]["control.score"], matched[arm]["control.d"],
                                 "strongest fitting-local upstream control at matched recall")}
        specs = [(f"{p_ext}.loss", "corrected.pr45_er", "pr45", "loss", "family"),
                 (f"{p_ext}.ap", "corrected", "pr45", "ap", "family"),
                 (f"{p_ctrl}.loss", "corrected", "control", "loss", "family"),
                 (f"{p_ctrl}.ap", "corrected", "control", "ap", "family")]
        for m in MEMBERS + ("c_gate",):
            if matched[arm].get(f"member.{m}") is None:
                continue
            score = None if m == "c_gate" else _member_scores(inp["arms"][arm])[m]
            st[m] = _stream(score, matched[arm][f"member.{m}"], f"{m} matched to the corrected T_k")
            if m != "c_gate":
                specs.append((f"vs {m} (ap)", "corrected", m, "ap", "secondary"))
            specs.append((f"vs {m} (loss)", "corrected", m, "loss", "secondary"))
        st["B"] = _stream(cols[f"corrected.{arm}.B"]["score"], cols[f"corrected.{arm}.B"]["d"], "Step 4A B control")
        specs.append(("vs B (loss)", "corrected", "B", "loss", "secondary"))
        for name in inp["pr45"]["historical"][arm]:
            if name == f"pr45.{arm}":
                continue
            h = cols[name]
            st[name] = _stream(h["score"], h["d"], h["role"])
            if h.get("score") is not None:
                specs.append((f"vs {name} (ap)", "corrected", name, "ap", "secondary"))
            specs.append((f"vs {name} (loss)", "corrected", name, "loss", "secondary"))
        groups[arm] = (st, specs)
    st = {f"corrected.{arm}": _stream(cols[f"corrected.{arm}"]["score"], cols[f"corrected.{arm}"]["d"], arm)
          for arm in ARMS}
    specs = [("glass vs opaque (ap)", "corrected.glass", "corrected.opaque", "ap", "secondary"),
             ("glass vs opaque (loss)", "corrected.glass", "corrected.opaque", "loss", "secondary")]
    groups["cross"] = (st, specs)
    return groups


def column_of(group, stream):
    """The system column of a contrast stream (for per-column AP intervals from the shared replicates)."""
    if group == "cross" or stream.startswith(("pr45.", "pr46.")):
        return stream
    return dict(corrected=f"corrected.{group}", pr45=f"pr45.{group}", control=f"corrected.{group}.control").get(
        stream, f"corrected.{group}.{stream}")


def ap_intervals(groups, reps) -> dict:
    out = {}
    for g, (st, specs) in groups.items():
        for _, cand, comp, endpoint, _ in specs:
            if endpoint != "ap":
                continue
            for stream in (cand, comp):
                key = PA.slug(f"{g}.ap.{stream}")
                if key in reps and column_of(g, stream) not in out:
                    out[column_of(g, stream)] = _interval(reps[key])["ci95"]
    return out


def bootstrap(y, fold, groups, deadline=None) -> tuple:
    """One shared stratified index (outer fold x class, seed 4506, 12,000 replicates, chunks of 250): the Commit 1
    family P1-P4 at the Bonferroni level and the descriptive contrasts at 95% (predictive_arbitration)."""
    draws = RE.Draws(y, fold)
    cs = {g: PA.register_contrasts(g, y, fold, st, specs, draws.boot) for g, (st, specs) in groups.items()}
    reps = draws.run(deadline)
    for g in cs:
        PA.finish_contrasts(cs[g], reps)
    return cs, reps


def _interval(values):
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    q = [float(x) for x in np.quantile(v[ok], (.025, .975))] if ok.any() else None
    return dict(ci95=q, undefined_replicates=int((~ok).sum()))


def mixed_control(cs, inp):
    """A control chosen differently across folds pools mixed score scales: its AP contrast is inconclusive (PR 46
    mixed_selection rule)."""
    for arm, slot in (("glass", "P3.ap"), ("opaque", "P4.ap")):
        chosen = {inp["arms"][arm]["step4a"][k]["P3P4"]["chosen"] for k in FOLDS}
        c = cs[arm][slot]
        c["control_choices"] = sorted(chosen)
        if len(chosen) > 1 and c.get("available"):
            for level in PA.LEVELS:
                c[level]["verdict"] = "inconclusive: mixed_selection"
    return cs


# =========================================================================== matched decisions
def matched_decisions(inp, locks, arm, acts) -> dict:
    """Outer calls of the fit-free members and the Commit 1 P3/P4 control at their locked cuts (per fold, pooled;
    unavailable when any fold's match is infeasible), and the P1/P2 re-cut of the corrected arm."""
    A, fold = inp["arms"][arm], inp["fold"]
    L = locks["arms"][arm]
    out = {"C.pr45_er": acts.get("C.pr45_er")}
    score, d = np.empty(len(fold)), np.empty(len(fold), np.int8)
    for k in FOLDS:
        at = fold == k
        lk = L[str(k)]["control"]
        ch = STEP4A_CONTROL[lk["chosen"]]
        score[at] = np.asarray(A[ch], float)[at]
        dd = sel.apply_recut(np.asarray(A[ch], float)[at], lk["matching"])
        if dd is None:
            d = None
            break
        d[at] = dd
    out["control.score"], out["control.d"] = score, d
    members = _member_scores(A)
    for m in MEMBERS:
        d = np.empty(len(fold), np.int8)
        for k in FOLDS:
            at = fold == k
            dd = sel.apply_recut(members[m][at], L[str(k)]["members"][m])
            if dd is None:
                d = None
                break
            d[at] = dd
        out[f"member.{m}"] = d
    routed, routed_d = _routed(A["route"])
    d = routed_d.copy()
    for k in FOLDS:
        at = (fold == k) & ~routed
        lk = L[str(k)]["members"]["c_gate"]
        if lk["status"] != "attained":
            d = None
            break
        d[at] = V.apply_cut(np.asarray(A["p3"], float)[at], lk)
    out["member.c_gate"] = d
    return out


# =========================================================================== the evaluation phase
def _column(inp, arm, **kw):
    base = {k: v for k, v in inp["identities"][f"{arm}.stage1"].items() if k not in ("role", "score_type",
                                                                                     "configuration")}
    return dict(base, d=None, probability=None, **kw)


def evaluate_phase(inp, labels, locks, deadline=None) -> tuple:
    """Every registered quantity on outer rows after label release. Returns the record body and the archive."""
    rows, fold = inp["rows"], inp["fold"]
    y = labels.outer(rows).astype(np.int8)
    P, N = int(y.sum()), len(y)
    arrays = dict(rows=np.asarray(rows, np.int64), fold=np.asarray(fold, np.int8), y=y)
    arms_eval, curves, outer, matched, stage = {}, {}, {}, {}, {}
    for arm in ARMS:
        A = inp["arms"][arm]
        route = np.asarray(A["route"]).astype(str)
        entries, counts, acts = evaluate_arm(inp, locks, arm, y, route)
        arms_eval[arm] = entries
        outer[arm], curves[arm] = exploratory(y, fold, A)
        matched[arm] = matched_decisions(inp, locks, arm, acts)
        primary = {k.split("@")[1]: v for k, v in acts.items() if k.startswith("F.shared.reliability@")}
        stage[arm] = stagewise(y, fold, A, primary)
        arrays.update({f"{arm}.native": np.asarray(A["d"], np.int8), f"{arm}.score": np.asarray(A["score"], float),
                       f"{arm}.conf.reliability": sel.reliability_confidence(A["eta"]["primary"]),
                       f"{arm}.conf.margin": np.asarray(A["confidence"], float), f"{arm}.route": route.astype("U9")})
        for name, a in acts.items():
            arrays[f"{arm}.actions.{name}"] = a
        for fam in sorted({e["family"] for e in entries.values()}):
            names = [n for n, e in entries.items() if e["family"] == fam and n in counts]
            if names:
                arrays[f"{arm}.counts.{fam}"] = np.stack([counts[n] for n in names])
                arrays[f"{arm}.names.{fam}"] = np.asarray(names, dtype="U64")
        arrays.update({f"{arm}.{k}": v for k, v in curves[arm].items()})
        for m in MEMBERS + ("c_gate",):
            if matched[arm].get(f"member.{m}") is not None:
                arrays[f"{arm}.member.{m}"] = matched[arm][f"member.{m}"]
        if matched[arm]["control.d"] is not None:
            arrays[f"{arm}.control.d"] = matched[arm]["control.d"]
    cols = systems(inp, y)
    for arm in ARMS:
        for m in ("stage1", "stage3_raw", "stage3_calibrated"):
            cols[f"corrected.{arm}.{m}"]["matched"] = matched[arm][f"member.{m}"]
        for m in ("c_mean", "c_logit"):
            cols[f"corrected.{arm}.{m}"] = _column(
                inp, arm, role=f"fit-free simple combination of corrected Stage 1 and Stage 3 ({m}), matched to the "
                               "corrected T_k", configuration=m, score_type="ranking-only combination of calibrated "
                                                                          "probabilities",
                score=_member_scores(inp["arms"][arm])[m], matched=matched[arm][f"member.{m}"])
        cols[f"corrected.{arm}.c_gate"] = _column(
            inp, arm, role="router-gated combination (routed rows keep the router call; uncertain rows Stage 3 "
                           "calibrated at a matched cut)", configuration="c_gate",
            score_type="issued classification only (no score)", score=None, matched=matched[arm]["member.c_gate"])
        cols[f"corrected.{arm}.control"] = _column(
            inp, arm, role="Commit 1 P3/P4 control: strongest fitting-local eligible upstream control at matched recall",
            configuration=sorted({inp["arms"][arm]["step4a"][k]["P3P4"]["chosen"] for k in FOLDS}),
            score_type="per-fold chosen upstream score", score=matched[arm]["control.score"],
            matched=matched[arm]["control.d"])
    statistics = {name: column_statistics(y, fold, col) for name, col in cols.items()}
    inv = investigations(y, arms_eval, curves, outer)
    if deadline is not None:
        deadline.check("bootstrap")
    groups = contrast_groups(inp, cols, matched)
    cs, reps = bootstrap(y, fold, groups, deadline)
    cs = mixed_control(cs, inp)
    family = {slot: cs[arm][slot] for arm in ARMS for slot in cs[arm] if slot[:2] in ("P1", "P2", "P3", "P4")}
    descriptive = {g: {k: v for k, v in c.items() if k[:2] not in ("P1", "P2", "P3", "P4")} for g, c in cs.items()}
    body = dict(
        population=dict(rows=N, positives=P, negatives=N - P, folds=[int(np.sum(fold == k)) for k in FOLDS]),
        denominators=sel.DENOMINATORS,
        arms={arm: dict(policies=arms_eval[arm], exploratory=outer[arm], stagewise=stage[arm]) for arm in ARMS},
        investigations=inv, systems=statistics,
        family=dict(members=family, m=8, level="Bonferroni two-sided 1 - 0.05/8 (family) beside 95% (secondary)",
                    registration="development_comparisons_v1 family"),
        descriptive_contrasts=descriptive, ap_intervals=ap_intervals(groups, reps),
        historical=dict(pr39_recorded=inp["recorded"]["pr39"],
                        note="PR 39 values are recorded test-split results (previously exposed; 8,238 rows): no row is "
                             "read, nothing is recomputed, nothing is compared with training-side columns"),
        external=dict(studies=inp["recorded"]["external"],
                      note="published external results, unchanged and descriptive; separate from every column"))
    return body, arrays
