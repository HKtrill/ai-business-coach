"""PR 47 Step 5B: the executable selective operating mode of the corrected cascades.

Every row receives one of three actions: issue positive (1), issue negative (0) or abstain (-1). Each threshold is
locked on one outer partition's fitting-local predictions and applied unchanged to that partition's outer rows. No
review capacity, review cost, minimum gain, superiority over auto-rejection, recall-loss gate or promotion statistic
takes part in a lock, and none can turn an abstention into a full-coverage fallback.

Families (registration ``modes``):

- ``F``: the cascade's native full-coverage calls are fixed and only abstention moves. ``shared`` uses one threshold
  on a confidence ordering; ``grid`` is the complete landscape of independent positive and negative thresholds;
  ``split`` locks the independent pair by the fitting-local retained errors at each coverage.
- ``C``: classification-cut adjustment at full coverage (no abstention).
- ``J``: joint classification and abstention: an accept-above / reject-below pair on the decision score.

Pure functions only: no file is read or written here.
"""
from fractions import Fraction
from math import ceil

import numpy as np
from scipy.special import expit

from corrected_stage4.step4a import require
from feature_research import arbiter_landscape as land
from feature_research import stage_value_inputs as V

ABSTAIN = -1
GRID = tuple(Fraction(k, 100) for k in range(10, 101))          # the registered 91-point coverage landscape
DECILES = tuple(Fraction(k, 10) for k in range(1, 11))           # report points and independent-threshold axes
DIAGNOSTIC_BELOW = Fraction(1, 2)                                # requested coverage below 0.50 is diagnostic only
ER_TARGETS = tuple(Fraction(k, 100) for k in range(40, 91, 5))   # classification-cut targets 0.40 .. 0.90
ORDERINGS = ("reliability", "margin")
OBJECTIVES = dict(errors=(1., 1.))                                # (FP weight, FN weight) of fitting-local locks
JOINT = dict(errors=((1., 1.), False), native_recall=((1., 1.), True))
CELLS = dict(tp=(1, 1), fp=(1, 0), fn=(0, 1), tn=(0, 0))         # (issued call, true class)
COUNT_FIELDS = ("tp", "fp", "fn", "tn", "abstained_positive", "abstained_negative",
                "abstained_native_tp", "abstained_native_fp", "abstained_native_fn", "abstained_native_tn",
                "changed_up_positive", "changed_up_negative", "changed_down_positive", "changed_down_negative")
DENOMINATORS = dict(
    coverage="retained rows / all eligible rows", abstention_rate="abstained rows / all eligible rows",
    selective_accuracy="(TP + TN) / retained rows", selective_error="(FP + FN) / retained rows",
    selective_risk="(FP + 2 FN) / retained rows (registered FP 1, FN 2)",
    balanced_accuracy="(retained recall + retained specificity) / 2, both over retained rows",
    precision="TP / issued positives", npv="TN / issued negatives",
    effective_recall="TP / all eligible positives (abstained positives count as not found)",
    retained_recall="TP / retained positives (positives that received a call)",
    specificity="TN / retained negatives", effective_specificity="TN / all eligible negatives",
    f1="2 TP / (2 TP + FP + FN) over issued calls", f2="5 TP / (5 TP + FP + 4 FN) over issued calls",
    effective_f1="2 TP / (TP + FP + all positives): abstained positives count as misses",
    effective_f2="5 TP / (TP + FP + 4 all positives): abstained positives count as misses",
    positive_retention="retained positives / all positives", negative_retention="retained negatives / all negatives",
    retained_prevalence="retained positives / retained rows", automatic_loss="(FP + 2 FN) / all eligible rows",
    removed_incorrect="abstained rows whose native full-coverage call is wrong",
    removed_correct="abstained rows whose native full-coverage call is right",
    enrichment="native-call error rate among abstained rows / among retained rows (undefined: no abstained rows, "
               "no retained rows or no retained error)")


def label(g) -> str:
    return f"{float(g):.2f}"


def diagnostic(g) -> bool:
    return Fraction(g) < DIAGNOSTIC_BELOW


def _ratio(a, b):
    return float(a) / float(b) if b else None


# --------------------------------------------------------------------------- actions and point metrics
def actions(d, keep) -> np.ndarray:
    d, keep = np.asarray(d), np.asarray(keep, bool)
    require(d.shape == keep.shape and np.isin(d, (0, 1)).all(), "action inputs")
    return np.where(keep, d, ABSTAIN).astype(np.int8)


def count_vector(y, a, native=None) -> np.ndarray:
    """The registered count fields (COUNT_FIELDS) of one action vector; native-cell and changed-call fields are zero
    without native calls."""
    y, a = np.asarray(y), np.asarray(a)
    require(y.shape == a.shape and np.isin(y, (0, 1)).all() and np.isin(a, (-1, 0, 1)).all(), "count inputs")
    ab = a == ABSTAIN
    out = [np.sum((a == d) & (y == t)) for d, t in CELLS.values()]
    out += [np.sum(ab & (y == 1)), np.sum(ab & (y == 0))]
    if native is None:
        out += [0] * 8
    else:
        d0 = np.asarray(native)
        require(d0.shape == y.shape and np.isin(d0, (0, 1)).all(), "native calls")
        out += [np.sum(ab & (d0 == d) & (y == t)) for d, t in CELLS.values()]
        kept = ~ab
        out += [np.sum(kept & (d0 == 0) & (a == 1) & (y == 1)), np.sum(kept & (d0 == 0) & (a == 1) & (y == 0)),
                np.sum(kept & (d0 == 1) & (a == 0) & (y == 1)), np.sum(kept & (d0 == 1) & (a == 0) & (y == 0))]
    return np.asarray(out, np.int64)


def from_counts(v, rows, positives, native=None) -> dict:
    """Every point quantity of DENOMINATORS from a count vector; undefined ratios are None (never imputed).
    ``native`` = (tp, fp, fn, tn) of the native full-coverage calls on the same rows (for enrichment)."""
    c = dict(zip(COUNT_FIELDS, (int(x) for x in v)))
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    P, N = int(positives), int(rows)
    Q = N - P
    kept = tp + fp + fn + tn
    rr, sp = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    out = dict(rows=N, positives=P, negatives=Q, kept=kept, abstained=N - kept, issued_positive=tp + fp,
               issued_negative=fn + tn, **c,
               coverage=kept / N if N else None, abstention_rate=(N - kept) / N if N else None,
               selective_accuracy=_ratio(tp + tn, kept), selective_error=_ratio(fp + fn, kept),
               selective_risk=_ratio(fp + 2 * fn, kept),
               balanced_accuracy=None if rr is None or sp is None else (rr + sp) / 2,
               precision=_ratio(tp, tp + fp), npv=_ratio(tn, tn + fn), effective_recall=_ratio(tp, P),
               retained_recall=rr, specificity=sp, effective_specificity=_ratio(tn, Q),
               f1=_ratio(2 * tp, 2 * tp + fp + fn), f2=_ratio(5 * tp, 5 * tp + fp + 4 * fn),
               effective_f1=_ratio(2 * tp, tp + fp + P), effective_f2=_ratio(5 * tp, tp + fp + 4 * P),
               positive_retention=_ratio(tp + fn, P), negative_retention=_ratio(fp + tn, Q),
               retained_prevalence=_ratio(tp + fn, kept), automatic_loss=(fp + 2 * fn) / N if N else None)
    out["supported"] = bool(out["coverage"] is not None and out["coverage"] >= .5 and min(tp + fn, fp + tn) >= 20 and
                            min(out["positive_retention"] or 0., out["negative_retention"] or 0.) >= .5)
    if native is not None:
        ntp, nfp, nfn, ntn = (int(x) for x in native)
        removed_bad = c["abstained_native_fp"] + c["abstained_native_fn"]
        removed_good = c["abstained_native_tp"] + c["abstained_native_tn"]
        kept_bad = nfp + nfn - removed_bad
        e_def, e_ret = _ratio(removed_bad, N - kept), _ratio(kept_bad, kept)
        out.update(removed_incorrect=removed_bad, removed_correct=removed_good,
                   native_errors=nfp + nfn,
                   enrichment=dict(deferred_error_rate=e_def, retained_error_rate=e_ret,
                                   ratio=None if e_def is None or not e_ret else e_def / e_ret,
                                   issued_positive=dict(
                                       deferred_fp_rate=_ratio(c["abstained_native_fp"],
                                                               c["abstained_native_fp"] + c["abstained_native_tp"]),
                                       retained_fp_rate=_ratio(nfp - c["abstained_native_fp"],
                                                               nfp + ntp - c["abstained_native_fp"]
                                                               - c["abstained_native_tp"])),
                                   issued_negative=dict(
                                       deferred_fn_rate=_ratio(c["abstained_native_fn"],
                                                               c["abstained_native_fn"] + c["abstained_native_tn"]),
                                       retained_fn_rate=_ratio(nfn - c["abstained_native_fn"],
                                                               nfn + ntn - c["abstained_native_fn"]
                                                               - c["abstained_native_tn"]))))
    return out


def point(y, a, native=None) -> dict:
    y = np.asarray(y)
    nat = None if native is None else count_vector(y, np.asarray(native).astype(np.int8))[:4]
    return from_counts(count_vector(y, a, native), len(y), int(np.sum(y == 1)), nat)


# --------------------------------------------------------------------------- confidence orderings
def reliability_confidence(eta) -> np.ndarray:
    """1 - q = expit(-eta) of the registered Step 4A reliability estimate (higher is more confident)."""
    eta = np.asarray(eta, float)
    require(np.isfinite(eta).all(), "reliability estimate missing")
    return expit(-eta)


def margin_confidence(u, cut) -> np.ndarray:
    """|u - cut|: distance of the cascade's reliability score to its native cut (Step 4A R.confidence)."""
    c = np.abs(np.asarray(u, float) - np.asarray(cut, float))
    require(np.isfinite(c).all(), "margin confidence")
    return c


# --------------------------------------------------------------------------- F: fixed native calls
def shared_lock(c_fit, grid=GRID) -> list:
    """One threshold per requested coverage: the largest observed fitting confidence retaining ceil(g n) rows,
    whole ties (``arbiter_landscape.prescribe``); 0 at g = 1."""
    c = np.asarray(c_fit, float)
    require(len(c) > 0 and np.isfinite(c).all() and (c >= 0).all(), "shared lock inputs")
    t = land.prescribe(c, grid)
    out = []
    for g, v in zip(grid, t):
        kept = int(np.sum(c >= v))
        out.append(dict(requested=label(g), threshold=float(v), fitting_kept=kept, fitting_coverage=kept / len(c),
                        exact=kept == ceil(Fraction(g) * len(c)), diagnostic=diagnostic(g)))
    return out


def class_lock(c_fit, d_fit, grid=DECILES) -> dict:
    """Per issued class, the class-specific prescription of each requested within-class coverage."""
    c, d = np.asarray(c_fit, float), np.asarray(d_fit)
    out = {}
    for name, v in (("positive", 1), ("negative", 0)):
        at = c[d == v]
        if not len(at):
            out[name] = [dict(requested=label(g), threshold=None, fitting_kept=0, fitting_coverage=None,
                              status="infeasible: no fitting rows issued this class") for g in grid]
            continue
        out[name] = [dict(r, status="locked") for r in shared_lock(at, grid)]
    return out


def apply_threshold(d, c, t) -> np.ndarray:
    return actions(d, np.asarray(c, float) >= t)


def apply_class(d, c, t_pos, t_neg) -> np.ndarray:
    d, c = np.asarray(d), np.asarray(c, float)
    keep = np.where(d == 1, c >= (np.inf if t_pos is None else t_pos), c >= (np.inf if t_neg is None else t_neg))
    return actions(d, keep)


def _class_curve(y, c):
    """Tie groups of one issued class in descending confidence: cumulative kept rows, positives and negatives, and
    the smallest confidence of each prefix (index 0: nothing retained, threshold +inf)."""
    order = np.argsort(-c, kind="stable")
    cs, ys = c[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(cs)), len(cs) - 1] if len(cs) else np.zeros(0, int)
    pos = np.r_[0, np.cumsum(ys == 1)[ends]] if len(cs) else np.zeros(1, int)
    tot = np.r_[0, ends + 1] if len(cs) else np.zeros(1, int)
    cut = np.r_[np.inf, cs[ends]] if len(cs) else np.array([np.inf])
    return tot.astype(np.int64), pos.astype(np.int64), cut


def split_lock(y_fit, d_fit, c_fit, coverage, weights) -> dict:
    """Class-specific thresholds at one requested coverage, locked on fitting rows: over every pair of whole-tie
    prefixes (issued positives, issued negatives) retaining at least ceil(g n) rows, the least weighted retained
    errors w_fp FP + w_fn FN; ties go to more retained rows, then more true positives, then fewer retained issued
    positives. Calls never change; only abstention moves."""
    y, d, c = np.asarray(y_fit), np.asarray(d_fit), np.asarray(c_fit, float)
    n = len(y)
    need = ceil(Fraction(coverage) * n)
    k1, p1, t1 = _class_curve(y[d == 1], c[d == 1])
    k0, p0, t0 = _class_curve(y[d == 0], c[d == 0])
    fp1 = k1 - p1                                    # retained issued positives that are negative
    fn0 = p0                                         # retained issued negatives that are positive
    i1 = np.arange(len(k1))
    j = np.searchsorted(k0, need - k1, side="left")  # fewest negative groups meeting coverage
    ok = j < len(k0)
    j = np.minimum(j, len(k0) - 1)
    # more coverage at equal errors: extend the negative prefix over groups without positives
    j = np.where(ok, np.searchsorted(fn0, fn0[j], side="right") - 1, j)
    w_fp, w_fn = weights
    value = np.where(ok, w_fp * fp1[i1] + w_fn * fn0[j], np.inf)
    if not np.isfinite(value).any():
        return dict(requested=label(coverage), status="infeasible: coverage unattainable")
    kept = k1[i1] + k0[j]
    order = np.lexsort((k1[i1], -(p1[i1]), -kept, value))
    b = int(order[0])
    jb = int(j[b])
    return dict(requested=label(coverage), status="locked", t_pos=float(t1[b]) if b else None,
                t_neg=float(t0[jb]) if jb else None, fitting_kept=int(kept[b]), fitting_coverage=float(kept[b] / n),
                fitting_fp=int(fp1[b]), fitting_fn=int(fn0[jb]), fitting_tp=int(p1[b]), diagnostic=diagnostic(coverage))


# --------------------------------------------------------------------------- C: classification-cut adjustment
def recut_er(score_fit, y_fit, target) -> dict:
    """The registered matching rule (stage_value_inputs.matched_cut): the largest cut whose fitting effective recall
    reaches ``target``, ties whole; never relaxed."""
    return V.matched_cut(np.asarray(score_fit, float), np.asarray(y_fit), float(target))


def recut_precision(score_fit, y_fit, target) -> dict:
    """The cut with the largest fitting effective recall among cuts whose fitting precision reaches ``target``
    (candidates: every distinct fitting score, ties whole); equal recall goes to the larger cut. Infeasible when no
    cut reaches the target; never relaxed."""
    s, y = np.asarray(score_fit, float), np.asarray(y_fit)
    require(s.shape == y.shape and np.isfinite(s).all() and np.isin(y, (0, 1)).all(), "precision cut inputs")
    P = int(y.sum())
    if not P or target is None:
        return dict(status="infeasible", reason="no fitting positives or no target", cut=None, target=target)
    values = np.unique(s)[::-1]
    idx = np.searchsorted(-values, -s)
    tp = np.cumsum(np.bincount(idx, weights=y, minlength=len(values)))
    called = np.cumsum(np.bincount(idx, minlength=len(values)))
    precision = tp / called
    ok = precision >= float(target)
    if not ok.any():
        return dict(status="infeasible", reason="no cut reaches the precision target", cut=None, target=target)
    best = tp[ok].max()
    i = int(np.flatnonzero(ok & (tp == best))[0])        # the largest cut at that recall
    return dict(status="attained", cut=float(values[i]), target=float(target), called=int(called[i]),
                precision=float(precision[i]), recall=float(tp[i] / P), boundary="interior")


def apply_recut(score, receipt):
    return None if receipt.get("status") != "attained" else V.apply_cut(np.asarray(score, float), receipt)


def precision_of(d, y) -> float:
    d, y = np.asarray(d), np.asarray(y)
    return _ratio(np.sum((d == 1) & (y == 1)), np.sum(d == 1))


# --------------------------------------------------------------------------- J: joint two-cut policies
def joint_lock(score_fit, y_fit, coverage, weights, min_tp=0) -> dict:
    """An accept-above / reject-below pair on the decision score, locked on fitting rows: over every attainable pair
    of whole distinct-score groups (g accepted from the top, h rejected from the bottom) with at least ceil(c n) rows
    retained and at least ``min_tp`` fitting true positives, the least w_fp FP + w_fn FN; ties go to more retained
    rows, then more true positives, then fewer accepted groups. Positive at s >= upper, negative at s <= lower,
    abstain strictly between (``arbiter_landscape.apply_policy``)."""
    s, y = np.asarray(score_fit, float), np.asarray(y_fit)
    require(s.shape == y.shape and np.isfinite(s).all() and np.isin(y, (0, 1)).all(), "joint lock inputs")
    T = land.TwoCut(y, s, [np.ones(len(y), bool)])
    p, G = T.parts[0], T.G
    n = len(y)
    need = ceil(Fraction(coverage) * n)
    g = np.arange(G + 1)
    h = np.searchsorted(p["lo"], need - p["up"], side="left")
    ok = (h <= G - g) & (p["tp"] >= min_tp)
    h = np.minimum(h, G)
    ext = np.searchsorted(p["fn"], p["fn"][h], side="right") - 1      # pure-negative bottom groups: more coverage
    h = np.where(ok, np.minimum(ext, G - g), h)
    w_fp, w_fn = weights
    value = np.where(ok, w_fp * p["fp"] + w_fn * p["fn"][h], np.inf)
    if not np.isfinite(value).any():
        return dict(requested=label(coverage), status="infeasible: no pair meets the coverage and recall floor")
    kept = p["up"] + p["lo"][h]
    b = int(np.lexsort((g, -p["tp"], -kept, value))[0])
    pol = T.policy(b, int(h[b]))
    return dict(requested=label(coverage), status="locked", policy=pol, accepted_groups=b, rejected_groups=int(h[b]),
                groups=G, fitting_kept=int(kept[b]), fitting_coverage=float(kept[b] / n), fitting_tp=int(p["tp"][b]),
                fitting_fp=int(p["fp"][b]), fitting_fn=int(p["fn"][int(h[b])]), diagnostic=diagnostic(coverage))


def apply_joint(score, pol) -> np.ndarray:
    d, keep = land.apply_policy(dict(s=np.asarray(score, float), strict=False), pol)
    return actions(d, keep)


# --------------------------------------------------------------------------- exploratory (outer, descriptive)
def fixed_curve(y, d, c):
    """Every attainable retained set {c >= cut} of fixed calls on pooled outer rows (whole ties): cuts and counts
    (tp, fp, fn, tn). Exploratory: chosen on the rows it describes."""
    return land.tie_curve(np.asarray(y), np.asarray(d), np.asarray(c, float))


def oracle_confidence(y, d) -> np.ndarray:
    """The registered oracle ordering (arbiter_landscape.quality): defer FN first, then FP, then correct calls."""
    y, d = np.asarray(y), np.asarray(d)
    correct = d == y
    return 2. * correct + (d > y) + np.arange(len(y)) / (len(y) + 1)


def random_counts(y, d, coverage):
    """Analytic expected counts of uniformly random deferral at each coverage (the registered random reference)."""
    y, d = np.asarray(y), np.asarray(d)
    full = np.array([np.sum((d == a) & (y == b)) for a, b in CELLS.values()], float)
    return np.outer(np.asarray([float(g) for g in coverage]), full)


def score_curve(y, s):
    """Full-coverage re-cut curve of a decision score (positive at s >= cut, every distinct cut, ties whole):
    cuts and counts (tp, fp, fn, tn), from the empty positive set to all rows positive."""
    y, s = np.asarray(y), np.asarray(s, float)
    values = np.unique(s)[::-1]
    idx = np.searchsorted(-values, -s)
    tp = np.r_[0, np.cumsum(np.bincount(idx, weights=(y == 1), minlength=len(values)))].astype(np.int64)
    called = np.r_[0, np.cumsum(np.bincount(idx, minlength=len(values)))].astype(np.int64)
    P, N = int(np.sum(y == 1)), len(y)
    fp = called - tp
    return np.r_[np.inf, values], np.stack([tp, fp, P - tp, (N - P) - fp], axis=1)


def curve_metrics(counts, positives, rows) -> dict:
    """Vectorized point quantities of curve counts (tp, fp, fn, tn); undefined ratios are NaN."""
    tp, fp, fn, tn = (np.asarray(counts, float)[:, i] for i in range(4))
    kept = tp + fp + fn + tn

    def r(a, b):
        return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b > 0)
    return dict(coverage=kept / rows, precision=r(tp, tp + fp), npv=r(tn, tn + fn), effective_recall=tp / positives,
                selective_accuracy=r(tp + tn, kept), selective_risk=r(fp + 2 * fn, kept),
                selective_error=r(fp + fn, kept))


def best_at(curve_counts, positives, rows, *, precision=None, effective_recall=None, coverage=None):
    """Descriptive matching on an exploratory curve: the point with the largest effective recall (then coverage)
    whose precision reaches ``precision``; or the smallest retained set whose effective recall reaches
    ``effective_recall``; or the smallest retained set whose coverage reaches ``coverage``. None when unattainable."""
    m = curve_metrics(curve_counts, positives, rows)
    if precision is not None:
        ok = np.nan_to_num(m["precision"], nan=-1.) >= precision
        if not ok.any():
            return None
        er, cov = np.where(ok, m["effective_recall"], -1.), np.where(ok, m["coverage"], -1.)
        i = int(np.lexsort((-cov, -er))[0])
    elif effective_recall is not None:
        ok = m["effective_recall"] >= effective_recall - 1e-12
        if not ok.any():
            return None
        i = int(np.flatnonzero(ok)[0])
    else:
        ok = m["coverage"] >= coverage - 1e-12
        if not ok.any():
            return None
        i = int(np.flatnonzero(ok)[0])
    return i
