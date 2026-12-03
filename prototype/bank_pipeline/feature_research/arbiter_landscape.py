"""PR45 Commit 4 extension: the complete operating landscape of every sealed Stage 4 candidate.

Exploratory and fit-free. The sealed Commit 3 streams and the accepted Commit 4 records are only read;
protocol 1.0.1 and its outcomes are unchanged. Fitting-local inner predictions lock every deployable cut
and every alternative operating point (``landscape_locks``) before any outer label is joined. Outer
predictions then score those locks once. They also supply explicitly exploratory landscapes whose cuts
are chosen on the same rows; such points are never independently validated selections.

Joint search. For one decision score, issuing the top g distinct-score groups as positive and the bottom
h groups as negative (g + h <= G) enumerates every class threshold combined with every abstention
threshold of any confidence that grows with distance from that threshold on each side, including the
registered |score - threshold|. Counts are separable, so frontiers are exact over all (G+1)(G+2)/2 pairs
without storing them. The formulas' winning-vote confidence is not monotone in their vote margin: its
joint landscape is an exhaustive abstention sweep at each of a dense set of margin thresholds, refined
around every frontier-supporting threshold.
"""
import argparse
from fractions import Fraction
from math import ceil
from time import perf_counter

import numpy as np
from sklearn.metrics import roc_auc_score

from feature_research import arbiter_operating as op, stage4_policy as policy
from shared.stage4.protocol import tune_min_confidence

n, records, reg, predictive, require = op.n, op.records, op.reg, op.predictive, op.require
OPERATING = 'c4_20261202_111406'
LOCKS, NAME = 'landscape_locks', 'operating_landscape'
CANDIDATES = dict(glass=('formula', 'normalized', 'linear', 'meta'), blackbox=('formula', 'linear', 'meta'))
REFERENCE = dict(glass='formula', blackbox='meta')
FORMULAS, CROSSOVER = ('formula', 'normalized'), ('formula', 'meta')
COSTS = (.1, .25, .5)
PERCENT = tuple(Fraction(k, 100) for k in range(1, 101))
BINS, LEVELS = 1000, 101
RULES = ('complete_registered', 'reference_recall', 'safeguard_aligned')
METRICS = ('coverage', 'accuracy', 'precision', 'recall', 'effective_recall', 'f1', 'f2', 'positive_retention',
           'negative_retention', 'retained_prevalence', 'correct_deferred', 'wrong_deferred',
           'loss_0.1', 'loss_0.25', 'loss_0.5')
SCOPES = dict(
    fitting_local='Inner OOF predictions of one outer training partition. Every lock is chosen here.',
    locked='Fitting-local locks applied unchanged to outer rows and pooled: the nested, deployable path.',
    exploratory='Pooled outer predictions with cuts chosen on those same rows. Visualization only; never '
                'an independently validated selection.')
RULE_TEXT = dict(
    complete_registered='Registered objective over the complete joint space: least inner loss subject to the '
                        'absolute floors and own full-coverage recall - 0.02, pooled and in each inner fold.',
    reference_recall='As above, anchoring effective recall to the native reference full-coverage recall - 0.02.',
    safeguard_aligned='As above, also requiring pooled class retention and effective recall within 0.02 of the '
                      'reference Commit 4 selected inner policy (the registered comparative safeguards).')


# --------------------------------------------------------------------------- counts and metrics
def measures(counts, pos, neg, correct=None):
    """Vectorized metrics of (..., 4) tp/fp/fn/tn counts. Undefined denominators are NaN."""
    tp, fp, fn, tn = np.moveaxis(np.asarray(counts, float), -1, 0)
    rows, kept = pos + neg, tp + fp + fn + tn

    def ratio(a, b):
        return np.divide(a, b, out=np.full(np.shape(a), np.nan), where=b > 0)
    out = dict(coverage=kept/rows, accuracy=ratio(tp+tn, kept), precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
               effective_recall=tp/pos, f1=ratio(2*tp, 2*tp+fp+fn), f2=ratio(5*tp, 5*tp+fp+4*fn),
               positive_retention=(tp+fn)/pos, negative_retention=(fp+tn)/neg, retained_prevalence=ratio(tp+fn, kept),
               risk=ratio(fp+2*fn, kept), **{f'loss_{c:g}': (fp+2*fn+c*(rows-kept))/rows for c in COSTS})
    if correct is not None:
        out['correct_deferred'] = correct - tp - tn
        out['wrong_deferred'] = rows - kept - out['correct_deferred']
    return out


def tie_curve(y, d, c, strata=None):
    """Every attainable retained set {c >= cut} of fixed decisions, from the empty set to full coverage.

    Confidence ties stay together. Returns each set's cut (its smallest retained confidence, +inf for the
    empty set) and cumulative tp, fp, fn, tn counts, per stratum when ``strata`` is given."""
    y, d, c = np.asarray(y), np.asarray(d), np.asarray(c, float)
    require(len(y) == len(d) == len(c) > 0 and np.isfinite(c).all() and (c >= 0).all()
            and np.isin(y, [0, 1]).all() and np.isin(d, [0, 1]).all(), 'Curve inputs')
    s = np.zeros(len(c), int) if strata is None else np.asarray(strata, int)
    order = np.argsort(-c, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(c[order])), len(c)-1]
    onehot = np.zeros((len(c), 4*(s.max()+1)), np.int64)
    onehot[np.arange(len(c)), (4*s + 2*(d == 0) + (y == 0))[order]] = 1
    counts = np.vstack([onehot[:1]*0, np.cumsum(onehot, axis=0)[ends]]).reshape(len(ends)+1, -1, 4)
    return np.r_[np.inf, c[order][ends]], counts[:, 0] if strata is None else counts


def at_cuts(cuts, counts, query):
    """Counts of the retained sets {c >= q} read from a tie curve."""
    return counts[np.searchsorted(-cuts, -np.asarray(query, float), side='right') - 1]


def prescribe(c, grid=PERCENT):
    """Registered tie-preserving locks: the largest observed confidence retaining ceil(g N); zero at g = 1."""
    ordered = np.sort(np.asarray(c, float))[::-1]
    return np.array([0. if g == 1 else ordered[ceil(g*len(ordered))-1] for g in grid])


def rank_map(d, c):
    """Label-free within-issued-class empirical distribution of a confidence on fitting rows."""
    reference = [np.sort(c[d == v]) for v in (0, 1)]

    def apply(d2, c2):
        out = np.zeros(len(c2))
        for v, ref in enumerate(reference):
            at = d2 == v
            if len(ref):
                out[at] = np.searchsorted(ref, c2[at], side='right') / len(ref)
        return out
    return apply, n._array_digest(np.r_[reference[0], -1., reference[1]])


def quality(y, d, c, fold=None):
    """Threshold-free confidence quality: AUROC for issued-decision correctness and fold-weighted
    registered whole-tie AURC on [0, 1] and [0.5, 1], beside an oracle that defers FN, then FP, first."""
    correct = d == y
    groups = [np.ones(len(y), bool)] if fold is None else [fold == k for k in np.unique(fold)]
    oracle = 2.*correct + (d > y) + np.arange(len(y))/(len(y)+1)
    area = {}
    for label, conf in (('', c), ('oracle_', oracle)):
        curves = [policy.risk_curve(y[g], d[g], conf[g], op.COST) for g in groups]
        for floor, name in ((0., 'aurc'), (.5, 'partial_aurc')):
            area[label+name] = float(np.average([policy.partial_aurc(v, floor) for v in curves],
                                                weights=[g.sum() for g in groups]))
    return dict(correctness_auroc=float(roc_auc_score(correct, c)) if 0 < correct.sum() < len(c) else None, **area)


def summarize(y, d, keep):
    row = op.summary(y, d, keep)
    return dict(row, accuracy=op.ratio(row['tp']+row['tn'], row['kept']))


# --------------------------------------------------------------------------- exact joint engine
def _sparse(values):
    """Range-minimum table; ties resolve to the larger index (more retained negatives)."""
    vals, args, width = [np.asarray(values, float)], [np.arange(len(values))], 1
    while 2*width <= len(values):
        v, a = vals[-1], args[-1]
        right = v[width:] <= v[:-width]
        vals.append(np.where(right, v[width:], v[:-width]))
        args.append(np.where(right, a[width:], a[:-width]))
        width *= 2
    V, I = np.full((len(vals), len(values)), np.inf), np.zeros((len(vals), len(values)), int)
    for j, (v, a) in enumerate(zip(vals, args)):
        V[j, :len(v)], I[j, :len(a)] = v, a
    return V, I


def _argmin(table, lo, hi):
    V, I = table
    j = np.floor(np.log2(hi - lo + 1)).astype(int)
    j += (1 << (j+1)) <= hi - lo + 1
    j -= (1 << j) > hi - lo + 1
    r = hi - (1 << j) + 1
    right = V[j, r] <= V[j, lo]
    return np.where(right, I[j, r], I[j, lo]), np.where(right, V[j, r], V[j, lo])


class TwoCut:
    """All attainable (accept-above, reject-below) partitions of one decision score, per part of the rows."""

    def __init__(self, y, s, parts):
        self.values, inv = np.unique(np.asarray(s, float), return_inverse=True)
        self.G = G = len(self.values)
        self.parts = []
        for m in parts:
            pos, tot = np.bincount(inv[m & (y == 1)], minlength=G), np.bincount(inv[m], minlength=G)
            tp, up = np.r_[0, np.cumsum(pos[::-1])], np.r_[0, np.cumsum(tot[::-1])]
            fn, lo = np.r_[0, np.cumsum(pos)], np.r_[0, np.cumsum(tot)]
            self.parts.append(dict(tp=tp, fp=up-tp, fn=fn, tn=lo-fn, up=up, lo=lo, P=int(tp[-1]), N=int(up[-1]-tp[-1])))

    def floors(self, coverage=.5, retention=.5, count=20, relative=None):
        """Integer (kept, positives kept, negatives kept) minima per part; ``relative`` raises the pooled ones."""
        out = []
        for i, p in enumerate(self.parts):
            pos, neg = max(count, ceil(retention*p['P'] - 1e-9)), max(count, ceil(retention*p['N'] - 1e-9))
            if relative and i == 0:
                pos, neg = max(pos, ceil(relative[0]*p['P'] - 1e-9)), max(neg, ceil(relative[1]*p['N'] - 1e-9))
            out.append((ceil(coverage*(p['P']+p['N']) - 1e-9), pos, neg))
        return out

    def lower(self, floors):
        """Fewest bottom groups meeting every part's floors for each g (G + 1 when impossible)."""
        h = np.zeros(self.G+1, int)
        for p, (kept, pos, neg) in zip(self.parts, floors):
            for need, have, arr in ((kept, p['up'], p['lo']), (pos, p['tp'], p['fn']), (neg, p['fp'], p['tn'])):
                h = np.maximum(h, np.searchsorted(arr, need - have, side='left'))
        return h

    def by_recall(self, floors=None, cost=.25, min_tp=None):
        """For each g, the h with least pooled loss under the floors (ties: more coverage), or -1."""
        p, G = self.parts[0], self.G
        lo = self.lower(floors) if floors else np.zeros(G+1, int)
        hi = G - np.arange(G+1)
        ok = lo <= hi
        for part, need in zip(self.parts, min_tp or ()):
            ok &= part['tp'] >= need
        h = np.full(G+1, -1)
        if ok.any():
            h[ok] = _argmin(_sparse(2*p['fn'] - cost*p['lo']), lo[ok], hi[ok])[0]
        return h

    def by_coverage(self, errors, floors=None, cost=.25, bins=BINS, chunk=256):
        """Per coverage bin floor(bins kept / n), the (g, h) with least pooled loss, or least errors."""
        p, G = self.parts[0], self.G
        rows = p['P'] + p['N']
        A, B = (p['fp'], p['fn']) if errors else (p['fp'] - cost*p['up'], 2*p['fn'] - cost*p['lo'])
        table, floor = _sparse(B), self.lower(floors) if floors else np.zeros(G+1, int)
        edges = -(-np.arange(bins+2)*rows // bins)
        best, arg = np.full(bins+1, np.inf), np.full((bins+1, 2), -1)
        for start in range(0, G+1, chunk):
            g = np.arange(start, min(start+chunk, G+1))
            need = edges[None, :] - p['up'][g][:, None]
            a = np.maximum(np.searchsorted(p['lo'], need[:, :-1], 'left'), floor[g][:, None])
            b = np.minimum(np.searchsorted(p['lo'], need[:, 1:], 'left') - 1, (G-g)[:, None])
            ok = a <= b
            h, value = np.full(a.shape, -1), np.full(a.shape, np.inf)
            h[ok], value[ok] = _argmin(table, a[ok], b[ok])
            value += A[g][:, None]
            i = np.argmin(value, axis=0)
            pick = value[i, np.arange(bins+1)]
            better = pick < best
            best[better] = pick[better]
            arg[better] = np.c_[g[i], h[i, np.arange(bins+1)]][better]
        return arg

    def counts(self, g, h, part=0):
        p = self.parts[part]
        g, h = np.asarray(g), np.asarray(h)
        return np.stack([p['tp'][g], p['fp'][g], p['fn'][h], p['tn'][h]], axis=-1)

    def policy(self, g, h):
        v = self.values
        return dict(upper=float(v[self.G-g]) if g else None, lower=float(v[h-1]) if h else None,
                    full=bool(g + h == self.G))


def apply_policy(score, pol):
    """Positive at or above ``upper``, negative at or below ``lower``, deferral between. A full-coverage
    pair keeps the native tie rule: scalar scores positive at s >= upper, formula margins at m > lower."""
    s = score['s']
    hi = s >= pol['upper'] if pol['upper'] is not None else np.zeros(len(s), bool)
    if pol['full']:
        if score['strict']:
            hi = s > pol['lower'] if pol['lower'] is not None else np.ones(len(s), bool)
        return hi.astype('i1'), np.ones(len(s), bool)
    low = s <= pol['lower'] if pol['lower'] is not None else np.zeros(len(s), bool)
    return hi.astype('i1'), hi | low


def implied_threshold(score, pol):
    """The class threshold of a two-cut policy: the band midpoint, or the full-coverage cut."""
    up, lo = pol['upper'], pol['lower']
    if pol['full']:
        return lo if score['strict'] else up
    return None if up is None or lo is None else (up + lo)/2


# --------------------------------------------------------------------------- stream semantics
def decision_score(name, frame):
    """Formulas decide by their signed weighted vote margin; the others by their ranking score."""
    if name in FORMULAS:
        terms = np.asarray(frame['terms'], float)
        pos, neg = np.maximum(terms, 0).sum(axis=1), -np.minimum(terms, 0).sum(axis=1)
        require(np.array_equal(np.asarray(frame['decision']) == 1, pos > neg) and
                np.array_equal(np.asarray(frame['confidence'], float), np.maximum(pos, neg)), 'Formula vote parity')
        return dict(s=pos - neg, pos=pos, neg=neg, strict=True)
    return dict(s=np.asarray(frame['ranking'], float), strict=False)


def joint(score, t, kind):
    """Decision at class threshold t and its recalculated confidence."""
    s = score['s']
    d = s > t if score['strict'] else s >= t
    if kind == 'distance':
        c = np.abs(s - t)
    elif kind == 'vote':
        c = np.where(d, score['pos'], score['neg'])
    else:
        c = np.where(d, s, 1 - s)
    return d.astype('i1'), c


def constructions(name, frame, score, t, probability):
    """Registered decision and each applicable confidence construction at it."""
    if name in FORMULAS:
        d = np.asarray(frame['decision']).astype('i1')
        c = dict(registered=np.asarray(frame['confidence'], float),
                 margin=np.abs(np.asarray(frame['terms'], float).sum(axis=1)))
    else:
        d, distance = joint(score, t, 'distance')
        c = dict(registered=distance)
        if probability:
            c['probability'] = joint(score, t, 'probability')[1]
    return d, c


def kinds(name, probability):
    return ('distance', 'vote') if name in FORMULAS else ('distance', 'probability') if probability else ('distance',)


# --------------------------------------------------------------------------- Commit 4 inventory
def _exclusions(row, full, calibrated):
    """Every registered inner condition a Commit 4 point failed, pooled or in any inner fold."""
    out = set() if row['prescription'] >= .5 else {'prescription below the 0.50 deployable minimum'}
    for v, ref in zip([row['pooled'], *row['folds']], [full['pooled'], *full['folds']]):
        out |= {text for text, failed in (
            ('coverage < 0.50', v['coverage'] < .5),
            ('class retention < 0.50', min(v['positive_retention'] or 0, v['negative_retention'] or 0) < .5),
            ('fewer than 20 retained in a class', min(v['positive_kept'], v['negative_kept']) < 20),
            ('effective recall < own full coverage - 0.02', v['effective_recall'] < ref['effective_recall'] - .02))
            if failed}
    return out | (set() if calibrated else {'probability calibration safeguard'})


def commit4(run_id=OPERATING):
    """Authenticated Commit 4 locks and evaluation, and an inventory of the searches they actually executed."""
    locks = records.read_run_record(run_id, 'operating_locks', root=reg.ROOT)
    evaluation = records.read_run_record(run_id, 'operating_evaluation', root=reg.ROOT)
    require(locks['parent'] == op.SEAL and locks['protocol'] == reg.DIGEST and locks['predictive_fits'] == 0 and
            evaluation['parent'] == op.SEAL and evaluation['lock_sha256'] == locks['content_sha256'],
            'Commit 4 provenance')
    inventory = {}
    for arm, names in CANDIDATES.items():
        for name in names:
            parts = [locks['partitions'][f'{arm}.{k}'][name] for k in range(5)]
            searched, summary = {}, dict(unavailable=[k for k, part in enumerate(parts) if 'base' not in part])
            for k, part in enumerate(parts):
                if 'base' not in part:
                    continue
                calibrated = all(v['passed'] for v in part['calibration'].values())
                for stage, group in (('base', part['base']), ('expanded', part['expanded'])):
                    for r in group:
                        label = f"{stage} | class cut {r['class_cut']} | {r['confidence']} | {r['prescription']:g}"
                        searched.setdefault(label, []).append((k, r, _exclusions(r, part['base'][-1], calibrated)))
            summary.update(
                expansion_executed=[bool(part.get('expanded')) for part in parts],
                selected=[part.get('selected') for part in parts],
                calibration_passed=[all(v['passed'] for v in part.get('calibration', {}).values()) for part in parts],
                outer_labels=sorted(evaluation['policies'][f'{arm}.{name}']),
                searched={label: dict(
                    partitions=[k for k, _, _ in rows], eligible=[k for k, r, _ in rows if r['eligible']],
                    numeric_cut=[r['cut'] for _, r, _ in rows],
                    realized_coverage=[min(r['pooled']['coverage'] for _, r, _ in rows),
                                       max(r['pooled']['coverage'] for _, r, _ in rows)],
                    inner_loss=[min(r['pooled']['loss'] for _, r, _ in rows), max(r['pooled']['loss'] for _, r, _ in rows)],
                    exclusions={text: sum(text in why for _, _, why in rows)
                                for text in sorted(set().union(*(why for _, _, why in rows)))})
                    for label, rows in searched.items()})
            inventory[f'{arm}.{name}'] = summary
    comparisons = {label: dict(nontransfer=c.get('nontransfer'), role=c.get('role'),
                               failed_safeguards=sorted(k for k, v in c.get('safeguards', {}).items() if not v),
                               loss=c.get('loss'), ap=c.get('ap'))
                   for label, c in evaluation['comparisons'].items()}
    return locks, evaluation, dict(
        run=run_id, locks=locks['content_sha256'], evaluation=evaluation['content_sha256'], candidates=inventory,
        comparisons=comparisons, outer_curves='Commit 4 built risk curves only at the 1.0 prescription and selected policy')


def selected_row(part):
    """The Commit 4 inner evidence row behind a partition's selected policy (full coverage if none)."""
    rows = part['base'] + part['expanded']
    sel = part.get('selected')
    if sel is None:
        return part['base'][-1]
    match = [r for r in rows if all(r[f] == sel[f] for f in ('class_cut', 'confidence', 'cut', 'prescription'))]
    require(match, 'Commit 4 selected row')
    return match[0]


# --------------------------------------------------------------------------- fitting-local locks
def choose(engine, floors, min_tp):
    """Least pooled loss at review cost 0.25 (exact integer arithmetic); ties: more coverage, fewer positives."""
    h = engine.by_recall(floors, .25, min_tp)
    g = np.flatnonzero(h >= 0)
    if not len(g):
        return None
    p, hh = engine.parts[0], h[g]
    kept = p['up'][g] + p['lo'][hh]
    i = np.lexsort((g, -kept, 4*p['fp'][g] + 8*p['fn'][hh] + p['P'] + p['N'] - kept))[0]
    return int(g[i]), int(hh[i])


def lock_partition(arm, k, c4locks):
    """Every fitting-local lock of one outer training partition, from its sealed inner streams only."""
    specs, local = predictive.fitting_local(op.RUN, arm, k, include_policy_inputs=True)
    y, ids = local[f'inner_label.{k}'], local[f'inner_fold.{k}']
    parts = [np.ones(len(y), bool), *(ids == j for j in range(3))]
    order = sorted(CANDIDATES[arm], key=lambda name: name != REFERENCE[arm])
    locks, arrays, memo, reference = {}, {}, {}, {}
    for name in order:
        lock = specs[name]
        if 'inner_key' not in lock:
            locks[name] = dict(unavailable=lock['disposition'])
            continue
        prefix = f"{arm}.{k}.{lock['inner_key']}."
        frame = {key[len(prefix):]: v for key, v in local.items() if key.startswith(prefix)}
        score = decision_score(name, frame)
        t = 0. if lock['cut'] is None else lock['cut']
        d, conf = constructions(name, frame, score, t, lock['probability'])
        ranker, rank_digest = rank_map(d, conf['registered'])
        conf['rank'] = ranker(d, conf['registered'])
        cuts, qual = {}, {}
        for kind, c in conf.items():
            cuts[kind] = prescribe(c)
            curve = tie_curve(y, d, c)
            arrays[f'locks.{arm}.{name}.{k}.{kind}.cuts'] = cuts[kind]
            arrays[f'locks.{arm}.{name}.{k}.{kind}.counts'] = at_cuts(*curve, cuts[kind]).astype(np.int32)
            qual[kind] = quality(y, d, c)
        part = c4locks['partitions'][f'{arm}.{k}'][name]
        engine = TwoCut(y, score['s'], parts)
        own = [int(np.count_nonzero(m & (d == 1) & (y == 1))) for m in parts]
        if name == REFERENCE[arm]:
            row = selected_row(part)['pooled']
            reference = dict(full=own, selected=(row['positive_retention'], row['negative_retention'],
                                                 row['effective_recall']))
        guard = [max(0, ceil(tp - .02*q['P'] - 1e-9)) for tp, q in zip(own, engine.parts)]
        rules = dict(complete_registered=(engine.floors(), guard))
        if name != REFERENCE[arm] and reference:
            ref_guard = [max(0, ceil(tp - .02*q['P'] - 1e-9)) for tp, q in zip(reference['full'], engine.parts)]
            pos, neg, recall = reference['selected']
            aligned = [max(guard[0], ceil((recall - .02)*engine.parts[0]['P'] - 1e-9)), *guard[1:]]
            rules.update(reference_recall=(engine.floors(), ref_guard),
                         safeguard_aligned=(engine.floors(relative=(pos - .02, neg - .02)), aligned))
        points = {}
        for rule, (floors, need) in rules.items():
            pick = choose(engine, floors, need)
            if pick is None:
                points[rule] = dict(unavailable='No attainable pair meets the floors')
                continue
            pol = engine.policy(*pick)
            dd, keep = apply_policy(score, pol)
            require(np.array_equal(engine.counts(*pick), [np.count_nonzero(keep & (dd == a) & (y == b))
                                                          for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))]),
                    'Two-cut translation')
            points[rule] = dict(pol, groups=list(pick), class_threshold=implied_threshold(score, pol),
                                inner={m: summarize(y, dd, keep)[m] for m in ('coverage', 'loss', 'effective_recall',
                                       'positive_retention', 'negative_retention', 'accuracy')},
                                inner_folds_supported=[op.floors(summarize(y[m], dd[m], keep[m])) for m in parts[1:]],
                                calibration_passed=all(v['passed'] for v in part['calibration'].values()))
        if name in CROSSOVER:
            found = tune_min_confidence(y, d, conf['registered'])
            points['pr39_rule'] = None if found is None else dict(
                cut=found['min_confidence'], inner_coverage=found['train_coverage'], inner_f2=found['train_f2'],
                candidates=found['n_candidates'])
        points['commit4_selected'] = part.get('selected')
        locks[name] = dict(class_cut=lock['cut'], probability=lock['probability'], rank_map_sha256=rank_digest,
                           cuts_sha256={kind: n._array_digest(v) for kind, v in cuts.items()},
                           points=points, quality=qual, inner_rows=len(y), distinct_scores=engine.G)
        memo[name] = dict(t=t, ranker=ranker, cuts=cuts, points=points)
    return locks, arrays, memo


# --------------------------------------------------------------------------- outer evaluation
def _outer(a, arm, name, fold):
    frames = [{col: a[f'{arm}.{k}.{name}.outer.{col}'] for col in ('decision', 'ranking', 'confidence', 'terms')
               if f'{arm}.{k}.{name}.outer.{col}' in a} for k in range(5)]
    pooled = {col: np.empty((len(fold),) + v.shape[1:], v.dtype) for col, v in frames[0].items()}
    for k, frame in enumerate(frames):
        for col, v in frame.items():
            pooled[col][fold == k] = v
    return frames, pooled


def point_evidence(y, fold, d, keep, conf=None, reference=None, own=None):
    """Locked outer evidence of one operating point under the registered outer safeguards."""
    folds = [summarize(y[fold == k], d[fold == k], keep[fold == k]) for k in range(5)]
    pooled = summarize(y, d, keep)
    out = dict(pooled=pooled, folds_coverage=[f['coverage'] for f in folds],
               outer_support=all(op.floors(f) for f in folds),
               own_recall=None if own is None else pooled['effective_recall'] >= own - .02)
    if conf is not None:
        areas = [policy.partial_aurc(policy.risk_curve(y[fold == k], d[fold == k], conf[fold == k], op.COST), .5)
                 for k in range(5)]
        out['partial_aurc'] = float(np.average(areas, weights=np.bincount(fold)))
    if reference is not None:
        out['comparative'] = all(pooled[m] >= reference[m] - .02
                                 for m in ('positive_retention', 'negative_retention', 'effective_recall'))
        if conf is not None and reference.get('partial_aurc') is not None:
            out['partial_aurc_safeguard'] = out['partial_aurc'] <= reference['partial_aurc'] + .005
    return out


def _decile_rows(counts, cuts, pos, neg, correct):
    """Prescribed and realized coverage, numeric cuts and metrics at each decile of the 1-pp lock grid."""
    m = measures(counts, pos, neg, correct)
    return [dict(prescribed=float(PERCENT[i]), cut=np.asarray(cuts)[i].tolist(), tp=int(counts[i, 0]),
                 fp=int(counts[i, 1]), fn=int(counts[i, 2]), tn=int(counts[i, 3]), **{k: m[k][i] for k in METRICS})
            for i in range(9, len(PERCENT), 10)]


OBJECTIVES = ('recall_loss', 'coverage_loss', 'coverage_errors')


def _merge(best, b, value, counts, cuts, t):
    """Fold one curve into running per-bin minima. Bins never decrease along a curve, so each bin is one run;
    ties keep the larger retained set."""
    starts = np.r_[0, np.flatnonzero(np.diff(b)) + 1]
    least = np.minimum.reduceat(value, starts)
    hit = np.flatnonzero(value == np.repeat(least, np.diff(np.r_[starts, len(b)])))
    last = np.full(len(starts), -1)
    np.maximum.at(last, np.searchsorted(starts, hit, 'right') - 1, hit)
    vals, store, params = best
    better = least < vals[b[starts]]
    i, j = b[starts][better], last[better]
    vals[i], store[i], params[i] = least[better], counts[j], np.c_[np.full(len(j), t), cuts[j]]


def family_frontier(y, fold, score, kind, thresholds, levels=None):
    """Every abstention tie group at each class threshold, reduced to the per-bin frontier of that family
    under the registered absolute floors (pooled and per outer fold), plus heatmap counts at ``levels``."""
    rows, P, sizes = len(y), int(y.sum()), np.bincount(fold)
    pf = np.bincount(fold[y == 1], minlength=len(sizes))
    pos_need = np.r_[max(20, ceil(.5*P - 1e-9)), np.maximum(20, np.ceil(.5*pf - 1e-9))]
    neg_need = np.r_[max(20, ceil(.5*(rows-P) - 1e-9)), np.maximum(20, np.ceil(.5*(sizes-pf) - 1e-9))]
    best = {o: (np.full(BINS+1, np.inf), np.full((BINS+1, 4), -1, np.int64), np.full((BINS+1, 2), np.nan))
            for o in OBJECTIVES}
    heat = []
    for t in thresholds:
        d, c = joint(score, t, kind)
        cuts, parts = tie_curve(y, d, c, fold)
        counts = parts.sum(axis=1)
        if levels is not None:
            heat.append(at_cuts(cuts, counts, levels).astype(np.int32))
        every = np.concatenate([counts[:, None], parts], axis=1)
        tp, fp, fn, tn = np.moveaxis(every, -1, 0)
        kept = tp + fp + fn + tn
        classes = ((tp + fn >= pos_need) & (fp + tn >= neg_need)).all(axis=1)
        covered = classes & (2*kept >= np.r_[rows, sizes]).all(axis=1)
        loss = (fp[:, 0] + 2*fn[:, 0] + .25*(rows - kept[:, 0]))/rows
        coverage_bin = (BINS*kept[:, 0])//rows
        for objective, ok, b, value in (('recall_loss', covered, (BINS*tp[:, 0])//P, loss),
                                        ('coverage_loss', classes, coverage_bin, loss),
                                        ('coverage_errors', classes, coverage_bin, (fp[:, 0] + fn[:, 0]).astype(float))):
            _merge(best[objective], b, np.where(ok, value, np.inf), counts, cuts, t)
    return best, None if levels is None else np.stack(heat)


def exact_frontiers(y, fold, score):
    """Exact two-cut frontiers on pooled outer rows with the registered absolute floors per outer fold."""
    engine = TwoCut(y, score['s'], [np.ones(len(y), bool), *(fold == k for k in range(5))])
    supported, classes = engine.floors(), engine.floors(coverage=0.)
    out, per_g = {}, {}
    for label, floors, cost in (('recall_loss', supported, .25), ('recall_loss_c10', supported, .1),
                                ('recall_loss_c50', supported, .5), ('recall_loss_any', None, .25)):
        h = engine.by_recall(floors, cost)
        g = np.flatnonzero(h >= 0)
        per_g[label] = (g, h[g])
        counts = engine.counts(g, h[g])
        p = engine.parts[0]
        loss = (counts[:, 1] + 2*counts[:, 2] + cost*(p['P'] + p['N'] - counts.sum(1)))/(p['P'] + p['N'])
        b = (BINS*counts[:, 0])//p['P']
        i = np.lexsort((loss, b))
        first = i[np.r_[True, np.diff(b[i]) != 0]]
        gh = np.full((BINS+1, 2), -1)
        gh[b[first]] = np.c_[g[first], h[g][first]]
        out[label] = gh
    for label, floors, errors in (('coverage_loss', classes, False), ('coverage_loss_any', None, False),
                                  ('coverage_errors', classes, True), ('coverage_errors_any', None, True)):
        out[label] = engine.by_coverage(errors, floors)
    return engine, out, per_g


def _frontier_arrays(engine, gh):
    ok = gh[:, 0] >= 0
    counts = np.full((len(gh), 4), -1, np.int64)
    counts[ok] = engine.counts(gh[ok, 0], gh[ok, 1])
    cuts = np.full((len(gh), 2), np.nan)
    for i in np.flatnonzero(ok):
        pol = engine.policy(*gh[i])
        cuts[i] = [np.nan if pol['upper'] is None else pol['upper'], np.nan if pol['lower'] is None else pol['lower']]
    return counts, cuts


def frontier_summary(engine, per_g, coverage_gh, levels):
    """Least loss attaining each effective-recall level, and the best attainable at each coverage floor."""
    p = engine.parts[0]
    g, h = per_g['recall_loss']
    recall = _least_at(engine.counts(g, h), p['P'], p['N'], levels, lambda i: engine.policy(g[i], h[i]))
    coverage = {}
    for label, objective, key in (('least_loss', 'coverage_loss', 'loss_0.25'),
                                  ('most_accurate', 'coverage_errors', 'accuracy')):
        gh = coverage_gh[objective][coverage_gh[objective][:, 0] >= 0]
        m = measures(engine.counts(gh[:, 0], gh[:, 1]), p['P'], p['N'])
        value = m[key] if key.startswith('loss') else -m[key]
        coverage[label] = {}
        for floor in np.round(np.arange(.5, 1.001, .1), 1):
            at = np.flatnonzero(m['coverage'] >= floor - 1e-12)
            if len(at):
                j = at[np.nanargmin(value[at])]
                coverage[label][f'{floor:.1f}'] = {k: float(m[k][j]) for k in (
                    'coverage', 'accuracy', 'loss_0.25', 'effective_recall', 'positive_retention', 'negative_retention')}
    return dict(least_loss_at_recall=recall, best_at_coverage_floor=coverage,
                attainable_pairs=(engine.G+1)*(engine.G+2)//2, distinct_scores=engine.G)


def _least_at(counts, pos, neg, levels, describe=None):
    """Least review-cost-0.25 loss among frontier points attaining each effective-recall level."""
    ok = np.flatnonzero(counts[:, 0] >= 0)
    m = measures(counts[ok], pos, neg)
    out = {}
    for label, r in levels.items():
        at = np.flatnonzero(counts[ok][:, 0] >= r*pos - 1e-9)
        i = at[np.argmin(m['loss_0.25'][at])] if len(at) else None
        out[label] = None if i is None else dict(level=r, **(describe(ok[i]) if describe else {}), **{
            k: float(m[k][i]) for k in ('loss_0.25', 'coverage', 'accuracy', 'effective_recall',
                                         'positive_retention', 'negative_retention', 'precision')})
    return out


def _gap(engine, exact, best, key):
    """Largest excess of a family's per-bin optimum over the exact two-cut optimum; it can never be negative."""
    p, gap = engine.parts[0], {}
    rows = p['P'] + p['N']
    for objective, (vals, _, _) in best.items():
        gh = exact[objective]
        c = engine.counts(np.maximum(gh[:, 0], 0), np.maximum(gh[:, 1], 0))
        ex = (c[:, 1] + c[:, 2]).astype(float) if objective == 'coverage_errors' else (
            c[:, 1] + 2*c[:, 2] + .25*(rows - c.sum(1)))/rows
        both = (gh[:, 0] >= 0) & np.isfinite(vals)
        require(np.all(vals[both] >= ex[both] - 1e-9) and not (np.isfinite(vals) & (gh[:, 0] < 0)).any(),
                'A swept family beat the exact frontier ' + key)
        gap[objective] = float(np.max(vals[both] - ex[both])) if both.any() else None
    return gap


def evaluate_stream(a, y, fold, arm, name, memos, c3, c4eval, refs):
    """Locked and exploratory outer evidence of one candidate stream."""
    key = f'{arm}.{name}'
    frames, pooled = _outer(a, arm, name, fold)
    score = decision_score(name, pooled)
    probability = memos[0]['probability']
    t = np.empty(len(y))
    d = np.empty(len(y), 'i1')
    conf = {}
    for k, frame in enumerate(frames):
        at = fold == k
        memo = memos[k]
        dk, ck = constructions(name, frame, decision_score(name, frame), memo['t'], probability)
        ck['rank'] = memo['ranker'](dk, ck['registered'])
        t[at], d[at] = memo['t'], dk
        for kind, v in ck.items():
            conf.setdefault(kind, np.empty(len(y)))[at] = v
    P, N = int(y.sum()), len(y) - int(y.sum())
    correct = int(np.count_nonzero(d == y))
    arrays, deciles, qual = {}, dict(locked={}, exploratory={}), {}
    for kind, c in conf.items():
        counts = np.zeros((len(PERCENT), 4), np.int64)
        fold_cov = np.zeros((5, len(PERCENT)))
        cuts = np.stack([memos[k]['cuts'][kind] for k in range(5)])
        for k in range(5):
            at = fold == k
            ck = at_cuts(*tie_curve(y[at], d[at], c[at]), cuts[k])
            counts += ck
            fold_cov[k] = ck.sum(1)/at.sum()
        tag = f'{key}.{kind}'
        arrays.update({f'locked.{tag}.counts': counts.astype(np.int32), f'locked.{tag}.fold_coverage': fold_cov,
                       f'locked.{tag}.cuts': cuts})
        deciles['locked'][kind] = _decile_rows(counts, cuts.T, P, N, correct)
        for i, row in zip(range(9, 100, 10), deciles['locked'][kind]):
            row['fold_coverage'] = [float(fold_cov[:, i].min()), float(fold_cov[:, i].max())]
        cut_curve, cnt = tie_curve(y, d, c)
        explore = prescribe(c)
        ex_counts = at_cuts(cut_curve, cnt, explore)
        arrays.update({f'outer.{tag}.cuts': cut_curve, f'outer.{tag}.counts': cnt.astype(np.int32),
                       f'outer.{tag}.prescribed_cuts': explore, f'outer.{tag}.prescribed_counts': ex_counts.astype(np.int32)})
        deciles['exploratory'][kind] = _decile_rows(ex_counts, explore, P, N, correct)
        if probability:
            order = np.argsort(-c, kind='stable')
            ends = np.flatnonzero(np.r_[np.diff(c[order]) != 0, True])
            arrays[f'outer.{tag}.brier'] = np.r_[np.nan, np.cumsum((score['s'][order] - y[order])**2)[ends]/(ends+1)]
            locked_cut = cuts[fold, :]
            arrays[f'locked.{tag}.calibration'] = np.array([
                [np.mean((score['s'][keep] - y[keep])**2), n.calculate_ece(y[keep], score['s'][keep])]
                if keep.any() else [np.nan, np.nan] for keep in (c[:, None] >= locked_cut).T])
        qual[kind] = quality(y, d, c, fold)
    # Named operating points: native full coverage, Commit 4 selections, the PR 39 rule and the joint rules.
    own = summarize(y, d, np.ones(len(y), bool))['effective_recall']
    reference = refs.get(arm) if name != REFERENCE[arm] else None
    points = dict(full_coverage=dict(point_evidence(y, fold, d, np.ones(len(y), bool), conf['registered'], reference,
                                                    own), class_threshold=sorted({float(v) for v in t})))
    selected = [memos[k]['points']['commit4_selected'] for k in range(5)]
    if all(selected):
        dd, cc, kk = np.empty(len(y), 'i1'), np.empty(len(y)), np.empty(len(y), bool)
        for k, frame in enumerate(frames):
            at = fold == k
            dd[at], cc[at], kk[at] = op.actions(frame, selected[k])
        points['commit4_selected'] = dict(point_evidence(y, fold, dd, kk, cc, reference, own), locks=selected)
        recorded = c4eval['policies'][key]['selected']['pooled']
        require(records.content_digest(dict(v=op.summary(y, dd, kk))) == records.content_digest(dict(v=recorded)),
                'Commit 4 selected replay '+key)
    if name in CROSSOVER:
        rules = [memos[k]['points'].get('pr39_rule') for k in range(5)]
        if all(rules):
            cut = np.array([rules[k]['cut'] for k in fold])
            points['pr39_rule'] = dict(point_evidence(y, fold, d, conf['registered'] >= cut, conf['registered'],
                                                      reference, own), cuts=[r['cut'] for r in rules])
    for rule in RULES:
        pols = [memos[k]['points'].get(rule) for k in range(5)]
        if not all(p and 'upper' in p for p in pols):
            continue
        dd, kk, cc = np.empty(len(y), 'i1'), np.empty(len(y), bool), np.empty(len(y))
        aurc = True
        for k, frame in enumerate(frames):
            at = fold == k
            sk = decision_score(name, frame)
            impl = implied_threshold(sk, pols[k])
            _, kk[at] = apply_policy(sk, pols[k])
            if impl is None:
                aurc, dd[at] = False, apply_policy(sk, pols[k])[0]
            else:
                dd[at], cc[at] = joint(sk, impl, 'distance')
        points[rule] = point_evidence(y, fold, dd, kk, cc if aurc else None, reference, own)
        points[rule]['policies'] = [{f: p[f] for f in ('upper', 'lower', 'full', 'class_threshold')} for p in pols]
        points[rule]['calibration_passed'] = all(p['calibration_passed'] for p in pols)
        points[rule]['inner_folds_supported'] = all(all(p['inner_folds_supported']) for p in pols)
    # Exploratory joint landscape on pooled outer rows.
    refs_level = {f'{r:.2f}': r for r in np.arange(.40, .801, .05)}
    refs_level['own_full_minus_0.02'] = own - .02
    if reference is not None:
        refs_level['reference_selected_minus_0.02'] = reference['effective_recall'] - .02
    engine, gh, per_g = exact_frontiers(y, fold, score)
    for label, v in gh.items():
        counts, cuts = _frontier_arrays(engine, v)
        arrays.update({f'frontier.{key}.{label}.counts': counts, f'frontier.{key}.{label}.cuts': cuts})
    grid = np.unique(np.r_[np.quantile(score['s'], np.linspace(0, 1, LEVELS)), np.unique(t),
                           [] if name in FORMULAS else n.CLASS_THRESHOLDS])
    searches = {}
    for kind in kinds(name, probability):
        # Abstention levels follow the quantiles of this construction at the registered threshold.
        levels = np.unique(np.r_[0., np.quantile(joint(score, float(np.median(t)), kind)[1], np.linspace(0, 1, LEVELS))])
        best, heat = family_frontier(y, fold, score, kind, grid, levels)
        arrays.update({f'heatmap.{key}.{kind}.thresholds': grid, f'heatmap.{key}.{kind}.levels': levels,
                       f'heatmap.{key}.{kind}.counts': heat})
        if kind == 'vote':
            # The issued-side vote depends on the threshold only through the decision: sweep every partition.
            every = np.r_[engine.values[0] - 1., engine.values]
            best, _ = family_frontier(y, fold, score, kind, every)
            for objective, (_, counts, params) in best.items():
                arrays.update({f'family.{key}.vote.{objective}.counts': counts,
                               f'family.{key}.vote.{objective}.params': params})
            searches[kind] = dict(method='exhaustive: every attainable margin partition x every abstention tie group',
                                  thresholds=len(every), least_loss_at_recall=_least_at(
                                      best['recall_loss'][1], P, N, refs_level))
        else:
            searches[kind] = dict(method='exact two-cut frontier', grid_thresholds=len(grid),
                                  grid_gap_to_exact=_gap(engine, gh, best, key))
    info = dict(role='crossover cell' if name in CROSSOVER else 'registered challenger',
                reference=f"{arm}.{REFERENCE[arm]}",
                decision_score='signed weighted vote margin (decision margin > threshold; ties negative)'
                if name in FORMULAS else ('calibrated probability' if probability else 'raw ranking score (not a probability)')
                + ' (decision score >= threshold)',
                registered_threshold=sorted({float(v) for v in t}), constructions=sorted(conf),
                joint_constructions=list(kinds(name, probability)), probability_valid=probability,
                ranking=dict(scope='threshold-free, Commit 3 full coverage',
                             **{m: c3['metrics'][key]['pooled'][m] for m in ('ap', 'roc_auc')}),
                own_full_effective_recall=own, safeguard_reference=reference, quality=qual, deciles=deciles,
                points=points, frontier=frontier_summary(engine, per_g, gh, refs_level), joint_search=searches)
    return info, arrays


# --------------------------------------------------------------------------- run, record, verify
def _manifest(arrays):
    return {key: dict(sha256=n._array_digest(v), shape=list(v.shape), dtype=v.dtype.str) for key, v in arrays.items()}


def _archive(folder, name, arrays, manifest, write):
    """Write a local (Git-ignored) archive once beside its tracked record, then check it array by array."""
    path = folder / name
    if write:
        with open(path, 'xb') as fh:
            np.savez_compressed(fh, **arrays)
    with np.load(path, allow_pickle=False) as z:
        stored = {key: n._array_digest(z[key]) for key in z.files}
    require(stored == {k: v['sha256'] for k, v in manifest.items()}, name + ' archive mismatch')


def run(verify=None, operating=OPERATING):
    full = op.parents()
    locks4, eval4, inventory = commit4(operating)
    start = perf_counter()
    if verify:
        run_id, folder = verify, reg.ROOT / verify
    else:
        current = records.start_run(commit=4, seeds={}, notebook=n.NOTEBOOK, root=reg.ROOT, code_files=(
            *predictive.runner.CODE, 'feature_research/arbiter_operating.py', 'feature_research/arbiter_landscape.py',
            'feature_research/operating_figures.py', 'shared/stage4/protocol.py'))
        run_id, folder = current.run_id, current.folder

    def checkpoint(name, body):
        if not verify:
            records.write_run_record(current, name, body)
        saved = records.read_run_record(run_id, name, root=reg.ROOT)
        require(saved['content_sha256'] == records.content_digest(body), name + ' replay mismatch')
        return saved['content_sha256']

    partitions, lock_arrays, memos = {}, {}, {}
    for arm in n.UPSTREAMS:
        for k in range(5):
            partitions[f'{arm}.{k}'], arrays, memos[(arm, k)] = lock_partition(arm, k, locks4)
            lock_arrays.update(arrays)
    manifest = _manifest(lock_arrays)
    lock_digest = checkpoint(LOCKS, dict(parent=op.SEAL, protocol=reg.DIGEST, commit4=dict(
        run=operating, locks=locks4['content_sha256'], evaluation=eval4['content_sha256']), partitions=partitions,
        rules=RULE_TEXT, arrays=manifest, scope=SCOPES['fitting_local'], predictive_fits=0))
    _archive(folder, LOCKS + '.npz', lock_arrays, manifest, not verify)
    # First outer join of this run follows the write-once fitting-local lock.
    _, a = predictive.load(op.RUN)
    y, fold = a['y'], a['outer_fold']
    refs = {}
    for arm in n.UPSTREAMS:
        evidence = point_evidence(y, fold, *_reference_actions(a, arm, fold, memos))
        refs[arm] = dict(evidence['pooled'], partial_aurc=evidence['partial_aurc'])
    streams, arrays = {}, {}
    for arm in n.UPSTREAMS:
        for name in CANDIDATES[arm]:
            parts = [memos[(arm, k)].get(name) for k in range(5)]
            if not all(parts):
                streams[f'{arm}.{name}'] = dict(unavailable='Incomplete fitting-local stream')
                continue
            memo = [dict(m, probability=partitions[f'{arm}.{k}'][name]['probability']) for k, m in enumerate(parts)]
            streams[f'{arm}.{name}'], extra = evaluate_stream(a, y, fold, arm, name, memo, full, eval4, refs)
            arrays.update(extra)
    manifest = _manifest(arrays)
    _archive(folder, NAME + '.npz', arrays, manifest, not verify)
    body = dict(parent=op.SEAL, full_coverage_parent=op.FULL, protocol=reg.DIGEST, landscape_locks=lock_digest,
                commit4=inventory, scopes=SCOPES, rules=RULE_TEXT, streams=streams, arrays=manifest,
                computation=dict(
                    joint='Exact over every (accept-above, reject-below) pair of distinct decision scores: every class '
                          'threshold with every score-monotone abstention threshold. Exhaustive enumeration of all '
                          'pairs would be about 0.5 G^2 operating points per stream (G distinct scores; about 5e7 to '
                          '9e7 here), too many to store; frontiers use separable cumulative counts and range-minimum '
                          'queries instead. Winning-vote abstention at shifted margin thresholds is not score-monotone: '
                          'exhaustive abstention sweeps at the 1% score quantiles, refined between the neighbours of '
                          'every frontier-supporting threshold; the same grid on the distance construction is checked '
                          'against the exact frontier.',
                    frontier_bins=f'{BINS} equal bins of coverage or effective recall; each holds its exact best pair',
                    zero_coverage='The empty retained set has coverage 0; accuracy, precision, recall, F-scores and '
                                  'risk are undefined (stored as NaN/None); effective recall is 0 and loss equals the '
                                  'review cost.'),
                claim='Exploratory and conditional on the upstream OOF producers. Protocol 1.0.1 outcomes unchanged.',
                predictive_fits=0, upstream_fits=0)
    digest = checkpoint(NAME, body)
    print(run_id, digest, f'{perf_counter()-start:.1f}s')
    return run_id


def _reference_actions(a, arm, fold, memos):
    """The native reference's Commit 4 selected (or full-coverage) outer actions and confidence."""
    name = REFERENCE[arm]
    d, keep, c = np.empty(len(fold), 'i1'), np.empty(len(fold), bool), np.empty(len(fold))
    for k in range(5):
        at = fold == k
        frame = {col: a[f'{arm}.{k}.{name}.outer.{col}'] for col in ('decision', 'ranking', 'confidence', 'terms')
                 if f'{arm}.{k}.{name}.outer.{col}' in a}
        memo = memos[(arm, k)][name]
        lock = memo['points']['commit4_selected'] or dict(
            class_cut=None if name in FORMULAS else memo['t'],
            confidence='winning vote' if name in FORMULAS else 'class-cut distance', cut=0.)
        d[at], c[at], keep[at] = op.actions(frame, lock)
    return d, keep, c


def read(run_id):
    """The authenticated landscape record and its local archive, checked array by array."""
    record = records.read_run_record(run_id, NAME, root=reg.ROOT)
    with np.load(reg.ROOT / run_id / (NAME + '.npz'), allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    require(sorted(arrays) == sorted(record['arrays']) and
            all(n._array_digest(v) == record['arrays'][k]['sha256'] for k, v in arrays.items()), 'Landscape archive')
    return record, arrays


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', metavar='RUN_ID')
    parser.add_argument('--operating', default=OPERATING, metavar='C4_RUN_ID')
    args = parser.parse_args()
    run(args.verify, args.operating)
