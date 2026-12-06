"""PR 46 Commit 2, Step 2B: fit-free stage value, recoverable errors, deferral headroom and screens (D1-D7).

Consumes the accepted Step 2A boundary only through ``stage_value_inputs.read_boundary`` and computes the diagnostics
registered in ``stage_value_diagnostics_v1.json`` under the procedural supplement ``stage_value_supplement_v1.json``.
One write-once ``c2_*`` run under ``research_logs/pr46`` holds, in order: ``stage_value`` (D1, D2), ``voter_recovery``
(D3), ``headroom`` (D4, D5, D6 with the E5 procedure) and ``decision_table`` (D7); a Git-ignored ``stage_value.npz``
beside them (per-row derived decisions, bands, strata, E5 groups, oracle paths and every bootstrap replicate vector,
each digest in ``stage_value``); and ``step2b_runtime`` (seconds, warnings, stops; outside replay).

Zero estimator, calibration and upstream fits; no test row; no archive replayed beyond what ``read_boundary`` binds.
Matching and oracle references use the registered ``stage_value_inputs.matched_cut`` and ``stage_value_inputs.oracle``.

``--boundary`` authenticates the accepted Step 2A boundary and prints its status; ``--run`` computes and writes;
``--authenticate RUN_ID`` checks a completed run's records, binding, parent records and archive digests without
replay and reports current dependency status separately; ``--verify RUN_ID`` recomputes everything and must
reproduce every content and array digest; ``--summary RUN_ID`` prints the decision-table summary as JSON.
"""
import argparse
import json
import warnings
from fractions import Fraction
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from feature_research import arbiter_predictors as pred, stage_value_inputs as V, voter_diagnostics as vd
from feature_research.arbiter_predictive_report import bootstrap_ap
from feature_research.arbiter_refinement import verdict
from feature_research.metrics import wilson_ci
from stage1_calibration.evidence import stratified_row_weights
from upstream_regeneration.records import file_sha256_lf

records, require, land, n, R = V.records, V.require, V.land, V.n, V.R
ROOT = V.ROOT
STEP2A = dict(run='c2_20261205_142337',
              input_boundary='b6951ee83ff86e2ffde4aff05426f99892d04bb60e2f41a414676fd1a717d2e8',
              evidence_inventory='70e8ae549f6899a2dedb8daa617d925d075ef7da553b07a933376adf427e8621',
              diagnostic_registration='b03b22c89a21a99741ae76b4e090b4d0b6b685a9c5d0b911f6e247bd8e8b436f')
SUPPLEMENT = ROOT / 'stage_value_supplement_v1.json'
SUPPLEMENT_SHA256 = 'd063bde1f5dd2b33b3cbfd9896f8cd3f9fc52e77ba088009a3932f20aa11c81d'
RECORDS = ('stage_value', 'voter_recovery', 'headroom', 'decision_table')
RUNTIME, ARCHIVE = 'step2b_runtime', 'stage_value.npz'
SEED, REPLICATES, CHUNK = 4506, 12000, 250
CHECK_EVERY = 512                        # oracle counts scanned between two checks of the registered cap (S17)
COSTS, MARGIN, CAP_SECONDS = (.1, .25, .5), .005, 3600
GRID = tuple(Fraction(k, 100) for k in range(10, 101))
CAPTURE_POINTS = tuple(Fraction(k, 100) for k in (95, 90, 85, 80, 70, 60, 50))
BUDGETS = dict(primary=Fraction(2, 100), scenario=Fraction(5, 100))
STATES = ('pass1', 'pass2', 'uncertain')
PRIMARY = dict(stage1='stage1.b', stage2='stage2', stage3='stage3.b', c_mean='c_mean.b', c_logit='c_logit.b')
MATCHED = ('stage1.b', 'stage3.b', 'c_mean.b', 'c_logit.b', 'c_gate.b')
UPSTREAM = ('stage1.a', 'stage1.b', 'stage2', 'stage3.a', 'stage3.b', 'c_mean.full', 'c_mean.b', 'c_logit.full',
            'c_logit.b', 'c_gate.full', 'c_gate.b')
EVIDENCE = ('E1_disagreement', 'E2_opposition', 'E3_router_support', 'E4_probability_gap', 'E5_calibration_residual')
REGISTERED_ITEMS = EVIDENCE[:4]          # D6 band screens read by G2 and H3 (registration D7); E5 enters by concordance
CATEGORIES = ('unanimous_correct', 'majority_correct', 'split', 'majority_wrong', 'joint_miss')
OUTCOMES = ('resolved_disagreement', 'introduced_error', 'unrecovered_selectable', 'joint_miss_recovered',
            'joint_miss_unresolved', 'unanimous_correct_kept')
FITS = dict(estimator_fits=0, calibration_fits=0, upstream_fits=0, test_rows_read=0)
CODE = tuple(dict.fromkeys((*V.CODE, 'feature_research/stage_value.py',
                            'research_logs/pr46/stage_value_supplement_v1.json')))
CLAIM = ('Training-side OOF diagnostics, conditional on the frozen upstream producers, with the inherited '
         'cross-partition dependence of input_boundary.lineage (F39). Descriptive and screening only; examined during '
         'development; not independent generalization.')


# --------------------------------------------------------------------------- inputs
def supplement():
    """The Step 2B supplement, refused unless its canonical digest is the pinned one."""
    value = json.loads(SUPPLEMENT.read_text(encoding='utf-8'))
    require(R.canonical(SUPPLEMENT) == SUPPLEMENT_SHA256, 'Changed Step 2B supplement: register a new version')
    require(value['governs']['canonical_sha256'] == V.REGISTRATION_SHA256, 'Supplement governs another registration')
    return value


def boundary(step2a=STEP2A, root=None):
    """The accepted Step 2A boundary, re-authenticated now; its content digests must be the accepted ones."""
    view = V.read_boundary(step2a['run'], root=root)
    for name in V.CONTENT:
        require(view.records[name]['content_sha256'] == step2a[name], 'Accepted Step 2A record changed: ' + name)
    return view


def landscape_available(view):
    return view.landscape is not None and not any(r.startswith('D5_deferral_references') for r in view.restrictions)


# --------------------------------------------------------------------------- small helpers
def num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def ratio(a, b):
    return None if not b else a / b


def interval(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(q) for q in np.quantile(v, [.025, .975])] if len(v) else [None, None]


def wilson(k, total):
    return [num(x) for x in wilson_ci(int(k), int(total))] if total else [None, None]


def supported_cell(rows, events):
    """Registration support.cells: at least 30 rows, 5 events and 5 non-events."""
    return rows >= 30 and events >= 5 and rows - events >= 5


def clipped_logit(p):
    return logit(np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6))


def groups_by_count(score, groups):
    """S8 (C10): equal-count tie-preserving groups of a descending score, 0 (highest) to groups - 1.

    Stable descending order; a boundary falls at the end of the first tie group whose cumulative count reaches each
    multiple of N / groups. A tie group spanning several multiples leaves the groups between them empty."""
    s = np.asarray(score, float)
    order = np.argsort(-s, kind='stable')
    so = s[order]
    starts = np.r_[0, np.flatnonzero(so[1:] != so[:-1]) + 1]
    ends = np.r_[starts[1:], len(s)]
    cut_after = np.searchsorted(ends * groups, np.arange(1, groups) * len(s), side='left')
    label = np.searchsorted(cut_after, np.arange(len(starts)), side='left')
    out = np.empty(len(s), np.int64)
    out[order] = np.repeat(label, ends - starts)
    return out


def row_loss(y, d, keep, cost=.25):
    """Whole-system row loss: FP 1, FN 2, deferral ``cost``."""
    return np.where(keep, np.where(d > y, 1., np.where(d < y, 2., 0.)), cost)


# --------------------------------------------------------------------------- arm data and members
def arm_data(view, arm):
    """Authenticated per-arm arrays, the reference's partition targets T_k and the D3 votes (C6)."""
    b, t = view.boundary, view.tables[arm]
    y, fold = t.y.to_numpy().astype(int), np.asarray(view.outer_fold).astype(int)
    route = t.route.to_numpy().astype(str)
    reference = f'{arm}.{land.REFERENCE[arm]}'
    targets = []
    for k in range(5):
        d, label = np.asarray(view.inner[k][arm]).astype(int), np.asarray(view.inner[k]['label']).astype(int)
        targets.append(ratio(int(np.sum((d == 1) & (label == 1))), int(np.sum(label == 1))))
    cuts = b['stage4']['voter_cuts'][arm]
    p1, p3 = t.stage1_proba.to_numpy(float), t.stage3_proba.to_numpy(float)
    c1 = np.array([cuts[k]['stage1'] for k in range(5)])[fold]
    c3 = np.array([cuts[k]['stage3'] for k in range(5)])[fold]
    routed = route != 'uncertain'
    return dict(arm=arm, y=y, fold=fold, route=route, routed=routed, p1=p1, p3=p3,
                r3=t.stage3_raw.to_numpy(float), router_score=t.router_score.to_numpy(float),
                stage3_fold=t.stage3_fold.to_numpy().astype(int), table=t, targets=targets, reference=reference,
                ref_d=np.asarray(view.streams[reference]['decision']).astype(int),
                ref_s=np.asarray(view.streams[reference]['ranking'], float),
                lr=(p1 >= c1).astype(int), ebm=(p3 >= c3).astype(int),
                router=np.where(routed, (route == 'pass2').astype(float), np.nan),
                R_ref=b['stage4']['adopted'][arm]['effective_recall'], thresholds=b['production_thresholds'][arm])


def _matched(score, data, fixed=None, movable=None):
    """Registered matching per partition (V.matched_cut, C1, C20); fixed decisions stay. None if any partition fails."""
    y, fold, targets = data['y'], data['fold'], data['targets']
    movable = np.ones(len(y), bool) if movable is None else movable
    d = np.zeros(len(y), 'i1') if fixed is None else fixed.astype('i1').copy()
    receipts = []
    for k in range(5):
        fit, at = fold != k, fold == k
        if targets[k] is None:
            receipts.append(dict(partition=k, status='infeasible', reason='no positives on the reference inner rows: '
                                                                         'T_k undefined'))
            continue
        held = fit & ~movable
        contribution = (0, 0) if fixed is None else (int(np.sum(held & (fixed == 1) & (y == 1))),
                                                     int(np.sum(held & (y == 1))))
        m = V.matched_cut(score[fit & movable], y[fit & movable], targets[k], fixed=contribution)
        receipts.append(dict(m, partition=k))
        if m['status'] == 'attained':
            d[at & movable] = V.apply_cut(score[at & movable], m)
    ok = all(r['status'] == 'attained' for r in receipts)
    return (d if ok else None), receipts


def _evaluation_matched(score, data, fixed=None, movable=None):
    """Descriptive (tier descriptive_frontier): the same rule on pooled outer rows with target R_ref. Never a lock."""
    y = data['y']
    movable = np.ones(len(y), bool) if movable is None else movable
    contribution = (0, 0) if fixed is None else (int(np.sum(~movable & (fixed == 1) & (y == 1))),
                                                 int(np.sum(~movable & (y == 1))))
    return dict(V.matched_cut(score[movable], y[movable], data['R_ref'], fixed=contribution),
                tier='descriptive_frontier')


def members(data, view):
    """Every registered member: decisions (-1 where none is issued), ranking score, probability, tier and receipts."""
    y, fold, routed, arm = data['y'], data['fold'], data['routed'], data['arm']
    N = len(y)
    p1, p3, r3 = data['p1'], data['p3'], data['r3']
    c_mean = (p1 + p3) / 2
    c_logit = expit((clipped_logit(p1) + clipped_logit(p3)) / 2)
    routed_d = (data['route'] == 'pass2').astype('i1')
    out = {}

    def add(name, d, score, tier, probability=None, issued=None, **extra):
        out[name] = dict(d=None if d is None else np.asarray(d).astype('i1'), score=score, probability=probability,
                         tier=tier, issued=np.ones(N, bool) if issued is None else issued, **extra)

    th = data['thresholds']
    add('stage1.a', p1 >= th['stage1']['cut'], p1, 'historical_threshold', p1, cut=th['stage1']['cut'])
    d, rec = _matched(p1, data)
    add('stage1.b', d, p1, 'locked_outer', p1, matching=rec, evaluation_matched=_evaluation_matched(p1, data))
    add('stage2', np.where(routed, routed_d, -1), data['router_score'], 'contract', issued=routed,
        matching='unavailable: matched recall, coverage prescriptions and flag budgets would move Stage 2 quantities, '
                 'which the frozen routing contract forbids')
    add('stage3.a', r3 >= th['stage3']['cut'], r3, 'historical_threshold', p3, cut=th['stage3']['cut'], calibrated=p3)
    d, rec = _matched(r3, data)
    add('stage3.b', d, r3, 'locked_outer', p3, matching=rec, evaluation_matched=_evaluation_matched(r3, data),
        calibrated=p3)
    for name, score in (('c_mean', c_mean), ('c_logit', c_logit)):
        full, cuts = np.zeros(N, 'i1'), []
        for k in range(5):
            fit, at = fold != k, fold == k
            cuts.append(pred.full_cut(y[fit], score[fit]))
            full[at] = score[at] >= cuts[-1]
        add(f'{name}.full', full, score, 'locked_outer', cuts=cuts)
        d, rec = _matched(score, data)
        add(f'{name}.b', d, score, 'locked_outer', matching=rec, evaluation_matched=_evaluation_matched(score, data))
    full, cuts = routed_d.copy(), []
    for k in range(5):
        fit, at = (fold != k) & ~routed, (fold == k) & ~routed
        cuts.append(pred.full_cut(y[fit], p3[fit]))
        full[at] = p3[at] >= cuts[-1]
    add('c_gate.full', full, None, 'locked_outer', cuts=cuts, rule='C4: only the uncertain-row Stage 3 cut moves')
    d, rec = _matched(p3, data, fixed=routed_d, movable=~routed)
    add('c_gate.b', d, None, 'locked_outer', matching=rec, rule='C4: only the uncertain-row Stage 3 cut moves',
        evaluation_matched=_evaluation_matched(p3, data, fixed=routed_d, movable=~routed))
    for name in land.CANDIDATES[arm]:
        stream = f'{arm}.{name}'
        s = view.streams[stream]
        ranking = np.asarray(s['ranking'], float)
        valid = bool(view.boundary['stage4']['streams'][stream]['probability'])
        add(stream, s['decision'], ranking, 'locked_outer', ranking if valid else None,
            role='reference' if stream == data['reference'] else 'comparator')
    for m in out.values():
        m['available'] = m['d'] is not None
    return out


# --------------------------------------------------------------------------- D1
def _issued(y, d, keep):
    tp, fp = int(np.sum(keep & (d == 1) & (y == 1))), int(np.sum(keep & (d == 1) & (y == 0)))
    fn, tn = int(np.sum(keep & (d == 0) & (y == 1))), int(np.sum(keep & (d == 0) & (y == 0)))
    rows = tp + fp + fn + tn
    recall, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return dict(rows=rows, share=rows / len(y), tp=tp, fp=fp, fn=fn, tn=tn, accuracy=ratio(tp + tn, rows),
                balanced_accuracy=None if recall is None or specificity is None else (recall + specificity) / 2,
                precision=ratio(tp, tp + fp), recall=recall, f1=ratio(2 * tp, 2 * tp + fp + fn),
                f2=ratio(5 * tp, 5 * tp + fp + 4 * fn))


def _whole(y, d, keep):
    """Whole-system view: rows without a decision count as deferred and not called."""
    s = V.op.summary(y, np.where(keep, d, 0), keep)
    return dict(coverage=s['coverage'], effective_recall=s['effective_recall'], tp=s['tp'], fp=s['fp'], fn=s['fn'],
                tn=s['tn'], deferred=s['rows'] - s['kept'],
                loss={'0.1': s['sensitivity']['0.1'], '0.25': s['loss'], '0.5': s['sensitivity']['0.5']})


def _ranking(y, s, keep):
    if s is None or len(np.unique(y[keep])) < 2:
        return None
    return dict(rows=int(keep.sum()), ap=float(average_precision_score(y[keep], s[keep])),
                roc_auc=float(roc_auc_score(y[keep], s[keep])))


def _probability(y, p):
    return dict(brier=float(brier_score_loss(y, p)), log_loss=float(log_loss(y, p, labels=[0, 1])),
                ece=float(n.calculate_ece(y, p)), boundaries=int(np.sum((p == 0) | (p == 1))))


def stagewise(data, ms, boot):
    """D1: per-member metrics, and contrasts whose intervals are filled from the shared replicates."""
    y, fold, arm = data['y'], data['fold'], data['arm']
    everything = np.ones(len(y), bool)
    ref = ms[data['reference']]
    out = {}
    for name, m in ms.items():
        entry = dict(available=m['available'], tier=m['tier'])
        for key in ('cut', 'cuts', 'matching', 'evaluation_matched', 'rule', 'role'):
            if key in m:
                entry[key] = m[key]
        if m['available']:
            keep = m['issued'] & (m['d'] >= 0)
            entry.update(population=dict(issued=int(keep.sum()), share=float(keep.mean())),
                         issued=_issued(y, m['d'], keep), whole=_whole(y, m['d'], keep),
                         by_fold={str(k): _whole(y[fold == k], m['d'][fold == k], keep[fold == k]) for k in range(5)})
        if m['score'] is not None:
            entry['ranking'] = dict(issued=_ranking(y, m['score'], m['issued']), whole=_ranking(y, m['score'],
                                                                                                everything),
                                    score='router_score' if name == 'stage2' else
                                    'stage3_raw' if name.startswith('stage3') else 'own ranking score')
        if 'calibrated' in m:
            entry['ranking_calibrated_secondary'] = _ranking(y, m['calibrated'], everything)
        if m['probability'] is not None:
            entry['probability'] = _probability(y, m['probability'])
        out[name] = entry
    contrasts = {}
    boot.function(f'{arm}.ap.reference', _ap_function(y, ref['score']))
    for key, name in PRIMARY.items():
        s = ms[name]['score']
        folds = [float(average_precision_score(y[fold == k], ref['score'][fold == k]) -
                       average_precision_score(y[fold == k], s[fold == k])) for k in range(5)]
        boot.function(f'{arm}.ap.{key}', _ap_function(y, s))
        contrasts[f'ap.{key}'] = dict(endpoint='average precision, whole population', member=key, member_slot=name,
                                      orientation='reference minus member', gap=0.,
                                      benefit=float(average_precision_score(y, ref['score']) -
                                                    average_precision_score(y, s)),
                                      fold=folds, sd=float(np.std(folds, ddof=1)),
                                      replicates=[f'{arm}.ap.reference', f'{arm}.ap.{key}'])
    contrasts['loss.stage2'] = dict(endpoint='whole-population loss at review cost 0.25', member='stage2',
                                    available=False, classification='unavailable', reason=ms['stage2']['matching'])
    ref_loss = row_loss(y, ref['d'], everything)
    for name in MATCHED:
        m = ms[name]
        key = f'loss.{name}'
        if not m['available']:
            contrasts[key] = dict(endpoint='whole-population loss at review cost 0.25', member=name, available=False,
                                  classification='unavailable', reason='matched decisions unavailable (infeasible '
                                                                       'partition)')
            continue
        diff = row_loss(y, m['d'], everything) - ref_loss
        boot.column(f'{arm}.{key}', diff)
        folds = [float(diff[fold == k].mean()) for k in range(5)]
        contrasts[key] = dict(endpoint='whole-population loss at review cost 0.25', member=name, available=True,
                              orientation='member minus reference', benefit=float(diff.mean()), fold=folds,
                              sd=float(np.std(folds, ddof=1)), gap=float(out[name]['whole']['effective_recall'] -
                                                                         data['R_ref']),
                              replicates=[f'{arm}.{key}'])
    return out, contrasts


def _ap_function(y, s):
    ap = bootstrap_ap(np.asarray(y), np.asarray(s, float))
    return lambda W: np.array([ap(w) for w in W])


def finish_contrasts(contrasts, reps):
    for key, c in contrasts.items():
        if 'replicates' not in c:
            continue
        names = c.pop('replicates')
        values = reps[names[0]] - reps[names[1]] if key.startswith('ap.') else reps[names[0]] / reps['__rows__']
        lo, hi = interval(values)
        c['ci95'] = [lo, hi]
        c['classification'] = verdict(lo, hi, c['benefit'], c['sd'], True, c['gap'])
        c['label'] = ('descriptive: protocol 1.0.1 rule, margin 0.005; promotes nothing' if abs(c['gap']) <= .01 else
                      'descriptive only: not recall-matched (achieved pooled effective recall differs from R_ref by '
                      'more than 0.01)')
    return contrasts


# --------------------------------------------------------------------------- D2
def _pair_table(y, up_ok, ref_ok, shared, mask, cost):
    rec, reg = shared & ~up_ok & ref_ok, shared & up_ok & ~ref_ok
    cells = {}
    for c in (1, 0):
        at = mask & shared & (y == c)
        cells[str(c)] = dict(rows=int(at.sum()), both_correct=int(np.sum(at & up_ok & ref_ok)),
                             recoveries=int(np.sum(at & ~up_ok & ref_ok)),
                             regressions=int(np.sum(at & up_ok & ~ref_ok)),
                             both_wrong=int(np.sum(at & ~up_ok & ~ref_ok)), error='FN' if c == 1 else 'FP',
                             supported=int(at.sum()) >= 20)
    rows = int(np.sum(mask & shared))
    r, g = int(np.sum(mask & rec)), int(np.sum(mask & reg))
    err, cor = int(np.sum(mask & shared & ~up_ok)), int(np.sum(mask & shared & up_ok))
    return dict(rows=rows, by_class=cells, recoveries=r, regressions=g, upstream_errors=err, upstream_correct=cor,
                shared_correct=int(np.sum(mask & shared & up_ok & ref_ok)),
                shared_incorrect=int(np.sum(mask & shared & ~up_ok & ~ref_ok)),
                recovery_rate=ratio(r, err), regression_rate=ratio(g, cor), net_correction_rate=ratio(r - g, rows),
                net_cost_correction=ratio(float(cost[mask & rec].sum() - cost[mask & reg].sum()), rows),
                recovery_wilson95=wilson(r, err), regression_wilson95=wilson(g, cor))


def error_tables(data, ms, boot):
    """D2: each upstream member against the reference on their shared issued-decision population (C5 rates)."""
    y, fold, route, arm = data['y'], data['fold'], data['route'], data['arm']
    ref_ok = ms[data['reference']]['d'] == y
    cost = np.where(y == 1, 2., 1.)
    out = {}
    for name in UPSTREAM:
        m = ms[name]
        if not m['available']:
            out[name] = dict(available=False, tier=m['tier'])
            continue
        shared = m['issued'] & (m['d'] >= 0)
        up_ok = m['d'] == y
        every = np.ones(len(y), bool)
        table = lambda mask: _pair_table(y, up_ok, ref_ok, shared, mask, cost)  # noqa: E731
        out[name] = dict(available=True, tier=m['tier'], population='shared issued', rows=int(shared.sum()),
                         share=float(shared.mean()), outside_shared=dict(member=0, reference=int(np.sum(~shared))),
                         pooled=table(every), by_class={str(c): table(y == c) for c in (1, 0)},
                         by_route={s: table(route == s) for s in STATES},
                         by_fold={str(k): table(fold == k) for k in range(5)})
        rec, reg = shared & ~up_ok & ref_ok, shared & up_ok & ~ref_ok
        for scope, mask in (('pooled', every), ('1', y == 1), ('0', y == 0)):
            tag = f'{arm}.d2.{name}.{scope}'
            for part, col in (('rec', mask & rec), ('reg', mask & reg), ('err', mask & shared & ~up_ok),
                              ('cor', mask & shared & up_ok), ('rows', mask & shared),
                              ('crec', np.where(mask & rec, cost, 0.)), ('creg', np.where(mask & reg, cost, 0.))):
                boot.column(f'{tag}.{part}', col)
    return out


def finish_error_tables(arm, tables, reps):
    for name, entry in tables.items():
        if not entry['available']:
            continue
        for scope in ('pooled', '1', '0'):
            t = entry['pooled'] if scope == 'pooled' else entry['by_class'][scope]
            g = lambda part: reps[f'{arm}.d2.{name}.{scope}.{part}']  # noqa: E731
            with np.errstate(divide='ignore', invalid='ignore'):
                t['bootstrap95'] = dict(recovery_rate=interval(g('rec') / g('err')),
                                        regression_rate=interval(g('reg') / g('cor')),
                                        net_correction_rate=interval((g('rec') - g('reg')) / g('rows')),
                                        net_cost_correction=interval((g('crec') - g('creg')) / g('rows')))
    return tables


# --------------------------------------------------------------------------- D3
def voter_recovery(data, ms):
    """D3: vote_counts on the C6 votes, extended with the reference decision (S6 categories and outcomes)."""
    y, fold, route = data['y'], data['fold'], data['route']
    ref = ms[data['reference']]['d']
    ref_ok = ref == y
    active = np.column_stack([np.ones(len(y), bool), np.ones(len(y), bool), data['routed']])
    votes = np.column_stack([data['lr'], data['ebm'], np.nan_to_num(data['router'], nan=-1).astype(int)])
    correct = (votes == y[:, None]) & active
    n_active, n_right = active.sum(1), correct.sum(1)
    n_wrong = n_active - n_right
    category = np.select([n_right == n_active, n_right > n_wrong, n_right == n_wrong, n_right > 0],
                         list(CATEGORIES[:4]), CATEGORIES[4])
    sole = (n_right == 1) & (n_active >= 2)
    disagree = (n_right > 0) & (n_right < n_active)
    outcome = np.select([disagree & ref_ok, (category == 'unanimous_correct') & ~ref_ok, disagree & ~ref_ok,
                         (category == 'joint_miss') & ref_ok, category == 'joint_miss'],
                        list(OUTCOMES[:5]), OUTCOMES[5])
    gap = np.abs(clipped_logit(data['p1']) - clipped_logit(data['p3']))
    strata = [('pooled', np.ones(len(y), bool))] + [(f'class.{c}', y == c) for c in (1, 0)] + \
             [(f'route.{s}', route == s) for s in STATES] + [(f'fold.{k}', fold == k) for k in range(5)]
    tables = {}
    for label, mask in strata:
        t = {}
        for c in CATEGORIES + ('sole_correct',):
            at = mask & (sole if c == 'sole_correct' else category == c)
            rows, right = int(at.sum()), int(np.sum(at & ref_ok))
            t[c] = dict(rows=rows, reference_right=right, reference_wrong=rows - right,
                        reference_right_wilson95=wilson(right, rows), supported=supported_cell(rows, right),
                        mean_abs_logit_gap=num(gap[at].mean()) if rows else None,
                        mean_reference_ranking=num(data['ref_s'][at].mean()) if rows else None)
        t['recoveries'] = {c: t[c]['reference_right'] for c in ('joint_miss', 'sole_correct', 'majority_wrong')}
        t['regressions'] = {c: t[c]['reference_wrong'] for c in ('unanimous_correct', 'majority_correct')}
        t['outcomes'] = {o: int(np.sum(mask & (outcome == o))) for o in OUTCOMES}
        association = {}
        for j, v in enumerate(vd.VOTERS):
            on = mask & active[:, j]
            v_wrong, v_right = on & ~correct[:, j], on & correct[:, j]
            a, b = int(np.sum(v_wrong & ~ref_ok)), int(v_wrong.sum())
            c, d = int(np.sum(v_right & ~ref_ok)), int(v_right.sum())
            e1, e2 = (~correct[:, j])[on].astype(float), (~ref_ok)[on].astype(float)
            phi = float(np.corrcoef(e1, e2)[0, 1]) if on.sum() > 1 and e1.std() > 0 and e2.std() > 0 else None
            pw, pr = ratio(a, b), ratio(c, d)
            association[v] = dict(rows=int(on.sum()), reference_wrong_given_voter_wrong=pw, wilson95_given_wrong=
                                  wilson(a, b), reference_wrong_given_voter_right=pr,
                                  wilson95_given_right=wilson(c, d),
                                  difference=None if pw is None or pr is None else pw - pr, phi=phi)
        t['association'] = association
        tables[label] = t
    frame = pd.DataFrame(dict(route=route, y=y, lr=data['lr'].astype(float), ebm=data['ebm'].astype(float),
                              router=data['router']))
    pattern = pd.DataFrame(dict(route=route, lr=data['lr'], ebm=data['ebm'], y=y, reference_right=ref_ok.astype(int)))
    joint = pattern.groupby(['route', 'lr', 'ebm', 'y']).reference_right.agg(rows='size', reference_right='sum')
    body = dict(votes='C6: Stage 1 p1 and Stage 3 p3 at the sealed formula voter cuts of each partition (GLASS: the '
                      'reference; OPAQUE: the blackbox.formula crossover); router pass2 -> 1, pass1 -> 0, uncertain '
                      'absent',
                vote_counts={'pooled': vd.vote_counts(frame),
                             **{f'fold.{k}': vd.vote_counts(frame[fold == k]) for k in range(5)}},
                reference_by_joint_pattern=joint.reset_index().to_dict('records'), strata=tables,
                definitions='S6')
    return body, dict(category=category, outcome=outcome)


# --------------------------------------------------------------------------- D4
def hard_selector(data, ms, boot):
    """D4: best-single-member ceilings of U_b (primary), U_a (historical) and U_b plus the reference (C9)."""
    y, fold, route, arm = data['y'], data['fold'], data['route'], data['arm']
    ref = ms[data['reference']]
    ref_loss = row_loss(y, ref['d'], np.ones(len(y), bool))
    sets = dict(U_b=(('stage1.b', 'stage2', 'stage3.b'), 'locked_outer'),
                U_a=(('stage1.a', 'stage2', 'stage3.a'), 'historical_threshold'),
                U_b_reference=(('stage1.b', 'stage2', 'stage3.b', data['reference']), 'locked_outer'))
    out = {}
    for label, (names, tier) in sets.items():
        if not all(ms[x]['available'] for x in names):
            out[label] = dict(available=False, members=list(names), tier=tier,
                              missing=[x for x in names if not ms[x]['available']])
            continue
        right = np.column_stack([ms[x]['issued'] & (ms[x]['d'] >= 0) & (ms[x]['d'] == y) for x in names])
        recoverable = right.any(1)
        ceiling = np.where(recoverable, 0., np.where(y == 1, 2., 1.))

        def summary(mask):
            rows, P = int(mask.sum()), int(np.sum(mask & (y == 1)))
            rec = int(np.sum(mask & recoverable))
            return dict(rows=rows, recoverable=rec, recoverable_wilson95=wilson(rec, rows),
                        ceiling_errors=rows - rec, ceiling_fn=int(np.sum(mask & ~recoverable & (y == 1))),
                        ceiling_fp=int(np.sum(mask & ~recoverable & (y == 0))),
                        ceiling_loss=ratio(float(ceiling[mask].sum()), rows),
                        ceiling_effective_recall=ratio(int(np.sum(mask & recoverable & (y == 1))), P),
                        reference_loss=ratio(float(ref_loss[mask].sum()), rows),
                        reference_effective_recall=ratio(int(np.sum(mask & (ref['d'] == 1) & (y == 1))), P))
        every = np.ones(len(y), bool)
        out[label] = dict(available=True, members=list(names), tier=tier, pooled=summary(every),
                          by_class={str(c): summary(y == c) for c in (1, 0)},
                          by_route={s: summary(route == s) for s in STATES},
                          by_fold={str(k): summary(fold == k) for k in range(5)},
                          delta_sel=float(ref_loss.mean() - ceiling.mean()),
                          limitation='Not an available policy; bounds selection among existing hard decisions only.')
        for scope, mask in (('pooled', every), ('1', y == 1), ('0', y == 0)):
            boot.column(f'{arm}.d4.{label}.{scope}.rec', mask & recoverable)
            boot.column(f'{arm}.d4.{label}.{scope}.rows', mask)
        boot.column(f'{arm}.d4.{label}.ceiling', ceiling)
        boot.column(f'{arm}.d4.{label}.delta', ref_loss - ceiling)
    return out


def finish_hard_selector(arm, sel, reps):
    rows = reps['__rows__']
    for label, entry in sel.items():
        if not entry['available']:
            continue
        g = lambda part: reps[f'{arm}.d4.{label}.{part}']  # noqa: E731
        entry['pooled']['bootstrap95'] = dict(recoverable_rate=interval(g('pooled.rec') / g('pooled.rows')),
                                              ceiling_loss=interval(g('ceiling') / rows))
        entry['delta_sel_bootstrap95'] = interval(g('delta') / rows)
        for c in ('1', '0'):
            entry['by_class'][c]['bootstrap95'] = dict(recoverable_rate=interval(g(f'{c}.rec') / g(f'{c}.rows')))
    return sel


# --------------------------------------------------------------------------- D5
def _counts(y, d):
    return dict(tp=int(np.sum((d == 1) & (y == 1))), fp=int(np.sum((d == 1) & (y == 0))),
                fn=int(np.sum((d == 0) & (y == 1))), tn=int(np.sum((d == 0) & (y == 0))))


def _caps(full, budget):
    """S2: integer per-class caps and the recall floor in retained true positives."""
    P, Q = full['tp'] + full['fn'], full['fp'] + full['tn']
    return ((P * budget.numerator) // budget.denominator, (Q * budget.numerator) // budget.denominator,
            full['tp'] - (2 * P) // 100)


def _loss(ret, m, N, c):
    return (ret['fp'] + 2 * ret['fn'] + c * m) / N


def _safeguards(full, ret, budget):
    """S2 compliance of a retained composition (counts may be expectations: labelled by the caller)."""
    P, Q = full['tp'] + full['fn'], full['fp'] + full['tn']
    cap_p, cap_q, floor = _caps(full, budget)
    kept_p, kept_q = ret['tp'] + ret['fn'], ret['fp'] + ret['tn']
    support = (2 * (kept_p + kept_q) >= P + Q and 2 * kept_p >= P and 2 * kept_q >= Q and min(kept_p, kept_q) >= 20)
    return dict(deferred_positives=num(P - kept_p), deferred_negatives=num(Q - kept_q), cap_positives=cap_p,
                cap_negatives=cap_q, tp_floor=floor,
                compliant=bool(P - kept_p <= cap_p and Q - kept_q <= cap_q and ret['tp'] >= floor and support))


def _point(full, ret, m, N, reference=True):
    """Improvements against full coverage at the same calls (error count and cost kept apart). Reference points
    (random, oracles) carry the retained composition and improvements, from which every selective metric follows;
    executable points add the selective metrics."""
    P, Q = full['tp'] + full['fn'], full['fp'] + full['tn']
    kept = N - m
    err_full, err = full['fp'] + full['fn'], ret['fp'] + ret['fn']
    out = dict(m=int(m), retained={k: num(v) for k, v in ret.items()}, error_count_improvement=num(err_full - err),
               cost_improvement={str(c): num(_loss(full, 0, N, c) - _loss(ret, m, N, c)) for c in COSTS})
    if not reference:
        out.update(coverage=kept / N, loss={str(c): num(_loss(ret, m, N, c)) for c in COSTS},
                   effective_recall=num(ret['tp'] / P), positive_retention=num((ret['tp'] + ret['fn']) / P),
                   negative_retention=num((ret['fp'] + ret['tn']) / Q),
                   selective_risk=num(ratio(ret['fp'] + 2 * ret['fn'], kept)),
                   selective_precision=num(ratio(ret['tp'], ret['tp'] + ret['fp'])),
                   selective_accuracy=num(ratio(ret['tp'] + ret['tn'], kept)),
                   correct_deferred=num(full['tp'] + full['tn'] - ret['tp'] - ret['tn']),
                   incorrect_deferred=num(err_full - err))
    return out


def _random(full, m, N):
    """C8: analytic expectation at exactly m deferrals."""
    return {k: v * (N - m) / N for k, v in full.items()}


def _oracle(y, d, m, full, budget=None):
    if budget is None:
        return V.oracle(y, d, m)
    cap_p, cap_q, floor = _caps(full, budget)
    return V.oracle(y, d, m, caps=(cap_p, cap_q), tp_floor=floor)


def oracle_path(y, d, full, limit, budget=None, deadline=None):
    """S1: the registered oracle at every integer m = 0..limit; retained (tp, fp, fn, tn), -1 where infeasible.
    The registered cap is checked every CHECK_EVERY counts (S17)."""
    out = np.full((limit + 1, 4), -1, np.int64)
    for m in range(limit + 1):
        if deadline is not None and m % CHECK_EVERY == 0:
            deadline.check('oracle')
        o = _oracle(y, d, m, full, budget)
        if o['status'] == 'feasible':
            r = o['retained']
            out[m] = r['tp'], r['fp'], r['fn'], r['tn']
    return out


def _headroom(path, full, N, c):
    ok = path[:, 0] >= 0
    m = np.arange(len(path))
    gain = np.where(ok, _loss(full, 0, N, c) - (path[:, 1] + 2 * path[:, 2] + c * m) / N, -np.inf)
    i = int(np.argmax(gain))                                     # ties: the smallest count
    errors = full['fp'] + full['fn'] - (path[:, 1] + path[:, 2])
    return dict(headroom=float(gain[i]), m=i, removed_errors=int(errors[i]),
                feasible_counts=int(ok.sum()), scanned=[0, len(path) - 1])


def deferral(y, d, stream, scape, reference, binding=None, deadline=None):
    """D5 at fixed calls d: grid references, integer-resolved headroom (S1, S2), executable points (S12, only when
    the fixed-call binding of S20 is established) and the exploratory frontier quantities (S13). Returns the body and
    the oracle paths."""
    N = len(y)
    full = _counts(y, d)
    P, Q = full['tp'] + full['fn'], full['fp'] + full['tn']
    deployable = N - ceil(Fraction(1, 2) * N)
    paths = dict(unrestricted=oracle_path(y, d, full, deployable, deadline=deadline))
    for label, budget in BUDGETS.items():
        cap_p, cap_q, _ = _caps(full, budget)
        paths[label] = oracle_path(y, d, full, min(cap_p + cap_q, deployable), budget, deadline)

    def at(label, m):
        """The oracle at count m: from the scanned path, else a direct registered call."""
        path = paths[label]
        if m < len(path):
            row = path[m]
            return None if row[0] < 0 else dict(zip(('tp', 'fp', 'fn', 'tn'), map(int, row)))
        if label != 'unrestricted':
            return None                                              # beyond the caps: infeasible
        return _oracle(y, d, m, full)['retained']

    grid = []
    for g in GRID:
        m = N - ceil(g * N)
        rnd = _random(full, m, N)
        row = dict(g=float(g), m=m, coverage=(N - m) / N, deployable=g >= Fraction(1, 2),
                   random=dict(_point(full, rnd, m, N), label='expected',
                               safeguards=_safeguards(full, rnd, BUDGETS['primary'])),
                   oracle_unrestricted=_point(full, at('unrestricted', m), m, N))
        for label in BUDGETS:
            o = at(label, m)
            row[f'oracle_{label}'] = dict(feasible=False) if o is None else dict(feasible=True, **_point(full, o, m, N))
        grid.append(row)
    headroom = {}
    for c in COSTS:
        h = dict(H_unres=_headroom(paths['unrestricted'], full, N, c))
        for label in BUDGETS:
            h[f'H_safe_{label}'] = _headroom(paths[label], full, N, c)
            h[f'objective_imposed_{label}'] = h['H_unres']['headroom'] - h[f'H_safe_{label}']['headroom']
        headroom[str(c)] = h
    err = lambda p: int(np.max(np.where(p[:, 0] >= 0, full['fp'] + full['fn'] - p[:, 1] - p[:, 2], -1)))  # noqa: E731
    headroom['error_counts'] = dict(errors_full=full['fp'] + full['fn'],
                                    **{f'max_removed_{k}': err(p) for k, p in paths.items()},
                                    label='error-count improvements; never described as cost improvements')
    body = dict(stream=stream, calls='fixed full-coverage decisions', full=full, P=P, Q=Q, N=N,
                effective_recall=full['tp'] / P, loss_full={str(c): _loss(full, 0, N, c) for c in COSTS},
                safeguards={k: dict(zip(('cap_positives', 'cap_negatives', 'tp_floor'), _caps(full, b)))
                            for k, b in BUDGETS.items()},
                deployable_counts=[0, deployable], grid=grid, headroom=headroom)
    body['fixed_calls'] = binding or dict(status='unavailable', reason='landscape restricted (S16)')
    if scape is None:
        body['executable'] = body['frontier'] = dict(available=False, reason='landscape restricted (S16)')
        return body, paths
    if body['fixed_calls']['status'] == 'established':
        body['executable'] = executable(y, d, full, scape, stream, at)
    else:
        body['executable'] = dict(available=False, reason='fixed-call binding not established (S20): ordering and '
                                                          'capture comparisons restricted')
    body['frontier'] = frontier(scape, stream, reference or body)
    return body, paths


def executable(y, d, full, scape, stream, at):
    """S12: registered-construction locked points against random and both oracles at their own achieved counts."""
    N = len(y)
    arm, name = stream.split('.')
    counts = scape[f'locked.{arm}.{name}.registered.counts'].astype(int)
    points = []
    for i, row in enumerate(counts):
        ret = dict(zip(('tp', 'fp', 'fn', 'tn'), map(int, row)))
        m = N - sum(ret.values())
        p = dict(prescription=(i + 1) / 100, **_point(full, ret, m, N, reference=False),
                 safeguards={k: _safeguards(full, ret, b) for k, b in BUDGETS.items()},
                 safeguard_scope='pooled counts (registration safeguards.scope)',
                 random=_point(full, _random(full, m, N), m, N),
                 oracle_unrestricted=_point(full, at('unrestricted', m), m, N))
        for label in BUDGETS:
            o = at(label, m)
            p[f'oracle_{label}'] = None if o is None else _point(full, o, m, N)
        if p['safeguards']['primary']['compliant'] and p['oracle_primary'] is not None:
            p['ordering'] = {}
            for key in (*map(str, COSTS), 'errors'):
                safe, own = ((p['oracle_primary']['error_count_improvement'], p['error_count_improvement'])
                             if key == 'errors' else
                             (p['oracle_primary']['cost_improvement'][key], p['cost_improvement'][key]))
                p['ordering'][key] = dict(shortfall=num(safe - own), capture=num(own / safe) if safe > 0 else None)
            p['shortfall'], p['capture'] = p['ordering']['0.25']['shortfall'], p['ordering']['0.25']['capture']
        points.append(p)
    compliant = [p for p in points if p['m'] > 0 and p['safeguards']['primary']['compliant']]
    best = max(compliant, key=lambda p: (p['cost_improvement']['0.25'], p['coverage']), default=None)
    explore = scape[f'outer.{arm}.{name}.registered.prescribed_counts'].astype(int)
    exploratory = []
    for i, row in enumerate(explore):
        ret = dict(zip(('tp', 'fp', 'fn', 'tn'), map(int, row)))
        m = N - sum(ret.values())
        safe = at('primary', m)
        exploratory.append(dict(prescription=(i + 1) / 100, m=m, retained=ret,
                                cost_improvement=num(_loss(full, 0, N, .25) - _loss(ret, m, N, .25)),
                                random=num(_loss(full, 0, N, .25) - _loss(_random(full, m, N), m, N, .25)),
                                oracle_unrestricted=num(_loss(full, 0, N, .25) -
                                                        _loss(at('unrestricted', m), m, N, .25)),
                                oracle_primary=None if safe is None else num(_loss(full, 0, N, .25) -
                                                                             _loss(safe, m, N, .25)),
                                primary_compliant=_safeguards(full, ret, BUDGETS['primary'])['compliant']))
    phi = {}
    for g in CAPTURE_POINTS:
        entry = {}
        for label, row in (('locked', counts[int(g * 100) - 1]), ('exploratory', explore[int(g * 100) - 1])):
            ret = dict(zip(('tp', 'fp', 'fn', 'tn'), map(int, row)))
            m = N - sum(ret.values())
            lr, le = _loss(_random(full, m, N), m, N, .25), _loss(ret, m, N, .25)
            lo = _loss(at('unrestricted', m), m, N, .25)
            entry[label] = dict(m=m, phi_unres=num((lr - le) / (lr - lo)) if lr != lo else None)
        phi[str(float(g))] = entry
    return dict(available=True, construction='registered (locked, whole ties)', points=points,
                compliant_points=len(compliant),
                best_compliant=None if best is None else dict(prescription=best['prescription'], m=best['m'],
                                                              H_exec=best['cost_improvement']['0.25'],
                                                              capture=best.get('capture'),
                                                              shortfall=best.get('shortfall')),
                exploratory=dict(points=exploratory, label='exploratory fixed-call tie curve at the registered '
                                                          'prescriptions (cuts chosen on the rows they describe); '
                                                          'review cost 0.25; never used in G3'),
                phi=phi, phi_label='descriptive (C13); exploratory beside it, labelled')


def frontier(scape, stream, reference):
    """S13: exploratory least losses from the stored per-bin exact frontiers (calls may change)."""
    arm, name = stream.split('.')
    full, N, P = reference['full'], reference['N'], reference['P']
    floor = full['tp'] - (2 * P) // 100
    out = {}
    for label, cost in (('recall_loss_c10', .1), ('recall_loss', .25), ('recall_loss_c50', .5)):
        c = scape[f'frontier.{arm}.{name}.{label}.counts'].astype(np.int64)
        ok = (c[:, 0] >= 0) & (c[:, 0] >= floor)
        loss = (c[:, 1] + 2 * c[:, 2] + cost * (N - c.sum(1))) / N
        least = float(loss[ok].min()) if ok.any() else None
        out[f'recall_floored_{cost}'] = dict(least_loss=least, gain=None if least is None else
                                             _loss(full, 0, N, cost) - least)
    c = scape[f'frontier.{arm}.{name}.coverage_loss.counts'].astype(np.int64)
    ok = (c[:, 0] >= 0) & (2 * c.sum(1) >= N)
    loss = (c[:, 1] + 2 * c[:, 2] + .25 * (N - c.sum(1))) / N
    least = float(loss[ok].min()) if ok.any() else None
    out['coverage_floored_0.25'] = dict(least_loss=least,
                                        gain=None if least is None else _loss(full, 0, N, .25) - least)
    g1, g2 = out['recall_floored_0.25']['gain'], out['coverage_floored_0.25']['gain']
    out['conflict'] = None if g1 is None or g2 is None else bool(g1 < MARGIN <= g2)
    out['label'] = ('exploratory and optimistic (cuts chosen on the rows they describe; calls may change); against the '
                    'reference full-coverage loss and floor; possibly conservative by one recall bin (S13)')
    return out


def landscape_provenance(view):
    """The authenticated PR 45 landscape and landscape-lock records behind the bound landscape archive (S20). Both
    are fail-closed Step 2A dependencies (record.pr45.operating_landscape, chain.pr45); nothing is replayed."""
    run, name = view.boundary['bound']['landscape']['record'].split('/')
    return dict(run=run, landscape=records.read_run_record(run, name, root=land.reg.ROOT),
                locks=records.read_run_record(run, land.LOCKS, root=land.reg.ROOT))


def fixed_call_binding(view, data, stream, d, scape, provenance):
    """S20: are the PR 45 locked and exploratory curves of ``stream`` built on exactly the calls d that the Step 2B
    oracles use? Established from authenticated identities (the landscape and its locks descend from the bound seal),
    the recorded construction contract (unchanged ``arbiter_landscape.py``; class cuts equal the sealed cuts) and a
    row-level check that the contract applied to the bound seal arrays reproduces d. Aggregate counts only
    corroborate. Nothing is recomputed from the landscape and nothing is fitted."""
    if scape is None or provenance is None:
        return dict(status='unavailable', reason='landscape restricted (S16)')
    b, (arm, name) = view.boundary, stream.split('.')
    L, K = provenance['landscape'], provenance['locks']
    seal = b['bound']['seal']['content_sha256']
    cuts = b['stage4']['streams'][stream]['cuts']
    contract = 'feature_research/arbiter_landscape.py'
    checks = dict(
        landscape_record_is_bound=L['content_sha256'] == b['bound']['landscape']['content_sha256'],
        landscape_and_locks_descend_from_bound_seal=L['parent'] == K['parent'] == seal,
        locks_record_is_bound=(K['content_sha256'] == L['landscape_locks'] ==
                               b['parents']['commit4_and_step4b'].get(f"pr45/{provenance['run']}/{land.LOCKS}")),
        construction_contract_unchanged=L['code']['files_sha256_lf'].get(contract) == file_sha256_lf(V.BANK / contract),
        class_cuts_are_sealed_cuts=all(K['partitions'][f'{arm}.{k}'][name].get('class_cut') == cuts[k]
                                       for k in range(5)))
    frame, fold = view.streams[stream], data['fold']
    rebuilt = np.full(len(d), -1, 'i1')
    try:
        for k in range(5):
            at = fold == k
            part = {col: np.asarray(v)[at] for col, v in frame.items()}
            rebuilt[at] = land.constructions(name, part, land.decision_score(name, part),
                                             0. if cuts[k] is None else cuts[k], False)[0]
        checks['contract_reproduces_calls_row_by_row'] = bool(np.array_equal(rebuilt, d))
    except ValueError:                                  # formula vote parity refused by the contract
        checks['contract_reproduces_calls_row_by_row'] = False
    full = _counts(data['y'], d)
    row = [full['tp'], full['fp'], full['fn'], full['tn']]
    pooled = L['streams'][stream]['points']['full_coverage']['pooled']
    checks['recorded_full_coverage_counts'] = all(pooled[k] == full[k] for k in full)
    checks['locked_curve_full_row'] = bool(np.array_equal(scape[f'locked.{stream}.registered.counts'][-1], row))
    checks['exploratory_curve_full_row'] = bool(np.array_equal(
        scape[f'outer.{stream}.registered.prescribed_counts'][-1], row))
    seal_arrays = b['bound']['seal']['arrays']
    return dict(status='established' if all(checks.values()) else 'not established', checks=checks,
                decision_sha256=n._array_digest(np.asarray(d, 'i1')),
                seal_decision_sha256=[seal_arrays.get(f'{arm}.{k}.{name}.outer.decision', {}).get('sha256')
                                      for k in range(5)],
                landscape=dict(record=f"{provenance['run']}/{land.NAME}", content_sha256=L['content_sha256'],
                               locks_sha256=K['content_sha256'], parent=L['parent'],
                               contract_sha256_lf=L['code']['files_sha256_lf'].get(contract)),
                rule='S20: ordering and capture comparisons need status established')


# --------------------------------------------------------------------------- D6 and E5
def e5_groups(data, recorded):
    """C21/S10: fold-local calibration tie groups, recomputed label-free and checked against input_boundary."""
    structure = V.calibration_structure({data['arm']: data['table']})['arms'][data['arm']]
    require(structure == recorded, f"E5 groups differ from input_boundary.calibration ({data['arm']})")
    r3, p3, f3 = data['r3'], data['p3'], data['stage3_fold']
    group = np.full(len(r3), -1, np.int64)
    next_id = 0
    for k in sorted(structure, key=int):
        if not structure[k]['eligible_groups']:
            continue
        at = f3 == int(k)
        distinct = pd.Series(r3[at]).groupby(p3[at]).nunique()
        eligible = distinct[distinct >= 2].index.to_numpy()
        lookup = dict(zip(eligible, range(next_id, next_id + len(eligible))))
        next_id += len(eligible)
        group[np.flatnonzero(at)] = [lookup.get(v, -1) for v in p3[at]]
    return group


def _plan(strata, raw, y):
    order = np.lexsort((raw, strata))
    s, r = strata[order], raw[order]
    starts = np.flatnonzero(np.r_[True, (s[1:] != s[:-1]) | (r[1:] != r[:-1])])
    first = np.flatnonzero(np.r_[True, s[starts][1:] != s[starts][:-1]])
    stratum = np.cumsum(np.isin(np.arange(len(starts)), first)) - 1
    return order, starts, first, stratum, np.asarray(y)[order].astype(float)


def concordance(plan, W):
    """Within-stratum concordance numerators and pair weights per weight row: a positive above a negative counts 1,
    a raw tie 1/2 (S10)."""
    order, starts, first, stratum, yy = plan
    Wo = np.atleast_2d(W)[:, order]
    wp = np.add.reduceat(Wo * yy, starts, axis=1)
    wn = np.add.reduceat(Wo * (1 - yy), starts, axis=1)
    below = np.cumsum(wn, axis=1) - wn
    below = below - below[:, first][:, stratum]
    concordant = np.sum(wp * (below + .5 * wn), axis=1)
    pairs = np.sum(np.add.reduceat(wp, first, axis=1) * np.add.reduceat(wn, first, axis=1), axis=1)
    return concordant, pairs


def _c(strata, raw, y):
    if not len(y):
        return None, 0
    c, p = concordance(_plan(strata, raw, y), np.ones((1, len(y))))
    return (float(c[0] / p[0]) if p[0] else None), int(p[0])


def e5_procedure(data, group, boot):
    """E5 (C22, S10): C_y and C_e within fold-local groups, per producing fold and under confounding splits."""
    y, arm = data['y'], data['arm']
    idx = np.flatnonzero(group >= 0)
    splits = dict(route=pd.factorize(data['route'])[0], stage1_quintile=groups_by_count(data['p1'], 5),
                  reference_quintile=groups_by_count(data['ref_s'], 5))
    out = {}
    for stat, extra in (('C_y', np.zeros(len(y), np.int64)), ('C_e', data['ref_d'].astype(np.int64))):
        base = group * 2 + extra
        value, pairs = _c(base[idx], data['r3'][idx], y[idx])
        folds = {}
        for k in sorted(np.unique(data['stage3_fold'])):
            at = idx[data['stage3_fold'][idx] == k]
            v, pk = _c(base[at], data['r3'][at], y[at])
            folds[str(int(k))] = dict(value=v, pairs=pk, supported=pk >= 100)
        confounding = {}
        for label, split in splits.items():
            v, pk = _c((base * 5 + split)[idx], data['r3'][idx], y[idx])
            confounding[label] = dict(value=v, pairs=pk)
        plan = _plan(base[idx], data['r3'][idx], y[idx])
        boot.function(f'{arm}.e5.{stat}', lambda W, plan=plan, idx=idx: _ratio_rows(*concordance(plan, W[:, idx])))
        out[stat] = dict(value=value, pairs=pairs, rows=int(len(idx)), folds=folds, confounding=confounding,
                         strata='group x reference decision' if stat == 'C_e' else 'group')
    return out


def _ratio_rows(a, b):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def finish_e5(arm, e5, reps):
    for stat, entry in e5.items():
        values = reps[f'{arm}.e5.{stat}']
        entry['excluded_replicates'] = int(np.sum(~np.isfinite(values)))
        entry['ci95'] = interval(values)
        entry['screen'] = e5_screen(entry)
    return e5


def e5_screen(entry):
    """Registration E5_procedure.screen with the S10 support reading."""
    v, (lo, hi) = entry['value'], entry['ci95']
    supported = [f for f in entry['folds'].values() if f['supported']]
    if v is None or lo is None or entry['pairs'] < 1000 or len(supported) < 4:
        entry['screen_parts'] = dict(pairs=entry['pairs'], supported_folds=len(supported))
        return 'insufficient evidence'
    side = np.sign(v - .5)
    on_side = sum(f['value'] is not None and np.sign(f['value'] - .5) == side for f in supported)
    kept = all(s['value'] is not None and np.sign(s['value'] - .5) == side and abs(s['value'] - .5) >= .01
               for s in entry['confounding'].values())
    excludes = bool(lo > .5 or hi < .5)
    entry['screen_parts'] = dict(interval_excludes_half=excludes, magnitude=abs(v - .5), folds_on_side=int(on_side),
                                 supported_folds=len(supported), confounding_kept=bool(kept))
    return 'positive' if excludes and abs(v - .5) >= .02 and on_side >= 4 and kept else 'negative'


def evidence_strata(data, d, group):
    """E1-E5 for a stream's decision d: (first stratum, eligible rows) per item (C11)."""
    gap = np.abs(clipped_logit(data['p1']) - clipped_logit(data['p3']))
    router = np.nan_to_num(data['router'], nan=-1).astype(int)
    oppose = (data['lr'] != d) | (data['ebm'] != d) | (data['routed'] & (router != d))
    on = group >= 0
    median = pd.Series(data['r3'][on]).groupby(group[on]).median()
    above = np.zeros(len(d), bool)
    above[on] = data['r3'][on] > median.reindex(group[on]).to_numpy()
    every = np.ones(len(d), bool)
    return {'E1_disagreement': (data['lr'] != data['ebm'], every), 'E2_opposition': (oppose, every),
            'E3_router_support': (~data['routed'], every), 'E4_probability_gap': (gap > np.median(gap), every),
            'E5_calibration_residual': (above, on)}


def band_screen(data, stream, d, s, group):
    """D6 for one stream: band x issued-class cells, Delta, support, screen and fold consistency (C10-C12, S9)."""
    y, fold = data['y'], data['fold']
    band = groups_by_count(s, 10)
    err = d != y
    items = {}
    for item, (first, eligible) in evidence_strata(data, d, group).items():
        cells, masks = [], []
        for b in range(10):
            for c in (1, 0):
                at = eligible & (band == b) & (d == c)
                A, B = at & first, at & ~first
                nA, eA, nB, eB = int(A.sum()), int(np.sum(A & err)), int(B.sum()), int(np.sum(B & err))
                ok = supported_cell(nA, eA) and supported_cell(nB, eB)
                ca, cb = wilson(eA, nA), wilson(eB, nB)
                delta = None if not nA or not nB else eA / nA - eB / nB
                apart = ok and (ca[1] < cb[0] or cb[1] < ca[0])
                cells.append(dict(band=b, issued=c, first=dict(rows=nA, errors=eA, wilson95=ca),
                                  second=dict(rows=nB, errors=eB, wilson95=cb), delta=delta, supported=ok,
                                  strong=bool(ok and abs(delta) >= .05 and apart)))
                if ok:
                    masks.append((A, B, delta))
        size = sum(int(A.sum() + B.sum()) for A, B, _ in masks)
        pooled = sum(delta * int(A.sum() + B.sum()) for A, B, delta in masks) / size if size else None
        folds = {}
        for k in range(5):
            w = sz = 0.
            for A, B, _ in masks:
                Ak, Bk = A & (fold == k), B & (fold == k)
                if Ak.any() and Bk.any():
                    w += (err[Ak].mean() - err[Bk].mean()) * (Ak.sum() + Bk.sum())
                    sz += Ak.sum() + Bk.sum()
            folds[str(k)] = float(w / sz) if sz else None
        agree = sum(v is not None and pooled is not None and np.sign(v) == np.sign(pooled) != 0 for v in folds.values())
        strong = sum(c['strong'] for c in cells)
        items[item] = dict(cells=cells, supported_cells=len(masks), strong_cells=strong, weighted_delta=pooled,
                           fold_weighted_delta=folds, folds_same_sign=int(agree),
                           eligible_rows=int(eligible.sum()),
                           screen='insufficient evidence' if not masks else
                           ('positive' if strong >= 3 and agree >= 4 else 'negative'))
    return dict(stream=stream, bands='ten equal-count tie-preserving bands of the pooled outer score (C10, S8)',
                score_only_reference='headroom.arms.<arm>.d5 entry of this stream (curves and frontiers)',
                response='e = 1[d != y] of the stream\'s own full-coverage decision', items=items,
                limits='screening only; unadjusted; descriptive tier'), band


# --------------------------------------------------------------------------- cap and bootstrap
class Stopped(Exception):
    """The registered cap was reached inside a diagnostic: it is recorded stopped and its partial output discarded."""


class Deadline:
    """The registered 3,600-second cap (S17), checked before each diagnostic and at its interruptible boundaries:
    between bootstrap chunks and every CHECK_EVERY oracle counts. ``cap=None`` (replay) never expires."""

    def __init__(self, start, cap):
        self.start, self.cap = start, cap

    def expired(self):
        return self.cap is not None and perf_counter() - self.start > self.cap

    def check(self, where=''):
        if self.expired():
            raise Stopped(where)


class Replicates:
    """One shared stratified index (outer fold x class, seed 4506, 12,000 draws, chunks of CHUNK <= 500): weighted
    column sums and per-draw statistics for every interval of the report. No draws x rows x members array is formed."""

    def __init__(self, y, fold):
        self.y, self.fold, self.columns, self.functions = np.asarray(y), np.asarray(fold), {}, {}

    def column(self, name, values):
        require(name not in self.columns, 'Duplicate replicate column ' + name)
        self.columns[name] = np.asarray(values, np.float32)

    def function(self, name, fn):
        require(name not in self.functions, 'Duplicate replicate function ' + name)
        self.functions[name] = fn

    def run(self, deadline=None):
        replicates, seed, chunk = REPLICATES, SEED, CHUNK
        require(0 < chunk <= 500, 'Registered chunk bound')
        names = list(self.columns)
        C = np.column_stack([self.columns[k] for k in names]) if names else np.zeros((len(self.y), 0), np.float32)
        out = {k: [] for k in (*names, *self.functions, '__rows__')}
        rows = []

        def flush():
            W = np.asarray(rows, np.float32)            # integer multiplicities: float32 sums below are exact
            S = W @ C
            for j, k in enumerate(names):
                out[k].append(S[:, j].astype(float))
            W64 = W.astype(float)
            for k, fn in self.functions.items():
                out[k].append(np.asarray(fn(W64), float))
            out['__rows__'].append(W64.sum(1))
        for w in stratified_row_weights(self.y, self.fold, replicates, seed):
            rows.append(w.copy())                       # the generator reuses its vector
            if len(rows) == chunk:
                flush()
                rows = []
                if deadline is not None:
                    deadline.check('bootstrap')         # between chunks (S17)
        if rows:
            flush()
        return {k: np.concatenate(v) for k, v in out.items()}


# --------------------------------------------------------------------------- D7
def _status(flag):
    return 'insufficient evidence' if flag is None else ('supported' if flag else 'not supported')


def _any(flags):
    """Supported if any is supported; not supported if all are not; otherwise insufficient evidence."""
    flags = list(flags)
    return True if any(f is True for f in flags) else (False if all(f is False for f in flags) else None)


DIRECTIONS = dict(
    R1_simple_reference=dict(hypothesis='H1_stage4_value', use='predictive', items=['stage1_proba', 'stage3_proba'],
                             question='Does a fit-free combination of Stage 1 and Stage 3 match the adopted Stage 4?',
                             extensions='none (fit-free control)'),
    R2_alternative_fusion=dict(hypothesis='H2_fusion', use='predictive',
                               items=['stage1_proba', 'stage3_proba', 'route', 'router_confidence', 'voter_votes',
                                      'voter_disagreement'],
                               question='Can another fusion of the existing decision-time evidence beat the reference '
                                        'at matched recall?',
                               extensions='a Commit 3 candidate space, controls and fit budget registered first'),
    R3_dynamic_voter_selection=dict(hypothesis='H2_fusion', use='predictive',
                                    items=['voter_votes', 'voter_disagreement', 'router_confidence'],
                                    question='Can row-wise selection among existing votes realize part of the '
                                             'hard-selector headroom?',
                                    extensions='a fitting-local selector registered in Commit 3'),
    R4_raw_stage3_evidence=dict(hypothesis='H2_fusion', use='predictive', items=['stage3_raw', 'calibration_residual'],
                                question='Does stage3_raw carry ranking information that calibration merges into ties?',
                                extensions='a Stage 4 contract extension admitting stage3_raw (GLASS: an additive raw '
                                           'term); no map reconstruction without its own registration'),
    R5_residual_correction=dict(hypothesis='H2_fusion', use='predictive',
                                items=['stage4_reference', 'voter_disagreement', 'voter_votes', 'route',
                                       'stage1_proba', 'stage3_proba'],
                                question='Can an additive correction of the reference by screened evidence reduce its '
                                         'errors?',
                                extensions='a registered correction family naming the screened items'),
    R6_independent_reliability=dict(hypothesis='H3_reliability', use='reliability',
                                    items=['stage4_reference', 'voter_disagreement', 'router_confidence',
                                           'stage3_raw'],
                                    question='Does an independent reliability estimator order the reference\'s errors '
                                             'better than its own score under the safeguards?',
                                    extensions='honest out-of-fit error targets with F39 dependence recorded '
                                               '(Commit 4)'),
    R7_review_objective=dict(hypothesis='H4_review_objective', use='reliability', items=[],
                             question='Which review objective or scenario makes review worthwhile under the registered '
                                      'safeguards?', extensions='registered reviewer scenarios (Commit 4)'),
    R8_rule_identity=dict(hypothesis=None, use='predictive', items=['rule_or_band_identity'],
                          question='Do exact rule or band identities carry information beyond rule precision?',
                          extensions='a fold-comparable identity and a new-row contract extension'))


def research_directions(spec, registration, inventory, gates, arm):
    """S15: each direction with its gate, disposition, decision-time evidence and eligibility from the inventory, the
    cheapest competing explanation, its question and the extensions it needs. None registers a candidate space."""
    defs = spec['conventions']['S15_research_directions']['directions']
    gate_of = dict(R1_simple_reference='H1', R2_alternative_fusion='G1_or_E124', R3_dynamic_voter_selection='G1',
                   R4_raw_stage3_evidence='E5_Cy', R5_residual_correction='predictive',
                   R6_independent_reliability='H3', R7_review_objective='G4')
    eligibility = {it['id']: it['eligibility'] for it in inventory['arms'][arm]['items']}
    hypotheses = registration['diagnostics']['D7_decision_table']['hypotheses']
    out, by_commit = {}, {}
    for name, d in defs.items():
        info = DIRECTIONS[name]
        entry = dict(commit=d['commit'], gate=d['gate'], question=info['question'], extensions=info['extensions'],
                     evidence={i: eligibility.get(i, {}).get(info['use']) for i in info['items']},
                     competing=None if info['hypothesis'] is None else
                     hypotheses[info['hypothesis']].split('Cheapest competing explanation: ')[-1])
        if name == 'R8_rule_identity':
            entry['disposition'] = 'deferred'
        else:
            g = gates[gate_of[name]]
            if name == 'R1_simple_reference':
                entry['disposition'] = ('unresolved' if g is None else 'reported comparator' if g else
                                        'advance (mandatory fit-free Commit 3 control)')
            elif name == 'R7_review_objective':
                entry['disposition'] = ('unresolved' if g is None else 'advance: the review objective is the Commit 4 '
                                        'question; cost-optimal review under the primary safeguards stops' if g else
                                        'not stopped by the objective')
            else:
                entry['disposition'] = 'unresolved' if g is None else ('advance' if g else 'stop')
        if arm == 'glass' and d['commit'] in ('3', '4'):
            entry['interpretability'] = 'GLASS: additive and traceable mechanisms only'
        out[name] = entry
        by_commit.setdefault(d['commit'], []).append(name)
    return dict(directions=out, by_commit=by_commit)


def _screen(entry):
    """A screen's status; insufficient evidence when it was not produced (stopped, restricted or no bootstrap)."""
    return entry.get('screen', 'insufficient evidence') if entry else 'insufficient evidence'


def _flag(screen):
    return None if screen == 'insufficient evidence' else screen == 'positive'


def gate_evidence(d6, e5):
    """S19: the registered G2 and H3 evidence. G2 reads the E1-E4 reference band screens and the E5 concordance
    screens (C_y or C_e); H3 reads an E1-E4 item or C_e (reliability); predictive directions read an E1-E4 item or
    C_y. The E5 median-split band screen of D6 is descriptive and enters no gate or direction."""
    ref = (d6 or {}).get('reference')
    items = {k: ref['items'][k]['screen'] if ref else 'insufficient evidence' for k in REGISTERED_ITEMS}
    concordance = {k: _screen((e5 or {}).get(k)) for k in ('C_y', 'C_e')}
    flags = [_flag(v) for v in items.values()]
    body = dict(registered_items=items, concordance=concordance,
                descriptive=dict(E5_median_split_band=(ref['items']['E5_calibration_residual']['screen'] if ref else
                                                       'insufficient evidence'),
                                 label='descriptive screening evidence; not a registered G2 or H3 criterion (S19)'))
    return body, dict(G2=_any(flags + [_flag(concordance['C_y']), _flag(concordance['C_e'])]),
                      reliability=_any(flags + [_flag(concordance['C_e'])]),
                      predictive=_any(flags + [_flag(concordance['C_y'])]), C_y=_flag(concordance['C_y']),
                      E124=_any([_flag(items[k]) for k in ('E1_disagreement', 'E2_opposition',
                                                           'E4_probability_gap')]))


def stage4_value(d1, contrasts):
    """G0 and H1 (S5); insufficient evidence when D1 or its bootstrap intervals are missing."""
    ap = {c['member']: c for k, c in (contrasts or {}).items() if k.startswith('ap.')}
    if d1 is None or not ap or any('classification' not in c for c in ap.values()):
        return dict(status='insufficient evidence', reason='D1 contrasts or their bootstrap intervals were not '
                                                           'produced (S17)'), None, None
    strongest_ap = max(ap, key=lambda k: d1[PRIMARY[k]]['ranking']['whole']['ap'])
    matched = [k for k in MATCHED if contrasts[f'loss.{k}']['available'] and abs(contrasts[f'loss.{k}']['gap']) <= .01]
    strongest_loss = min(matched, key=lambda k: d1[k]['whole']['loss']['0.25'], default=None)
    c_ap = ap[strongest_ap]['classification']
    c_loss = contrasts[f'loss.{strongest_loss}']['classification'] if strongest_loss else 'unavailable'
    settled = {'comparable', 'noninferior', 'worse'}
    if 'improved' in (c_ap, c_loss) and 'worse' not in (c_ap, c_loss):
        h1 = True
    elif 'improved' not in (c_ap, c_loss) and {c_ap, c_loss} <= settled:
        h1 = False
    else:
        h1 = None
    g0 = dict(strongest_ap_member=strongest_ap, ap_classification=c_ap, ap_benefit=ap[strongest_ap]['benefit'],
              ap_ci95=ap[strongest_ap]['ci95'], strongest_loss_member=strongest_loss, loss_classification=c_loss,
              loss_benefit=contrasts[f'loss.{strongest_loss}']['benefit'] if strongest_loss else None,
              loss_ci95=contrasts[f'loss.{strongest_loss}']['ci95'] if strongest_loss else None,
              recall_matched_members=matched, status=_status(h1), rule='S5')
    return g0, h1, strongest_ap


def decision_table(arm, spec, registration, inventory, d1, contrasts, sel, d5, d6, e5):
    """D7 per arm: gaps, hypotheses, stops, the Abstention Dilemma attribution (S14) and directions (S15). Any input
    stopped or restricted makes exactly the dispositions that depend on it insufficient evidence (S16, S17)."""
    g0, h1, strongest_ap = stage4_value(d1, contrasts)
    g1 = sel['U_b']['delta_sel'] >= MARGIN if sel and sel['U_b']['available'] else None
    evidence, ev = gate_evidence(d6, e5)
    g2 = ev['G2']
    ref5 = (d5 or {}).get('reference')
    if ref5 is None:
        g3 = g4 = review_cost = None
        h = ex = frontier = None
    else:
        h, ex, frontier = ref5['headroom']['0.25'], ref5['executable'], ref5['frontier']
        H_unres, H_safe = h['H_unres']['headroom'], h['H_safe_primary']['headroom']
        if not ex['available']:
            g3 = None
        else:
            best = ex['best_compliant']
            g3 = H_safe >= MARGIN and (best is None or best['H_exec'] <= 0 or
                                       (best['capture'] is not None and best['capture'] < .5))
        g4 = H_unres >= MARGIN and H_safe < MARGIN
        review_cost = ref5['headroom']['0.1']['H_safe_primary']['headroom'] >= MARGIN and H_safe < MARGIN
    h3 = False if g3 is False else (None if g3 is None else ev['reliability'])
    gates = dict(H1=h1, G1=g1, G2=g2, G3=g3, G4=g4, H3=h3, E5_Cy=ev['C_y'], predictive=ev['predictive'],
                 G1_or_E124=_any([g1, ev['E124']]))
    conflict = None if frontier is None or not frontier.get('available', True) else frontier['conflict']
    gaps = dict(G0_stage4_value=g0, G1_selection_headroom=_status(g1), G2_discarded_evidence=_status(g2),
                G3_error_ordering=_status(g3), G4_objective_limit=_status(g4), G4_cost_recall_conflict=conflict)
    texts = registration['diagnostics']['D7_decision_table']['hypotheses']
    hypotheses = {k: dict(status=_status(v), registered=texts[k]) for k, v in
                  (('H1_stage4_value', h1), ('H2_fusion', _any([g1, g2])), ('H3_reliability', h3),
                   ('H4_review_objective', g4))}
    stops = dict(hard_selection_among_upstream_decisions=g1 is False, added_evidence_blocks=g2 is False,
                 reliability_estimation=g3 is False, review_under_primary_safeguards=g4 is True,
                 rule='stopped only when the gap is not supported (G4: when supported); insufficient evidence stops '
                      'nothing')
    if ref5 is None:
        dilemma = dict(primary='insufficient evidence', factors=[], reason='D5 for the reference was not produced')
    else:
        flags = [k for k, v in (('ordering', g3), ('constraints', g4), ('review cost', review_cost)) if v]
        primary = ('insufficient evidence' if g3 is None else flags[0] if len(flags) == 1 else
                   'combination' if flags else 'none flagged')
        dilemma = dict(primary=primary, factors=flags, H_unres=H_unres, H_safe_primary=H_safe,
                       H_safe_scenario=h['H_safe_scenario']['headroom'],
                       objective_imposed_primary=h['objective_imposed_primary'],
                       objective_imposed_scenario=h['objective_imposed_scenario'],
                       best_compliant=ex.get('best_compliant'), fixed_calls=ref5['fixed_calls']['status'],
                       by_review_cost={c: dict(H_unres=ref5['headroom'][c]['H_unres']['headroom'],
                                               H_safe_primary=ref5['headroom'][c]['H_safe_primary']['headroom'],
                                               H_safe_scenario=ref5['headroom'][c]['H_safe_scenario']['headroom'])
                                       for c in ('0.1', '0.25', '0.5')},
                       error_counts=ref5['headroom']['error_counts'], cost_recall_conflict=conflict)
    dilemma['discrimination'] = None if strongest_ap is None else dict(
        reference_ap=d1[ref5['stream'] if ref5 else f'{arm}.{land.REFERENCE[arm]}']['ranking']['whole']['ap'],
        strongest_ap_member=strongest_ap, strongest_member_ap=d1[PRIMARY[strongest_ap]]['ranking']['whole']['ap'])
    dilemma['rule'] = 'S14; the 5% scenario is reported and never changes the attribution'
    return dict(gaps=gaps, hypotheses=hypotheses, stops=stops, abstention_dilemma=dilemma,
                research=research_directions(spec, registration, inventory, gates, arm),
                evidence=dict(evidence, delta_sel=sel['U_b'].get('delta_sel') if sel else None),
                rule='Every Commit 3 or Commit 4 fit must name the gap it addresses. Screening, not confirmation; '
                     'adopts and rejects nothing; not a primary family.')


# --------------------------------------------------------------------------- run
def compute(view, stopped=(), clock=None, cap=CAP_SECONDS):
    """Every diagnostic for both arms from one authenticated view: record sections, archive arrays, accounting.

    ``stopped`` (replay) names diagnostics the original run stopped: they are skipped, and with ``cap=None`` nothing
    else can stop, so replay reproduces the original stop dispositions exactly (S17)."""
    deadline = Deadline(perf_counter() if clock is None else clock, cap)
    seconds, stops = {}, list(stopped)
    scape = view.landscape if landscape_available(view) else None
    provenance = landscape_provenance(view) if scape is not None else None
    y = view.tables['glass'].y.to_numpy().astype(int)
    fold = np.asarray(view.outer_fold).astype(int)
    for arm in V.ARMS:
        require(np.array_equal(view.tables[arm].y.to_numpy().astype(int), y), 'Arms share rows and labels')
    boot = Replicates(y, fold)
    arms, arrays = {}, {}

    def timed(name, fn):
        """Run one diagnostic unless stopped; one interrupted at the cap is recorded stopped, output discarded."""
        if name in stops:
            return None
        if deadline.expired():
            stops.append(name)
            return None
        t = perf_counter()
        try:
            value = fn()
        except Stopped:
            stops.append(name)
            return None
        seconds[name] = perf_counter() - t
        return value

    for arm in V.ARMS:
        data = arm_data(view, arm)
        ms = members(data, view)
        a = dict(targets=data['targets'], R_ref=data['R_ref'], reference=data['reference'],
                 slots=dict(unavailable=sorted(k for k, m in ms.items() if not m['available']),
                            infeasible_partitions={k: [r['partition'] for r in m['matching'] if r['status'] !=
                                                       'attained'] for k, m in ms.items()
                                                   if isinstance(m.get('matching'), list) and not m['available']}))
        a['d1'], a['contrasts'] = timed(f'{arm}.D1', lambda: stagewise(data, ms, boot)) or (None, None)
        a['d2'] = timed(f'{arm}.D2', lambda: error_tables(data, ms, boot))
        d3 = timed(f'{arm}.D3', lambda: voter_recovery(data, ms))
        a['d3'], cats = d3 if d3 else (None, None)
        a['d4'] = timed(f'{arm}.D4', lambda: hard_selector(data, ms, boot))
        d5 = {}
        reference = None
        for name in sorted(land.CANDIDATES[arm], key=lambda x: f'{arm}.{x}' != data['reference']):
            stream = f'{arm}.{name}'
            binding = fixed_call_binding(view, data, stream, ms[stream]['d'], scape, provenance)
            got = timed(f'{arm}.D5.{name}', lambda: deferral(y, ms[stream]['d'], stream, scape, reference, binding,
                                                             deadline))
            if got:
                body, paths = got
                if stream == data['reference']:
                    reference = body
                d5['reference' if stream == data['reference'] else stream] = body
                arrays.update({f'{arm}.oracle.{name}.{k}': v.astype(np.int32) for k, v in paths.items()})
        a['d5'] = d5
        group = e5_groups(data, view.boundary['calibration']['arms'][arm])
        a['e5'] = timed(f'{arm}.E5', lambda: e5_procedure(data, group, boot))
        a['d6'] = {}
        for label, stream in (('reference', data['reference']), ('linear', f'{arm}.linear')):
            got = timed(f'{arm}.D6.{label}', lambda: band_screen(data, stream, ms[stream]['d'], ms[stream]['score'],
                                                                 group))
            if got:
                a['d6'][label], arrays[f'{arm}.band.{label}'] = got[0], got[1].astype(np.int8)
                for item, (first, eligible) in evidence_strata(data, ms[stream]['d'], group).items():
                    arrays[f'{arm}.strata.{label}.{item}'] = np.where(eligible, first, -1).astype(np.int8)
        for name, m in ms.items():
            if m['available']:
                arrays[f'{arm}.decision.{name}'] = m['d']
        arrays[f'{arm}.votes'] = np.column_stack([data['lr'], data['ebm'],
                                                  np.nan_to_num(data['router'], nan=-1)]).astype(np.int8)
        arrays[f'{arm}.e5_group'] = group.astype(np.int32)
        if cats:
            arrays[f'{arm}.voter_category'] = np.array([CATEGORIES.index(c) for c in cats['category']], np.int8)
            arrays[f'{arm}.voter_outcome'] = np.array([OUTCOMES.index(o) for o in cats['outcome']], np.int8)
        arms[arm] = a
    reps = timed('bootstrap', lambda: boot.run(deadline))
    for arm, a in arms.items():
        if reps is None:
            continue
        if a['contrasts'] is not None:
            a['contrasts'] = finish_contrasts(a['contrasts'], reps)
        if a['d2'] is not None:
            a['d2'] = finish_error_tables(arm, a['d2'], reps)
        if a['d4'] is not None:
            a['d4'] = finish_hard_selector(arm, a['d4'], reps)
        if a['e5'] is not None:
            a['e5'] = finish_e5(arm, a['e5'], reps)
    if reps is not None:
        arrays.update({f'replicates.{k}': v for k, v in reps.items()})
    return arms, arrays, dict(seconds=seconds, stops=stops, landscape=scape is not None)


def bodies(view, spec, arms, manifest, accounting):
    """The four record bodies, each with the registered binding."""
    b = view.boundary
    binding = dict(registration=dict(id=view.registration['id'], version=view.registration['version'],
                                     canonical_sha256=V.REGISTRATION_SHA256),
                   supplement=dict(id=spec['id'], version=spec['version'], canonical_sha256=SUPPLEMENT_SHA256),
                   step2a=dict(run=view.run_id, **{k: view.records[k]['content_sha256'] for k in V.CONTENT}),
                   comparison=dict(canonical_sha256=V.B.COMPARISON_SHA256),
                   availability=dict(recorded=view.recorded_restrictions, current=view.current,
                                     effective=view.restrictions, landscape_used=accounting['landscape']),
                   sources=dict(seal=b['bound']['seal']['content_sha256'],
                                landscape=b['bound']['landscape']['content_sha256'],
                                bound_arrays=dict(seal=len(b['bound']['seal']['arrays']),
                                                  landscape=len(b['bound']['landscape']['arrays'])),
                                producers={r: e['sha256'] for r, e in b['producers']['roles'].items()},
                                tables=b['producers']['tables_sha256']),
                   stops=accounting['stops'], claim=CLAIM, fits=FITS)
    complete = 'bootstrap' not in accounting['stops']
    stage = dict(binding=binding, archive=dict(file=ARCHIVE, arrays=manifest),
                 bootstrap=dict(seed=SEED, replicates=REPLICATES, chunk=CHUNK, strata='outer fold x true class',
                                complete=complete),
                 arms={arm: dict(reference=a['reference'], R_ref=a['R_ref'], targets=a['targets'], slots=a['slots'],
                                 d1=a['d1'], contrasts=a['contrasts'], d2=a['d2']) for arm, a in arms.items()})
    voter = dict(binding=binding, arms={arm: a['d3'] for arm, a in arms.items()})
    head = dict(binding=binding, arms={arm: dict(d4=a['d4'], d5=a['d5'], d6=a['d6'], e5=a['e5'])
                                       for arm, a in arms.items()})
    inventory = view.records[V.INVENTORY]
    table = {arm: decision_table(arm, spec, view.registration, inventory, a['d1'], a['contrasts'], a['d4'], a['d5'],
                                 a['d6'], a['e5']) for arm, a in arms.items()}
    return dict(zip(RECORDS, (stage, voter, head, dict(binding=binding, arms=table))))


def run(verify=None, root=None, view=None, step2a=STEP2A):
    """Write (or with ``verify`` recompute and compare) the four Step 2B records and the archive."""
    root, start = Path(root or ROOT), perf_counter()
    spec = supplement()
    view = view or boundary(step2a)
    stopped = tuple(records.read_run_record(verify, RUNTIME, root=root)['stops']) if verify else ()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        arms, arrays, accounting = compute(view, stopped, start, cap=None if verify else CAP_SECONDS)
    manifest = land._manifest(arrays)
    content = bodies(view, spec, arms, manifest, accounting)
    if verify:
        run_id = verify
    else:
        current = records.start_run(commit=2, seeds=dict(bootstrap=SEED), notebook=n.NOTEBOOK, root=root,
                                    code_files=CODE)
        run_id = current.run_id
    digests = {}
    for name in RECORDS:
        if not verify:
            records.write_run_record(current, name, content[name])
            if name == RECORDS[0]:
                land._archive(root / run_id, ARCHIVE, arrays, manifest, write=True)
        saved = records.read_run_record(run_id, name, root=root)
        require(saved['content_sha256'] == records.content_digest(content[name]), name + ' replay mismatch')
        digests[name] = saved['content_sha256']
    if verify:
        land._archive(root / run_id, ARCHIVE, arrays, manifest, write=False)
    else:
        messages = sorted({f'{w.category.__name__}: {w.message}' for w in caught})
        records.write_run_record(current, RUNTIME, dict(
            seconds=dict(accounting['seconds'], total=perf_counter() - start), stops=accounting['stops'],
            warnings=dict(count=len(caught), distinct=messages[:50]), content=digests, fits=FITS,
            unavailable_slots={arm: a['slots']['unavailable'] for arm, a in arms.items()},
            archive=dict(arrays=len(arrays), bytes=(root / run_id / ARCHIVE).stat().st_size)))
    print(run_id, *(f'{k}={digests[k]}' for k in RECORDS), f'{perf_counter() - start:.1f}s')
    return run_id


def check_binding(binding, step2a=STEP2A):
    """A Step 2B run is accepted for review or resume only when it is bound to the accepted boundary and pins."""
    require(binding['registration']['canonical_sha256'] == V.REGISTRATION_SHA256, 'Run bound to another registration')
    require(binding['supplement']['canonical_sha256'] == SUPPLEMENT_SHA256, 'Run bound to another supplement')
    require(binding['step2a'] == dict(run=step2a['run'], **{k: step2a[k] for k in V.CONTENT}),
            'Run bound to another Step 2A boundary')
    require(binding['fits'] == FITS, 'Run records fits')


def run_records(run_id, root=None, step2a=STEP2A):
    """A completed run's records: each sidecar and content digest (read_run_record), one binding shared by all four,
    the runtime's copy of their digests, and the binding against the accepted boundary and pins."""
    root = Path(root or ROOT)
    recs = {name: records.read_run_record(run_id, name, root=root) for name in RECORDS + (RUNTIME,)}
    for name in RECORDS:
        require(recs[name]['binding'] == recs[RECORDS[0]]['binding'], 'Records of one run disagree on binding')
        require(recs[RUNTIME]['content'][name] == recs[name]['content_sha256'], 'Runtime digests ' + name)
    check_binding(recs[RECORDS[0]]['binding'], step2a)
    return recs


def authenticate(run_id, root=None, step2a=STEP2A, parent_root=None, current=True):
    """Lightweight authentication of a completed run without replay (S21).

    Historical integrity: records and binding (``run_records``), every derived array against the manifest in
    ``stage_value`` (the existing archive check), the Step 2A parent records against the bound digests, and the
    registration and supplement pins as they stand now. Availability at run time is reported as recorded. Current
    dependency availability and integrity are re-checked separately (``current_status`` of the Step 2A manifest) and
    reported, never written into the run. Full scientific replay stays ``--verify``."""
    root, parent_root = Path(root or ROOT), Path(parent_root or ROOT)
    recs = run_records(run_id, root, step2a)
    V.registration()
    spec = supplement()
    manifest = recs['stage_value']['archive']['arrays']
    land._archive(root / run_id, ARCHIVE, None, manifest, write=False)
    parent = {k: records.read_run_record(step2a['run'], k, root=parent_root)['content_sha256'] for k in V.CONTENT}
    require(parent == {k: step2a[k] for k in V.CONTENT}, 'Step 2A parent records differ from the bound digests')
    binding = recs['stage_value']['binding']
    historical = dict(records={k: recs[k]['content_sha256'] for k in (*RECORDS, RUNTIME)},
                      archive=dict(file=ARCHIVE, arrays=len(manifest), bytes=(root / run_id / ARCHIVE).stat().st_size,
                                   verified='every array digest equals the stage_value manifest'),
                      parent=dict(run=step2a['run'], **parent), registration=V.REGISTRATION_SHA256,
                      supplement=dict(version=spec['version'], canonical_sha256=SUPPLEMENT_SHA256),
                      availability_at_run=binding['availability'], stops=recs[RUNTIME]['stops'])
    now = None
    if current:
        manifest = records.read_run_record(step2a['run'], V.BOUNDARY, root=parent_root)['dependencies']
        try:
            status = V.current_status(manifest)
            now = dict(boundary_holds=True, restrictions=status['restrictions'],
                       newly_unavailable=status['newly_unavailable'], status=status['status'])
        except ValueError as error:
            now = dict(boundary_holds=False, reason=str(error))
    return dict(run_id=run_id, authenticated=True, historical=historical, current=now,
                replay='not performed here: --verify RUN_ID recomputes every diagnostic and array')


def summary(run_id, root=None, step2a=STEP2A):
    """Decision-table summary for the wrapper (records only; sidecars, digests and binding checked)."""
    recs = run_records(run_id, root, step2a)
    rt = recs[RUNTIME]
    arms = {}
    for arm, t in recs['decision_table']['arms'].items():
        g = t['gaps']
        arms[arm] = dict(G0=dict(status=g['G0_stage4_value']['status'],
                                 ap=g['G0_stage4_value'].get('ap_classification'),
                                 loss=g['G0_stage4_value'].get('loss_classification')),
                         **{k.split('_')[0]: v for k, v in g.items() if k not in ('G0_stage4_value',
                                                                                 'G4_cost_recall_conflict')},
                         G4_cost_recall_conflict=g['G4_cost_recall_conflict'],
                         hypotheses={k: v['status'] for k, v in t['hypotheses'].items()},
                         stops={k: v for k, v in t['stops'].items() if k != 'rule'},
                         dilemma=t['abstention_dilemma']['primary'],
                         H_unres=t['abstention_dilemma'].get('H_unres'),
                         H_safe=t['abstention_dilemma'].get('H_safe_primary'),
                         fixed_calls=t['abstention_dilemma'].get('fixed_calls'), evidence=t['evidence'],
                         directions={k: v['disposition'] for k, v in t['research']['directions'].items()})
    return dict(run_id=run_id, content={k: recs[k]['content_sha256'] for k in RECORDS}, seconds=rt['seconds'],
                stops=rt['stops'], warnings=rt['warnings'], fits=rt['fits'], archive=rt['archive'],
                availability=recs['decision_table']['binding']['availability']['effective'],
                supplement=recs['decision_table']['binding']['supplement']['canonical_sha256'], arms=arms)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', action='store_true', help='Compute Step 2B and write its run')
    cli.add_argument('--verify', metavar='RUN_ID', help='Recompute and reproduce every content and array digest')
    cli.add_argument('--summary', metavar='RUN_ID', help='Print the decision-table summary as JSON')
    cli.add_argument('--boundary', action='store_true', help='Authenticate the accepted Step 2A boundary; print JSON')
    cli.add_argument('--authenticate', metavar='RUN_ID', help='Authenticate a completed run without replay; print JSON')
    args = cli.parse_args()
    if args.summary:
        print(json.dumps(summary(args.summary), sort_keys=True))
    elif args.authenticate:
        print(json.dumps(authenticate(args.authenticate), sort_keys=True))
    elif args.boundary:
        supplement()
        print(json.dumps(dict(V.summary(boundary()), accepted=STEP2A, supplement=SUPPLEMENT_SHA256), sort_keys=True))
    elif args.run or args.verify:
        run(args.verify)
    else:
        cli.print_help()
