"""PR 45 Commit 5 Step 5B: registered arbiter selection, full-refit transfer and the original 2 x 2 crossover.

Run 1 (``--select``) is fit-free: it applies ``stage4_selection_v1.json`` to the accepted Step 5A records and
assembles the crossover from the sealed Commit 3 streams. Run 2 (``--transfer SELECTION_RUN``) spends the one
registered transfer pool per upstream on the selected procedure: every fit and lock on the PR43 fitting pool is
written and authenticated before any held-out score or label is read.
"""
import argparse
import json
from math import ceil
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from threadpoolctl import threadpool_limits

from feature_research import arbiter_landscape as land, arbiter_operating as op, arbiter_refinement as R
from feature_research import arbiter_transfer as T
from stage1_calibration.evidence import stratified_row_weights

n, reg, records, require, predictive, pred = op.n, op.reg, op.records, op.require, op.predictive, T.pred
RULES = reg.ROOT / 'stage4_selection_v1.json'
RULES_SHA256 = 'b78a283d93f2ca4eeb92bd7587a83b1c2c2dc2924d9770266805ec57f8b67e3f'
STEP5A_REGISTRATION, STEP5A = 'c5_20261202_153448', 'c5_20261202_153537'
SELECTION, CROSSOVER = 'selection', 'crossover'
LOCKS, EVALUATION, HANDOFF = 'transfer_locks', 'transfer_evaluation', 'step5b_handoff'
PROFILE, BUDGET, PRESETS = 'recall_oriented', .02, ('balanced', 'precision_oriented')
POLICIES = ('native', PROFILE, *PRESETS)
PAIRS = (('glass', 'linear', 'formula'), ('glass', 'normalized', 'formula'), ('blackbox', 'linear', 'meta'))
RETAINED = ('positive_retention', 'negative_retention', 'effective_recall')
NESTED = ('c2_20261125_142638', 'nested_references')
CODE = (*R.CODE, 'feature_research/arbiter_transfer.py', 'feature_research/arbiter_selection.py',
        'research_logs/pr45/stage4_selection_v1.json')


# --------------------------------------------------------------------------- registered parents
def rules():
    value = json.loads(RULES.read_text(encoding='utf-8'))
    require(R.canonical(RULES) == RULES_SHA256, 'Changed Step 5B selection rules: register a new version')
    require(value['parents']['supplement']['canonical_sha256'] == R.SUPPLEMENT_SHA256, 'Selection supplement')
    R.supplement()
    reg.protocol()
    return value


def step5a(value):
    """The accepted Step 5A records with their archives, pinned by the selection rules."""
    pins = value['parents']['step5a']
    saved = records.read_run_record(STEP5A_REGISTRATION, R.REGISTRATION, root=reg.ROOT)
    (locks, lock_arrays), (evaluation, arrays) = R.read(STEP5A)
    for name, record in (('registration', saved), ('refinement_locks', locks), ('refinement_evaluation', evaluation)):
        require([record['run']['run_id'], record['content_sha256']] == pins[name], 'Step 5A parent ' + name)
    require(evaluation['refinement_locks'] == locks['content_sha256'], 'Step 5A lock chain')
    return locks, lock_arrays, evaluation, arrays


def inputs():
    """Authenticated parents shared by both runs: the c3 seal and full-coverage record, and the outer archive."""
    full = op.parents()
    _, a = predictive.load(op.RUN)
    return full, a, np.asarray(a['y']).astype(int), np.asarray(a['outer_fold'])


def by_fold(a, fold, key):
    """One sealed outer column assembled over the five outer folds."""
    first = np.asarray(a[key.format(k=0)])
    out = np.empty(len(fold), first.dtype)
    for k in range(5):
        out[fold == k] = a[key.format(k=k)]
    return out


def native_decision(a, fold, arm):
    return by_fold(a, fold, f'{arm}.{{k}}.{land.REFERENCE[arm]}.outer.decision').astype('i1')


# --------------------------------------------------------------------------- selection
def label(arm, cand, ref, profile=PROFILE, budget=BUDGET):
    return f'{arm}.{cand} / {arm}.{ref} | {profile} | budget {budget:g}'


def policy(evaluation, key, profile=PROFILE, budget=BUDGET):
    return evaluation['streams'][key]['policies'][profile][f'{budget:g}']


def compact(row):
    if row is None or 'benefit' not in row:
        return row
    return {k: row[k] for k in ('benefit', 'interval', 'level', 'sd', 'effective_recall_gap', 'coverage_gap',
                                'verdict', 'role')}


def probability(a, y, fold, arm):
    """Probability claims of the Linear stream on outer rows, pooled and in every fold, against Stage 1."""
    p, stage1 = by_fold(a, fold, f'{arm}.{{k}}.linear.outer.ranking').astype(float), np.asarray(a[arm + '.stage1_proba'])
    rows = [dict(ece=float(n.calculate_ece(y[m], p[m])), brier=float(brier_score_loss(y[m], p[m])),
                 stage1_brier=float(brier_score_loss(y[m], stage1[m])))
            for m in (np.ones(len(y), bool), *(fold == k for k in range(5)))]
    return dict(pooled=rows[0], folds=rows[1:],
                passed=all(r['ece'] <= .05 and r['brier'] <= r['stage1_brier'] + .005 for r in rows))


def passed(guard):
    if isinstance(guard, bool):
        return guard
    if 'passed' in guard:
        return guard['passed']
    return guard['met'] if 'met' in guard else all(v['met'] for v in guard.values())


def own_recall(evaluation, key, ev):
    native = evaluation['streams'][key]['own_full_effective_recall']
    return dict(effective_recall=ev['pooled']['effective_recall'], native=native, floor=native - .02,
                met=bool(ev['own_recall']))


def candidate(evaluation, locks, a, y, fold, arm, cand, ref):
    """Registered disposition of one primary challenger (selection rules: selection.disposition)."""
    row = evaluation['comparisons'].get(label(arm, cand, ref))
    out = dict(primary=compact(row), balanced=compact(evaluation['comparisons'].get(label(arm, cand, ref, 'balanced'))))
    c, r = policy(evaluation, f'{arm}.{cand}'), policy(evaluation, f'{arm}.{ref}')
    if row is None or 'benefit' not in row or 'pooled' not in c or 'pooled' not in r:
        return dict(out, safeguards=None, failures=[], disposition='inconclusive',
                    reason='Unavailable or infeasible primary evidence')
    area = row['partial_aurc'] or dict(difference=None, folds=None)
    guards = dict(outer_support=bool(c['outer_support']),
                  comparative={m: dict(candidate=c['pooled'][m], reference=r['pooled'][m],
                                       met=c['pooled'][m] >= r['pooled'][m] - .02) for m in RETAINED},
                  own_recall=own_recall(evaluation, f'{arm}.{cand}', c),
                  partial_aurc=dict(difference=area['difference'], folds=area['folds'], margin=.005,
                                    met=area['difference'] is not None and area['difference'] <= .005))
    if cand == 'linear':
        require(all(locks['partitions'][f'{arm}.{k}']['selected'] == 'L0' for k in range(5)),
                'Selected Linear differs from the sealed L0 stream')
        guards['probability'] = probability(a, y, fold, arm)
    failures = [name for name, guard in guards.items() if not passed(guard)]
    verdict = row['verdict']
    if verdict == 'not recall-matched':
        disposition, reason = 'inconclusive', 'Primary contrast not recall-matched'
    elif failures:
        disposition, reason = 'rejected', 'Safeguard failure: ' + ', '.join(failures)
    elif verdict == 'worse':
        disposition, reason = 'rejected', 'Worse matched-recall loss'
    elif verdict == 'improved':
        disposition, reason = 'qualified pending transfer', 'Improved matched-recall loss with every safeguard'
    elif verdict == 'comparable':
        disposition, reason = 'comparable', 'Comparable matched-recall loss: the native reference wins comparability'
    else:
        disposition, reason = 'not promoted', f'Matched-recall loss {verdict}: no improvement'
    return dict(out, safeguards=guards, failures=failures, disposition=disposition, reason=reason)


def summary_block(evaluation, key, profile):
    ev = policy(evaluation, key, profile)
    if 'pooled' not in ev:
        return dict(unavailable=ev.get('unavailable'))
    outer = ev['outer']
    return dict(profile=profile, budget=BUDGET, cuts=ev['cuts'], pooled={m: ev['pooled'][m] for m in (
        'coverage', 'effective_recall', 'precision', 'accuracy', 'f1', 'f2', 'positive_retention',
        'negative_retention', 'loss')}, review_inclusive_recall=ev['review_inclusive_recall'],
        review_volume=ev['review_volume'], partial_aurc=ev.get('partial_aurc'),
        requested_effective_recall=outer['target']['pooled_requested'],
        fitting_local=ev['fitting_local'], outer_support=ev['outer_support'],
        own_recall=own_recall(evaluation, key, ev),
        outer_compliance=dict(target_folds_met=sum(outer['target']['met']),
                              budget_folds_met=sum(all(p) for p in zip(*(v['met'] for v in
                                                                            outer['review_budget'].values()))),
                              pooled=outer['pooled'], compliant=outer['compliant']))


def native(evaluation, a, y, fold, arm):
    """The native reference's registered primary policy, its presets and its full-coverage fallback."""
    key = f'{arm}.{land.REFERENCE[arm]}'
    primary = summary_block(evaluation, key, PROFILE)
    adoptable = 'pooled' in primary and primary['outer_support'] and primary['own_recall']['met']
    d = native_decision(a, fold, arm)
    keep = np.ones(len(y), bool)
    folds = [land.summarize(y[fold == k], d[fold == k], keep[fold == k]) for k in range(5)]
    fallback = dict(kind='native full coverage', score='formula vote margin' if arm == 'glass' else 'raw Meta score',
                    rule='positive when positive weighted votes outweigh negative ones (sealed vote decision)'
                    if arm == 'glass' else 'raw score >= the sealed full-coverage class cut',
                    cuts=None if arm == 'glass' else [sealed_cut(arm, k) for k in range(5)],
                    pooled=land.summarize(y, d, keep), outer_support=all(op.floors(f) for f in folds))
    require(abs(fallback['pooled']['effective_recall'] - evaluation['streams'][key]['own_full_effective_recall']) < 1e-12,
            'Native full-coverage decisions differ from Step 5A')
    adopted = dict(policy=PROFILE, **primary) if adoptable else dict(policy='native', **fallback)
    status = ('adopted' if adoptable else 'registered experimental configuration, not adopted: fails ' +
              ', '.join(k for k, v in (('outer support', primary.get('outer_support')),
                                        ('own native recall', primary.get('own_recall', {}).get('met'))) if not v))
    return dict(candidate=land.REFERENCE[arm], primary=dict(primary, status=status), full_coverage=fallback,
                adopted=adopted, presets={p: dict(summary_block(evaluation, key, p),
                                                  status='candidate preset, not adopted: fails own native recall '
                                                  'by design of its recall offset') for p in PRESETS})


SEALED = {}


def sealed_cut(arm, k):
    if 'seal' not in SEALED:
        SEALED['seal'] = records.read_run_record(op.RUN, 'predictive_seal', root=reg.ROOT)
        require(SEALED['seal']['content_sha256'] == op.SEAL, 'Predictive seal')
    return SEALED['seal']['folds'][f'{arm}.{k}']['locks'][land.REFERENCE[arm]]['cut']


def deferral_only(evaluation, arrays, a, y, fold):
    """Each banded policy against the same model and call cut with its band auto-rejected instead of reviewed."""
    out = {}
    for key, stream in evaluation['streams'].items():
        arm, name = key.split('.')
        for profile, group in stream.get('policies', {}).items():
            for b, ev in group.items():
                if float(b) == 0 or 'pooled' not in ev or all(c['full'] for c in ev['cuts']):
                    continue
                d, keep = arrays[f'{key}.{profile}.{b}.decision'], arrays[f'{key}.{profile}.{b}.retain']
                called = np.zeros(len(y), bool)
                for k, cut in enumerate(ev['cuts']):
                    at = fold == k
                    score, _ = R.outer_score(a, arm, name, k, dict(selected='L0'))
                    if cut['full']:
                        called[at] = keep[at] & (d[at] == 1)
                    elif cut['upper'] is not None:
                        called[at] = score['s'] >= cut['upper']
                require(np.array_equal(called, keep & (d == 1)), 'Deferral-only calls differ from the locked policy')
                every = np.ones(len(y), bool)
                rows = []
                for m in (every, *(fold == j for j in range(5))):
                    with_band, without = (land.summarize(y[m], dd[m], kk[m]) for dd, kk in ((d, keep), (called, every)))
                    band = ~keep[m]
                    rows.append(dict(policy=effect_metrics(with_band, y[m]),
                                     same_call_full_coverage=effect_metrics(without, y[m]),
                                     band_positives=int(np.sum(band & (y[m] == 1))),
                                     band_negatives=int(np.sum(band & (y[m] == 0)))))
                for row in rows:
                    row['effect'] = {m: None if None in (row['policy'][m], row['same_call_full_coverage'][m]) else
                                     row['policy'][m] - row['same_call_full_coverage'][m] for m in row['policy']}
                    require(row['effect']['effective_recall'] == 0, 'Deferral changed effective recall')
                out[f'{key}.{profile}.{b}'] = dict(pooled=rows[0], folds=rows[1:])
    return out


def effect_metrics(row, y):
    retained_negative_calls = row['tn'] + row['fn']
    return dict(coverage=row['coverage'], effective_recall=row['effective_recall'],
                review_inclusive_recall=1 - row['fn'] / int(y.sum()), accuracy=row['accuracy'],
                precision=row['precision'], negative_predictive_value=row['tn'] / retained_negative_calls
                if retained_negative_calls else None, negative_retention=row['negative_retention'],
                loss=row['loss'], **{f'loss_{c}': row['sensitivity'][c] for c in ('0.1', '0.5')})


def select(value, evaluation, locks, arrays, a, y, fold):
    candidates = {arm: {} for arm in n.UPSTREAMS}
    for arm, cand, ref in PAIRS:
        candidates[arm][cand] = candidate(evaluation, locks, a, y, fold, arm, cand, ref)
    selected, natives = {}, {}
    for arm in n.UPSTREAMS:
        qualified = [c for c, v in candidates[arm].items() if v['disposition'] == 'qualified pending transfer']
        natives[arm] = native(evaluation, a, y, fold, arm)
        require(len(qualified) <= 1, 'Several qualifying challengers: apply protocol endpoints.final_ties')
        require(not qualified, 'Transfer of a qualifying challenger is not implemented in this step')
        selected[arm] = dict(procedure=land.REFERENCE[arm], role='native reference retained',
                             reason='No qualifying challenger', adopted_policy=natives[arm]['adopted']['policy'],
                             transfer='pending: one registered pool on this procedure')
    comparators = {f'{arm}.linear': dict(adoption=candidates[arm]['linear']['disposition'],
                                         reason=candidates[arm]['linear']['reason'], variant='L0 in every partition',
                                         role='Research comparator for PR 48 across the comprehensive coverage grid')
                   for arm in n.UPSTREAMS}
    plan = {arm: dict(procedure=land.REFERENCE[arm], policies=list(POLICIES), budget=BUDGET,
                      fits=value['transfer']['fits']) for arm in n.UPSTREAMS}
    return dict(candidates=candidates, native=natives, selected=selected, research_comparators=comparators,
                deferral_only=deferral_only(evaluation, arrays, a, y, fold), transfer_plan=plan)


# --------------------------------------------------------------------------- crossover
CELLS = ('glass.formula', 'glass.meta', 'blackbox.formula', 'blackbox.meta')
CROSS = ((('glass.meta', 'glass.formula'), 'within upstream: GLASS, Meta minus formula'),
         (('blackbox.meta', 'blackbox.formula'), 'within upstream: black-box, Meta minus formula'),
         (('glass.formula', 'blackbox.formula'), 'within arbiter: formula, GLASS minus black-box'),
         (('glass.meta', 'blackbox.meta'), 'within arbiter: Meta, GLASS minus black-box'),
         (('glass.meta', 'glass.formula', 'blackbox.formula', 'blackbox.meta'), 'difference of differences'))
NORMALIZED = ((('glass.normalized', 'glass.formula'), 'secondary: normalized minus original formula'),
              (('glass.normalized', 'glass.meta'), 'secondary: normalized minus raw Meta'))
METRICS = ('accuracy', 'precision', 'recall', 'f1', 'f2')


def full_decisions(a, fold, key):
    arm, name = key.split('.')
    return by_fold(a, fold, f'{arm}.{{k}}.{name}.outer.decision').astype('i1')


def crossover(full, a, y, fold):
    """Full-coverage 2 x 2 crossover from the sealed Commit 3 decisions, with normalized GLASS reported apart."""
    spec = reg.protocol()['endpoints']['uncertainty']
    keys = sorted({k for group in (CROSS, NORMALIZED) for keys, _ in group for k in keys})
    decisions = {k: full_decisions(a, fold, k) for k in keys}
    for k, d in decisions.items():
        pooled = full['metrics'][k]['pooled']
        require([pooled[c] for c in ('tp', 'fp', 'fn', 'tn')] == [int(np.sum((d == u) & (y == v))) for u, v in
                                                                    ((1, 1), (1, 0), (0, 1), (0, 0))], 'Sealed cell ' + k)
    columns = np.column_stack([(decisions[k] == u) & (y == v) for k in keys for u, v in ((1, 1), (1, 0), (0, 1), (0, 0))])
    draws, batch = [], []
    for w in stratified_row_weights(y, fold, spec['replicates'], spec['seed']):
        batch.append(w.copy())
        if len(batch) == 500:
            draws.append(np.asarray(batch, float) @ columns)
            batch = []
    if batch:
        draws.append(np.asarray(batch, float) @ columns)
    counts = np.vstack(draws)
    pos, neg = int(y.sum()), int(len(y) - y.sum())

    def values(block, k, p, q):
        i = keys.index(k)
        return land.measures(block[..., 4*i:4*i + 4], p, q)

    def point(k, m):
        d = decisions[k]
        c = np.array([np.sum(m & (d == u) & (y == v)) for u, v in ((1, 1), (1, 0), (0, 1), (0, 0))], float)
        return land.measures(c, int(y[m].sum()), int(m.sum() - y[m].sum()))
    out = {}
    for group, role in ((CROSS, 'crossover'), (NORMALIZED, 'secondary')):
        for keys_, title in group:
            signs = [(-1)**i for i in range(len(keys_))]
            ap = full['paired_ap'][' / '.join(keys_)]
            row = dict(title=title, role=role, ap=dict(ap, source='Commit 3 full_coverage, authenticated'))
            for metric in ('loss_0.25', *METRICS):
                flip = -1 if metric.startswith('loss') else 1
                combine = lambda f: flip * sum(s * f(k)[metric] for s, k in zip(signs, keys_))  # noqa: E731
                sample = combine(lambda k: values(counts, k, pos, neg))
                folds = [float(combine(lambda k: point(k, fold == j))) for j in range(5)]
                row['loss' if metric == 'loss_0.25' else metric] = dict(
                    estimate=float(combine(lambda k: point(k, np.ones(len(y), bool)))),
                    interval=np.quantile(sample, [.025, .975]).tolist(), folds=folds, sd=float(np.std(folds, ddof=1)))
            out[' / '.join(keys_)] = row
    cells = {k: dict(pooled=full['metrics'][k]['pooled'], folds=full['metrics'][k]['folds']) for k in CELLS}
    return dict(full_coverage=full['content_sha256'], seal=full['seal'], cells=cells, contrasts=out,
                conventions=dict(ap='candidate minus reference (Commit 3 record, its own interval level)',
                                 loss='reference minus candidate at full coverage: positive favors the first-named cell',
                                 metrics='first-named minus second-named; difference of differences is '
                                         '(GLASS Meta - GLASS formula) - (black-box Meta - black-box formula)',
                                 draws=f"seed {spec['seed']}, {spec['replicates']} replicates, "
                                       "outer fold x true class, 95%"),
                roles={'controlled crossover': list(CELLS),
                       'secondary': 'glass.normalized against the original formula and raw Meta',
                       'selected architecture': 'native full-coverage decisions of the selected procedures (selection '
                                                'record); equal to the formula and Meta cells by construction, but '
                                                'reported in their own role',
                       'research comparator': 'Linear (L0) on both upstreams: rejected or not promoted, kept for PR 48',
                       'routing variants': 'Step 5A; none advanced',
                       'operating profiles': 'Step 5A two-cut profiles; supplementary, never substituted into the '
                                             'crossover'},
                frozen=dict(pr39='Frozen crossover cells and deployment settings as referenced by protocol '
                                 'reuse.sources.pr39; not recomputed', pr43_v1=reg.protocol()['historical_policy']))


def run_select(verify=None):
    value = rules()
    locks, _, evaluation, arrays = step5a(value)
    full, a, y, fold = inputs()
    start = perf_counter()
    if verify:
        run_id = verify
    else:
        current = records.start_run(commit=5, seeds=dict(bootstrap=reg.protocol()['endpoints']['uncertainty']['seed']),
                                    notebook=n.NOTEBOOK, root=reg.ROOT, code_files=CODE)
        run_id = current.run_id

    def checkpoint(name, body):
        if not verify:
            records.write_run_record(current, name, body)
        saved = records.read_run_record(run_id, name, root=reg.ROOT)
        require(saved['content_sha256'] == records.content_digest(body), name + ' replay mismatch')
        return saved['content_sha256']
    parents = dict(rules=dict(path='research_logs/pr45/stage4_selection_v1.json', id=value['id'],
                              version=value['version'], canonical_sha256=RULES_SHA256),
                   supplement=R.SUPPLEMENT_SHA256, protocol=reg.DIGEST, seal=op.SEAL,
                   step5a=value['parents']['step5a'])
    body = dict(parents=parents, decisions=value['decisions'], provenance=value['provenance'],
                **select(value, evaluation, locks, arrays, a, y, fold), fits=0,
                claim='Selection applies registered rules to nested, post hoc evidence on previously examined '
                      'training rows; transfer is pending. Protocol 1.0.1 and Step 5A outcomes are unchanged.')
    selection = checkpoint(SELECTION, body)
    checkpoint(CROSSOVER, dict(parents=parents, selection=selection, **crossover(full, a, y, fold), fits=0))
    print(run_id, selection, f'{perf_counter() - start:.1f}s')
    return run_id


# --------------------------------------------------------------------------- transfer pool
def required():
    """Every local, Git-ignored input of both Step 5B runs, listed before anything is opened or fitted.
    Nothing is regenerated or substituted."""
    history, _ = T.inventory()
    nested = records.read_run_record(*NESTED, root=n.LOGS)
    files = [reg.ROOT / op.RUN / 'nested_predictions.npz',                 # sealed Commit 3 streams
             reg.ROOT / op.RUN / 'predictive_attempts.jsonl',               # Commit 3 fit journal
             n.LOGS / NESTED[0] / nested['predictions']['file'],            # PR43 nested archive
             *(reg.ROOT / STEP5A / f'{name}.npz' for name in (R.LOCKS, R.NAME))]   # accepted Step 5A archives
    for arm in n.UPSTREAMS:                       # PR43 frozen upstream producers (PR43 Meta is not reused)
        folder = n.LOGS / 'holdout_cache' / arm
        files += [folder / f'{stage}_{e["producer"]}' / 'scores.npz'
                  for stage, entries in history[arm]['ledger'].items() if stage != 'meta' for e in entries]
    return history, [str(f.relative_to(n.LOGS.parent.parent)) for f in files if not f.is_file()]


def authenticate(history, train_y, held_index):
    """Open every prerequisite through its existing authenticated reader before either pool is spent: the Commit 3
    seal with its fit journal and the PR43 nested archive, the accepted Step 5A archives, and both arms' frozen
    upstream frames with their producer receipts. Held-out rows supply Stage 1-3 inputs only, never labels."""
    op.parents()
    predictive.load(op.RUN)
    R.read(STEP5A)
    return {arm: T.frozen_frames(arm, history[arm], train_y, held_index) for arm in n.UPSTREAMS}


class ScoringFailure(RuntimeError):
    """A nonfinite or failed arbiter prediction: recorded as inconclusive, never retried."""


def proposals():
    nested = records.read_run_record(*NESTED, root=n.LOGS)
    require(nested['content_sha256'] == reg.protocol()['parents']['pr43/' + '/'.join(NESTED)], 'PR43 nested references')
    params = nested['procedures']['blackbox']['meta_xgb']['candidates']
    require(len(params) == 12 and len({tuple(sorted(p.items())) for p in params}) == 12, 'Meta space')
    return params


class Trees:
    """Meta tree fits of one pool: models live in memory; every prediction is archived so replay never fits."""
    def __init__(self, archive=None):
        self.estimator, self.models, self.archive, self.arrays = n.MetaXGB([]), {}, archive, {}

    def fit(self, tag, params, rows):
        self.models[tag] = self.estimator.fit(params, rows)
        return dict(rows=len(rows), positives=int(rows.y.sum()))

    def predict(self, tag, rows, key):
        if self.archive is not None:
            value = np.asarray(self.archive[key])
        else:
            try:
                value = self.estimator.score(self.models[tag], rows).ranking.to_numpy()
            except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as exc:
                raise ScoringFailure(f'{key}: {exc}') from exc
        if len(value) != len(rows) or not np.isfinite(value).all():
            raise ScoringFailure('Nonfinite tree predictions ' + key)
        self.arrays[key] = value
        return value


def two_cut(y, frame, arm, parts, native):
    """Every registered B = 0.02 profile lock on one set of fitting-local predictions (supplement rules)."""
    score = land.decision_score('formula', frame) if arm == 'glass' else dict(s=np.asarray(frame['ranking'], float),
                                                                             strict=False)
    d = decide(arm, frame, native)
    P = int(y.sum())
    r_ref = float(np.sum((d == 1) & (y == 1)) / P)
    engine = land.TwoCut(y, score['s'], parts)
    locks = {p: R.profile_lock(y, parts, engine, score, max(0, ceil((r_ref - R.PROFILES[p]) * P - 1e-9)), BUDGET)
             for p in (PROFILE, *PRESETS)}
    return dict(native=native, reference_effective_recall=r_ref, **locks)


def decide(arm, frame, lock):
    if arm == 'glass':
        return np.asarray(frame['decision']).astype('i1')
    return (np.asarray(frame['ranking'], float) >= lock['cut']).astype('i1')


def act(arm, frame, lock, name):
    if name == 'native':
        d = decide(arm, frame, lock)
        return d, np.ones(len(d), bool)
    score = land.decision_score('formula', frame) if arm == 'glass' else dict(s=np.asarray(frame['ranking'], float),
                                                                             strict=False)
    d, keep, _ = R.locked_actions(score, lock)
    return d, keep


def native_lock(arm, y, frame):
    if arm == 'glass':
        return dict(kind='native', rule='sealed formula vote decision')
    return dict(kind='native', cut=pred.full_cut(y, np.asarray(frame['ranking'], float)))


def pool(arm, train, historical, budget, trees):
    """Rebuild the selected procedure on the fitting pool and lock every policy, globally and per replica."""
    y = train.y.to_numpy()
    ids = n.FoldPlan.build(y, 3, 42).fold_id
    parts = [np.ones(len(y), bool), *(ids == j for j in range(3))]
    folds = train.stage3_fold.to_numpy()
    arrays, spec = {}, {}
    if arm == 'glass':
        pieces = [pred.formula(budget.fit('formula', str(j), pred.comp.FORMULA.fit, n.FORMULA, train[ids != j]),
                               train[ids == j].drop(columns='y'), False) for j in range(3)]
        order = np.argsort(np.concatenate([np.flatnonzero(ids == j) for j in range(3)]))
        inner = {c: np.concatenate([p[c] for p in pieces])[order] for c in pieces[0]}
        parity(historical, inner, train.index, 'fitting_oof')
        replicas = [budget.fit('formula', f'replica.{j}', pred.comp.FORMULA.fit, n.FORMULA, train[folds != j])
                    for j in range(5)]
        validation = [pred.formula(m, train[folds == j].drop(columns='y'), False) for j, m in enumerate(replicas)]
        spec = dict(procedure='original formula', configuration=n.FORMULA, full_model='PR43 full-pool formula (reused)',
                    matched_outer_partitions=list(range(5)))
        models = dict(full=historical['formula'], replicas=replicas)
    else:
        params = proposals()
        raw = np.full((12, len(y)), np.nan)
        for i, p in enumerate(params):
            for j in range(3):
                budget.fit('trees', f'{i}.{j}', trees.fit, f'{i}.{j}', p, train[ids != j])
                raw[i, ids == j] = trees.predict(f'{i}.{j}', train[ids == j], f'inner.{i}.{j}')
        chosen, objective = n.MetaXGB(params).select([pd.DataFrame(dict(ranking=r), index=train.index) for r in raw],
                                                     y, ids)
        budget.fit('trees', 'outer', trees.fit, 'outer', params[chosen], train)
        validation = []
        for j in range(5):
            budget.fit('trees', f'replica.{j}', trees.fit, f'replica.{j}', params[chosen], train[folds != j])
            validation.append(dict(ranking=trees.predict(f'replica.{j}', train[folds == j], f'validation.{j}')))
        inner = dict(ranking=raw[chosen])
        nested = [sealed_cut_candidate(k) for k in range(5)]
        spec = dict(procedure='searched Meta-XGBoost', chosen=int(chosen), params=params[chosen], objective=objective,
                    nested_choices=nested, matched_outer_partitions=[k for k, c in enumerate(nested) if c == chosen])
        models = dict(full='outer', replicas=[f'replica.{j}' for j in range(5)])
    if arm == 'glass':                            # Meta predictions are archived by Trees under their own keys
        arrays.update({f'glass.inner.{key}': np.asarray(value) for key, value in inner.items()})
        arrays.update({f'glass.validation.{j}.{key}': np.asarray(value)
                       for j, frame in enumerate(validation) for key, value in frame.items()})
    locks = dict(pool=two_cut(y, inner, arm, parts, native_lock(arm, y, inner)), local=[])
    for j, frame in enumerate(validation):
        at = folds == j
        sub = n.FoldPlan.build(y[at], 3, 42).fold_id
        locks['local'].append(two_cut(y[at], frame, arm, [np.ones(at.sum(), bool), *(sub == s for s in range(3))],
                                      native_lock(arm, y[at], frame)))
    return spec, locks, models, arrays


def sealed_cut_candidate(k):
    if 'seal' not in SEALED:
        sealed_cut('blackbox', 0)
    return SEALED['seal']['folds'][f'blackbox.{k}']['locks']['meta']['candidate']


def parity(historical, frame, index, mode):
    values = pd.DataFrame({c: frame[c] for c in ('ranking', 'decision', 'confidence')}, index=index)
    require(n._digest(values) == historical['locked_prediction_digests']['glass_formula'][mode],
            'Changed historical formula stream ' + mode)


def formula_scores(model, rows, key):
    try:
        frame = pred.formula(model, rows, False)
    except (ArithmeticError, np.linalg.LinAlgError) as exc:
        raise ScoringFailure(f'{key}: {exc}') from exc
    if not all(np.isfinite(np.asarray(frame[c], float)).all() for c in ('ranking', 'terms')):
        raise ScoringFailure('Nonfinite formula predictions ' + key)
    return frame


def holdout_cells(arm, hosts, models, historical, trees):
    """Held-out arbiter scores. Historical-stream parity is authentication and is never caught."""
    cells = {}
    for mode, rows in hosts.items():
        if arm == 'glass':
            cells[mode + '.full'] = formula_scores(models['full'], rows, f'holdout.{mode}.full')
            parity(historical, cells[mode + '.full'], rows.index, mode)
            cells[mode + '.average'] = T.combine([formula_scores(m, rows, f'holdout.{mode}.replica.{j}')
                                                  for j, m in enumerate(models['replicas'])], True)
        else:
            cells[mode + '.full'] = dict(ranking=trees.predict('outer', rows, f'holdout.{mode}.outer'))
            cells[mode + '.average'] = T.combine([dict(ranking=trees.predict(t, rows, f'holdout.{mode}.{t}'))
                                                  for t in models['replicas']], False)
    return cells


def assess(arm, y, cells, locks, name, scope):
    """One policy's registered transfer factorial and clearance (protocol transfer.clearance)."""
    base = locks['pool'][name]
    local = [lock[name] for lock in locks['local']]
    if base is None:
        return dict(status='inconclusive', reason='Infeasible on the fitting pool', scope=scope)
    if any(v is None for v in local):
        return dict(status='inconclusive', reason='Unsupported replica lock', scope=scope)
    if not scope['matched_outer_partitions']:
        return dict(status='inconclusive', reason='Pool specification matches no nested selection', scope=scope)
    actions = {key: act(arm, frame, base, name) for key, frame in cells.items()}
    pairs = [('average.full', 'full.full'), ('average.average', 'full.average'), ('full.average', 'full.full'),
             ('average.average', 'average.full'), ('average.average', 'full.full')]
    learned = not (arm == 'glass' and name == 'native')
    for j, lock in enumerate(local if learned else []):
        actions[f'fold{j}.local'] = act(arm, cells['full.full'], lock, name)
        actions[f'fold{j}.joint_reference'] = act(arm, cells['average.average'], lock, name)
        pairs += [(f'fold{j}.local', 'full.full'), (f'fold{j}.joint_reference', 'full.full')]
    report = T.transfer_statistics(y, actions, pairs)
    native = float(act(arm, cells['full.full'], locks['pool']['native'], 'native')[0][y == 1].mean())
    recall = report['cells']['full.full']['effective_recall']
    report['holdout_own_recall'] = dict(effective_recall=recall, native=native, floor=native - .02,
                                        met=recall >= native - .02)
    if report['status'] == 'cleared':
        report['status'] = 'cleared for matched specification only'
    report['contrasts'] = {k: {f: np.asarray(v).tolist() if f in ('delta', 'lower', 'upper') else v
                               for f, v in c.items()} for k, c in report['contrasts'].items()}
    return dict(report, cut_transfer='replaced together' if learned and name != 'native' else
                'class cut' if learned else 'not applicable: the native vote learns no cut', scope=scope,
                tested_policy={k: v for k, v in base.items() if k in ('upper', 'lower', 'full', 'class_threshold',
                                                                      'cut', 'kind', 'rule')})


def selection_record(run_id):
    saved = records.read_run_record(run_id, SELECTION, root=reg.ROOT)
    require(saved['parents']['rules']['canonical_sha256'] == RULES_SHA256, 'Selection rules')
    return saved


def run_transfer(selection_run, verify=None):
    """Phases: authenticate every input; fit and lock both pools; authenticate the locks and their archive;
    score held-out rows; read held-out labels; assess. A numerical, fit or time failure inside a phase becomes a
    recorded, inconclusive status for that arm; authentication failures stop the run."""
    rules()
    selected = selection_record(selection_run)
    history, missing = required()
    if missing:
        raise FileNotFoundError('Required local artifacts are missing; nothing was written:\n  ' + '\n  '.join(missing))
    protocol = reg.protocol()
    cap = protocol['budget']['seconds']['transfer_per_upstream']
    _, train_y, held_index, outcomes = T.transfer_split()
    frames = authenticate(history, train_y, held_index)
    prior = prior_scoring = archive = None
    if verify:
        run_id = verify
        prior = records.read_run_record(verify, LOCKS, root=reg.ROOT)
        prior_scoring = records.read_run_record(verify, EVALUATION, root=reg.ROOT)['scoring']
        archive = {}
        for name in (LOCKS, EVALUATION):
            with np.load(reg.ROOT / verify / (name + '.npz'), allow_pickle=False) as z:
                archive.update({k: z[k] for k in z.files})
    else:
        current = records.start_run(commit=5, seeds=dict(transfer=4504, inner=42), notebook=n.NOTEBOOK,
                                    root=reg.ROOT, code_files=CODE)
        require(current.started_utc >= selected['run']['finished_utc'], 'Transfer must follow selection')
        run_id = current.run_id
    folder = reg.ROOT / run_id

    def checkpoint(name, body):
        if not verify:
            records.write_run_record(current, name, body)
        saved = records.read_run_record(run_id, name, root=reg.ROOT)
        require(saved['content_sha256'] == records.content_digest(body), name + ' replay mismatch')
        return saved['content_sha256']
    arms, models, lock_arrays = {}, {}, {}
    for arm in n.UPSTREAMS:
        require(selected['selected'][arm]['procedure'] == land.REFERENCE[arm], 'Transfer allocation differs from selection')
        if prior and 'failure' in prior['arms'][arm]['specification']:
            arms[arm], models[arm] = prior['arms'][arm], None          # a recorded pool failure is not re-executed
            continue
        budget = T.TransferBudget(protocol, prior['arms'][arm]['fits'] if prior else None)
        if prior:
            budget.replay_stop = prior['arms'][arm]['stopped_at']
        trees, failure = Trees(archive), None
        with threadpool_limits(limits=1):
            try:
                spec, locks, fitted, arrays = pool(arm, frames[arm][0], history[arm], budget, trees)
            except (T.TransferFitFailure, TimeoutError, ScoringFailure) as exc:
                failure = f'{type(exc).__name__}: {exc}'
        seconds = prior['arms'][arm]['seconds'] if prior else perf_counter() - budget.started
        if failure:                                                     # partial predictions are not archived
            spec, locks, models[arm] = dict(failure=failure, matched_outer_partitions=[]), None, None
        else:
            lock_arrays.update(arrays)
            lock_arrays.update(trees.arrays)
            models[arm] = (fitted, trees)
        arms[arm] = dict(procedure=land.REFERENCE[arm], specification=spec, locks=locks, fits=budget.entries,
                         counts=dict(budget.counts), stopped_at=budget.stopped_at, seconds=seconds,
                         source=history[arm]['content_sha256'], holdout_ids=history[arm]['split']['holdout_ids'])
    manifest = land._manifest(lock_arrays)
    body = dict(selection=dict(run=selection_run, content_sha256=selected['content_sha256']), rules=RULES_SHA256,
                protocol=reg.DIGEST, parent=op.SEAL, arms=arms, arrays=manifest,
                scope='Fitting pool only: written and authenticated before any held-out score or label.')
    lock_digest = checkpoint(LOCKS, body)
    land._archive(folder, LOCKS + '.npz', lock_arrays, manifest, not verify)
    # Held-out arbiter scoring starts only after both arms' locks and their archive are authenticated.
    cells, scoring, eval_arrays = {}, {}, {}
    for arm in n.UPSTREAMS:
        if models[arm] is None:
            scoring[arm] = dict(seconds=0., failure=None)
            continue
        if prior_scoring and prior_scoring[arm]['failure']:
            scoring[arm] = prior_scoring[arm]                        # a recorded scoring failure is not re-executed
            continue
        (fitted, trees), start, failure = models[arm], perf_counter(), None
        with threadpool_limits(limits=1):
            try:
                cells[arm] = holdout_cells(arm, frames[arm][1], fitted, history[arm], trees)
            except ScoringFailure as exc:
                failure = f'{type(exc).__name__}: {exc}'
        scoring[arm] = dict(seconds=prior_scoring[arm]['seconds'] if verify else perf_counter() - start,
                            failure=failure)
        if not failure:
            eval_arrays.update({k: v for k, v in trees.arrays.items() if k.startswith('holdout.')})
    y = np.asarray(outcomes()).astype(int) if cells else None      # held-out labels follow all scoring
    results = {}
    for arm in n.UPSTREAMS:
        total = arms[arm]['seconds'] + scoring[arm]['seconds']
        reason = (arms[arm]['specification'].get('failure') or scoring[arm]['failure'] or
                  ('Transfer time budget exhausted' if total >= cap else None))
        results[arm] = ({name: dict(status='inconclusive', reason=reason) for name in POLICIES} if reason else
                        {name: assess(arm, y, cells[arm], arms[arm]['locks'], name, arms[arm]['specification'])
                         for name in POLICIES})
        results[arm]['seconds'] = dict(pool=arms[arm]['seconds'], scoring=scoring[arm]['seconds'], total=total,
                                       cap=cap)
    eval_manifest = land._manifest(eval_arrays)
    land._archive(folder, EVALUATION + '.npz', eval_arrays, eval_manifest, not verify)
    evaluation = dict(transfer_locks=lock_digest, scoring=scoring, results=results, arrays=eval_manifest,
                      holdout_rows=len(held_index),
                      claim='PR43 simulated holdout, inspected historically: transfer sensitivity, not independent '
                            'generalization.')
    digest = checkpoint(EVALUATION, evaluation)
    checkpoint(HANDOFF, handoff(selected, arms, results, digest))
    print(run_id, digest)
    return run_id


def handoff(selected, arms, results, evaluation):
    """Specification-specific clearance per procedure and policy, and what Step 5C must register."""
    out = {}
    for arm in n.UPSTREAMS:
        native = selected['native'][arm]
        adopted = native['adopted']['policy']
        status = {name: results[arm][name]['status'] for name in POLICIES}
        chosen = results[arm]['native' if adopted == 'native' else adopted]
        cleared = chosen['status'].startswith('cleared') and chosen['holdout_own_recall']['met']
        freeze = ('resolved' if status['native'].startswith('cleared') else
                  'failed' if status['native'] == 'failed' else 'unresolved')
        out[arm] = dict(
            procedure=land.REFERENCE[arm], specification=arms[arm]['specification'],
            adopted_policy=dict(name=adopted, transfer=chosen['status'],
                                holdout_own_recall=chosen.get('holdout_own_recall'), deployment_validated=cleared),
            registered_primary=dict(name=PROFILE, budget=BUDGET, adoption=native['primary']['status'],
                                    transfer=status[PROFILE], deployment_validated=False),
            presets={p: dict(adoption=native['presets'][p]['status'], transfer=status[p], deployment_validated=False)
                     for p in PRESETS},
            native_freeze=freeze,
            fits=dict(counts=arms[arm]['counts'], stopped_at=arms[arm]['stopped_at'], seconds=results[arm]['seconds']))
    return dict(selection=selected['content_sha256'], transfer_evaluation=evaluation, arms=out,
                research_comparators=selected['research_comparators'],
                step5c=['Freeze the selected procedures, adopted policies, class cuts and confidence definitions '
                        'exactly as locked here before PR 46.',
                        'Carry the registered primary experimental policy and the candidate presets as configurable '
                        'policies with their adoption and transfer status; none is deployment-validated.',
                        'Register PR 48 comparisons across the 10-100% coverage grid for the selected procedures, '
                        'Linear and normalized comparators and the historical abstention mechanisms, reporting the '
                        'native-recall finding and the deferral-only effect side by side.',
                        'Apply training cuts unchanged to test and check test-side compliance with training '
                        'obligations; outer compliance remains a diagnostic.'])


def read(run_id, names):
    out = {}
    for name in names:
        out[name] = records.read_run_record(run_id, name, root=reg.ROOT)
    return out



# PR 46 Step 5A consumes the accepted outer reports. Keep the PR 45 entry points independent.
OUTER_RUN = 'c4_20261207_221216'
OUTER_RUNTIME = '02b8299d320eca5f5484be9bf17b870902f238ccf0761b1383bffd42ba7b55a6'
HISTORY_RUN = 'c5_20261202_174927'
HISTORY_DIGEST = 'bdf56c30619d3363f7eea573250766bd9de635fd0931b84269c4148e1e4a0fac'
OUTER_RECORDS = ('outer_selection', 'exact_policy_handoff')


def outer_family(evaluation, slots):
    """Retain inactive slots in the denominator. Recheck the decision rule on the sealed intervals."""
    family, draws = evaluation['family'], evaluation['draws']
    require(family['slots'] == slots and family['m'] == len(slots) and
            family['level'] == 1 - .05 / len(slots), 'Registered family mismatch')
    require(evaluation['complete'] and draws['complete'] and draws['seed'] == 4506 and
            draws['replicates'] == 12000, 'Incomplete paired bootstrap')
    for arm, evidence in evaluation['arms'].items():
        for key, c in evidence['contrasts'].items():
            if not c['available'] or c.get('flag') == 'mixed_selection':
                continue
            for level in ('secondary', 'family'):
                if level in c:
                    interval = c[level]['interval']
                    require(interval is not None and R.verdict(*interval, c['benefit'], c['sd'],
                            c.get('matched', True), c['gap']) == c[level]['verdict'], arm + ' ' + key)


def outer_arm(arm, predictive_policy, review_policy, predictive_ev, review_ev, carried, offered, native_row):
    from feature_research import predictive_arbitration as pa, reliability_execution as re

    cs, guards, routes = predictive_ev['contrasts'], predictive_ev['safeguards'], predictive_ev['routes']
    chains = pa.chains(arm, predictive_policy, cs)
    labels = pa.labels(arm, predictive_policy, chains)
    require(chains == predictive_ev['chains'] and labels == predictive_ev['labels'], 'Predictive chain')
    for name, stream, need in [('A', 'C', 'improved'), ('B', 'B', 'noninferior')]:
        route = routes[name]
        slots = {e: cs[f'{name}.{e}']['family']['verdict'] for e in ('ap', 'loss')}
        trace = (arm != 'glass' or route['traceability'] is True) if name == 'A' else route['traceability_gain']['gain']
        qualifies = all(pa.meets(v, need) for v in slots.values()) and guards[stream]['passed'] and trace
        require(route['slots'] == slots and route['safeguards'] == guards[stream]['passed'] and
                qualifies == route['qualifies'], arm + ' predictive eligibility ' + name)
    choice = pa.carry(arm, routes['A'], routes['B'], labels, chains)
    classifier = choice['classifier']
    require(choice == predictive_ev['carry'] and classifier == carried['carried'], 'Predictive selection')

    review_chains = re.chain_steps(review_policy, review_ev['contrasts'], arm)
    promotion = offered['promotion']
    primary = arm + '.review'
    slots = {step['test']: re._passed(review_chains, step['test']) for step in review_chains[primary]}
    promote = all(slots.values()) and review_ev['safeguards']['passed']
    require(offered['scientific_verification']['status'] == 'passed' and promotion['actionable'] and
            promotion['safeguards'] == review_ev['safeguards']['passed'] and
            review_chains == review_ev['chains'] and slots == promotion['slots'] and
            promote == promotion['qualifies'] == (offered['candidate'] is not None), 'Review eligibility')

    native_policy = native_row['full_coverage']
    procedure = predictive_ev['reference'] if classifier is None else arm + '.' + classifier
    decision = dict(architecture=procedure, pathway=choice, policy=offered['candidate'] if promote else 'full coverage',
                    score=carried.get('members', native_policy['score']),
                    decision=carried.get('decision', native_policy['rule']),
                    cuts=carried.get('cuts', native_policy['cuts']), cut_scope='outer evaluation' if classifier else
                    'sealed native', review_locks=offered['locks'] if promote else None,
                    full_coverage_point=review_ev['operating_points'][procedure + (' (matched)' if classifier else ' (native)')])
    decision['streams'] = carried.get('streams', [predictive_ev['reference'] + ' native score and calls'])
    decision['review_rule'] = 'apply primary locks' if promote else 'issue every call'
    decision['score_contract'] = (dict(members=carried['members'], probability_claim=carried['probability_claim'])
                                  if classifier == 'B' else dict(native=native_policy['score']))
    if classifier == 'B':
        require(carried['cuts'] == [row['cut'] for row in predictive_ev['simple_reference']['choices']],
                'B cuts differ from its partition choices')
    review_dispositions = {}
    for steps in review_chains.values():
        for step in steps:
            if step['tested']:
                review_dispositions[step['test']] = step['verdict']
            else:
                review_dispositions[step['test']] = dict(
                    disposition='blocked companion', descriptive=step['secondary'], reason=step['reason'])
    controls = {k: v for k, v in cs.items() if k.startswith('C vs S*_') or v.get('comparator') in
                ('S*_AP', 'S*_L', 'stage1.b', 'stage3.b', 'stage3_proba', 'c_gate.b', 'c_logit.b', 'c_mean.b')}
    return dict(selected=decision, native_fallback=dict(procedure=predictive_ev['reference'], **native_policy),
                eligible_predictive_routes=[k for k, v in routes.items() if v['qualifies']],
                tie_break=dict(applied=False, reason='The registered carry order resolved this field without a tie.',
                               order=['simpler auditable procedure', 'lower inference cost', 'frozen reference']),
                predictive=dict(routes=routes, safeguards=guards, labels=labels, chains=chains,
                                metrics=predictive_ev['metrics'], contrasts={k: v for k, v in cs.items() if k not in controls}),
                upstream_control_contrasts=controls,
                review=dict(dispositions=review_dispositions, contrasts=review_ev['contrasts'], chains=review_chains, promotion=promotion,
                            safeguards=review_ev['safeguards'], experimental_locks=offered['locks'],
                            labels=offered['labels'], policies=review_ev['policies']))


def outer_handoff(arm, selected, prior):
    """Carry historical transfer under its own procedure. Compare only names and coverage here."""
    native = prior['adopted_policy']
    return dict(selected=selected, historical_procedure=prior['procedure'], historical_native_policy=native,
                historical_specification=prior['specification'], historical_pool='spent',
                preliminary_match=dict(procedure_name=selected['architecture'] == arm + '.' + prior['procedure'],
                                       full_coverage=native['name'] == 'native' and selected['policy'] == 'full coverage'),
                exact_policy_identity='unverified: configuration, score semantics, classification cuts and operating policy',
                exact_policy_transfer='pending Step 5B', artifact_freeze='pending Step 5B',
                executability='pending Step 5B', deployment_validation='pending Step 5B', deployment_validated=False)


def outer_bodies():
    from feature_research import reliability_execution as re

    rg, pa, s = re.RG, re.PA, re.S
    p = rg.registration()
    governing = rg.governing(p)
    two_a, two_b, _ = rg.P.parents(p)
    s.authenticate(rg.P.STEP2B['run'], current=False)
    three_a = records.read_run_record(pa.STEP3A['run'], rg.P.NAME, root=re.ROOT)
    require(three_a['content_sha256'] == pa.STEP3A['content_sha256'], 'Step 3A parent')
    three_b = pa.authenticate(rg.STEP3B['run'])
    require(dict(run=three_b['run'], **three_b['records']) == rg.STEP3B, 'Step 3B parent')
    four_a = rg.authenticate(re.STEP4A['run'])
    require(dict(run=four_a['run'], **four_a['records']) == re.STEP4A, 'Step 4A parent')
    four_b = re.authenticate(OUTER_RUN)
    require(four_b['records'][re.RUNTIME] == OUTER_RUNTIME and four_b['scientific_recorded'] == 'passed',
            'Step 4B accepted runtime and scientific verification')
    predictive_records = pa.run_records(three_b['run'])
    review_records = re.run_records(OUTER_RUN)
    pe, ph = (predictive_records[k] for k in pa.RECORDS[-2:])
    ev, hand = (review_records[k] for k in re.RECORDS[-2:])
    policy = rg.P.registration()
    outer_family(pe, policy['family']['slots'])
    outer_family(ev, p['family']['slots'])
    landscape = re.V.LANDSCAPE
    saved = records.read_run_record(landscape['run'], landscape['record'], root=re.PR45)
    require(saved['content_sha256'] == landscape['content_sha256'] ==
            two_a['input_boundary']['bound']['landscape']['content_sha256'], 'PR 45 landscape')
    history = records.read_run_record(HISTORY_RUN, HANDOFF, root=re.PR45)
    baseline = selection_record('c5_20261202_174851')
    require(history['content_sha256'] == HISTORY_DIGEST and history['selection'] == baseline['content_sha256'],
            'PR 45 native policy lineage')
    registration = records.read_run_record(four_a['run'], rg.NAMES[0], root=re.ROOT)
    require(registration['population'] == review_records['reliability_plan']['population'] ==
            dict(re.V.EXPECTED, stage_io_split_fingerprint='d6cddadc3439'), 'Frozen outer population')
    arms, next_step = {}, {}
    for arm in re.ARMS:
        a = outer_arm(arm, policy, p, pe['arms'][arm], ev['arms'][arm], ph['arms'][arm],
                      hand['arms'][arm], baseline['native'][arm])
        a['review']['eligibility'] = registration['eligibility'][arm]
        prior = history['arms'][arm]
        a['historical_experimental'] = dict(primary=prior['registered_primary'], presets=prior['presets'])
        a['stage_value_gate'] = two_b['decision_table']['arms'][arm]['gaps']['G0_stage4_value']
        a['step2b_controls'] = two_b['stage_value']['arms'][arm]['contrasts']
        arms[arm] = a
        next_step[arm] = outer_handoff(arm, a['selected'], prior)
    body = dict(governing=governing, population=registration['population'], parents=dict(
        **registration['parents'], step4a=re.STEP4A, step4b=dict(run=OUTER_RUN, **four_b['records']),
        landscape=landscape, historical_transfer=dict(run=HISTORY_RUN, content_sha256=HISTORY_DIGEST)),
        reliability_registration=registration['registration'], families=dict(predictive=pe['family'], review=ev['family']),
        draws=dict(predictive=pe['draws'], review=ev['draws']), arms=arms, fits=0, claim=ev['claim'])
    return body, dict(selection=records.content_digest(body), arms=next_step,
                      raw_contract=registration['raw_contract'], numerical_stability=hand['numerical_stability'],
                      scope=hand['claim'])


def run_outer(verify=None):
    from feature_research import reliability_execution as re

    bodies = outer_bodies()
    if verify is None:
        current = records.start_run(commit=5, seeds=dict(bootstrap=4506), root=re.ROOT, notebook=n.NOTEBOOK,
                                    code_files=tuple(dict.fromkeys((*re.CODE, 'feature_research/arbiter_selection.py'))))
        run_id = current.run_id
    else:
        run_id = verify
    for name, body in zip(OUTER_RECORDS, bodies):
        if verify is None:
            records.write_run_record(current, name, body)
        saved = records.read_run_record(run_id, name, root=re.ROOT)
        require(saved['run']['run_id'] == run_id and saved['run']['commit'] == 5 and
                saved['content_sha256'] == records.content_digest(body), name + ' replay mismatch')
    print(run_id)
    return run_id


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--select', action='store_true', help='Run 1: fit-free selection and crossover')
    cli.add_argument('--transfer', metavar='SELECTION_RUN', help='Run 2: spend the registered transfer pools')
    cli.add_argument('--check', action='store_true', help='List required local transfer artifacts and stop')
    cli.add_argument('--verify', metavar='RUN_ID', help='Fit-free replay of a --select or --transfer run')
    cli.add_argument('--pr46-outer', action='store_true', help='PR 46 Step 5A: adjudicate sealed outer evidence')
    args = cli.parse_args()
    if args.pr46_outer:
        if args.transfer or args.select or args.check:
            cli.error('--pr46-outer supports only --verify RUN_ID')
        run_outer(args.verify)
    elif args.check:
        inventory, gaps = required()
        if gaps:
            raise SystemExit('Missing (nothing was opened or fitted):\n  ' + '\n  '.join(gaps))
        _, pool_labels, held_rows, _ = T.transfer_split()
        authenticate(inventory, pool_labels, held_rows)
        print('All required local artifacts are present and authenticated.')
    elif args.transfer:
        run_transfer(args.transfer, args.verify)
    elif args.select or args.verify:
        run_select(args.verify)
