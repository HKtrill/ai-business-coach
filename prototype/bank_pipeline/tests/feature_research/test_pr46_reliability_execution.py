"""PR 46 Commit 4, Step 4B: the reliability and review-policy executor.

Synthetic tests only. The real formula and Meta subfit procedures build the synthetic 'sealed' inner predictions, so
the reproduction gates, the classifier-call lineage and every executor phase run unchanged. No record of the real run,
archive, artifact or test row is opened, and nothing here is a research outcome.
"""
import copy
import inspect
import json
import shutil
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from feature_research import predictive_arbitration as PA
from feature_research import reliability_execution as X
from feature_research import reliability_registration as RG
from feature_research import review_reliability as RR
from feature_research import stage_value as S
from feature_research import stage4_nested as nested
from feature_research.linear_arbiter import FitFailure
from shared.stage3.data import FoldPlan

META = dict(candidate=0, cut=.5, inner_key='meta.inner',
            params=dict(learning_rate=.1, max_depth=2, min_child_weight=1., n_estimators=20, reg_alpha=0.,
                        reg_lambda=1., subsample=1.))
REPLICATES = 400


# --------------------------------------------------------------------------- synthetic inputs
def _table(rng, z, y, route, noise):
    n = len(z)
    base, rate = np.full(n, .11), expit(z + rng.normal(size=n))
    return pd.DataFrame(dict(
        y=y, stage1_proba=expit(z + noise * rng.normal(size=n) - 1.5),
        stage3_proba=np.round(expit(z + .6 * rng.normal(size=n) - 1.5), 2),
        router_score=np.where(route == 'pass1', rate * base,
                              np.where(route == 'pass2', base + rate * (1 - base), base)),
        route=route, router_base_rate=base))


def _inputs(n=3000, seed=0, router=.6):
    """Step 4B inputs in the authenticated layout. The 'sealed' formula and Meta inner predictions are produced by the
    registered subfit procedures on the two other inner folds, as the PR 45 seal was."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    route = rng.choice(np.array(RR.STATES), size=n, p=[.35, .2, .45])
    shift = router * np.where(route == 'pass1', -1., np.where(route == 'pass2', 1., 0.))
    y = (rng.random(n) < expit(-2.2 + 1.3 * z + shift)).astype(int)
    fold = FoldPlan.build(y, 5, 7, purpose='synthetic outer folds').fold_id.astype(int)
    index = np.arange(n) + 100_000
    glass, black = _table(rng, z, y, route, .8), _table(rng, z, y, route, .5)
    glass.index = black.index = index
    r3 = expit(-.2 + 1.3 * z + .4 * rng.normal(size=n))
    inner, formula, meta, cuts, halves, F_inner = {}, {}, {}, [], {}, {}
    meta_rank, meta_dec, ref_dec, ref_conf = np.zeros(n), np.zeros(n, np.int8), np.zeros(n, np.int8), np.zeros(n)
    eta_F = logit(np.clip(r3, 1e-6, 1 - 1e-6)) * .9 - 1.4
    for k in range(5):
        F = fold != k
        m = int(F.sum())
        inner[k] = FoldPlan.build(y[F], 3, 42, purpose='synthetic inner folds').fold_id.astype(int)
        tg, tb = glass[list(RG.FORMULA_INPUTS)][F], black[list(RG.META_INPUTS)][F]
        cols = dict(decision=np.zeros(m, int), ranking=np.zeros(m), confidence=np.zeros(m), terms=np.zeros((m, 3)))
        configs, rank, dec = [], np.zeros(m), np.zeros(m, np.int8)
        for j in range(3):
            predict = RR.formula_subfit(tg)(inner[k] != j)
            out = predict(inner[k] == j)
            for c in cols:
                cols[c][inner[k] == j] = out[c]
            configs.append(predict.configuration)
            o = RR.meta_subfit(tb, META)(inner[k] != j)(inner[k] == j)
            rank[inner[k] == j], dec[inner[k] == j] = o['ranking'], o['decision']
        formula[k], meta[k] = dict(columns=cols, configurations=configs, sha256={}), dict(ranking=rank, decision=dec)
        cuts.append(RR.matched_on(r3[F], y[F], cols['decision'], np.ones(m, bool))['cut'])
        halves[k] = nested._array_digest(RR.half_folds(y[F], inner[k]))
        o = RR.meta_subfit(black[list(RG.META_INPUTS)], META)(F)(~F)
        meta_rank[~F], meta_dec[~F] = o['ranking'], o['decision']
        f = RR.formula_subfit(glass[list(RG.FORMULA_INPUTS)])(F)(~F)
        ref_dec[~F], ref_conf[~F] = f['decision'], f['confidence']
        F_inner[k] = eta_F[F] + .1 * rng.normal(size=m)
    common = dict(y=y, fold=fold, rows=index, route=route.astype(str), inner=inner, R_ref=.69, targets=[.69] * 5)
    arms = dict(
        glass=dict(common, arm='glass', p1=glass.stage1_proba.to_numpy(), score=r3, p3=glass.stage3_proba.to_numpy(),
                   table=glass[list(RG.FORMULA_INPUTS)], decision=(r3 >= np.asarray(cuts)[fold]).astype(np.int8),
                   cuts=[float(c) for c in cuts], F=dict(outer=eta_F, inner=F_inner), sealed=formula, halves=halves,
                   sealed_inner={k: formula[k]['columns']['decision'].astype(np.int8) for k in range(5)},
                   reference=dict(decision=ref_dec, confidence=ref_conf)),
        blackbox=dict(common, arm='blackbox', p1=black.stage1_proba.to_numpy(), score=meta_rank, decision=meta_dec,
                      table=black[list(RG.META_INPUTS)], cuts=[.5] * 5,
                      sealed_ranking={k: meta[k]['ranking'] for k in range(5)},
                      sealed_inner={k: meta[k]['decision'] for k in range(5)},
                      configs={k: dict(META) for k in range(5)},
                      reference=dict(decision=meta_dec, confidence=np.abs(meta_rank - .5))))
    every = np.ones(n, bool)
    diff = S.row_loss(y, ref_dec, every) - S.row_loss(y, arms['glass']['decision'], every)
    gap = float(S._whole(y, arms['glass']['decision'], every)['effective_recall'] -
                S._whole(y, ref_dec, every)['effective_recall'])
    bound = dict(registration=dict(id=RG.ID, version=RG.VERSION, canonical_sha256=RG.REGISTRATION_SHA256),
                 step4a=dict(run=X.STEP4A['run'], records={k: X.STEP4A[k] for k in RG.NAMES}, contract='passed'),
                 synthetic=dict(seed=seed, rows=n))
    return dict(p=RG.registration(), binding=bound, contract='passed', batch_sensitivity=dict(synthetic=True),
                arms=arms, references=dict(two_cut={a: dict(source='synthetic') for a in X.ARMS}, landscape=None,
                                           landscape_status='unavailable: synthetic'),
                prediction_only=dict(benefit=float(diff.mean()), gap=gap), step2b_headroom=None)


def _execute(root, inp, monkeypatch, clock=perf_counter):
    monkeypatch.setattr(S, 'REPLICATES', REPLICATES)
    run_id, digests = X.run(root=root, inp=inp, clock=clock)
    recs = X.run_records(run_id, root)
    with np.load(Path(root) / run_id / X.PREDICTIONS, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return dict(run=run_id, root=root, digests=digests, recs=recs, arrays=arrays, inp=inp)


@pytest.fixture(scope='module')
def executed(tmp_path_factory):
    """One synthetic run at a nonzero counter origin, instrumented to record what existed when each phase began."""
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp('step4b')
    seen = {}

    def files():
        return sorted(p.name for p in root.rglob('*.json'))

    def first(name, fn):
        def wrapped(*args, **kwargs):
            seen.setdefault(name, files())
            return fn(*args, **kwargs)
        return wrapped
    mp.setattr(X.Ledger, 'run', first('fit', X.Ledger.run))
    mp.setattr(X.RR, 'glass_calls', first('glass_calls', RR.glass_calls))
    mp.setattr(X.RR, 'blackbox_calls', first('blackbox_calls', RR.blackbox_calls))
    mp.setattr(X, '_labels', first('labels', X._labels))
    try:
        out = _execute(root, _inputs(), mp, clock=lambda: perf_counter() + 1e6)
    finally:
        mp.undo()
    out['seen'] = seen
    return out


# --------------------------------------------------------------------------- authentication
def test_step4a_is_recomputed_and_must_equal_the_accepted_digests(monkeypatch):
    calls = []

    def verified(run_id, root, parent_root, pr45_root):
        calls.append(run_id)
        boundary = dict(subfits=dict(partitions=[dict(half_folds=dict(sha256=str(k))) for k in range(5)]))
        return dict(reliability_registration=dict(content_sha256=X.STEP4A['reliability_registration']),
                    reliability_boundary=dict(boundary, content_sha256=X.STEP4A['reliability_boundary']),
                    raw_stage3_contract=dict(content_sha256=X.STEP4A['raw_stage3_contract'], status='passed',
                                             observations=dict(batch_sensitivity=dict(invariant=False))))
    monkeypatch.setattr(RG, 'verify', verified)
    out = X.step4a()
    assert calls == [X.STEP4A['run']] and out['contract'] == 'passed' and out['halves'][3] == '3'
    assert out['records'] == {n: X.STEP4A[n] for n in RG.NAMES}

    def changed(*args):
        saved = verified(*args)
        saved['reliability_boundary']['content_sha256'] = '0' * 64
        return saved
    monkeypatch.setattr(RG, 'verify', changed)
    with pytest.raises(ValueError, match='Step 4A records differ'):
        X.step4a()


def test_step3b_is_read_through_its_accepted_reader_and_pins(monkeypatch):
    pinned = {n: v for n, v in RG.STEP3B.items() if n != 'run'}
    monkeypatch.setattr(PA, 'authenticate', lambda run, root: dict(records=dict(pinned, arbitration_fits='0' * 64)))
    with pytest.raises(ValueError, match='Step 3B records differ'):
        X.step3b()


def test_authentication_wires_the_accepted_readers_into_the_executor_inputs(executed, monkeypatch):
    """authenticated() with every accepted reader stubbed by the synthetic run's own inputs: the arm inputs it
    assembles are the ones the executor consumed, and the fit-free plan (with the outer cuts) is reproduced."""
    want = executed['inp']['arms']
    g, b = want['glass'], want['blackbox']
    tables = dict(glass=g['table'].assign(stage3_raw=g['score']), blackbox=b['table'].assign(stage3_raw=g['score']))
    data = {arm: dict(y=want[arm]['y'], fold=want[arm]['fold'], route=want[arm]['route'], p1=want[arm]['p1'],
                      p3=g['p3'], r3=g['score'], table=tables[arm], inner=want[arm]['inner'], targets=[.69] * 5,
                      R_ref=.69) for arm in X.ARMS}
    seal = dict(record='c3_20261202_013515/predictive_seal', content_sha256='seal')
    view = type('View', (), dict(
        boundary=dict(bound=dict(seal=seal), producers=dict(tables_sha256=dict(glass='t', blackbox='t'))),
        inner={k: dict(glass=g['sealed_inner'][k], blackbox=b['sealed_inner'][k]) for k in range(5)},
        streams={'glass.formula': g['reference'], 'blackbox.meta': dict(ranking=b['score'], decision=b['decision'])}))
    arrays = {'glass.B.score': g['score'], 'glass.B.decision': g['decision'], 'glass.F.outer.eta': g['F']['outer'],
              **{f'glass.{k}.C.inner.inf.eta': g['F']['inner'][k] for k in range(5)}}
    pins = {n: v for n, v in X.P.STEP2B.items() if n != 'run'}
    step2b = {n: dict(content_sha256=v) for n, v in pins.items()}
    step2b['headroom'] = dict(content_sha256=pins['headroom'],
                              arms=dict(blackbox=dict(d5=dict(reference=dict(headroom='recorded')))))
    four_a = dict(records='4a', contract='passed', halves=g['halves'], batch_sensitivity='observed')
    monkeypatch.setattr(X, 'step4a', lambda root, logs: four_a)
    three_b = dict(records='3b', arrays=arrays, prediction_only='po', cuts=g['cuts'])
    monkeypatch.setattr(X, 'step3b', lambda root: three_b)
    monkeypatch.setattr(S, 'boundary', lambda step2a, root: view)
    monkeypatch.setattr(S, 'run_records', lambda run, root: step2b)
    monkeypatch.setattr(PA, 'arm_inputs', lambda v, s: data)
    monkeypatch.setattr(X.records, 'read_run_record', lambda run, name, root: dict(content_sha256='seal'))
    monkeypatch.setattr(RG, 'sealed_formula', lambda v, logs: g['sealed'])
    monkeypatch.setattr(RG, 'sealed_meta', lambda v, logs: {k: dict(ranking=b['sealed_ranking'][k], cut=.5)
                                                            for k in range(5)})
    configs = {str(k): dict(b['configs'][k], sha256='x') for k in range(5)}
    monkeypatch.setattr(RG, 'lock_configurations', lambda s: configs)
    monkeypatch.setattr(X, 'references', lambda v, logs: 'references')
    monkeypatch.setattr(X, 'binding', lambda v, a, t: executed['inp']['binding'])
    with pytest.raises(ValueError, match='handoff cuts'):                  # the synthetic cuts are not Commit 3's
        X.authenticated()
    p = json.loads(json.dumps(executed['inp']['p']))
    p['commit3']['handoff']['glass']['cuts'] = g['cuts']
    monkeypatch.setattr(RG, 'registration', lambda: p)
    got = X.authenticated()
    assert got['contract'] == 'passed' and got['step2b_headroom'] == 'recorded' and got['references'] == 'references'
    for arm in X.ARMS:
        for key in ('y', 'fold', 'rows', 'score', 'decision', 'cuts', 'p1'):
            assert np.array_equal(np.asarray(got['arms'][arm][key]), np.asarray(want[arm][key])), (arm, key)
        assert all(np.array_equal(got['arms'][arm]['sealed_inner'][k], want[arm]['sealed_inner'][k]) for k in range(5))
    assert got['arms']['blackbox']['configs'] == b['configs']
    assert X.plan(got) == X.plan(executed['inp'])
    bad = dict(arrays, **{'glass.B.score': np.nextafter(g['score'], 1.)})
    monkeypatch.setattr(X, 'step3b', lambda root: dict(records='3b', arrays=bad, prediction_only='po', cuts=g['cuts']))
    with pytest.raises(ValueError, match='stage3_raw'):
        X.authenticated()


def test_the_glass_outer_cuts_are_recomputed_not_reselected(executed):
    A = executed['inp']['arms']['glass']
    rows = X.outer_cuts(A)
    assert [r['cut'] for r in rows] == A['cuts'] and all(r['equal'] for r in rows)
    changed = dict(A, cuts=[*A['cuts'][:4], A['cuts'][4] + 1e-9])
    with pytest.raises(ValueError, match='outer cut differs'):
        X.outer_cuts(changed)
    flipped = dict(A, decision=A['decision'].copy())
    flipped['decision'][np.flatnonzero(A['fold'] == 2)[0]] ^= 1
    with pytest.raises(ValueError, match='B outer decisions'):
        X.outer_cuts(flipped)


def test_the_module_reads_no_test_side_field():
    source = inspect.getsource(X)
    assert not [f for f in RG.TEST_FIELDS if f in source]


# --------------------------------------------------------------------------- phase order and label release
def test_plan_and_reproduction_are_sealed_before_any_construction_and_fits_before_any_label(executed):
    seen = executed['seen']
    assert seen['fit'] == ['reliability_plan.json']                       # plan before the first (reproduction) fit
    for name in ('glass_calls', 'blackbox_calls'):                       # the receipt before any matching target
        assert seen[name] == ['reliability_plan.json', 'reliability_reproduction.json']
    assert 'reliability_fits.json' in seen['labels'] and 'reliability_evaluation.json' not in seen['labels']
    recs = executed['recs']
    roles = {e['role'] for e in recs['reliability_reproduction']['journal'] if e.get('role')}
    assert roles == {'reproduction'} and len(recs['reliability_reproduction']['journal']) == 30
    assert recs['reliability_fits']['reproduction']['content_sha256'] == recs['reliability_reproduction'][
        'content_sha256']
    assert recs['reliability_evaluation']['label_release']['fits'] == recs['reliability_fits']['content_sha256']


def test_label_release_requires_every_sealed_partition_lock_or_disposition(executed):
    fits = executed['recs']['reliability_fits']
    assert X.label_release(fits)['arms']['glass']['partitions'] == ['locked'] * 5
    with pytest.raises(ValueError, match='sealed fits record'):
        X.label_release({k: v for k, v in fits.items() if k != 'content_sha256'})
    missing = json.loads(json.dumps(fits))
    missing['arms']['blackbox']['partitions'].pop(3)
    with pytest.raises(ValueError, match='partition lock is missing'):
        X.label_release(missing)
    silent = json.loads(json.dumps(fits))
    silent['arms']['glass']['partitions'][1] = dict(partition=1, status='unavailable')
    with pytest.raises(ValueError, match='neither locked nor recorded unavailable'):
        X.label_release(silent)


def test_a_partition_never_reads_its_evaluation_labels(executed):
    """Every quantity of partition k comes from split(): flipping all of E_k's labels changes nothing."""
    A = executed['inp']['arms']['glass']
    k = 1
    flipped = dict(A, y=np.where(A['fold'] == k, 1 - A['y'], A['y']))
    budget = executed['inp']['p']['budget']
    outs = []
    for arm in (A, flipped):
        ledger = X.Ledger(budget, perf_counter())
        ledger.begin('glass')
        outs.append(X.partition('glass', k, *X.split(arm, k), ledger))
    assert json.dumps(X.records._canonical(outs[0][0]), sort_keys=True) == json.dumps(
        X.records._canonical(outs[1][0]), sort_keys=True)
    assert outs[0][1].keys() == outs[1][1].keys() and all(np.array_equal(outs[0][1][key], outs[1][1][key])
                                                          for key in outs[0][1])


# --------------------------------------------------------------------------- reproduction gates and arm isolation
def test_a_failed_reproduction_stops_its_arm_only(tmp_path, monkeypatch):
    inp = _inputs(n=2000, seed=3)
    inp['arms']['glass']['sealed'][2]['columns']['ranking'][7] += 1e-6          # one sealed ranking off by 1e-6
    out = _execute(tmp_path, inp, monkeypatch)
    rep, fits, ev = (out['recs'][n]
                     for n in ('reliability_reproduction', 'reliability_fits', 'reliability_evaluation'))
    assert rep['arms']['glass']['status'] == 'failed' and rep['arms']['blackbox']['status'] == 'passed'
    receipt = rep['arms']['glass']['partitions'][2]['receipt']
    assert not receipt['passed'] and any(not c['passed'] for f in receipt['folds'].values()
                                         for c in f['columns'].values())
    glass = [e for e in fits['ledger']['events'] if e['arm'] == 'glass']
    assert [e['status'] for e in glass] == ['skipped'] and fits['ledger']['arms']['glass']['charged'] == 15
    assert all(p['status'] == 'unavailable' for p in fits['arms']['glass']['partitions'])
    assert fits['arms']['blackbox']['status'] == 'complete' and fits['ledger']['arms']['blackbox']['charged'] == 50
    for slot in ('glass.review', 'glass.reliability'):
        assert ev['arms']['glass']['contrasts'][slot]['family']['verdict'] == 'inconclusive: unavailable'
    assert ev['family']['m'] == 3 and not ev['arms']['glass']['promotion']['qualifies']
    hand = out['recs']['reliability_handoff']['arms']['glass']
    assert hand['fallback'] == 'B at its matched cuts (full coverage)' and hand['candidate'] is None
    assert ev['arms']['blackbox']['contrasts']['blackbox.review']['available']
    traced = ev['arms']['glass']['traces']                                 # a registered disposition, not a failure
    assert all(t['state'] == 'unavailable' and t['counts']['unavailable'] == 5 for t in traced.values())
    assert ev['arms']['glass']['integrity']['status'] == 'passed' and hand['promotion']['decision'] == 'not promoted'
    assert ev['scientific_verification']['status'] == 'passed'


def test_a_failed_raw_contract_blocks_every_glass_fit_and_not_opaque(tmp_path, monkeypatch):
    inp = _inputs(n=2000, seed=4)
    inp['contract'] = 'failed'
    out = _execute(tmp_path, inp, monkeypatch)
    fits = out['recs']['reliability_fits']
    assert out['recs']['reliability_reproduction']['arms']['glass']['status'] == 'blocked'
    assert fits['ledger']['arms']['glass']['charged'] == 0 and fits['gates']['glass'] == 'blocked'
    assert fits['ledger']['arms']['blackbox']['charged'] == 50 and fits['arms']['blackbox']['status'] == 'complete'


# --------------------------------------------------------------------------- calls, lineage and pairing
def test_opaque_calls_and_scores_are_one_construction_and_never_sealed_and_isolated_mixed(executed):
    a, inp = executed['arrays'], executed['inp']
    A = inp['arms']['blackbox']
    for k in range(5):
        inner = A['inner'][k]
        assert np.array_equal(a[f'blackbox.{k}.calls.outer_training'], A['sealed_inner'][k])
        for v in RR.FOLDS:
            calls, scores = a[f'blackbox.{k}.calls.inner.{v}'], a[f'blackbox.{k}.scores.inner.{v}']
            assert np.all(calls[inner == v] == -1) and np.all(np.isnan(scores[inner == v]))
            for f in (f for f in RR.FOLDS if f != v):
                key = f'blackbox.{k}.subfit.single.{3 - f - v}'
                scored = inner != 3 - f - v
                at = (inner == f)[scored]
                assert np.array_equal(scores[inner == f], a[key + '.ranking'][at])
                assert np.array_equal(calls[inner == f], a[key + '.decision'][at])
                assert np.array_equal(calls[inner == f], (scores[inner == f] >= .5).astype(np.int8))
    fit, ev = X.split(A, 0)
    ev['decision'] = ev['decision'].copy()
    ev['decision'][0] ^= 1
    ledger = X.Ledger(inp['p']['budget'], perf_counter())
    ledger.begin('blackbox')
    with pytest.raises(RR.InvalidInput, match='ranking >= cut'):
        X.partition('blackbox', 0, fit, ev, ledger)
    assert ledger.events == []                                             # refused before any subfit


def test_glass_training_calls_reconstruct_from_their_receipts_and_lineage(executed):
    a, fits = executed['arrays'], executed['recs']['reliability_fits']
    A = executed['inp']['arms']['glass']
    for k, part in enumerate(fits['arms']['glass']['partitions']):
        F = A['fold'] != k
        inner, score = A['inner'][k], A['score'][F]
        for j in RR.FOLDS:
            cut = part['calls']['receipts']['outer'][str(j)]['cut']
            assert np.array_equal(a[f'glass.{k}.calls.outer_training'][inner == j], (score[inner == j] >= cut))
        for row in part['calls']['lineage']:
            assert len(row['subfits']) == 2 and all(isinstance(i, str) for i in row['identities'])
            if row['level'] == 'inner_training':
                b = 3 - row['fold'] - row['validation']
                assert sorted(row['subfits']) == [f'half.{b}.0', f'half.{b}.1']


# --------------------------------------------------------------------------- fit accounting
def test_the_journal_matches_the_registered_tree_with_zero_upstream_fits(executed):
    fits = executed['recs']['reliability_fits']
    arms = fits['ledger']['arms']
    assert (arms['glass']['charged'], arms['blackbox']['charged']) == (115, 50)
    assert arms['glass']['reused'] == 20 and arms['glass']['upstream_fits'] == arms['blackbox']['upstream_fits'] == 0
    for arm in X.ARMS:
        for name, c in arms[arm]['components'].items():
            assert all(c['charged'][lv] <= c['planned'][lv] for lv in ('inner', 'outer'))
    hits = [e for e in fits['ledger']['events'] if e['status'] == 'cache hit']
    assert hits and all(e['key'].endswith('.inf') and not e['charged'] for e in hits)
    events = [*executed['recs']['reliability_reproduction']['journal'], *fits['ledger']['events']]
    for e in events:
        if e['charged']:
            assert e['identity'] and e['rows'] > 0 and e['seconds'] >= 0 and e['status'] in ('fitted', 'failed')
            if e['component'] in ('formula_targets', 'meta_inner_calls', 'formula_reproduction', 'meta_reproduction'):
                assert e['role'] in ('single', 'half', 'reproduction') and e['procedure'] in ('formula', 'meta')


class _Budget:
    def __init__(self, inp, **caps):
        b = json.loads(json.dumps(inp['p']['budget']))
        b['caps'].update(caps)
        self.budget = b


def test_the_ledger_charges_attempts_caches_identities_and_stops_at_any_counter_origin(executed):
    budget = _Budget(executed['inp']).budget
    now = [1e6]                                                            # a nonzero, injected origin
    ledger = X.Ledger(budget, start=now[0], clock=lambda: now[0])
    ledger.begin('glass')
    m = ledger.run('glass', 0, 'control', 'inner', 'control.inner.0', 'id-a', 10, lambda: 'model')
    assert m == 'model' and ledger.run('glass', 0, 'control', 'inner', 'again', 'id-a', 10, lambda: 'other') == 'model'
    assert [e['status'] for e in ledger.events] == ['fitted', 'cache hit'] and ledger.charged('glass') == 1

    def fail():
        raise FitFailure('no convergence')
    assert ledger.run('glass', 0, 'control', 'inner', 'control.inner.1', 'id-b', 10, fail) is None
    assert ledger.events[-1]['status'] == 'failed' and ledger.charged('glass') == 2
    now[0] += budget['seconds']['fits_per_arm'] + 1
    with pytest.raises(X.Stopped, match='fit time cap'):
        ledger.run('glass', 0, 'control', 'inner', 'control.inner.2', 'id-c', 10, lambda: 'late')
    assert ledger.events[-1]['status'] == 'stopped' and ledger.charged('glass') == 2
    ledger.end('glass')
    other = X.Ledger(budget, start=now[0] - budget['seconds']['total'] - 1, clock=lambda: now[0])
    other.begin('blackbox')
    with pytest.raises(X.Stopped, match='total time cap'):
        other.run('blackbox', 0, 'control', 'inner', 'k', 'id', 1, lambda: 'x')
    capped = X.Ledger(_Budget(executed['inp'], glass=1).budget, start=now[0], clock=lambda: now[0])
    capped.begin('glass')
    capped.run('glass', 0, 'control', 'inner', 'a', 'id-1', 1, lambda: 'x')
    with pytest.raises(X.Stopped, match='fit cap 1'):
        capped.run('glass', 0, 'control', 'inner', 'b', 'id-2', 1, lambda: 'y')
    tree = X.Ledger(budget, start=now[0], clock=lambda: now[0])
    tree.begin('blackbox')
    for i in range(budget['tree']['blackbox']['control']['outer']):
        tree.run('blackbox', i, 'control', 'outer', 'control.outer', f'id-{i}', 1, lambda: 'x')
    with pytest.raises(ValueError, match='beyond the registered tree'):
        tree.run('blackbox', 9, 'control', 'outer', 'control.outer', 'id-9', 1, lambda: 'x')


def test_a_failed_inner_control_fit_makes_its_partition_unavailable_and_its_slots_inconclusive(tmp_path, monkeypatch):
    real, count = RR.fit_control, [0]

    def flaky(*args, **kwargs):
        count[0] += 1
        if count[0] == 5:                                                  # GLASS partition 1, inner fold 0
            raise FitFailure('synthetic non-convergence')
        return real(*args, **kwargs)
    monkeypatch.setattr(X.RR, 'fit_control', flaky)
    out = _execute(tmp_path, _inputs(n=2000, seed=5), monkeypatch)
    fits, ev = out['recs']['reliability_fits'], out['recs']['reliability_evaluation']
    part = fits['arms']['glass']['partitions'][1]
    assert part['status'] == 'locked' and not part['estimates']['available']
    assert part['estimates']['inner']['0'] == 'control failed'
    assert all(p['status'] == 'unavailable' for p in part['policies'].values())
    events = [e for e in fits['ledger']['events'] if e['arm'] == 'glass' and e['partition'] == 1]
    assert [e['status'] for e in events if e['key'] == 'control.inner.0'] == ['failed']
    skipped = {e['key'] for e in events if e['status'] == 'skipped'}
    assert skipped >= {'regions.inner.0.100.0', 'regions.inner.0.10.0', 'control.outer', 'regions.outer'}
    for slot in ('glass.review', 'glass.reliability'):
        assert ev['arms']['glass']['contrasts'][slot]['family']['verdict'] == 'inconclusive: unavailable'
    assert ev['arms']['glass']['chains']['glass.review'][1]['tested'] is False
    assert ev['arms']['blackbox']['contrasts']['blackbox.review']['available']
    disp = ev['arms']['glass']['dispositions']
    assert any(f['partition'] == 1 and f['key'] == 'control.inner.0' and f['status'] == 'failed' for f in disp['fits'])
    assert [(r['partition'], r['estimates']) for r in disp['partitions']] == [(1, 'unavailable')]
    assert {(r['partition'], r['status']) for r in disp['policies'] if r['partition'] == 1} == {(1, 'unavailable')}
    assert disp['contrasts']['glass.review'] == dict(
        available=False, reason='primary policy unavailable in a partition', family='inconclusive: unavailable')
    for t in ev['arms']['glass']['traces'].values():
        assert t['partitions'][1]['state'] == t['state'] == 'unavailable' and not t['counts']['failed']
    assert ev['arms']['glass']['integrity']['status'] == 'passed'


# --------------------------------------------------------------------------- selection, locks and family
def test_every_selection_records_its_complete_grid_and_locks_its_choice(executed):
    fits = executed['recs']['reliability_fits']
    for arm in X.ARMS:
        for part in fits['arms'][arm]['partitions']:
            for name, pol in part['policies'].items():
                table = pol['table']
                assert len(table['loss']) == 17 and all(len(r) == 13 for r in table['loss'])
                assert sum(map(sum, table['feasible'])) == pol['feasible'] and pol['evaluated'] == 221
                chosen = X._best(dict(table, loss=table['loss']))
                if pol['status'] == 'review':
                    assert chosen == (table['positive'].index(pol['selected']['positive']),
                                      table['negative'].index(pol['selected']['negative']))
                    assert pol['tau'] == pol['selected']['tau'] and pol['gain'] >= RR.FALLBACK_GAIN
                elif pol['status'] == 'fallback':
                    assert pol['tau'] == [None, None]
                assert pol['capacity'] == X.POLICIES[arm][name][1]


def test_grid_ties_go_to_fewer_reviews_then_the_smaller_fractions_and_infeasible_pairs_never_win():
    table = dict(loss=[[.30, .29], [.29 + 1e-13, .20]], reviewed=[[0, 5], [3, 9]],
                 feasible=[[True, True], [True, False]])
    assert X._best(table) == (1, 0)                                          # tie within 1e-12: fewer reviews
    table['reviewed'][1][0] = 5
    assert X._best(table) == (0, 1)                                          # same reviews: smaller positive fraction
    assert X._best(dict(table, feasible=[[False, False], [False, False]])) is None


def test_the_historical_procedure_falls_back_below_the_gain_and_needs_full_coverage():
    rng = np.random.default_rng(1)
    n = 3000
    inner = np.tile([0, 1, 2], n // 3)
    y = (rng.random(n) < .2).astype(int)
    flat = rng.random(n)                                                    # uninformative confidence
    accurate = np.where(rng.random(n) < .02, 1 - y, y)                    # deferring costs more than it saves
    assert X.historical(y, accurate, flat, inner)['selected']['prescription'] == '1'
    noisy = (rng.random(n) < .3).astype(int)                                # deferring any row saves cost
    out = X.historical(y, noisy, flat, inner)
    g = out['selected']
    assert out['status'] == 'selected' and .5 <= float(Fraction(g['prescription'])) < 1
    full = X.op.summary(y, noisy, np.ones(n, bool))
    kept = X.op.summary(y, noisy, flat >= g['cut'])
    assert full['loss'] - kept['loss'] >= .005 and kept['effective_recall'] >= full['effective_recall'] - .02
    tiny = X.historical(y[:60], noisy[:60], flat[:60], inner[:60])          # fewer than 20 of a class: no policy
    assert tiny['status'] == 'infeasible' and tiny['selected'] is None


def test_the_family_tests_companions_only_after_their_slot_and_keeps_inactive_slots(executed):
    p = executed['inp']['p']

    def c(verdict, secondary='improved'):
        return dict(family=dict(verdict=verdict), secondary=dict(verdict=secondary))
    passed = X.chain_steps(p, {'glass.review': c('improved'), 'glass.joint': c('improved'),
                               'glass.reliability': c('noninferior'), 'glass.reliability_operational': c('improved')},
                           'glass')
    assert [s['tested'] for s in passed['glass.review']] == [True, True] and X._passed(passed, 'glass.joint')
    assert passed['glass.reliability'][1]['tested'] is False and not X._passed(passed, 'glass.reliability_operational')
    inactive = X.finish_contrast(X.unavailable('glass.review', 'slot', 'unavailable'), None)
    assert inactive['family']['verdict'] == inactive['secondary']['verdict'] == 'inconclusive: unavailable'
    ev = executed['recs']['reliability_evaluation']
    assert ev['family']['m'] == 3 and abs(ev['family']['quantiles'][0] - .05 / 6) < 1e-15
    assert set(ev['arms']['glass']['contrasts']) == {'glass.review', 'glass.joint', 'glass.reliability',
                                                     'glass.reliability_operational'}
    assert all('family' not in c for c in ev['arms']['glass']['ladder'].values())


# --------------------------------------------------------------------------- outer evidence
def _pooled_review(executed, arm, name):
    a, A = executed['arrays'], executed['inp']['arms'][arm]
    review = np.zeros(len(A['y']), bool)
    for k in range(5):
        review[A['fold'] == k] = a[f'{arm}.{k}.review.{name}'].astype(bool)
    return review


def test_reviewer_scenarios_rescore_the_identical_locked_actions(executed):
    ev = executed['recs']['reliability_evaluation']
    for arm in X.ARMS:
        A = executed['inp']['arms'][arm]
        y, d = A['y'], A['decision']
        for name, m in ev['arms'][arm]['policies'].items():
            review = _pooled_review(executed, arm, name)
            assert m['reviewed'] == int(review.sum())
            for (c, r) in X.SCENARIOS:
                assert m['loss'][X.scenario(c, r)] == float(RR.row_loss(y, d, review, c, RR.REVIEWERS[r]).mean())
            assert m['loss']['c0.25.perfect'] == pytest.approx(X.op.summary(y, d, ~review)['loss'], abs=1e-15)
            assert m['effective_recall'] == RR.effective_recall(y, d, review)
            assert m['review_inclusive_recall']['perfect'] == pytest.approx(
                (np.sum((d == 1) & (y == 1) & ~review) + np.sum(review & (y == 1))) / y.sum(), abs=1e-15)


def test_counterfactuals_and_their_issued_class_parts_reconcile(executed):
    ev = executed['recs']['reliability_evaluation']
    A = executed['inp']['arms']['glass']
    y, d, fold = A['y'], A['decision'], A['fold']
    for name, m in ev['arms']['glass']['policies'].items():
        review = _pooled_review(executed, 'glass', name)
        cf = m['counterfactuals']
        rejected = RR.auto_reject(d, review)
        assert cf['auto_reject']['loss'] == float(RR.row_loss(y, rejected, np.zeros(len(y), bool)).mean())
        for gain in (cf['auto_reject']['gain'], cf['band']['gain'], *cf['disabled']['gain'].values()):
            assert gain['pooled'] == pytest.approx(gain['issued_positive'] + gain['issued_negative'], abs=1e-12)
        banded = X.band(A['score'], np.asarray(A['cuts'])[fold], d, review, fold)
        for k in range(5):
            at = fold == k
            assert np.sum(banded[at] & (d[at] == 1)) == np.sum(review[at] & (d[at] == 1))
        assert np.array_equal(banded & (d == 0), review & (d == 0))


def test_every_locked_review_reports_composition_compliance_and_parts_per_fold_with_intervals(executed):
    ev = executed['recs']['reliability_evaluation']
    for arm in X.ARMS:
        A = executed['inp']['arms'][arm]
        y, d, fold = A['y'], A['decision'], A['fold']
        for name, m in ev['arms'][arm]['policies'].items():
            review = _pooled_review(executed, arm, name)
            for k, f in enumerate(m['folds']):
                at = fold == k
                r, yy, dd = review[at], y[at], d[at]
                sent = {s_: int(np.sum(r & (dd == a_) & (yy == b_))) for s_, (a_, b_) in X.SENT.items()}
                assert f['fold'] == k and f['reviewed'] == int(r.sum()) and f['sent'] == sent
                assert f['by_issued_class'] == dict(issued_positive=sent['tp'] + sent['fp'],
                                                    issued_negative=sent['fn'] + sent['tn'])
                assert f['by_true_class'] == dict(positive=sent['tp'] + sent['fn'], negative=sent['fp'] + sent['tn'])
                for budget in RR.CAPS.values():
                    cp, cq = RR.caps(yy, budget)
                    assert f['compliance'][str(budget)] == dict(caps=[cp, cq], within=bool(
                        sent['tp'] + sent['fn'] <= cp and sent['fp'] + sent['tn'] <= cq))
            assert {s_: sum(f['sent'][s_] for f in m['folds']) for s_ in X.SENT} == m['sent']
            for scope in ('auto_reject', 'band'):
                for part in ('pooled', 'issued_positive', 'issued_negative'):
                    assert sum(f['counterfactuals'][scope]['gain'][part] * f['rows'] for f in m['folds']) / len(y) == \
                        pytest.approx(m['counterfactuals'][scope]['gain'][part], abs=1e-15)
            values = [f['loss']['c0.5.specific_95'] for f in m['folds']]
            assert m['sd']['loss']['c0.5.specific_95'] == pytest.approx(np.std(values, ddof=1), abs=1e-15)
            assert {'reviewed', 'sent.fp', 'sent.fn', 'sent.tp', 'sent.tn', 'by_issued_class.issued_negative',
                    'part.auto_reject.issued_positive', 'part.band.issued_negative', 'gain.band',
                    'part.disabled.c0.1.equal_90.issued_negative', 'retained_risk'} <= set(m['intervals'])


def test_the_historical_procedure_locks_carry_their_counterfactuals_outside_the_family(executed):
    ev, fits = executed['recs']['reliability_evaluation'], executed['recs']['reliability_fits']
    A = executed['inp']['arms']['glass']
    y, d, fold = A['y'], A['decision'], A['fold']
    H = ev['arms']['glass']['historical_procedure']
    assert set(H) == {'raw', 'frozen', 'pooled', 'control', 'primary', 'native'}
    h = H['native']
    conf = np.abs(A['score'] - np.asarray(A['cuts'])[fold])
    keep = np.zeros(len(y), bool)
    for k, part in enumerate(fits['arms']['glass']['partitions']):
        keep[fold == k] = conf[fold == k] >= part['landscape']['native']['historical']['selected']['cut']
    m, none = h['operational'], np.zeros(len(y), bool)
    assert h['available'] and h['tier'].startswith('descriptive') and m['reviewed'] == int((~keep).sum())
    assert m['counterfactuals']['auto_reject']['loss'] == float(RR.row_loss(y, RR.auto_reject(d, ~keep), none).mean())
    assert m['counterfactuals']['disabled']['loss'] == float(RR.row_loss(y, d, none).mean())
    assert m['loss']['c0.25.perfect'] == pytest.approx(X.op.summary(y, d, keep)['loss'], abs=1e-15)
    for gain in (m['counterfactuals']['auto_reject']['gain'], m['counterfactuals']['band']['gain'],
                 *m['counterfactuals']['disabled']['gain'].values()):
        assert gain['pooled'] == pytest.approx(gain['issued_positive'] + gain['issued_negative'], abs=1e-12)
    assert len(m['folds']) == 5 and {'gain.auto_reject', 'gain.disabled.c0.25.perfect'} <= set(m['intervals'])
    for arm in X.ARMS:                              # no descriptive result enters the family or the promotion rule
        assert set(ev['arms'][arm]['promotion']['slots']) == ({'glass.review', 'glass.joint'} if arm == 'glass'
                                                              else {'blackbox.review'})
    assert not [k for k in executed['arrays'] if k.startswith('replicate.') and
                ('historical' in k or 'landscape' in k)]                    # intervals only: no archived replicates


def test_the_oracle_is_recomputed_on_the_actual_calls_and_reconciled_with_the_registered_bounds(executed):
    ev = executed['recs']['reliability_evaluation']
    for arm in X.ARMS:
        o = ev['arms'][arm]['oracle']
        assert all(b['reconciled'] for b in o['bounds'].values())
        A = executed['inp']['arms'][arm]
        full = S._counts(A['y'], A['decision'])
        assert o['full'] == full
        for name, rows in o['captured'].items():
            for c, row in rows.items():
                assert row['gain'] == ev['arms'][arm]['policies'][name]['counterfactuals']['disabled']['gain'][
                    X.scenario(float(c), 'perfect')]['pooled']
                assert row['capacity'] == str(RR.CAPS[X.POLICIES[arm][name][1]]) and row['negative_side']['consistent']
                assert row['interval'] is None or len(row['interval']) == 2


def _policy(y, d, review):
    return X.operational(y, d, review, review)


def test_captured_headroom_and_the_negative_side_bound_use_each_policys_own_capacity():
    """Errors far above both capacities: the 2% and 5% safeguarded oracles differ. The primary and control policies are
    measured against the 2% oracle and bound, the capacity sensitivity against the 5% ones; the unrestricted ratio is
    labelled descriptive."""
    rng = np.random.default_rng(7)
    n = 4000
    y = (rng.random(n) < .2).astype(int)
    d = np.where(rng.random(n) < .7, y, 1 - y).astype(np.int8)
    review = np.zeros(n, bool)
    review[np.flatnonzero((d == 0) & (y == 1))[:12]] = True                # twelve false negatives sent to review
    m = _policy(y, d, review)
    o, paths = X.oracle('glass', y, d, dict(primary=m, control=m, sensitivity=m), None)
    full = S._counts(y, d)
    for c in RR.REVIEW_COSTS:
        h = o['headroom'][str(c)]
        assert h['H_safe_primary']['headroom'] < h['H_safe_scenario']['headroom'] < h['H_unres']['headroom']
        for name, label, budget in (('primary', 'primary', '1/50'), ('control', 'primary', '1/50'),
                                    ('sensitivity', 'scenario', '1/20')):
            row = o['captured'][name][str(c)]
            cap_p, cap_q, _ = S._caps(full, S.BUDGETS[label])
            closed = ((2 - c) * min(full['fn'], cap_p) + (1 - c) * min(full['fp'], cap_q)) / n
            assert row['capacity'] == budget and row['denominator'] == f'H_safe_{label}'
            assert row['safeguarded'] == h[f'H_safe_{label}']['headroom'] == pytest.approx(closed, abs=1e-12)
            assert row['captured'] == row['gain'] / row['safeguarded']
            assert row['negative_side']['bound'] == min(full['fn'], cap_p) * (2 - c) / n
            assert row['negative_side']['capacity'] == budget and row['negative_side']['consistent']
            assert row['unrestricted']['denominator'] == 'H_unres' and row['unrestricted']['tier'].startswith('descr')
            assert o['bounds'][f'{c}.{label}']['capacity'] == budget and o['bounds'][f'{c}.{label}']['reconciled']
        assert o['captured']['sensitivity'][str(c)]['captured'] < o['captured']['primary'][str(c)]['captured']
    assert set(paths) == {'unrestricted', 'primary', 'scenario'}
    bad = copy.deepcopy(m)                                   # an issued-negative gain above the bound, within capacity
    bad['counterfactuals']['disabled']['gain']['c0.25.perfect']['issued_negative'] = 1.
    o, _ = X.oracle('glass', y, d, dict(primary=bad), None)
    assert not o['captured']['primary']['0.25']['negative_side']['consistent']
    assert X.integrity(dict(traces={}, oracle=o))['failures'] == ['oracle.negative_side']


def test_every_landscape_point_is_reported_from_fitting_local_locks(executed):
    ev, a = executed['recs']['reliability_evaluation'], executed['arrays']
    A = executed['inp']['arms']['glass']
    L = ev['arms']['glass']['landscape']
    assert len(L['grid']) == 122 and L['grids'] == dict(historical=91, supplementary=31)
    assert set(L['orderings']) == {'raw', 'frozen', 'pooled', 'control', 'primary', 'native'}
    native = L['orderings']['native']
    assert len(native['counts']) == len(native['failed']) == len(native['support']) == 122
    k, i = 2, 95                                                             # one fold, one supplementary point
    at = A['fold'] == k
    conf = np.abs(A['score'][at] - A['cuts'][k])
    keep = conf >= a[f'glass.{k}.landscape.native.cuts'][i]
    s = X.op.summary(A['y'][at], A['decision'][at], keep)
    total = np.zeros(4, int)
    for f in range(5):
        atf = A['fold'] == f
        kf = np.abs(A['score'][atf] - A['cuts'][f]) >= a[f'glass.{f}.landscape.native.cuts'][i]
        sf = X.op.summary(A['y'][atf], A['decision'][atf], kf)
        total += [sf['tp'], sf['fp'], sf['fn'], sf['tn']]
    assert native['counts'][i] == total.tolist() and s['kept'] <= at.sum()
    assert L['pr45']['available'] is False and 'synthetic' in L['pr45']['status']


def test_the_landscape_reports_coverage_references_and_its_registered_comparisons(executed):
    ev, a = executed['recs']['reliability_evaluation'], executed['arrays']
    fits = executed['recs']['reliability_fits']['arms']['glass']['partitions']
    A = executed['inp']['arms']['glass']
    y, d, fold, N = A['y'], A['decision'], A['fold'], len(A['y'])
    L = ev['arms']['glass']['landscape']
    g = np.array([float(x) for x in X.LANDSCAPE])
    assert L['diagnostic'] == (g < .5).tolist() and set(L['rules']) >= {'same_g', 'evaluation_matched', 'references'}
    native = L['orderings']['native']
    for k, part in enumerate(fits):                                   # requested and achieved on the selection rows
        cuts = [part['calls']['receipts']['outer'][str(j)]['cut'] for j in RR.FOLDS]
        inner = np.abs(A['score'][fold != k] - np.asarray(cuts)[A['inner'][k]])
        locks = a[f'glass.{k}.landscape.native.cuts']
        sel = part['landscape']['native']['selection']
        assert sel == dict(rows=len(inner), retained=[int(np.sum(inner >= c)) for c in locks])
        assert np.all(np.asarray(sel['retained']) >= np.ceil(g * len(inner) - 1e-9))     # whole tie groups
    cov = native['coverage']
    assert np.allclose(cov['selection']['deviation'], np.asarray(cov['selection']['pooled']) - g, atol=1e-15)
    assert np.allclose(cov['evaluation']['pooled'], np.asarray(native['counts']).sum(1) / N, atol=1e-15)
    assert np.allclose(cov['evaluation']['deviation'], np.asarray(cov['evaluation']['pooled']) - g, atol=1e-15)
    per = np.asarray(native['fold_counts'])
    for i in range(len(g)):                                     # diagnostic points need 20 retained rows per class
        kept = [(per[k, i, 0] + per[k, i, 2], per[k, i, 1] + per[k, i, 3]) for k in range(5)]
        if g[i] < .5:
            assert native['support'][i] == all(min(p_, q_) >= 20 for p_, q_ in kept)
    conf_n = np.abs(A['score'] - np.asarray(A['cuts'])[fold])
    eta = np.zeros(N)
    for k in range(5):
        eta[fold == k] = a[f'glass.{k}.outer.primary.eta']
    conf_p = X.confidence(expit(eta), d)
    i = int(np.flatnonzero(g == .95)[0])
    keep_n, keep_p = np.zeros(N, bool), np.zeros(N, bool)
    for k in range(5):
        at = fold == k
        keep_n[at] = conf_n[at] >= a[f'glass.{k}.landscape.native.cuts'][i]
        keep_p[at] = conf_p[at] >= a[f'glass.{k}.landscape.primary.cuts'][i]
    comp = L['comparisons']['primary']
    same, em = comp['same_g'], comp['evaluation_matched']
    assert same['benefit'][i] == pytest.approx((S.row_loss(y, d, keep_n) - S.row_loss(y, d, keep_p)).mean(), abs=1e-15)
    assert same['coverage']['gap'][i] == pytest.approx(keep_p.mean() - keep_n.mean(), abs=1e-15)
    assert len(same['intervals'][i]) == 2 and same['intervals'][0] is None and len(same['folds'][i]) == 5
    matched = X.matched_coverage(fold, conf_p, keep_n)
    assert em['retained']['ordering'][i] == [int(matched[fold == k].sum()) for k in range(5)]
    assert em['residual'][i] == [int(matched[fold == k].sum() - keep_n[fold == k].sum()) for k in range(5)]
    assert em['benefit'][i] == pytest.approx((S.row_loss(y, d, keep_n) - S.row_loss(y, d, matched)).mean(), abs=1e-15)
    assert (em['tier'], em['label']) == ('descriptive_frontier', 'evaluation-matched')
    m_ = N - sum(native['counts'][i])
    full = S._counts(y, d)
    refs = native['references']
    assert refs['random']['0.25'][i] == S._loss(S._random(full, m_, N), m_, N, .25)
    oracle = S._oracle(y, d, m_, full)['retained']
    assert refs['oracle']['unrestricted']['loss']['0.25'][i] == S._loss(oracle, m_, N, .25)
    assert refs['oracle']['primary']['capacity'] == '1/50' and refs['oracle']['scenario']['capacity'] == '1/20'
    assert len(native['partial_aurc']['folds']['high_coverage']) == 5 and 'correctness_auroc' in native['quality']
    counts = np.zeros((100, 4), np.int64)                    # a PR 45 landscape equal to the native ordering's points
    counts[[int(x * 100) - 1 for x in S.GRID]] = per.sum(0)[:len(S.GRID)]
    out = X.landscape('glass', A, y, executed['recs']['reliability_fits']['arms']['glass'], a, dict(native=conf_n),
                      dict(landscape=dict(glass=counts), landscape_status='synthetic read'), None, X.Draws(y, fold))
    assert out['pr45']['available'] and not np.any(out['pr45']['comparisons']['native']['benefit'])
    assert out['orderings']['native']['references']['oracle'] == dict(available=False)


def test_traces_are_exact_unavailable_by_registered_disposition_or_failed(executed):
    ev, a = executed['recs']['reliability_evaluation'], executed['arrays']
    events = [*executed['recs']['reliability_reproduction']['journal'],
              *executed['recs']['reliability_fits']['ledger']['events']]
    for arm in X.ARMS:
        for name in X.TRACED[arm]:
            t = ev['arms'][arm]['traces'][name]
            assert t['state'] == 'exact' and t['counts'] == dict(exact=5, unavailable=0, failed=0)
    fits_arm = executed['recs']['reliability_fits']['arms']['glass']
    A = executed['inp']['arms']['glass']
    for field in ('delta', 'q', 'review'):
        bad = dict(a)
        key = f'glass.3.trace.primary.{field}'
        bad[key] = a[key].copy()
        bad[key][4] = bad[key][4] + 1 if field == 'review' else bad[key][4] * (1 + 1e-12) + 1e-15
        out = X.traces('glass', A, fits_arm, events, bad)['primary']
        assert out['state'] == 'failed' and out['partitions'][3]['state'] == 'failed' and out['counts']['failed'] == 1
        assert field in out['partitions'][3]['mismatched']
    out = X.traces('glass', A, fits_arm, events, {k: v for k, v in a.items() if k != 'glass.3.trace.primary.q'})
    assert out['primary']['partitions'][3] == dict(partition=3, policy=fits_arm['partitions'][3]['policies'][
        'primary']['status'], state='failed', reason='a selected policy without its complete trace')
    relocked = copy.deepcopy(fits_arm)
    relocked['partitions'][1]['traces']['control']['lock'] = '0' * 64
    assert X.traces('glass', A, relocked, events, a)['control']['partitions'][1]['mismatched'] == ['lock']
    lost = [e for e in events if not (e['arm'] == 'glass' and e['partition'] == 4 and e['key'] == 'control.outer')]
    row = X.traces('glass', A, fits_arm, lost, a)['primary']['partitions'][4]
    assert row['state'] == 'failed' and row['reason'].startswith('KeyError')
    stopped = copy.deepcopy(fits_arm)                          # failures.cap: a registered disposition, never a failure
    stopped['partitions'][2] = dict(partition=2, status='unavailable', reason='stopped: fit time cap')
    out = X.traces('glass', A, stopped, events, a)['primary']
    assert out['state'] == 'unavailable' and out['counts'] == dict(exact=4, unavailable=1, failed=0)
    assert out['partitions'][2] == dict(partition=2, state='unavailable', disposition='partition unavailable',
                                        reason='stopped: fit time cap')


def _sealed(executed):
    recs = executed['recs']
    return dict(recs['reliability_fits'], reproduction_journal=recs['reliability_reproduction']['journal'])


def test_a_reconstruction_failure_blocks_only_its_arms_handoff_and_fails_verification(executed, monkeypatch):
    monkeypatch.setattr(S, 'REPLICATES', REPLICATES)
    a = dict(executed['arrays'])
    key = 'glass.1.trace.control.eta'
    a[key] = a[key].copy()
    a[key][0] = np.nextafter(a[key][0], np.inf)                            # one ulp on one traced row
    body, _, hand = X.evaluate_phase(executed['inp'], _sealed(executed), a)
    g, sealed = body['arms']['glass'], executed['recs']['reliability_evaluation']['arms']['glass']
    assert g['traces']['control']['partitions'][1]['state'] == 'failed' and g['integrity']['failures'] == [
        'trace.control']
    assert body['scientific_verification']['status'] == hand['scientific_verification']['status'] == 'failed'
    assert body['scientific_verification']['failures'] == ['glass.trace.control']
    gh, bh = hand['arms']['glass'], hand['arms']['blackbox']
    assert gh['promotion']['decision'] == 'blocked: scientific verification failed (trace.control)'
    assert gh['candidate'] is None and gh['promotion']['actionable'] is False and gh['obligation']
    assert gh['fallback'] == 'B at its matched cuts (full coverage)'
    assert gh['scientific_verification'] == dict(status='failed', failures=['trace.control'])
    assert bh['promotion']['actionable'] and body['arms']['blackbox']['integrity']['status'] == 'passed'
    assert g['promotion'] == sealed['promotion'] and g['labels'] == sealed['labels']     # no endpoint or family change
    assert {k: c['family']['verdict'] for k, c in g['contrasts'].items()} == {
        k: c['family']['verdict'] for k, c in sealed['contrasts'].items()}


def test_an_oracle_that_does_not_reconcile_blocks_its_arm(executed, monkeypatch):
    monkeypatch.setattr(S, 'REPLICATES', REPLICATES)
    A = executed['inp']['arms']['blackbox']
    o, _ = X.oracle('blackbox', A['y'], A['decision'], {}, None)
    recorded = {c: {k: dict(headroom=v['headroom']) for k, v in h.items()} for c, h in o['headroom'].items()}
    body, _, hand = X.evaluate_phase(dict(executed['inp'], step2b_headroom=recorded), _sealed(executed),
                                     executed['arrays'])
    assert body['arms']['blackbox']['integrity']['checks']['oracle.step2b']['state'] == 'passed'
    assert body['scientific_verification']['status'] == 'passed'
    recorded['0.25']['H_safe_primary']['headroom'] += 1e-9                # the Step 2B record disagrees
    body, _, hand = X.evaluate_phase(dict(executed['inp'], step2b_headroom=recorded), _sealed(executed),
                                     executed['arrays'])
    assert body['arms']['blackbox']['integrity']['failures'] == ['oracle.step2b']
    assert hand['arms']['blackbox']['promotion']['decision'].startswith('blocked') and not hand['arms']['blackbox'][
        'promotion']['actionable']
    assert body['arms']['glass']['integrity']['status'] == 'passed' and hand['arms']['glass']['promotion'][
        'actionable']
    real = S._headroom                                          # a safeguarded path that disagrees with its bound

    def off(path, full, N, c):
        h = real(path, full, N, c)
        return dict(h, headroom=h['headroom'] + (1e-9 if len(path) < N // 2 else 0.))
    monkeypatch.setattr(S, '_headroom', off)
    body, _, hand = X.evaluate_phase(executed['inp'], _sealed(executed), executed['arrays'])
    for arm in X.ARMS:
        assert body['arms'][arm]['integrity']['failures'] == ['oracle.bounds']
        assert hand['arms'][arm]['candidate'] is None and not hand['arms'][arm]['promotion']['actionable']


def test_the_prediction_only_contrast_is_re_reported_not_re_tested(executed):
    po = executed['recs']['reliability_evaluation']['arms']['glass']['prediction_only']
    assert po['reconciled'] and po['state'] == 'passed' and 'family' not in po
    assert po['recorded'] == executed['inp']['prediction_only']
    A = executed['inp']['arms']['glass']
    off = dict(executed['inp']['prediction_only'], gap=np.nextafter(executed['inp']['prediction_only']['gap'], 1.))
    assert X.prediction_only(A, A['y'], off)['state'] == 'failed'


# --------------------------------------------------------------------------- replay
def test_verify_replays_every_digest_without_any_fit(executed, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('a fit ran during verify')
    monkeypatch.setattr(X.RR, 'fit_control', forbidden)
    monkeypatch.setattr(X.RR, 'fit_regions', forbidden)
    monkeypatch.setattr(X.pred.comp.FORMULA, 'fit', forbidden)
    monkeypatch.setattr(X.pred.n.MetaXGB, 'fit', forbidden)
    monkeypatch.setattr(S, 'REPLICATES', REPLICATES)
    out = X.verify(executed['run'], executed['root'], inp=executed['inp'])
    assert out['replayed'] and out['records'] == {n: executed['recs'][n]['content_sha256'] for n in executed['recs']}
    assert out['scientific'] == dict(status='passed', arms=dict(glass='passed', blackbox='passed'), failures=[])


def test_a_failure_that_replays_exactly_still_fails_scientific_verification(tmp_path, monkeypatch):
    """The sealed prediction-only contrast disagrees with the sealed arrays by 1e-12: the run seals the failure, blocks
    the GLASS handoff only, and --verify reproduces every digest yet still reports the failure and exits 3."""
    inp = _inputs(n=2000, seed=8)
    inp['prediction_only'] = dict(inp['prediction_only'], benefit=inp['prediction_only']['benefit'] + 1e-12)
    out = _execute(tmp_path, inp, monkeypatch)
    ev, hand = out['recs']['reliability_evaluation'], out['recs']['reliability_handoff']
    assert ev['arms']['glass']['prediction_only']['state'] == 'failed'
    assert ev['scientific_verification']['failures'] == ['glass.prediction_only']
    assert hand['arms']['glass']['promotion']['decision'] == 'blocked: scientific verification failed (prediction_only)'
    assert hand['arms']['blackbox']['scientific_verification']['status'] == 'passed'
    result = X.verify(out['run'], tmp_path, inp=inp)
    assert result['replayed'] and result['scientific'] == dict(status='failed', failures=['glass.prediction_only'],
                                                               arms=dict(glass='failed', blackbox='passed'))
    monkeypatch.setattr(X, 'ROOT', tmp_path)
    monkeypatch.setattr(X, 'authenticated', lambda root, logs: inp)
    assert X.main(['--verify', out['run']]) == X.SCIENTIFIC_FAILURE == 3
    assert X.main(['--authenticate', out['run']]) == X.main(['--summary', out['run']]) == 0
    assert X.authenticate(out['run'], tmp_path)['scientific_recorded'] == 'failed'
    assert X.summary(out['run'], tmp_path)['arms']['glass']['handoff'].startswith('blocked')


def test_a_time_cap_stops_only_the_affected_fits_records_its_scope_and_replays(tmp_path, monkeypatch):
    """A deterministic counter (+4 s per reading) reaches GLASS's 1,800 s fit cap during construction: no further GLASS
    fit is launched, the stop and its partition are recorded, the remaining partitions carry the stop disposition,
    the slots are inconclusive, and verify replays the stop where it occurred."""
    ticks = [0]

    def clock():
        ticks[0] += 1
        return 5e5 + 4. * ticks[0]
    inp = _inputs(n=2000, seed=6)
    out = _execute(tmp_path, inp, monkeypatch, clock=clock)
    fits, ev = out['recs']['reliability_fits'], out['recs']['reliability_evaluation']
    stopped = [a for a in X.ARMS if fits['arms'][a]['status'] == 'stopped']
    assert stopped and all('time cap' in fits['arms'][a]['stop']['reason'] for a in stopped)
    for arm in stopped:
        k = fits['arms'][arm]['stop']['partition']
        assert all(p['status'] == 'unavailable' and p['reason'].startswith('stopped')
                   for p in fits['arms'][arm]['partitions'][k:])
        assert fits['ledger']['arms'][arm]['stopped'] == 1
        assert ev['arms'][arm]['contrasts'][f'{arm}.review']['family']['verdict'] == 'inconclusive: unavailable'
        rows = ev['arms'][arm]['traces']['primary']['partitions']
        assert all(r['state'] == 'unavailable' for r in rows[k:]) and ev['arms'][arm]['integrity']['status'] == 'passed'
    monkeypatch.setattr(S, 'REPLICATES', REPLICATES)
    result = X.verify(out['run'], tmp_path, inp=inp)
    assert result['replayed'] and result['scientific']['status'] == 'passed'


def test_verify_detects_changed_inputs_and_archive(executed, monkeypatch, tmp_path):
    monkeypatch.setattr(S, 'REPLICATES', REPLICATES)
    inp = dict(executed['inp'], arms=dict(executed['inp']['arms']))
    glass = dict(inp['arms']['glass'], score=inp['arms']['glass']['score'].copy())
    row = np.flatnonzero(glass['fold'] != 0)[3]
    glass['score'][row] = np.nextafter(glass['score'][row], 1.)            # one ulp on one fitting row
    inp['arms']['glass'] = glass
    with pytest.raises(ValueError):
        X.verify(executed['run'], executed['root'], inp=inp)
    root = tmp_path / 'copy'
    shutil.copytree(Path(executed['root']) / executed['run'], root / executed['run'])
    path = root / executed['run'] / X.PREDICTIONS
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    arrays['blackbox.2.review.primary'] = 1 - arrays['blackbox.2.review.primary']
    path.unlink()
    with open(path, 'xb') as fh:
        np.savez_compressed(fh, **arrays)
    with pytest.raises(ValueError, match='archive mismatch'):
        X.authenticate(executed['run'], root)


def test_the_draws_keep_quarter_multiples_exact_and_everything_else_float64():
    rng = np.random.default_rng(2)
    n = 500
    y, fold = (rng.random(n) < .3).astype(int), rng.integers(0, 5, n)
    quarter, real = rng.integers(-8, 9, n) / 4, rng.normal(size=n) / 10
    draws = X.Draws(y, fold)
    draws.add('quarter', quarter)
    draws.add('real', real)
    reps = draws.run()
    assert set(draws.boot.columns) == {'quarter'} and set(draws.boot.functions) == {'real'}
    from stage1_calibration.evidence import stratified_row_weights
    W = np.asarray([w.copy() for _, w in zip(range(3), stratified_row_weights(y, fold, S.REPLICATES, S.SEED))])
    assert np.array_equal(reps['quarter'][:3], W @ quarter) and np.allclose(reps['real'][:3], W @ real, atol=1e-12)
