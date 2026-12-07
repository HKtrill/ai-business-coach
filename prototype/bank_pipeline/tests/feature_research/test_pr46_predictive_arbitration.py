"""PR 46 Commit 3, Step 3B: execution boundaries of the registered predictive arbitration.

A synthetic boundary with the shape ``stage_value_inputs.read_boundary`` returns stands in for the authenticated
training rows, so no model artifact, prediction archive or test row is read. Only the accepted Step 3A record check
reads tracked records. Bootstrap draws are reduced for speed. The registration, chains, components and fit tree are
the accepted ones.
"""
import copy
import json
from math import inf
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.metrics import average_precision_score

from feature_research import anchored_fusion as A, arbiter_landscape as land, predictive_arbitration as X
from feature_research import predictive_registration as P, stage4_nested as nested, stage_value as S
from feature_research import stage_value_inputs as V


# --------------------------------------------------------------------------- synthetic boundary
def _view(n=2500, seed=0, flip_fold=None):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    y = (rng.random(n) < expit(-2.2 + 1.4 * s)).astype(int)
    fold = rng.integers(0, 5, n)
    if flip_fold is not None:                               # only the labels of one outer fold differ
        y = np.where(fold == flip_fold, 1 - y, y)
    route = rng.choice(np.array(['pass1', 'pass2', 'uncertain']), size=n, p=[.5, .1, .4])
    base = np.full(n, .11)
    rate = np.where(route == 'pass1', expit(-1.5 + .5 * s), expit(.5 + .5 * s))
    score = np.where(route == 'pass1', rate * base, np.where(route == 'pass2', base + rate * (1 - base), base))
    index = pd.Index(np.arange(10, 10 + n), name='row_id')
    tables, streams = {}, {}
    for arm, shift in (('glass', 0.), ('blackbox', .2)):
        tables[arm] = pd.DataFrame(dict(
            y=y, stage1_fold=fold, stage2_fold=fold, stage3_fold=fold,
            stage1_proba=expit(-2.2 + .7 * s + .9 * rng.normal(size=n)), route=route,
            router_confidence=np.abs(rate - .5), router_score=score, router_base_rate=base,
            stage3_raw=expit(.4 + (1.2 + shift) * s + .4 * rng.normal(size=n)),
            stage3_proba=np.round(expit(-2.2 + (1.1 + shift) * s + .2 * rng.normal(size=n)), 2)), index=index)
        for name in land.CANDIDATES[arm]:
            rank = expit(-2.2 + s + .8 * rng.normal(size=n))
            streams[f'{arm}.{name}'] = dict(decision=(rank >= .2).astype('i1'), ranking=rank,
                                            confidence=np.abs(rank - .2))
    outer, inner = nested.nested_folds(tables)
    inner_view = {}
    for k in range(5):
        fit = outer != k
        inner_view[k] = dict(row=index.to_numpy()[fit], label=y[fit], fold=inner[k])
        for arm in tables:
            inner_view[k][arm] = (rng.random(fit.sum()) < np.where(y[fit] == 1, .69, .2)).astype('i1')
    boundary = dict(
        stage4=dict(voter_cuts={a: [dict(stage1=.085, stage3=.073)] * 5 for a in tables},
                    adopted={a: dict(effective_recall=.69 if a == 'glass' else .62) for a in tables},
                    streams={k: dict(probability=k.endswith('linear')) for k in streams}),
        production_thresholds={a: dict(stage1=dict(cut=.1), stage3=dict(cut=.5)) for a in tables},
        bound=dict(seal=dict(record='c3_20261202_013515/predictive_seal', content_sha256='synthetic')),
        producers=dict(tables_sha256={a: 'synthetic-' + a for a in tables}))
    return SimpleNamespace(tables=tables, outer_fold=outer, inner=inner_view, streams=streams, boundary=boundary)


def _seal():
    cfg = dict(ebm=.073, lr=.085, weights=dict(ebm=.35, glass=.30, lr=.35))
    return dict(folds={f'{arm}.{k}': dict(locks=dict(
        formula=dict(configurations=[cfg] * 4, cut=None), normalized=dict(configurations=[cfg] * 4, cut=None),
        linear=dict(inner_key='l0.01_w0_s0_r0.inner'), meta=dict(params=dict(n_estimators=150, max_depth=2), cut=.5)))
        for arm in ('glass', 'blackbox') for k in range(5)})


def _inputs(n=2500, seed=0, flip_fold=None):
    view = _view(n, seed, flip_fold)
    y = view.tables['glass'].y.to_numpy()
    step2b = dict(stage_value=dict(arms={a: dict(targets=S.arm_data(view, a)['targets']) for a in view.tables}))
    data = X.arm_inputs(view, step2b, expected=dict(train_rows=n, train_positives=int(y.sum())))
    linear = {f'{a}.{k}': np.asarray(view.streams[f'{a}.linear']['ranking'])[view.outer_fold != k]
              for a in view.tables for k in range(5)}
    return dict(p=P.registration(), step3a=None, view=view, data=data, seal=_seal(), linear=linear,
                linear_status={key: 'authenticated' for key in linear})


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(S, 'REPLICATES', 300)
    monkeypatch.setattr(S, 'CHUNK', 100)


@pytest.fixture(scope='module')
def inp():
    return _inputs()


# --------------------------------------------------------------------------- authentication
def test_the_accepted_step3a_record_is_pinned_and_verified():
    saved = X.step3a()
    assert saved['run']['run_id'] == X.STEP3A['run'] and saved['content_sha256'] == X.STEP3A['content_sha256']
    assert saved['registration']['canonical_sha256'] == P.REGISTRATION_SHA256


# --------------------------------------------------------------------------- end to end
def test_end_to_end_run_seals_authenticates_and_replays_without_refitting(tmp_path, quick, inp, monkeypatch, capsys):
    run_id, digests = X.run(root=tmp_path, inp=inp)
    assert sorted(digests) == sorted((*X.RECORDS, X.FIT_RUNTIME))
    auth = X.authenticate(run_id, root=tmp_path)
    assert auth['execution_complete'] and auth['authenticated'] and not auth['replayed']
    assert auth['archives']['predictions'] > 0 and auth['archives']['evaluation'] > 0
    fits = X.records.read_run_record(run_id, 'arbitration_fits', root=tmp_path)
    tree = inp['p']['budget']['tree']
    for arm in X.ARMS:
        parts = fits['arms'][arm]['partitions']
        anchor_only = sum(part['selected'] == 'inf' for part in parts)
        assert fits['ledger']['charged'][arm] == tree[arm]['total'] - anchor_only
        assert fits['ledger']['cache_hits'][arm] == 15 + anchor_only            # F inner reuse + F outer reuse
        assert fits['ledger']['failed'][arm] == 0
        for comp, c in fits['ledger']['components'][arm].items():
            assert c['inner'] <= tree[arm][comp]['inner'] and c['outer'] <= tree[arm][comp]['outer']
    calls = []
    monkeypatch.setattr(A, 'fit', lambda *a, **k: calls.append(1))            # replay must never fit
    replay = X.verify(run_id, root=tmp_path, inp=inp)
    assert replay['execution_complete'] and replay['replayed'] and not calls
    ev = X.records.read_run_record(run_id, 'arbitration_evaluation', root=tmp_path)
    runtime = X.records.read_run_record(run_id, X.RUNTIME, root=tmp_path)
    for arm in X.ARMS:                                     # the recall gap is the signed pooled difference
        a = ev['arms'][arm]
        c_recall = a['metrics']['C']['matched']['whole']['effective_recall']
        r_recall = a['metrics']['R']['native']['whole']['effective_recall']
        assert a['contrasts']['A.loss']['gap'] == c_recall - r_recall
        assert a['contrasts']['A.ap']['gap'] == 0
        timed = runtime['inference'][arm]                  # each partition's own locked procedure is timed
        assert [b['member'] for b in timed['B']] == [c['s_ap'] for c in a['simple_reference']['choices']]
        assert [c['partition'] for c in timed['C']] == list(range(5))
    monkeypatch.setattr(X, 'ROOT', tmp_path)                                 # the JSON lines the wrapper reads
    X.main(['--authenticate', run_id])
    X.main(['--summary', run_id])
    auth, result = (json.loads(line) for line in capsys.readouterr().out.splitlines()[-2:])
    assert not auth['replayed'] and result['run'] == run_id and result['execution_complete']
    assert not result['bootstrap_stops'] and all(result['arms'][arm]['f_integrity']['holds'] for arm in X.ARMS)


def test_outer_labels_never_reach_fits_cuts_or_locks(inp):
    flipped = _inputs(flip_fold=0)
    first, arrays1, _ = X.fit_phase(inp, perf_counter())
    second, arrays2, _ = X.fit_phase(flipped, perf_counter())
    at = inp['data']['glass']['fold'] == 0
    for arm in X.ARMS:
        a, b = first[arm]['partitions'][0], second[arm]['partitions'][0]
        assert a['screen'] == b['screen'] and a['selected'] == b['selected']
        for comp in a['components']:
            assert a['components'][comp]['locks'] == b['components'][comp]['locks']
            assert a['components'][comp]['matching'] == b['components'][comp]['matching']
        ra, rb = first[arm]['references'], second[arm]['references']
        assert ra['simple_reference']['choices'][0] == rb['simple_reference']['choices'][0]
        assert all(ra['matching'][m][0] == rb['matching'][m][0] for m in ra['matching'])
        assert ra['linear'][0] == rb['linear'][0]
        for key in (f'{arm}.B.decision', f'{arm}.S_L.decision', f'{arm}.linear.matched', f'{arm}.C.outer.matched'):
            assert np.array_equal(arrays1[key][at], arrays2[key][at])
        assert first[arm]['partitions'][1]['screen'] != second[arm]['partitions'][1]['screen']   # fold 0 is fitted


def test_transforms_and_cuts_are_fitting_local(inp):
    arms, arrays, _ = X.fit_phase(inp, perf_counter())
    data = inp['data']['glass']
    assert arms['glass']['stop'] is None
    assert [part['partition'] for part in arms['glass']['partitions']] == [0, 1, 2, 3, 4]
    for part in arms['glass']['partitions']:
        k, c = part['partition'], part['components']['C']
        fit = data['fold'] != k
        rows, y_fit = data['table'][fit], data['y'][fit]
        model = X.model_from(c['model'])
        if model.kind == 'fusion':
            assert model.transform == A.fit_transform(A.inputs(rows, 'stage3_raw'))
        eta = arrays[f'glass.{k}.C.inner.{part["selected"]}.eta']
        assert c['matching'] == V.matched_cut(expit(eta), y_fit, data['targets'][k])
        assert c['locks']['matched']['cut'] == c['matching']['cut']


def test_selection_follows_the_inner_objective_and_ties_go_to_the_larger_lam():
    screen = {'inf': dict(available=True, ap=.40), '1.0': dict(available=True, ap=.41),
              '0.1': dict(available=True, ap=.41 + 1e-13), '0.01': dict(available=False, ap=None)}
    assert X.choose(screen) == '1.0'
    screen['0.1']['ap'] = .412
    assert X.choose(screen) == '0.1'
    assert X.choose({n: dict(available=False, ap=None) for n in screen}) is None


# --------------------------------------------------------------------------- ledger, failures and stops
def test_the_ledger_reuses_by_identity_charges_failures_and_never_retries(inp, monkeypatch):
    rows, y = inp['data']['glass']['table'], inp['data']['glass']['y']
    budget = P.registration()['budget']
    ledger = X.Ledger(dict(budget, caps=dict(glass=3, blackbox=3)), perf_counter())
    ledger.begin('glass')
    first = ledger.fit('glass', 'a', rows, y, 'stage3_raw', inf)
    assert ledger.fit('glass', 'b', rows.assign(stage1_proba=.5), y, 'stage3_raw', inf) is first   # exact reuse
    monkeypatch.setattr(A, 'fit', lambda *a, **k: (_ for _ in ()).throw(A.FitFailure('synthetic')))
    assert ledger.fit('glass', 'c', rows, y, 'stage3_raw', .1) is None
    assert ledger.fit('glass', 'd', rows, y, 'stage3_raw', .1) is None                              # no retry
    record = ledger.record()
    assert record['charged']['glass'] == 2 and record['cache_hits']['glass'] == 2 and record['failed']['glass'] == 1
    ledger.fit('glass', 'e', rows, y, 'stage3_raw', 1.)
    with pytest.raises(X.Stopped, match='fit cap'):
        ledger.fit('glass', 'f', rows, y, 'stage3_raw', .01)


def test_time_caps_count_from_the_run_start_whatever_the_counter_origin(inp, monkeypatch):
    """perf_counter has an arbitrary origin (on Windows it can be days of uptime): only elapsed time may count."""
    real, offset = X.perf_counter, [1e9]
    monkeypatch.setattr(X, 'perf_counter', lambda: real() + offset[0])
    arms, _, _ = X.fit_phase(inp, X.perf_counter())                       # a large origin is not elapsed time
    assert all(arms[arm]['stop'] is None and len(arms[arm]['partitions']) == 5 for arm in X.ARMS)
    budget, rows, y = P.registration()['budget'], inp['data']['glass']['table'], inp['data']['glass']['y']
    ledger = X.Ledger(budget, X.perf_counter())
    ledger.begin('glass')
    assert ledger.fit('glass', 'a', rows, y, 'stage3_raw', inf) is not None
    offset[0] += budget['seconds']['fits_per_arm'] + 1                    # the arm's 1,800 s have passed
    with pytest.raises(X.Stopped, match='glass: fit time cap 1800 s'):
        ledger.fit('glass', 'b', rows, y, 'stage3_raw', 1.)
    late = X.Ledger(budget, X.perf_counter() - budget['seconds']['total'] - 1)   # the run began 7,201 s ago
    late.begin('blackbox')
    with pytest.raises(X.Stopped, match='total time cap 7200 s'):
        late.fit('blackbox', 'c', rows, y, 'stage3_proba', inf)


def test_failures_and_cap_stops_are_recorded_with_their_scope(tmp_path, quick, monkeypatch):
    inp = _inputs()
    real = A.fit

    def failing(rows, y, anchor, lam):
        if lam == .01:
            raise A.FitFailure('synthetic failure of one spec')
        return real(rows, y, anchor, lam)
    monkeypatch.setattr(A, 'fit', failing)
    inp['p'] = copy.deepcopy(inp['p'])
    inp['p']['budget']['caps']['blackbox'] = 30                 # stops OPAQUE inside partition 2
    run_id, _ = X.run(root=tmp_path, inp=inp)
    fits = X.records.read_run_record(run_id, 'arbitration_fits', root=tmp_path)
    assert len(fits['arms']['glass']['partitions']) == 5 and fits['arms']['glass']['stop'] is None
    assert all(part['screen']['0.01']['failed'] == [0, 1, 2] and part['selected'] != '0.01'
               for part in fits['arms']['glass']['partitions'])
    stop = fits['arms']['blackbox']['stop']
    assert stop and 'fit cap 30' in stop['reason'] and not fits['complete']
    k = stop['partition']
    assert len(fits['arms']['blackbox']['partitions']) == k and fits['ledger']['charged']['blackbox'] == 30
    assert not any(key.startswith(f'blackbox.{k}.') for key in fits['archive']['arrays'])    # nothing partial kept
    with np.load(tmp_path / run_id / X.PREDICTIONS) as z:
        eta, fold = z['blackbox.C.outer.eta'], inp['data']['blackbox']['fold']
    assert np.isfinite(eta[fold < k]).all() and np.isnan(eta[fold >= k]).all()
    ev = X.records.read_run_record(run_id, 'arbitration_evaluation', root=tmp_path)
    assert ev['arms']['blackbox']['contrasts']['A.ap']['family']['verdict'] == 'inconclusive: unavailable'
    assert ev['arms']['blackbox']['carry']['step'] in (2, 4) and not ev['complete']
    assert X.verify(run_id, root=tmp_path, inp=inp)['execution_complete'] is False
    with np.load(tmp_path / run_id / X.PREDICTIONS) as z:                 # the stopped partitions stay sentinels
        arrays = {key: z[key] for key in z.files}
    filled = dict(arrays, **{'blackbox.C.outer.native': arrays['blackbox.C.outer.native'].copy()})
    filled['blackbox.C.outer.native'][fold >= k] = 0
    _rejects(inp, fits, filled, 'blackbox.C: archived outer native')
    unstopped = copy.deepcopy(fits)
    unstopped['arms']['blackbox']['stop'] = None
    _rejects(inp, unstopped, arrays, 'blackbox: partitions and stop')
    excused = copy.deepcopy(fits)
    excused['arms']['blackbox']['stop']['reason'] = 'blackbox: operator stop'
    _rejects(inp, excused, arrays, 'blackbox: an unregistered stop')


def test_a_failed_outer_refit_leaves_its_component_unavailable_and_the_run_complete(tmp_path, quick, monkeypatch):
    inp, real = _inputs(), A.fit

    def failing(rows, y, anchor, lam):                       # every outer refit on the calibrated anchor fails
        if anchor == 'stage3_proba' and len(rows) > 1800:
            raise A.FitFailure('synthetic outer failure')
        return real(rows, y, anchor, lam)
    monkeypatch.setattr(A, 'fit', failing)
    run_id, _ = X.run(root=tmp_path, inp=inp)
    fits = X.records.read_run_record(run_id, 'arbitration_fits', root=tmp_path)
    glass, opaque = fits['arms']['glass']['partitions'], fits['arms']['blackbox']['partitions']
    assert len(glass) == len(opaque) == 5
    assert all(part['components']['C']['available'] and not part['components']['A0']['available'] for part in glass)
    assert not any(part['components'][c]['available'] for part in opaque for c in ('C', 'F'))
    assert fits['complete'] and fits['ledger']['failed']['glass'] == 5        # charged once each, never retried
    ev = X.records.read_run_record(run_id, 'arbitration_evaluation', root=tmp_path)
    assert ev['complete'] and ev['arms']['glass']['contrasts']['C vs A0 (ap)']['family']['verdict'] == \
        'inconclusive: unavailable' and not ev['arms']['glass']['labels']['new_evidence']
    assert ev['arms']['blackbox']['contrasts']['A.ap']['family']['verdict'] == 'inconclusive: unavailable'
    assert ev['arms']['blackbox']['carry']['classifier'] != 'C'
    monkeypatch.setattr(A, 'fit', real)
    assert X.verify(run_id, root=tmp_path, inp=inp)['execution_complete']
    with np.load(tmp_path / run_id / X.PREDICTIONS) as z:                 # an unavailable component stays sentinel
        arrays = {key: z[key] for key in z.files}
    filled = dict(arrays, **{'glass.A0.outer.eta': np.zeros_like(arrays['glass.A0.outer.eta'])})
    _rejects(inp, fits, filled, 'glass.A0: archived outer eta')
    excused = copy.deepcopy(fits)                                         # a recorded failure that did not happen
    failed = next(e for e in excused['ledger']['events'] if e['arm'] == 'glass' and e['status'] == 'failed')
    failed.update(status='completed', iterations=1)
    _rejects(inp, excused, arrays, 'outcome differs from the record')


def test_an_undefined_target_removes_calls_and_loss_contrasts_only(quick):
    inp = _inputs()
    inp['data']['glass']['targets'][2] = None                  # registration failures.matching, in one partition
    fits, arrays, _ = X.fit_phase(inp, perf_counter())
    assert all(fits[arm]['stop'] is None and len(fits[arm]['partitions']) == 5 for arm in X.ARMS)
    part = fits['glass']['partitions'][2]
    c = part['components']['C']
    assert c['matching']['status'] == 'infeasible' and 'matched' not in c['locks']
    assert fits['glass']['references']['linear'][2]['status'] == 'unavailable'
    body, _, _ = X.evaluate_phase(inp, dict(arms=fits, complete=True), arrays)
    cs = body['arms']['glass']['contrasts']
    assert cs['A.loss']['family']['verdict'] == cs['B.loss']['family']['verdict'] == 'inconclusive: unavailable'
    assert cs['A.ap']['available'] and cs['C vs F (ap)']['available']          # rankings stay available
    assert body['arms']['blackbox']['contrasts']['A.loss']['available']        # the other arm is untouched


def test_support_counts_issued_rows_by_true_class_not_issued_decisions():
    fold = np.repeat(np.arange(5), 100)
    y = np.zeros(500, int)
    for k, positives in enumerate((19, 20, 30, 40, 50)):
        y[k * 100:k * 100 + positives] = 1
    for d in (np.zeros(500, 'i1'), np.ones(500, 'i1'), 1 - y):        # the decisions do not change the count
        s = X.support(y, fold, d)
        assert [f['positive_kept'] for f in s['folds']] == [19, 20, 30, 40, 50] and not s['passed']
        assert [f['supported'] for f in s['folds']] == [False, True, True, True, True]
    y[19] = 1
    assert X.support(y, fold, np.zeros(500, 'i1'))['passed']           # 20 true positives, none called


def test_loss_contrasts_require_a_recall_match_in_either_direction():
    reps = {'x': np.full(50, 20.), '__rows__': np.full(50, 1000.)}      # benefit .02 in every draw

    def verdict(gap):
        c = dict(available=True, endpoint='loss', benefit=.02, sd=.001, gap=gap, flag=None, replicates=['x'])
        return X.finish_contrasts({'c': c}, reps)['c']['family']['verdict']
    assert verdict(.0101) == verdict(-.0101) == 'not recall-matched'
    assert verdict(.01) == verdict(-.01) == verdict(0.) == 'improved'


def test_an_f_integrity_failure_flags_every_attribution_it_touches(quick, monkeypatch):
    inp = _inputs()
    fits, arrays, _ = X.fit_phase(inp, perf_counter())
    assert all(fits[arm]['stop'] is None and len(fits[arm]['partitions']) == 5 for arm in X.ARMS)
    real = X.f_integrity

    def broken(*args):
        out = real(*args)
        out[1] = dict(out[1], status='integrity failure')
        return out
    monkeypatch.setattr(X, 'f_integrity', broken)
    monkeypatch.setattr(X, 'carry', lambda *a: dict(step=1, classifier='C', labels=['added Stage 4 value']))
    body, _, handoff = X.evaluate_phase(inp, dict(arms=fits, complete=True), arrays)
    for arm in X.ARMS:
        a = body['arms'][arm]
        assert not a['f_integrity']['holds'] and a['f_integrity']['failures'] == [1] and a['label_caveats']
        assert a['attribution']['C vs F']['f_integrity'] == 'failure in partitions [1]'
        assert a['carry']['caveats'] == a['label_caveats'] == handoff['arms'][arm]['caveats']
        assert 'f_integrity' not in a['attribution'].get('C vs A0', {})


# --------------------------------------------------------------------------- references, chains and carry
def test_the_simple_reference_is_chosen_on_fitting_rows_by_its_endpoint(inp):
    data, arrays = inp['data']['glass'], {}
    refs = X.references('glass', data, inp['view'], inp['p'], inp['linear'], arrays)
    info, ms = refs['simple_reference'], S.members(data, inp['view'])
    X.check_members('glass', data, ms, arrays, inp['p'])              # the Step 2B members, exactly
    scores = X.member_scores(data)
    assert [c['partition'] for c in info['choices']] == [0, 1, 2, 3, 4]
    for c in info['choices']:
        fit, at = data['fold'] != c['partition'], data['fold'] == c['partition']
        best = max(average_precision_score(data['y'][fit], scores[m][fit]) for m in scores)
        assert c['ap'][c['s_ap']] == best and c['loss'][c['s_l']] == min(c['loss'].values())
        assert np.array_equal(arrays['glass.B.decision'][at], arrays[f"glass.S.{c['s_ap']}.matched"][at])
    assert info['mixed_selection'] == (len({c['s_ap'] for c in info['choices']}) > 1)
    mixed = X.finish_contrasts({'x': dict(available=True, endpoint='ap', benefit=.1, sd=.01, gap=0.,
                                          flag='mixed_selection', replicates=['a', 'b'])},
                               {'a': np.full(50, .2), 'b': np.zeros(50)})
    assert mixed['x']['family']['verdict'] == 'inconclusive: mixed_selection'


def test_chains_never_bypass_a_failed_predecessor():
    p = P.registration()
    good = {'A.ap': 'improved', 'A.loss': 'improved', 'C vs F (ap)': 'improved', 'C vs F (loss)': 'improved',
            'C vs S*_AP (ap)': 'improved', 'C vs S*_L (loss)': 'improved', 'C vs A0 (ap)': 'improved',
            'C vs A0 (loss)': 'noninferior'}
    cs = {k: dict(family=dict(verdict=v), secondary=dict(verdict=v)) for k, v in good.items()}
    chain = X.chains('glass', p, cs)
    assert X.labels('glass', p, chain) == dict(complementary_voter_value=True, added_stage4_value=True,
                                               new_evidence=True)
    cs['C vs F (loss)']['family']['verdict'] = 'comparable'     # a failed predecessor stops the loss chain
    chain = X.chains('glass', p, cs)
    loss = {s['test']: s for s in chain['loss']}
    assert not loss['C vs F']['passed'] and not loss['C vs S*_L']['tested'] and not loss['C vs A0']['tested']
    assert X.labels('glass', p, chain) == dict(complementary_voter_value=False, added_stage4_value=False,
                                               new_evidence=False)
    cs['C vs F (loss)']['family']['verdict'] = 'improved'
    cs['A.ap']['family']['verdict'] = 'inconclusive'              # an inconclusive slot is not bypassed either
    ap = X.chains('glass', p, cs)['ap']
    assert len(ap) == 4 and ap[0]['tested'] and not any(s['tested'] for s in ap[1:])
    assert X.chains('blackbox', p, cs)['loss'][-1]['test'] == 'C vs S*_L'


@pytest.mark.parametrize('a, added, b, expected', [
    (True, True, True, ('C', 1)), (True, False, True, ('B', 2)), (True, False, False, ('C', 3)),
    (False, False, True, ('B', 2)), (False, False, False, (None, 4))])
def test_the_carry_rule_applies_its_registered_order(a, added, b, expected):
    out = X.carry('glass', dict(qualifies=a), dict(qualifies=b), dict(added_stage4_value=added), dict(ap=[], loss=[]))
    assert (out['classifier'], out['step']) == expected


# --------------------------------------------------------------------------- sealing, replay and resume
def _sealed(tmp_path, inp):
    run_id, _ = X.run(root=tmp_path, inp=inp)
    with np.load(tmp_path / run_id / X.PREDICTIONS) as z:
        arrays = {k: z[k] for k in z.files}
    return run_id, X.records.read_run_record(run_id, 'arbitration_fits', root=tmp_path), arrays


def _rejects(inp, fits, arrays, match):
    with pytest.raises(ValueError, match=match):
        X.replay_fits(inp, fits, arrays)


def test_replay_detects_changed_predictions_locks_archives_and_ledgers(tmp_path, quick, inp):
    run_id, fits, arrays = _sealed(tmp_path, inp)
    assert X.replay_fits(inp, fits, arrays)
    changed = dict(arrays, **{'glass.C.outer.matched': arrays['glass.C.outer.matched'].copy()})
    changed['glass.C.outer.matched'][0] ^= 1
    _rejects(inp, fits, changed, 'archived outer matched')
    _rejects(inp, fits, dict(arrays, extra=np.zeros(3)), 'arrays the registered procedure does not produce')
    moved = copy.deepcopy(fits)
    moved['arms']['glass']['partitions'][1]['components']['C']['locks']['matched']['cut'] = .5
    _rejects(inp, moved, arrays, 'locks')
    padded = copy.deepcopy(fits)
    padded['ledger']['charged']['glass'] -= 1
    _rejects(inp, padded, arrays, 'fit ledger')
    chosen = copy.deepcopy(fits)
    choice = chosen['arms']['glass']['references']['simple_reference']['choices'][0]
    choice['s_ap'] = next(m for m in choice['ap'] if m != choice['s_ap'])
    _rejects(inp, chosen, arrays, 'fit-free references')
    (tmp_path / run_id / X.EVALUATION).write_bytes(b'not an archive')
    with pytest.raises(Exception):
        X.authenticate(run_id, root=tmp_path)


def test_replay_authenticates_the_registered_selection_and_component_specs(tmp_path, quick, inp):
    _, fits, arrays = _sealed(tmp_path, inp)
    part = next(q for q in fits['arms']['glass']['partitions'] if q['selected'] != 'inf')
    k, other = part['partition'], 'inf'                        # a consistent relabelling of C to another spec
    relabelled = copy.deepcopy(fits)
    c = relabelled['arms']['glass']['partitions'][k]['components']['C']
    c.update(lam=other, kind='anchor_only', inner=part['screen'][other]['models'],
             inner_source=f'glass.{k}.C.inner.{other}.eta')
    _rejects(inp, relabelled, arrays, f'glass.{k}.C: not the registered spec')
    reselected = copy.deepcopy(fits)
    reselected['arms']['glass']['partitions'][k]['selected'] = other
    _rejects(inp, reselected, arrays, f'glass.{k}: selection')
    for comp, field, value in (('A0', 'anchor', 'stage3_raw'), ('F', 'lam', '1.0'), ('A0', 'lam', other)):
        changed = copy.deepcopy(fits)
        changed['arms']['glass']['partitions'][k]['components'][comp][field] = value
        _rejects(inp, changed, arrays, f'glass.{k}.{comp}: not the registered spec')
    dropped = copy.deepcopy(fits)                              # a component reported unavailable without a failure
    a0 = dropped['arms']['glass']['partitions'][k]['components']['A0']
    for field in ('model', 'locks', 'ranking', 'complexity', 'trace'):
        a0.pop(field)
    a0['available'] = False
    _rejects(inp, dropped, arrays, 'glass.A0: archived outer eta differ from the replay and its unavailable sentinels')
    at, blanked = inp['data']['glass']['fold'] == k, dict(arrays)      # with sentinels archived, the journal decides
    for col, (fill, _) in X.POOLED.items():
        blanked[f'glass.A0.outer.{col}'] = arrays[f'glass.A0.outer.{col}'].copy()
        blanked[f'glass.A0.outer.{col}'][at] = fill
    _rejects(inp, dropped, blanked, f'A0.{k}.{part["selected"]}.outer outcome differs from the record')
    missing = copy.deepcopy(fits)
    del missing['arms']['blackbox']['partitions'][k]['components']['F']
    _rejects(inp, missing, arrays, f'blackbox.{k}: components differ from the registration')


def test_replay_reconciles_the_fit_journal_with_the_registered_operations(tmp_path, quick, inp):
    _, fits, arrays = _sealed(tmp_path, inp)
    events = fits['ledger']['events']
    removed = copy.deepcopy(fits)
    removed['ledger']['events'] = [e for e in events if e['key'] != 'A0.2.' + removed['arms']['glass']['partitions'][2]
                                   ['selected'] + '.inner1' or e['arm'] != 'glass']
    _rejects(inp, removed, arrays, 'glass: the fit journal is not the registered sequence of fits')
    retried = copy.deepcopy(fits)                              # one identity charged twice, counts unchanged
    first, second = [e for e in retried['ledger']['events'] if e['arm'] == 'glass' and e['charged']][:2]
    second['identity'] = first['identity']
    _rejects(inp, retried, arrays, 'registered sequence')
    resourced = copy.deepcopy(fits)
    hit = next(e for e in resourced['ledger']['events'] if e['status'] == 'cache hit')
    hit['source'] = 'C.0.1.0.inner0'
    _rejects(inp, resourced, arrays, 'is not an exact reuse')
    # a reused fit must be the same saved model: tamper the replayed slot of an exact reuse
    data, p, part = inp['data']['glass'], inp['p'], fits['arms']['glass']['partitions'][0]
    rebuilt = {c: {col: np.full(len(data['y']), fill, dtype) for col, (fill, dtype) in X.POOLED.items()}
               for c in X.components(p, 'glass')}
    ops = X.replay_partition('glass', part, data, p, arrays, rebuilt, set())
    j = next(i for i, (key, _, _) in enumerate(ops) if key.startswith('F.0.inf.inner'))
    key, identity, slot = ops[j]
    ops[j] = key, identity, dict(slot, intercept=slot['intercept'] + 1)
    journal = [e for e in events if e['arm'] == 'glass' and e['key'].split('.')[1] == '0']
    with pytest.raises(ValueError, match='is not an exact reuse'):
        X.reconcile_journal('glass', ops, journal, None, data, p)


def test_resume_continues_only_from_sealed_fits_and_never_overwrites(tmp_path, quick, inp, monkeypatch):
    real = X.evaluate_phase
    monkeypatch.setattr(X, 'evaluate_phase', lambda *a, **k: (_ for _ in ()).throw(RuntimeError('interrupted')))
    with pytest.raises(RuntimeError):
        X.run(root=tmp_path, inp=inp)
    run_id = next(path.name for path in tmp_path.iterdir())
    assert sorted(f.name for f in (tmp_path / run_id).iterdir() if f.suffix != '.sha256') == \
        sorted(['arbitration_plan.json', 'arbitration_fits.json', X.PREDICTIONS, 'step3b_fit_runtime.json'])
    monkeypatch.setattr(X, 'evaluate_phase', real)
    identity = X.records.code_identity
    monkeypatch.setattr(X.records, 'code_identity', lambda **k: dict(identity(**k), head='another commit'))
    with pytest.raises(ValueError, match='Code differs'):                   # resumed records carry the run's code
        X.run(root=tmp_path, inp=inp, resume=run_id)
    monkeypatch.setattr(X.records, 'code_identity', identity)
    calls = []
    monkeypatch.setattr(A, 'fit', lambda *a, **k: calls.append(1))           # resume never refits
    X.run(root=tmp_path, inp=inp, resume=run_id)
    assert not calls and X.authenticate(run_id, root=tmp_path)['execution_complete']
    runtime = X.records.read_run_record(run_id, X.RUNTIME, root=tmp_path)
    assert runtime['resumed'] and runtime['seconds']['before_this_session'] > 0
    with pytest.raises(ValueError, match='no overwrite'):
        X.run(root=tmp_path, inp=inp, resume=run_id)


def test_a_bootstrap_stop_is_recorded_and_replayed_as_a_stop(tmp_path, quick):
    inp = _inputs()
    inp['p'] = copy.deepcopy(inp['p'])
    inp['p']['budget']['seconds']['evaluation'] = 0          # the evaluation cap expires at the first chunk
    run_id, _ = X.run(root=tmp_path, inp=inp)
    ev = X.records.read_run_record(run_id, 'arbitration_evaluation', root=tmp_path)
    assert ev['stops'] == ['bootstrap: bootstrap'] and not ev['draws']['complete'] and not ev['complete']
    assert all(ev['arms'][arm]['contrasts'][slot]['family']['verdict'] == 'inconclusive: bootstrap stopped'
               for arm in X.ARMS for slot in ('A.ap', 'A.loss', 'B.ap', 'B.loss'))
    assert all(ev['arms'][arm]['carry']['step'] == 4 for arm in X.ARMS)
    replay = X.verify(run_id, root=tmp_path, inp=inp)                         # replayed as stopped, not rerun
    assert replay['replayed'] and replay['execution_complete'] is False
