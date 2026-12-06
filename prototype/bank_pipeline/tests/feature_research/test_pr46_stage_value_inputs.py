"""PR 46 Commit 2, Step 2A: frozen-input authentication, evidence inventory and the Step 2B registration."""
import json
import shutil
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from feature_research import stage_value_inputs as V
from glass_pipeline.glass_router.pipeline import fold_fingerprint
from tests.feature_research.test_pr43_stage4_nested import _table

SEAL_RUN = 'c3_20990101_000000'
RATE = 0.11


# --------------------------------------------------------------------------- registration and parents
def test_registration_is_pinned_bound_to_the_specification_and_immutable(tmp_path, monkeypatch):
    spec = V.registration()
    assert spec['version'] == '1.0.0' and spec['governing_specification']['canonical_sha256'] == V.B.COMPARISON_SHA256
    assert sorted(spec['diagnostics']) == sorted(V.STEP2B)
    assert '12,000 replicates, seed 4506' in spec['uncertainty']['bootstrap']
    assert 'g = 0.10, ..., 1.00' in spec['diagnostics']['D5_deferral_references']['grid']
    assert all(c['convention'] and c['justification'] for c in spec['added_conventions'])
    assert 'selects no candidate' in spec['scope'] and 'not a primary family' in spec['diagnostics'][
        'D7_decision_table']['rule']
    assert 'zero test rows' in spec['budget']['fits'] and 'no seed' in spec['references']['kinds']['random']
    assert set(spec['references']['kinds']) == {'executable', 'random', 'oracle'}
    assert {'locked_outer', 'historical_threshold'} <= set(spec['evidence_tier']) and 'implications' in spec['lineage']
    d5 = spec['diagnostics']['D5_deferral_references']
    assert {'oracle_unrestricted', 'oracle_safeguarded', 'headroom', 'improvements'} <= set(d5)
    assert 'not described as optimal, under any safeguard' in d5['oracle_unrestricted']
    assert 'Fold-local' in spec['diagnostics']['D6_band_screen']['evidence']['E5_calibration_residual']
    assert 'retrospective' in spec['diagnostics']['D6_band_screen']['E5_procedure']['eligibility']
    assert 'never relaxed' in spec['matching']['infeasible'].lower() or 'Nothing is relaxed' in spec['matching'][
        'infeasible']
    changed = tmp_path / 'changed.json'
    changed.write_text(json.dumps(dict(spec, version='1.0.1')), encoding='utf-8')
    monkeypatch.setattr(V, 'REGISTRATION', changed)
    with pytest.raises(ValueError, match='Changed Step 2B registration'):
        V.registration()


def test_parents_bind_the_pr45_chain_commit6_and_pr43_inputs(monkeypatch):
    p = V.parents()
    assert p['identities']['commit6'] == V.COMMIT6 and p['identities']['step5c']['comparison_specification'] == \
        V.B.COMPARISON_SHA256
    assert p['frozen_inputs']['upstreams']['stage1.lr']['accepted_configuration']['threshold'] == pytest.approx(.11)
    thresholds = V.production_thresholds(p['frozen_inputs'])
    assert thresholds['glass']['stage3']['cut'] == .53 and thresholds['blackbox']['stage1']['cut'] == pytest.approx(.09)
    monkeypatch.setitem(V.COMMIT6, 'artifact_freeze', '0' * 64)
    with pytest.raises(ValueError, match='Changed parent'):
        V.parents()


def test_population_identities_fail_closed():
    accepted = dict(V.EXPECTED, train_positive_rate=3712 / 32950)
    V.check_population(dict(accepted), accepted)
    for key in V.EXPECTED:
        wrong = dict(accepted, **{key: 'x'})
        with pytest.raises(ValueError, match='Training identity ' + key):
            V.check_population(wrong, accepted)
    with pytest.raises(ValueError, match='accepted receipt'):
        V.check_population(dict(accepted, train_positive_rate=.2), accepted)


# --------------------------------------------------------------------------- local inputs
def test_local_inputs_name_every_archive_and_what_it_restricts():
    every = V.local_inputs()
    assert len({r['id'] for r in every}) == len(every) and all(r['source'] and r['identity'] for r in every)
    rows = {r['role']: r for r in every}
    assert all('sha256' in r['identity'] for r in every if r['id'].startswith(('producer.', 'artifact.')))
    assert {'stage1.lr', 'stage1.mlp', 'stage2.glass_router', 'stage2.rf_router', 'stage3.ebm', 'stage3.xgb',
            'Commit 3 seal predictions', 'Commit 3 fit journal', 'training data'} <= set(rows)
    assert all(r['blocking'] for k, r in rows.items() if k.startswith(('stage', 'Commit 3', 'PR 43')))
    landscape = rows['Step 4B operating landscape']
    assert not landscape['blocking'] and any(t.startswith('D5') for t in landscape['step2b'])
    assert not rows['Commit 6 glass Stage 4 artifact']['blocking']
    assert rows['Commit 6 glass Stage 4 artifact']['step2b'] == [] and rows['Commit 6 glass Stage 4 artifact']['later']


def test_missing_blocking_inputs_open_and_write_nothing(monkeypatch, capsys):
    gap = [dict(id='producer.stage1.lr', path='models/lr/absent.joblib', role='stage1.lr', blocking=True,
                present=False, step2b=['all: no authenticated boundary'], later=['Commits 3-6'], source={},
                identity={})]
    monkeypatch.setattr(V, 'local_inputs', lambda: gap)
    monkeypatch.setattr(V, 'parents', lambda: {})
    monkeypatch.setattr(V, 'producers', lambda p: pytest.fail('a producer was opened'))
    monkeypatch.setattr(V.records, 'start_run', lambda **k: pytest.fail('a run was started'))
    with pytest.raises(FileNotFoundError, match='nothing was opened or written'):
        V.run()
    _, blocking = V.check()
    assert blocking == ['models/lr/absent.joblib'] and 'restricts all' in capsys.readouterr().out


# --------------------------------------------------------------------------- synthetic seal
def _streams(rng, rows):
    """Formula-like (signed terms, strict vote) and Meta-like (raw score, cut 0.5) outer streams."""
    terms = rng.normal(0, .1, (rows, 3))
    pos, neg = np.maximum(terms, 0).sum(1), -np.minimum(terms, 0).sum(1)
    formula = dict(decision=(pos > neg).astype('i1'), ranking=pos - neg + 1, confidence=np.maximum(pos, neg),
                   terms=terms)
    raw = rng.random(rows).astype(np.float32)
    meta = dict(decision=(raw >= .5).astype('i1'), ranking=raw, confidence=np.abs(raw - .5))
    return dict(formula=formula, meta=meta)


def _seal(root, n=600):
    """A written synthetic seal record and archive with the layout of the Commit 3 seal."""
    rng = np.random.default_rng(3)
    base = _table(n=n).assign(y=lambda t: t.y.astype('i1'))
    route, score, b = base.route.to_numpy(), base.router_score.to_numpy(), base.router_base_rate.to_numpy()
    base['router_confidence'] = np.where(route == 'pass1', 1 - score / b,
                                         np.where(route == 'pass2', (score - b) / (1 - b), 0.))
    base['stage3_raw'] = np.clip(base.stage3_proba + rng.normal(0, .05, n), 0, 1)
    fold = base.stage3_fold.to_numpy()
    a = dict(row_id=base.index.to_numpy(), y=base.y.to_numpy(), outer_fold=fold)
    folds, decisions = {}, {}
    for arm in V.ARMS:
        a.update({f'{arm}.{c}': base[c].to_numpy() for c in V.TABLE if c not in ('y', 'route')})
        a[f'{arm}.route'] = base.route.to_numpy().astype('U9')        # stored as the seal stores it
        for k in range(5):
            at, inside = fold == k, fold != k
            locks = {}
            for name, frame in _streams(rng, int(at.sum())).items():
                a.update({f'{arm}.{k}.{name}.outer.{c}': v for c, v in frame.items()})
                locks[name] = dict(probability=False, cut=None if name == 'formula' else .5,
                                   configurations=[dict(lr=.1 + k / 100, ebm=.2)] * 4)
            folds[f'{arm}.{k}'] = dict(locks=locks)
            ref = V.land.REFERENCE[arm]
            a[f'{arm}.{k}.{ref}.inner.decision'] = (rng.random(int(inside.sum())) < .3).astype('i1')
            a.update({f'inner_row.{k}': a['row_id'][inside], f'inner_label.{k}': a['y'][inside],
                      f'inner_fold.{k}': rng.integers(0, 3, int(inside.sum()))})
        frame = pd.DataFrame({c: a['y' if c == 'y' else f'{arm}.{c}'] for c in V.TABLE}, index=a['row_id'])
        decisions[arm] = V.n._digest(frame)
    manifest = {k: dict(sha256=V.n._array_digest(v), dtype=v.dtype.str, shape=list(v.shape)) for k, v in a.items()}
    run = V.records.start_run(commit=3, seeds={}, root=root, run_id=SEAL_RUN, code_files=())
    V.records.write_run_record(run, 'predictive_seal', dict(
        folds=folds, aliases={}, inputs=dict(tables_sha256=decisions),
        predictions=dict(file='nested_predictions.npz', arrays=manifest)))
    with open(root / SEAL_RUN / 'nested_predictions.npz', 'xb') as fh:
        np.savez(fh, **a)
    sealed = V.records.read_run_record(SEAL_RUN, 'predictive_seal', root=root)
    tables = {arm: pd.DataFrame({c: a['y' if c == 'y' else f'{arm}.{c}'] for c in V.TABLE}, index=a['row_id'])
              for arm in V.ARMS}
    return sealed, a, tables


def _expected(a):
    return dict(V.EXPECTED, shared_fold_fingerprint=fold_fingerprint(a['outer_fold']),
                stage1_fold_fingerprint=fold_fingerprint(a['glass.stage1_fold']))


@pytest.fixture
def seal(tmp_path, monkeypatch):
    monkeypatch.setattr(V, 'STREAMS', dict(glass=('formula', 'meta'), blackbox=('formula', 'meta')))
    return _seal(tmp_path / 'pr45')


def test_alignment_base_rates_and_score_semantics_fail_closed(seal):
    sealed, a, tables = seal
    accepted = sealed['inputs']['tables_sha256']
    folds = V.check_alignment(tables, a, sealed, accepted, expected=_expected(a))
    assert folds['rows'] == len(a['y'])
    bad = dict(tables, blackbox=tables['blackbox'].assign(y=lambda t: 1 - t.y))
    with pytest.raises(ValueError, match='Sealed table differs'):
        V.check_alignment(bad, a, sealed, accepted, expected=_expected(a))
    with pytest.raises(ValueError, match='Fold fingerprints'):
        V.check_alignment(tables, a, sealed, accepted)

    rates = V.base_rates(tables, RATE)
    assert len(rates['oof']['per_fold']) == 5 and rates['new_rows']['rate'] == RATE
    shifted = tables['glass'].copy()
    shifted.iloc[0, shifted.columns.get_loc('router_base_rate')] += 1e-9
    with pytest.raises(ValueError, match='producing folds'):
        V.base_rates(dict(tables, glass=shifted), RATE)
    uncertain = tables['glass'].route.eq('uncertain').to_numpy()
    moved = tables['glass'].assign(router_score=np.where(uncertain, tables['glass'].router_score + .01,
                                                         tables['glass'].router_score))
    with pytest.raises(ValueError, match='uncertain router evidence'):
        V.base_rates(dict(tables, glass=moved), RATE)

    semantics = V.stream_semantics(a, sealed, a['outer_fold'])
    assert not semantics['glass.formula']['probability'] and semantics['blackbox.meta']['cuts'] == [.5] * 5
    assert semantics['glass.formula']['role'].startswith('reference') and 'crossover' in semantics['glass.meta']['role']
    flipped = dict(a)
    flipped['blackbox.2.meta.outer.decision'] = 1 - a['blackbox.2.meta.outer.decision']
    with pytest.raises(ValueError, match='sealed cut'):
        V.stream_semantics(flipped, sealed, a['outer_fold'])
    vote = dict(a)
    vote['glass.1.formula.outer.decision'] = 1 - a['glass.1.formula.outer.decision']
    with pytest.raises(ValueError, match='Formula vote parity'):
        V.stream_semantics(vote, sealed, a['outer_fold'])
    sealed['folds']['glass.3']['locks']['meta']['probability'] = True
    with pytest.raises(ValueError, match='probability claim differs'):
        V.stream_semantics(a, sealed, a['outer_fold'])


def test_adopted_streams_reproduce_recorded_values_and_seal_keys_bind_digests(seal):
    sealed, a, _ = seal
    baseline = {}
    for arm, name in V.land.REFERENCE.items():
        d = np.asarray(V.land._outer(a, arm, name, a['outer_fold'])[1]['decision'])
        s = V.land.summarize(a['y'], d, np.ones(len(d), bool))
        baseline[arm] = dict(adopted_policy=dict(pooled_outer=dict(
            effective_recall=s['effective_recall'], loss=s['loss'], accuracy=s['accuracy'])))
    out = V.adopted(a, a['outer_fold'], baseline)
    assert out['blackbox']['stream'] == 'blackbox.meta'
    baseline['glass']['adopted_policy']['pooled_outer']['effective_recall'] += 1e-9
    with pytest.raises(ValueError, match='do not reproduce the adopted policy'):
        V.adopted(a, a['outer_fold'], baseline)
    keys = V.seal_keys(sealed, a)
    assert keys['y']['sha256'] == sealed['predictions']['arrays']['y']['sha256']
    assert 'glass.4.formula.inner.decision' in keys and 'blackbox.0.meta.outer.ranking' in keys
    sealed['aliases']['glass.0.formula.outer.terms'] = 'absent.array'
    with pytest.raises(ValueError, match='Seal array missing'):
        V.seal_keys(sealed, a)


def test_lineage_counts_direct_and_inherited_dependence(seal):
    _, a, _ = seal
    facts = V.lineage(a)
    for k, part in facts['partitions'].items():
        fit = int(np.count_nonzero(a['outer_fold'] != int(k)))
        assert part['fitting_rows'] == fit == part['fitting_rows_whose_stage23_producer_was_fitted_with_fold_k']
        assert part['stage1_producers_fitted_with_fold_k_rows'] == part['stage1_producers'] == 10
    shuffled = dict(a, **{'inner_row.2': a['inner_row.2'][::-1]})
    with pytest.raises(ValueError, match='inner rows are not its outer-training rows'):
        V.lineage(shuffled)


def test_e5_structure_is_fold_local_and_needs_an_applied_monotone_map():
    raw = np.tile(np.linspace(0, .99, 40), 3)
    fold = np.repeat([0, 1, 2], 40)
    cal = np.where(fold == 0, raw, np.where(fold == 1, np.floor(raw * 4) / 4, 1 - np.floor(raw * 4) / 4))
    table = pd.DataFrame(dict(stage3_fold=fold, stage3_raw=raw, stage3_proba=cal))
    out = V.calibration_structure(dict(glass=table))['arms']['glass']
    assert out['0']['map_applied'] is False and out['0']['eligible_groups'] == 0
    assert out['1']['map_applied'] and out['1']['monotone'] and out['1']['eligible_groups'] == 4
    assert out['1']['rows_in_eligible_groups'] == 40                 # groups never merge across folds
    assert out['2']['monotone'] is False and out['2']['eligible_groups'] == 0


# --------------------------------------------------------------------------- registered procedures
def test_matched_cut_boundaries_ties_fixed_contributions_and_infeasibility():
    s, y = np.array([.9, .8, .8, .5, .2]), np.array([1, 0, 1, 1, 0])
    zero = V.matched_cut(s, y, 0.)
    assert zero['boundary'] == 'all_negative' and zero['cut'] is None and not V.apply_cut(s, zero).any()
    tie = V.matched_cut(s, y, .5)                     # 1/3 at .9; the .8 tie group jumps to 2/3
    assert tie['cut'] == .8 and tie['recall'] == pytest.approx(2 / 3) and tie['residual'] > 0
    assert tie['bracket'] == dict(cut=.9, recall=pytest.approx(1 / 3), called=1) and tie['called'] == 3
    assert V.matched_cut(s, y, 1.)['cut'] == .5       # the smallest set reaching every positive
    full = V.matched_cut(s, np.array([1, 0, 1, 0, 1]), 1.)
    assert full['boundary'] == 'all_positive' and full['cut'] == .2 and V.apply_cut(s, full).all()
    met = V.matched_cut(s, y, .4, fixed=(4, 5))       # routed rows alone reach 4/8
    assert met['boundary'] == 'all_negative' and met['recall'] == .5
    short = V.matched_cut(s, y, .9, fixed=(0, 5))      # at most 3/8 even with every movable row positive
    assert short['status'] == 'infeasible' and short['reason'].startswith('unattainable')
    assert V.matched_cut(s, np.zeros(5, int), .5)['status'] == 'infeasible'
    with pytest.raises(ValueError, match='outside'):
        V.matched_cut(s, y, 1.1)
    with pytest.raises(ValueError, match='no decisions'):
        V.apply_cut(s, short)


def _brute(y, d, m, caps, floor):
    best = None
    pos = (y == 1)
    for rows in combinations(range(len(y)), m):
        out = np.zeros(len(y), bool)
        out[list(rows)] = True
        tp = int(np.sum(out & pos & (d == 1)))
        if caps and (int(np.sum(out & pos)) > caps[0] or int(np.sum(out & ~pos)) > caps[1]):
            continue
        if int(np.sum(pos & (d == 1))) - tp < floor:
            continue
        key = (2 * int(np.sum(out & pos & (d == 0))) + int(np.sum(out & ~pos & (d == 1))),
               int(np.sum(pos & (d == 1))) - tp)
        best = key if best is None or key > best else best
    return best


def test_oracle_matches_exhaustive_search_unrestricted_and_safeguarded():
    rng = np.random.default_rng(0)
    for _ in range(40):
        n = int(rng.integers(4, 10))
        y, d = rng.integers(0, 2, n), rng.integers(0, 2, n)
        for m in range(n + 1):
            for caps, floor in ((None, 0), ((1, 2), 0), ((2, 1), int(np.sum((y == 1) & (d == 1))) - 1)):
                got, want = V.oracle(y, d, m, caps, floor), _brute(y, d, m, caps, floor)
                if want is None:
                    assert got['status'] == 'infeasible'
                else:
                    assert (got['removed_cost'], got['retained']['tp']) == want
    y, d = np.array([1, 1, 0, 0, 1, 0]), np.array([1, 0, 1, 0, 0, 0])   # TP, FN, FP, TN, FN, TN
    order = [V.oracle(y, d, m)['deferred'] for m in range(7)]
    assert [o['fn'] for o in order] == [0, 1, 2, 2, 2, 2, 2] and order[3]['fp'] == 1
    assert order[4]['tn'] == 1 and order[5]['tn'] == 2 and order[6]['tp'] == 1      # TN before TP


def test_current_status_separates_recorded_and_current_and_fails_closed(tmp_path):
    logs = tmp_path / 'pr45'
    (logs / 'r').mkdir(parents=True)
    (logs / 'r' / 'kept.bin').write_bytes(b'kept')
    (logs / 'r' / 'arrays.npz').write_bytes(b'x')
    digest = V.sha256_file(logs / 'r' / 'kept.bin')
    entry = lambda key, rel, use='not read', missing='reported', **ident: dict(  # noqa: E731
        id=key, kind='file', identity=dict(path='research_logs/pr45/r/' + rel, **ident),
        step2a=dict(status='verified'), step2b=dict(use=use, missing=missing, changed='fail closed'),
        restricts=dict(step2b=[f'{key} restricted'], later=[]))
    manifest = [entry('kept', 'kept.bin', sha256=digest), entry('gone', 'gone.bin', sha256='0' * 64),
                entry('read', 'arrays.npz', use='read: bound arrays', missing='fail closed'),
                entry('optional', 'absent.npz', use='read: bound arrays', missing='restricted')]
    now = V.current_status(manifest, logs)
    assert now['status']['kept'] == 'verified' and now['status']['gone'] == 'absent'
    assert now['status']['read'].startswith('present') and now['restrictions'] == ['optional restricted']
    assert now['newly_unavailable'] == ['gone', 'optional']
    (logs / 'r' / 'kept.bin').write_bytes(b'changed')
    with pytest.raises(ValueError, match='kept: changed since Step 2A'):
        V.current_status(manifest, logs)
    (logs / 'r' / 'kept.bin').write_bytes(b'kept')
    (logs / 'r' / 'arrays.npz').unlink()
    with pytest.raises(ValueError, match='read: missing'):
        V.current_status(manifest, logs)


# --------------------------------------------------------------------------- end to end
def _parents(tables, a):
    roles = {role: dict(path=f'models/{role}.joblib', sha256=f'{i}' * 64, bytes=1)
             for i, role in enumerate(r for arm in V.ROLES.values() for r in arm.values())}
    baseline = {}
    for arm, name in V.land.REFERENCE.items():
        d = np.asarray(V.land._outer(a, arm, name, a['outer_fold'])[1]['decision'])
        s = V.op.summary(a['y'], d, np.ones(len(d), bool))
        baseline[arm] = dict(adopted_policy=dict(pooled_outer=dict(effective_recall=s['effective_recall'],
                                                                   loss=s['loss'])))
    config = dict(threshold=.1, threshold_source='in_stage_f2_cv', threshold_is_cross_fitted=False)
    population = dict(V.EXPECTED, train_positive_rate=float(a['y'].mean()))
    evidence = dict(population=population, upstream_run='c4_test', roles=roles,
                    tables_sha256={arm: V.n._digest(t) for arm, t in tables.items()}, feature_contracts={},
                    block_cache_sha256='b' * 64, ebm_pairs=[], saga=dict(activated=False))
    frozen = V.B.read(*V.B.UPSTREAM)['frozen_inputs']                 # the real, tracked PR 43 record
    p = dict(identities=dict(test=True, pr43_frozen_inputs=dict(run=frozen['run_id'],
                                                                content_sha256=frozen['content_sha256'])),
             upstream=dict(tables_sha256=evidence['tables_sha256']),
             step5c={V.B.BASELINE: dict(stage4=baseline)},
             commit6=dict(artifact_freeze=dict(artifacts={arm: dict(
                 path=f'models/pr45/c6_x/{arm}_stage4_baseline.joblib', sha256='a' * 64, bytes=1,
                 schema='pr45_stage4_baseline/1', status=dict(transfer='failed', deployment_validated=False))
                 for arm in V.ARMS})),
             frozen_inputs=dict(upstreams={role: dict(accepted_configuration=config) for role in roles}))
    return p, evidence


def test_end_to_end_run_replays_and_hands_an_authenticated_boundary_to_step_2b(seal, tmp_path, monkeypatch):
    sealed, a, tables = seal
    p, evidence = _parents(tables, a)
    logs, root = tmp_path / 'pr45', tmp_path / 'pr46'
    for run_id in (V.B.UPSTREAM[0], V.LANDSCAPE['run'], V.F.STEP5C['run'], V.COMMIT6['run']):   # tracked JSON only
        shutil.copytree(V.reg.ROOT / run_id, logs / run_id, ignore=shutil.ignore_patterns('*.npz', '*.pdf', '*.md'))
    source = dict(pr='PR 45', run=SEAL_RUN, record='predictive_seal', content_sha256=sealed['content_sha256'])
    row = lambda key, path, role, blocking, present, restricts, src, **ident: dict(  # noqa: E731
        id=key, path=path, role=role, blocking=blocking, present=present, source=src, identity=ident,
        **(restricts or dict(step2b=['all'], later=[])))
    rows = [row('training_data', 'data/raw/bank-additional-full.csv', 'training data', True, True, None,
                dict(pr='PR 39')),
            row('archive.seal_predictions', f'research_logs/pr45/{SEAL_RUN}/nested_predictions.npz', 'seal', True,
                True, None, source),
            row('archive.landscape', 'research_logs/pr45/c4_20261202_130211/operating_landscape.npz', 'landscape',
                False, False, V.RESTRICTS['landscape'], dict(pr='PR 45', run='c4_20261202_130211',
                                                             record='operating_landscape')),
            *(row(f'artifact.{arm}', e['path'], f'Commit 6 {arm}', False, False, V.RESTRICTS['artifacts'],
                  dict(pr='PR 45', run=V.COMMIT6['run'], record='artifact_freeze'), sha256=e['sha256'])
              for arm, e in p['commit6']['artifact_freeze']['artifacts'].items())]
    monkeypatch.setattr(V, 'EXPECTED', _expected(a))
    monkeypatch.setattr(V, 'parents', lambda: p)
    monkeypatch.setattr(V, 'local_inputs', lambda: rows)
    monkeypatch.setattr(V, 'producers', lambda p: (tables, evidence, dict(receipt=dict(reproduced=True),
                                                                            sidecars={})))
    monkeypatch.setattr(V.predictive, 'load', lambda run: (sealed, a))
    monkeypatch.setattr(V.op, 'RUN', SEAL_RUN)
    monkeypatch.setattr(V.op, 'SEAL', sealed['content_sha256'])
    monkeypatch.setattr(V.F, 'router_rate', lambda p: RATE)
    monkeypatch.setattr(V.reg, 'ROOT', logs)
    for target in (V.n.Formula, V.n.MetaXGB, V.S.Trees):          # zero estimator fits
        monkeypatch.setattr(target, 'fit', lambda *x, **k: pytest.fail('Step 2A fitted a model'))

    run = V.run(root=root)
    assert V.run(verify=run, root=root) == run
    saved = {name: V.records.read_run_record(run, name, root=root) for name in (*V.CONTENT, V.RUNTIME)}
    boundary, inventory, registered = (saved[name] for name in V.CONTENT)
    assert boundary['fits'] == V.FITS and registered['fits'] == V.FITS
    assert registered['input_boundary'] == boundary['content_sha256']
    assert registered['evidence_inventory'] == inventory['content_sha256']
    assert registered['registration']['canonical_sha256'] == V.REGISTRATION_SHA256
    assert registered['comparison']['canonical_sha256'] == V.B.COMPARISON_SHA256
    assert boundary['bound']['landscape']['status'] == 'absent'
    assert {a['status'] for a in boundary['artifacts'].values()} == {'absent'}
    assert any(t.startswith('D5') for t in boundary['availability']['step2b_restricted'])
    assert boundary['base_rates']['new_rows']['rate'] == RATE
    assert boundary['stage4']['voter_cuts']['glass'][2] == dict(stage1=.1 + 2 / 100, stage3=.2)
    assert set(boundary['lineage']['partitions']) == {'0', '1', '2', '3', '4'}
    manifest = {d['id']: d for d in boundary['dependencies']}
    assert manifest['archive.seal_predictions']['step2b']['missing'] == 'fail closed'
    assert manifest['archive.landscape']['step2b']['missing'] == 'restricted'
    assert manifest['archive.landscape']['step2a']['status'] == 'absent'
    assert manifest['record.pr45.predictive_seal']['identity']['content_sha256'] == sealed['content_sha256']
    assert {'specification.pr45.comparison', 'registration.pr46.stage_value_diagnostics'} <= set(manifest)

    for arm, entry in inventory['arms'].items():
        items = {i['id']: i for i in entry['items']}
        assert all(set(inventory['required_fields']) <= set(i) for i in items.values())
        for name in ('labels_and_errors', 'fold_identities', 'router_base_rate', 'rule_or_band_proxy'):
            assert items[name]['eligibility']['predictive'].startswith('ineligible')
        assert items['calibration_residual']['eligibility']['predictive'].startswith('ineligible as computed')
        assert items['router_confidence']['eligibility']['predictive'] == 'eligible'
        assert items['rule_or_band_identity']['eligibility']['predictive'].startswith('conditional')
        assert items['stage3_proba']['properties']['rows'] == len(a['y'])
        assert set(items['calibration_residual']['properties']) == {'0', '1', '2', '3', '4'}
        glass = arm == 'glass'
        assert (items['route']['interpretability'] == 'not required (OPAQUE)') != glass

    view = V.read_boundary(run, root=root, logs=logs)
    for arm, table in tables.items():
        assert V.n._digest(view.tables[arm]) == V.n._digest(table)
    at = a['outer_fold'] == 1
    assert np.array_equal(view.streams['glass.formula']['terms'][at], a['glass.1.formula.outer.terms'])
    assert np.array_equal(view.inner[3]['blackbox'], a['blackbox.3.meta.inner.decision'])
    assert view.landscape is None and view.recorded_restrictions == boundary['availability']['step2b_restricted']
    report = V.summary(view, root)
    assert report['recorded']['status']['archive.landscape'] == 'absent'
    assert report['current']['status']['archive.landscape'] == 'absent' and report['current']['newly_unavailable'] == []
    assert report['current']['restrictions'] == sorted(V.RESTRICTS['landscape']['step2b'])
    assert report['effective_restrictions'] == sorted(boundary['availability']['step2b_restricted'])
    assert report['current']['status']['record.pr45.final_upstream_inputs'] == 'verified'
    assert report['runtime_seconds']['total'] >= 0 and json.dumps(report)

    changed = dict(a, y=(1 - a['y']).astype('i1'))
    (logs / SEAL_RUN / 'nested_predictions.npz').unlink()
    with open(logs / SEAL_RUN / 'nested_predictions.npz', 'xb') as fh:
        np.savez(fh, **changed)
    with pytest.raises(ValueError, match='Bound array changed'):
        V.read_boundary(run, root=root, logs=logs)
    (logs / SEAL_RUN / 'nested_predictions.npz').unlink()
    with pytest.raises(ValueError, match='archive.seal_predictions: missing'):
        V.read_boundary(run, root=root, logs=logs)
