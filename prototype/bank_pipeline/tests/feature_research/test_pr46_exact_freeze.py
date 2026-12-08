"""Step 5B handoff, cache boundaries and ordinary full-coverage scoring."""
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from feature_research import exact_policy_freeze as X


@pytest.fixture(scope='module')
def parents():
    return X.historic()


def test_plan_binds_sources_and_spent_pools(parents):
    plan = X.plan(parents)
    assert plan['glass']['sensitivity'] == plan['glass']['full_selections'] == 1
    assert plan['blackbox']['sensitivity'] == plan['blackbox']['full_selections'] == 0
    assert plan['historical']['spent'] == ['glass.formula', 'blackbox.meta']
    assert plan['historical']['formula'] == 'failed'
    assert plan['historical']['meta']['matched_outer_partitions'] == []
    assert plan['allocation']['estimator_fits'] == 0
    assert plan['implementation'] and all(plan['implementation'].values())


def test_changed_windows_bytes_even_with_new_sidecar(tmp_path):
    folder = tmp_path / X.STEP5A
    shutil.copytree(X.ROOT / X.STEP5A, folder)
    path = folder / 'outer_selection.json'
    blob = path.read_bytes() + b' '
    path.write_bytes(blob)
    path.with_suffix('.json.sha256').write_text(hashlib.sha256(blob).hexdigest())
    with pytest.raises(ValueError, match='Authoritative Windows'):
        X.accepted(tmp_path)


def test_incompatible_meta_configuration_at_same_cut(parents):
    _, hand, _, old, _, fit, _ = parents
    target = fit['arms']['blackbox']
    wrong = dict(target, specification=dict(target['specification'], chosen=4))
    with pytest.raises(ValueError, match='scope'):
        X.meta_identity(hand['arms']['blackbox']['selected'], wrong, old['transfer_locks']['arms']['blackbox'],
                        old['transfer_evaluation']['results']['blackbox']['native'])


def test_fitting_local_raw_cut_and_full_coverage():
    score = np.array([.2, .44, .44, .91])
    lock = X.match(score, [0, 1, 1, 1], [0, 1, 1, 0])
    assert lock['cut'] == .44
    scores = X.actions(score, [(k, score.copy()) for k in range(5)], dict(pool=lock, local=[lock] * 5))
    assert np.array_equal(scores['full.full'], [0, 1, 1, 1])
    assert len(scores) == 17


def test_lock_archive_and_label_release_order(tmp_path, monkeypatch):
    run = X.rr.start_run(commit=5, seeds={}, root=tmp_path)
    X.checkpoint(run, X.PLAN, {'registered': True}, False)
    y = np.array([0, 1, 0, 1] * 5)
    raw = np.where(y, .7, .2)
    fold = np.repeat(np.arange(5), 4)
    events = []

    train = pd.Series(y, index=np.arange(200, 220))
    held_index = pd.Index(np.arange(500, 520))
    fold = X.F.n.FoldPlan.build(y, 5, 42).fold_id
    folder = tmp_path / 'holdout_cache/glass'
    monkeypatch.setattr(X.F.n, 'LOGS', tmp_path)
    entries = []
    for k in [0, 1, 2, 3, 4, -1]:
        prefix = raw[fold == k]
        values = np.r_[prefix, raw]
        arrays = dict(raw=values, stage3_raw=values.copy())
        info = dict(validation_rows=len(prefix), holdout_rows=len(held_index))
        _, receipt = X.T.hold.checkpoint(folder, 'binding', 'stage3', k, lambda: (arrays, info))
        entries.append(receipt)
    history = dict(binding='binding', folds={'stage3': X.digest(fold)}, ledger=dict(stage3=entries),
                   split={k: X.digest(pd.util.hash_pandas_object(i).to_numpy())
                         for k, i in [('fit_ids', train.index), ('holdout_ids', held_index)]})
    reader = X.raw_reader

    def observed_reader(*args):
        prefix, release_raw = reader(*args)
        def observed_release():
            X.rr.read_run_record(run.run_id, X.LOCKS, root=tmp_path)
            events.append('score')
            return release_raw()
        return prefix, observed_release
    monkeypatch.setattr(X, 'raw_reader', observed_reader)

    def release():
        seal = X.rr.read_run_record(run.run_id, X.SCORES, root=tmp_path)
        X.F.land._archive(run.folder, 'exact_transfer_scores.npz', None, seal['arrays'], False)
        events.append('labels')
        return y

    monkeypatch.setattr(X.T, 'transfer_split', lambda: ({}, train, held_index, release))
    monkeypatch.setattr(X, 'member', lambda run, name, rec, key: y if 'inner' in key else y[fold == int(key.split('.')[2])])
    monkeypatch.setattr(X, 'assessment', lambda labels, streams: dict(status='inconclusive'))
    parents = (None, None, None, {'transfer_locks': {}}, None, None, history)
    first = X.transfer(parents, run, False, lambda point: None)
    assert X.transfer(parents, run, True, lambda point: None) == first
    assert events == (['score'] * 6 + ['labels']) * 2
    with np.load(run.folder / 'exact_transfer_scores.npz') as archive:
        broken = dict(archive)
    broken['full.full'] = 1 - broken['full.full']
    np.savez(run.folder / 'exact_transfer_scores.npz', **broken)
    with pytest.raises(ValueError, match='archive mismatch'):
        X.transfer(parents, run, True, lambda point: None)
    assert events[-1] == 'score'


def test_ordinary_raw_policy_refuses_incompatible_input():
    inputs = [*X.serving.INPUTS, 'stage3_raw']
    policy = dict(architecture='glass.B', inputs=inputs, cut=.4, review=None, router_base_rate=.1)
    rows = pd.DataFrame([[.3, .8, 'uncertain', .1, .1, .4], [.9, .9, 'pass2', .9, .1, .39]], columns=inputs)
    issued = X.serving.score(policy, rows)
    assert issued.decision.tolist() == [1, 0] and issued.retained.all()
    for bad in (rows.drop(columns='stage3_raw'), rows.assign(stage3_raw=np.nan), rows.assign(router_base_rate=.2)):
        with pytest.raises(X.serving.Stage4InputError):
            X.serving.score(policy, bad)


def test_policy_reload_rejects_model_replacement(tmp_path):
    model = tmp_path / 'model.joblib'
    X.joblib.dump({'example': True}, model)
    descriptor = dict(path=model.name, bytes=model.stat().st_size, sha256=X.F.sha256_file(model))
    target = tmp_path / 'policy.json'
    target.write_text(json.dumps(dict(schema='pr46_full_coverage/1', model=descriptor)))
    pin = X.F.sha256_file(target)
    assert X.serving.load(target, pin, tmp_path)[1] == {'example': True}
    model.write_bytes(b'wrong model')
    with pytest.raises(X.serving.Stage4InputError, match='model digest'):
        X.serving.load(target, pin, tmp_path)


def test_raw_freeze_reloads_same_batch_and_reconstructs_the_full_cut(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tests.feature_research.test_pr46_reliability_registration import _fixture_artifact

    ebm, raw_rows, y, features, oof, _ = _fixture_artifact(batch_sensitive=True)
    artifact = tmp_path / 'fixture.joblib'
    X.joblib.dump(ebm, artifact)
    producer = dict(path=artifact.name, bytes=artifact.stat().st_size, sha256=X.F.sha256_file(artifact))
    table = pd.DataFrame(dict(y=y, stage1_proba=.3, stage3_proba=.8, route='uncertain', router_score=.1,
                              router_base_rate=.1, stage3_raw=oof), index=y.index)
    for col in ('stage1_fold', 'stage2_fold', 'stage3_fold', 'router_confidence'):
        table[col] = 0
    table = table.loc[:, X.V.TABLE]
    pop = dict(train_rows=len(y), train_positives=int(y.sum()))
    parents = (dict(population=pop, content_sha256='synthetic'), dict(arms=dict(glass=dict(selected=dict(
        architecture='glass.B')))), dict(producer=producer, columns=features), None, None,
        dict(population=dict(tables_sha256=dict(glass=X.F.n._digest(table)))), None)
    reference = (oof >= .35).astype('i1')
    monkeypatch.setattr(X, 'BANK', tmp_path)
    monkeypatch.setattr(X, 'member', lambda *args: reference)
    side = SimpleNamespace(identities=pop, X_train=raw_rows)
    monkeypatch.setattr(X.training_side, 'draw_training_side', lambda **kwargs: side)
    args = ('glass', table, parents, dict(glass=dict(stream=X.digest(oof))), tmp_path)
    receipt = X.freeze_arm(*args, replay=False)
    assert receipt['cut'] == X.match(oof, y, reference)['cut']
    assert receipt['fixture']['same_batch_trace']['passed'] and receipt['executable']
    assert X.freeze_arm(*args, replay=True) == receipt


def test_holdout_alias_mismatch_is_first_visible_after_release(tmp_path, monkeypatch):
    monkeypatch.setattr(X.F.n, 'LOGS', tmp_path)
    folder = tmp_path / 'holdout_cache/glass'
    arrays = dict(raw=np.array([.2, .7]), stage3_raw=np.array([.2, .9]))
    _, entry = X.T.hold.checkpoint(folder, 'binding', 'stage3', 0, lambda: (
        arrays, dict(validation_rows=1, holdout_rows=1)))
    prefix, held = X.raw_reader(dict(binding='binding'), entry, 1)
    assert prefix.tolist() == [.2]
    with pytest.raises(ValueError, match='cache segment'):
        held()


def test_historical_raw_column_and_both_reader_contracts(parents, monkeypatch):
    sel, _, contract, _, _, fit, _ = parents
    pin = sel['parents']['step2a']
    boundary = X.F.B.read(pin['run'], 'input_boundary', pin['input_boundary'], X.ROOT)
    seal_pin = sel['parents']['pr45']['predictive_seal']
    seal = X.F.B.read(seal_pin['run'], 'predictive_seal', seal_pin['content_sha256'])
    assert tuple(boundary['producers']['columns']) == X.V.TABLE == X.F.upstream_baselines.COLUMNS
    assert X.V.TABLE[-2:] == ('stage3_raw', 'stage3_proba')
    assert seal['inputs']['tables_sha256'] == boundary['producers']['tables_sha256'] == fit['population']['tables_sha256']
    assert seal['predictions']['arrays']['glass.stage3_raw']['sha256'] == contract['checks']['oof_alignment']['sha256']
    # Exercise the two return shapes without the ignored six producers or nested archive.
    tables = {arm: pd.DataFrame({c: [0, 1] for c in X.V.TABLE}) for arm in ('glass', 'blackbox')}
    arrays = {'row_id': np.arange(2), 'y': np.arange(2)}
    for arm, frame in tables.items():
        arrays.update({arm + '.' + c: frame[c].to_numpy() for c in X.V.TABLE if c != 'y'})
    hashes = {arm: X.F.n._digest(frame) for arm, frame in tables.items()}
    upstream = dict(population=dict(train_rows=2, train_positives=1), tables_sha256=hashes, versioned_sidecars={})
    monkeypatch.setattr(X.F.predictive, 'load', lambda run: (dict(inputs=dict(tables_sha256=hashes)), arrays))
    monkeypatch.setattr(X.V.upstream, 'verified_inputs', lambda: (tables, upstream))
    monkeypatch.setattr(X.V, 'check_population', lambda *args, **kwargs: None)
    produced, _, _ = X.V.producers(dict(upstream=upstream))
    sealed = X.F.tables(upstream)
    for arm in tables:
        pd.testing.assert_frame_equal(produced[arm], sealed[arm])


def test_own_recall_uses_reference_calls_and_can_fail(monkeypatch):
    monkeypatch.setattr(X.T, 'transfer_statistics', lambda *args: dict(cells={'full.full': {'effective_recall': .5}},
                                                                         contrasts={}))
    report = X.assessment(np.array([1, 1, 0]), {'own_full_coverage': np.array([1, 1, 0])})
    assert report['own_recall']['floor'] == .98
    assert not report['own_recall']['met']


def test_preflight_failure_does_not_spend_and_success_is_single_use(tmp_path, monkeypatch, parents):
    monkeypatch.setattr(X, 'ROOT', tmp_path)
    monkeypatch.setattr(X, 'historic', lambda: parents)
    # Simulate a dependency disappearing after a passing registration.
    available = True
    def readiness(parents, plan):
        errors = {} if available else {'pool': {'detail': 'missing raw EBM cache'}}
        return dict(plan=X.rr.content_digest(plan), ready=available, errors=errors), {}
    monkeypatch.setattr(X, 'readiness', readiness)
    token = tmp_path / ('allocation_' + X.STEP5A + '.txt')
    monkeypatch.setattr(X.rr, 'new_run_id', lambda commit: 'c5_20261208_090001')
    blocked = X.register()
    available = False
    X.execute(blocked)
    assert not token.exists()
    saved = X.rr.read_run_record(blocked, X.RESULT, root=tmp_path)
    assert saved['sensitivity_spent'] is False and saved['arms']['glass']['transfer']['status'] == 'blocked'
    available = True
    X.execute(blocked, replay=True)
    monkeypatch.setattr(X.rr, 'new_run_id', lambda commit: 'c5_20261208_090002')
    ready = X.register()
    executions = []
    monkeypatch.setattr(X, 'adjudicate', lambda *args: executions.append(ready))
    X.execute(ready)
    assert token.read_text().strip() == ready
    monkeypatch.setattr(X.rr, 'new_run_id', lambda commit: 'c5_20261208_090003')
    with pytest.raises(FileExistsError):
        X.execute(X.register())
    assert executions == [ready]


def test_preflight_reports_incompatible_cache_without_selecting(monkeypatch, parents):
    plan = X.plan(parents)
    def incompatible(history):
        raise ValueError('Raw cache receipt mismatch')
    monkeypatch.setattr(X, 'pool_inputs', incompatible)
    monkeypatch.setattr(X, 'pool_locks', lambda *args: pytest.fail('selected cuts during preflight'))
    report, _ = X.readiness(parents, plan)
    assert not report['ready']
    assert report['errors']['pool'] == dict(type='ValueError', detail='Raw cache receipt mismatch')
