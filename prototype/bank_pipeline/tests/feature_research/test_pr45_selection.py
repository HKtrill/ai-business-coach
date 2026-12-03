import numpy as np
import pandas as pd
import pytest

from feature_research import arbiter_landscape as land, arbiter_selection as S, arbiter_transfer as T
from tests.feature_research.test_pr43_stage4_nested import _table


def test_rules_are_authenticated(tmp_path, monkeypatch):
    value = S.rules()
    assert value['parents']['supplement']['canonical_sha256'] == S.R.SUPPLEMENT_SHA256
    assert set(value['decisions']) == {'partial_aurc', 'endpoint', 'own_recall', 'outer_compliance'}
    changed = tmp_path / 'rules.json'
    changed.write_text(S.RULES.read_text(encoding='utf-8').replace('"1.0.0"', '"1.0.1"', 1), encoding='utf-8')
    monkeypatch.setattr(S, 'RULES', changed)
    with pytest.raises(ValueError, match='Changed Step 5B selection rules'):
        S.rules()


def evaluation(verdict='comparable', area=-.01, own=True, support=True, er=.67):
    pooled = dict(effective_recall=er, positive_retention=.99, negative_retention=.99)
    stream = lambda ok: dict(own_full_effective_recall=.69, policies={  # noqa: E731
        'recall_oriented': {'0.02': dict(pooled=pooled, own_recall=ok, outer_support=support)}})
    row = dict(benefit=.003, interval=[-.001, .004], level=1 - .05/6, sd=.002, effective_recall_gap=0., coverage_gap=0.,
               verdict=verdict, role='primary', partial_aurc=dict(difference=area, folds=[area]*5))
    return dict(streams={'glass.normalized': stream(own), 'glass.formula': stream(True)},
                comparisons={S.label('glass', 'normalized', 'formula'): row})


@pytest.mark.parametrize('kwargs, disposition', [
    (dict(), 'comparable'),
    (dict(verdict='improved'), 'qualified pending transfer'),
    (dict(verdict='improved', area=.006), 'rejected'),            # partial AURC is a hard safeguard
    (dict(verdict='improved', own=False), 'rejected'),            # own native recall
    (dict(verdict='noninferior'), 'not promoted'),                # loss is the only Step 5B endpoint
    (dict(verdict='worse'), 'rejected'),
    (dict(verdict='not recall-matched', area=.1), 'inconclusive'),
])
def test_registered_dispositions(kwargs, disposition):
    out = S.candidate(evaluation(**kwargs), {}, None, None, None, 'glass', 'normalized', 'formula')
    assert out['disposition'] == disposition
    if disposition == 'rejected' and kwargs.get('area'):
        assert out['failures'] == ['partial_aurc']


def test_native_primary_failing_own_recall_falls_back_to_full_coverage():
    y, fold = np.tile([1, 0, 0, 0], 250), np.repeat(np.arange(5), 200)   # >= 20 of each class per fold
    d = np.tile([1, 1, 0, 0], 250).astype('i1')
    a = {f'glass.{k}.formula.outer.decision': d[fold == k] for k in range(5)}
    outer = dict(target=dict(pooled_requested=.98, met=[False]*5), review_budget=dict(positive=dict(met=[True]*5),
                 negative=dict(met=[True]*5)), pooled=False, compliant=False)
    block = dict(pooled=dict(effective_recall=.97, precision=.5, accuracy=.7, f1=.6, f2=.8, coverage=.99,
                             positive_retention=1., negative_retention=.98, loss=.2), outer=outer, cuts=[],
                 review_inclusive_recall=1., review_volume={}, fitting_local={}, outer_support=True, own_recall=False)
    ev = dict(streams={'glass.formula': dict(own_full_effective_recall=1., policies={
        p: {'0.02': block} for p in (S.PROFILE, *S.PRESETS)})})
    out = S.native(ev, a, y, fold, 'glass')
    assert out['adopted']['policy'] == 'native' and out['adopted']['pooled']['coverage'] == 1
    assert out['primary']['status'].endswith('fails own native recall') and out['adopted']['outer_support']
    assert all(p['status'].startswith('candidate preset, not adopted') for p in out['presets'].values())


def test_deferral_only_effect_holds_the_call_cut():
    y = np.tile([1, 0, 0, 0], 50)
    fold = np.repeat(np.arange(5), 40)
    s = np.tile([.9, .5, .45, .1], 50)
    keep = (s >= .8) | (s <= .2)                                       # band (0.2, 0.8) goes to review
    d = (s >= .8).astype('i1')
    a = {f'blackbox.{k}.meta.outer.ranking': s[fold == k] for k in range(5)}
    cuts = [dict(upper=.8, lower=.2, full=False, class_threshold=.5)]*5
    ev = dict(streams={'blackbox.meta': dict(policies={'balanced': {'0.02': dict(pooled={}, cuts=cuts)}})})
    out = S.deferral_only(ev, {'blackbox.meta.balanced.0.02.decision': d, 'blackbox.meta.balanced.0.02.retain': keep},
                          a, y, fold)['blackbox.meta.balanced.0.02']
    pooled = out['pooled']
    assert pooled['band_positives'] == 0 and pooled['band_negatives'] == 100
    assert pooled['effect']['effective_recall'] == 0 and pooled['effect']['coverage'] == pytest.approx(-.5)
    assert pooled['effect']['loss'] == pytest.approx(.25*100/200)     # deferring correct rejections only costs review
    assert len(out['folds']) == 5


def test_crossover_contrasts_share_unit_draws(monkeypatch):
    rng = np.random.default_rng(1)
    y, fold = (rng.random(500) < .2).astype(int), np.repeat(np.arange(5), 100)
    keys = ('glass.formula', 'glass.meta', 'blackbox.formula', 'blackbox.meta', 'glass.normalized')
    decisions = {k: (rng.random(500) < .3).astype('i1') for k in keys}
    a = {f'{k.split(".")[0]}.{j}.{k.split(".")[1]}.outer.decision': decisions[k][fold == j] for k in keys for j in range(5)}
    full = dict(content_sha256='f', seal='s', metrics={}, paired_ap={})
    for k, d in decisions.items():
        pooled = {c: int(np.sum((d == u) & (y == v))) for c, (u, v) in zip(('tp', 'fp', 'fn', 'tn'),
                                                                           ((1, 1), (1, 0), (0, 1), (0, 0)))}
        full['metrics'][k] = dict(pooled=pooled, folds=[{}]*5)
    for group in (S.CROSS, S.NORMALIZED):
        for keys_, _ in group:
            full['paired_ap'][' / '.join(keys_)] = dict(benefit=0., interval=[0., 0.])
    monkeypatch.setattr(S, 'stratified_row_weights', lambda *args: (np.ones(500, int) for _ in range(3)))
    out = S.crossover(full, a, y, fold)
    loss = lambda k: (np.sum((decisions[k] == 1) & (y == 0)) + 2*np.sum((decisions[k] == 0) & (y == 1)))/500  # noqa: E731
    within = out['contrasts']['glass.meta / glass.formula']
    assert within['loss']['estimate'] == pytest.approx(loss('glass.formula') - loss('glass.meta'))
    twice = out['contrasts']['glass.meta / glass.formula / blackbox.formula / blackbox.meta']['loss']['estimate']
    interaction = loss('glass.meta') - loss('glass.formula') + loss('blackbox.formula') - loss('blackbox.meta')
    assert twice == pytest.approx(-interaction)
    for row in out['contrasts'].values():
        for metric in ('loss', *S.METRICS):
            assert row[metric]['interval'] == pytest.approx([row[metric]['estimate']]*2)
    assert set(out['roles']['controlled crossover']) == set(S.CELLS)


# --------------------------------------------------------------------------- synthetic transfer pool
PARAMS = [dict(learning_rate=.1 + .02*i, max_depth=2 + i % 2, min_child_weight=1., n_estimators=15, reg_alpha=0.,
               reg_lambda=1., subsample=.9) for i in range(12)]


def holdout_digest(frame, index):
    return S.n._digest(pd.DataFrame({c: frame[c] for c in ('ranking', 'decision', 'confidence')}, index=index))


@pytest.fixture
def pool(tmp_path, monkeypatch):
    root = tmp_path / 'pr45'
    root.mkdir()
    monkeypatch.setattr(S.reg, 'ROOT', root)
    serial = iter(range(1, 100))
    monkeypatch.setattr(S.records, 'new_run_id', lambda commit: f'c{commit}_20990101_{next(serial):06d}')
    t = _table(n=3600)
    train, held = t.iloc[:3200], t.iloc[3200:]
    hosts = dict(full=held.drop(columns='y'),
                 average=held.drop(columns='y').assign(stage1_proba=lambda f: f.stage1_proba*.98))
    ids = S.n.FoldPlan.build(train.y.to_numpy(), 3, 42).fold_id
    fitted = [S.pred.comp.FORMULA.fit(S.n.FORMULA, train[ids != j]) for j in range(3)]
    pieces = [S.pred.formula(fitted[j], train[ids == j].drop(columns='y'), False) for j in range(3)]
    order = np.argsort(np.concatenate([np.flatnonzero(ids == j) for j in range(3)]))
    inner = {c: np.concatenate([p[c] for p in pieces])[order] for c in pieces[0]}
    full_formula = S.pred.comp.FORMULA.fit(S.n.FORMULA, train)
    digests = dict(fitting_oof=holdout_digest(inner, train.index),
                   **{mode: holdout_digest(S.pred.formula(full_formula, rows, False), rows.index)
                      for mode, rows in hosts.items()})
    history = {arm: dict(formula=full_formula, locked_prediction_digests=dict(glass_formula=digests),
                         content_sha256=arm*4, split=dict(holdout_ids='h'*64)) for arm in S.n.UPSTREAMS}
    events = []

    def outcomes():
        events.append(('labels', tuple(sorted(p.name for p in root.glob('*/*.json')))))
        return held.y.to_numpy()

    def logged(kind, real, label=lambda *a, **k: a[0]):
        def call(*args, **kwargs):
            out = real(*args, **kwargs)
            events.append((kind, label(*args, **kwargs)))
            return out
        return call
    monkeypatch.setattr(S, 'required', lambda: (history, []))
    monkeypatch.setattr(T, 'transfer_split', lambda: (None, train.y, held.index, outcomes))
    for name in ('parents', 'load', 'read'):          # the real readers need the authoritative local archives
        monkeypatch.setattr(dict(parents=S.op, load=S.predictive, read=S.R)[name], name,
                            lambda *a, name=name: events.append(('authenticate', name)))
    monkeypatch.setattr(T, 'frozen_frames', logged('frames', lambda arm, *args: (train, hosts)))
    monkeypatch.setattr(T.TransferBudget, 'fit', logged('fit', T.TransferBudget.fit, lambda self, kind, key, *a: key))
    monkeypatch.setattr(S.records, 'read_run_record', logged('read', S.records.read_run_record, lambda r, name, **k: name))
    monkeypatch.setattr(S.land, '_archive', logged('archive', S.land._archive, lambda folder, name, *a: name))
    monkeypatch.setattr(S, 'holdout_cells', logged('score', S.holdout_cells))
    monkeypatch.setattr(S, 'proposals', lambda: PARAMS)
    real, chosen = S.n.MetaXGB.select, {}

    def recording(self, *args):                       # nested choices match the pool's own choice in folds 0-3
        out = real(self, *args)
        chosen['value'] = out[0]
        return out
    monkeypatch.setattr(S.n.MetaXGB, 'select', recording)
    monkeypatch.setattr(S, 'sealed_cut_candidate', lambda k: chosen['value'] if k < 4 else -1)
    natives = {arm: dict(adopted=dict(policy='native'), primary=dict(status='registered experimental configuration, '
                                                                            'not adopted: fails own native recall'),
                         presets={p: dict(status='candidate preset, not adopted') for p in S.PRESETS})
               for arm in S.n.UPSTREAMS}
    selection = dict(content_sha256='s'*64, run=dict(finished_utc='2000-01-01T00:00:00Z'),
                     selected={arm: dict(procedure=land.REFERENCE[arm]) for arm in S.n.UPSTREAMS},
                     native=natives, research_comparators={})
    monkeypatch.setattr(S, 'selection_record', lambda run: selection)
    return root, events


def test_transfer_locks_precede_holdout_and_replay_is_fit_free(pool, monkeypatch):
    root, events = pool
    run = S.run_transfer('selection')
    order = [kind for kind, _ in events]
    where = lambda event: events.index(event)  # noqa: E731
    fits = [i for i, kind in enumerate(order) if kind == 'fit']
    scores = [i for i, kind in enumerate(order) if kind == 'score']
    assert max(i for i, kind in enumerate(order) if kind in ('authenticate', 'frames')) < fits[0]
    assert fits[-1] < where(('read', 'transfer_locks')) < where(('archive', 'transfer_locks.npz')) < scores[0]
    labels, = [i for i, kind in enumerate(order) if kind == 'labels']
    assert scores[-1] < labels and 'transfer_evaluation.json' not in events[labels][1]
    out = S.read(run, (S.LOCKS, S.EVALUATION, S.HANDOFF))
    arms = out[S.LOCKS]['arms']
    assert arms['glass']['counts'] == {'formula': 3, 'replica.formula': 5}
    assert arms['blackbox']['counts'] == {'trees': 37, 'replica.trees': 5}
    assert arms['blackbox']['specification']['matched_outer_partitions'] == [0, 1, 2, 3]
    for arm in S.n.UPSTREAMS:
        locks = arms[arm]['locks']
        assert set(locks['pool']) >= set(S.POLICIES) and len(locks['local']) == 5
        for name in S.POLICIES:
            result = out[S.EVALUATION]['results'][arm][name]
            assert result['status'] in ('cleared for matched specification only', 'failed', 'inconclusive')
            assert result['scope']['matched_outer_partitions'] and 'holdout_own_recall' in result
            native = result['holdout_own_recall']
            assert native['met'] == (native['effective_recall'] >= native['floor'])
        handoff = out[S.HANDOFF]['arms'][arm]
        assert handoff['native_freeze'] in ('resolved', 'unresolved', 'failed')
        assert not handoff['registered_primary']['deployment_validated']
        assert not any(p['deployment_validated'] for p in handoff['presets'].values())
    results = out[S.EVALUATION]['results']
    assert results['glass']['native']['cut_transfer'].startswith('not applicable')
    assert not any(k.startswith('fold') for k in results['glass']['native']['contrasts'])
    assert results['blackbox']['native']['cut_transfer'] == 'class cut'
    assert sum(k.startswith('fold') for k in results['blackbox']['recall_oriented']['contrasts']) == 10
    assert results['glass']['native']['holdout_own_recall']['met']
    monkeypatch.setattr(S.pred.comp.FORMULA, 'fit', lambda *a: pytest.fail('formula refit during replay'))
    monkeypatch.setattr(S.Trees, 'fit', lambda *a: pytest.fail('tree refit during replay'))
    assert S.run_transfer('selection', verify=run) == run
    path = root / run / 'transfer_evaluation.npz'
    path.write_bytes(path.read_bytes()[:-8] + bytes(8))
    with pytest.raises(Exception):
        S.run_transfer('selection', verify=run)


@pytest.mark.parametrize('mode', ['fit', 'score', 'time'])
def test_failures_complete_authenticated_replayable_records(pool, monkeypatch, mode):
    failed = dict(fit=['glass'], score=['blackbox'], time=['glass', 'blackbox'])[mode]
    if mode == 'fit':                                  # first formula replica fails numerically
        real, calls = S.pred.comp.FORMULA.fit, []

        def fit(*args):
            calls.append(1)
            if len(calls) == 4:
                raise FloatingPointError('overflow')
            return real(*args)
        monkeypatch.setattr(S.pred.comp.FORMULA, 'fit', fit)
    elif mode == 'score':                              # held-out rows (no labels) give nonfinite Meta scores
        real = S.n.MetaXGB.score
        monkeypatch.setattr(S.n.MetaXGB, 'score', lambda self, model, rows: real(self, model, rows) if 'y' in rows
                            else pd.DataFrame(dict(ranking=np.nan), index=rows.index))
    else:
        protocol = S.reg.protocol()
        protocol['budget']['seconds']['transfer_per_upstream'] = 1e-9
        monkeypatch.setattr(S.reg, 'protocol', lambda: protocol)
    run = S.run_transfer('selection')
    out = S.read(run, (S.LOCKS, S.EVALUATION, S.HANDOFF))
    expected = dict(fit='TransferFitFailure', score='ScoringFailure', time='TimeoutError')[mode]
    for arm in S.n.UPSTREAMS:
        results, handoff = out[S.EVALUATION]['results'][arm], out[S.HANDOFF]['arms'][arm]
        assert set(results['seconds']) == {'pool', 'scoring', 'total', 'cap'} and handoff['fits']['seconds']
        if arm in failed:
            assert all(results[p]['status'] == 'inconclusive' and results[p]['reason'].startswith(expected)
                       for p in S.POLICIES)
            assert handoff['native_freeze'] == 'unresolved' and not handoff['adopted_policy']['deployment_validated']
        else:
            assert 'contrasts' in results['native']
    monkeypatch.setattr(S.pred.comp.FORMULA, 'fit', lambda *a: pytest.fail('formula refit during replay'))
    monkeypatch.setattr(S.Trees, 'fit', lambda *a: pytest.fail('tree refit during replay'))
    assert S.run_transfer('selection', verify=run) == run


def test_unmatched_meta_specification_withholds_clearance():
    scope = dict(matched_outer_partitions=[])
    locks = dict(pool=dict(native=dict(kind='native', cut=.5)), local=[dict(native=dict(kind='native', cut=.5))]*5)
    out = S.assess('blackbox', np.zeros(4), {}, locks, 'native', scope)
    assert out['status'] == 'inconclusive' and 'matches no nested selection' in out['reason']
