import hashlib

import joblib
import numpy as np
import pytest

from feature_research import arbiter_freeze as F, arbiter_selection as S, holdout_producers
from tests.feature_research.test_pr43_stage4_nested import _table
from tests.feature_research.test_pr45_selection import PARAMS


def test_registered_deployment_allocation():
    budget = F.Budget(F.reg.protocol(), None)
    assert budget.seconds == 600 and budget.caps['formula'] == 4 and budget.caps['trees'] == 42


RATE = 3712 / 32950


def test_glass_reuses_the_exactly_reproduced_pr39_formula():
    p = F.parents()
    assert F.router_rate(p) == RATE
    model, source = F.glass_full(p)
    assert source['reproduction']['max_abs_difference'] == 0.0 and source['reproduction']['upstream'] == 'glass'
    assert set(model) == {'lr', 'ebm', 'weights'} and set(model['weights']) == {'lr', 'ebm', 'glass'}
    assert p['identities']['step5c']['comparison_specification'] == F.B.COMPARISON_SHA256
    p['identities']['pr39'][F.CROSSOVER] = '0' * 64
    with pytest.raises(ValueError, match='PR 39 crossover record'):
        F.glass_full(p)


def test_pins_and_upstream_identities_are_authenticated_before_any_fit(monkeypatch):
    p, seen = F.parents(), []
    monkeypatch.setattr(F, 'verify_pin', lambda pin, root: seen.append(pin))
    monkeypatch.setattr(F, 'archive_check', lambda run, name: dict(record=f'{run}/{name}'))
    checked = F.authenticate(p)
    roles = {pin.role: pin.sha256 for pin in seen}
    assert set(roles) == set(p['upstream']['roles']) | {'stage4.glass_arbiter', 'stage4.glass_arbiter_on_blackbox'}
    assert roles['stage4.glass_arbiter'].startswith('dac936b6') and len(checked['archives']) == 6
    cross = F.crossover(p)
    cross['arbiters']['glass_arbiter']['upstream_files']['stage1']['sha256'] = '0' * 64
    monkeypatch.setattr(F, 'crossover', lambda p: cross)
    with pytest.raises(ValueError, match='not fitted on the accepted producers'):
        F.authenticate(p)


def test_missing_local_inputs_write_nothing(monkeypatch):
    monkeypatch.setattr(F, 'local_inputs', lambda: ['models/lr/absent.joblib'])
    monkeypatch.setattr(F.records, 'start_run', lambda **k: pytest.fail('a run was started'))
    with pytest.raises(FileNotFoundError, match='nothing was written'):
        F.run()


@pytest.mark.parametrize('arm, kind, fits', [('glass', 'formula', 3), ('blackbox', 'trees', 37)])
def test_fit_locks_artifact_reload_and_fit_free_replay(tmp_path, monkeypatch, arm, kind, fits):
    table = _table(n=1500)
    monkeypatch.setattr(S, 'proposals', lambda: PARAMS)
    monkeypatch.setattr(S, 'sealed_cut_candidate', lambda k: 0)
    full = S.pred.comp.FORMULA.fit(S.n.FORMULA, table)
    monkeypatch.setattr(F, 'glass_full', lambda p: (full, dict(reused='synthetic')))
    p = dict(step5b=dict(transfer_locks=dict(arms=dict(blackbox=dict(specification=dict(chosen=0))))))
    budget, trees = F.Budget(F.reg.protocol(), None), S.Trees()
    spec, locks, arrays, model, scores = F.fit(arm, table, p, budget, trees)
    assert budget.counts == {kind: fits} and locks['native']['kind'] == 'native'
    arrays.update(trees.arrays)

    # The saved artifact reloads and reproduces its scores and every locked decision through the production path.
    path = tmp_path / f'{arm}.joblib'
    joblib.dump(F.bundle(arm, 'c6_test', spec, locks, model, 'x' * 64, dict(deployment_validated=False), RATE), path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = {c: F.n._array_digest(np.asarray(v)) for c, v in scores.items()}
    rows = table.drop(columns='y')
    check = F.production_check(arm, F.load(path, digest), rows, expected, locks, None)
    assert check['scores_reproduced'] and check['actions'] == F.actions(arm, scores, locks)

    # New rows: router evidence at the full-population rate is scored at that rate; fold-rate evidence is refused.
    art, state = F.load(path, digest), np.array(['pass1', 'pass2', 'uncertain'])[np.arange(len(rows)) % 3]
    new = holdout_producers.routes(rows.index, state, np.where(state == 'uncertain', 0, 0.6), RATE).assign(
        stage1_proba=rows.stage1_proba, stage3_proba=rows.stage3_proba)
    expected = F.score(art, new.assign(router_base_rate=RATE))
    got = F.score(art, new.drop(columns='router_base_rate'), new_rows=True)
    assert all(np.array_equal(got[c], expected[c]) for c in expected)
    fold = holdout_producers.routes(rows.index, state, np.where(state == 'uncertain', 0, 0.6), RATE + 1e-4)
    with pytest.raises(ValueError, match='full-population base rate'):
        F.score(art, fold.assign(stage1_proba=rows.stage1_proba, stage3_proba=rows.stage3_proba), new_rows=True)
    path.write_bytes(path.read_bytes() + b'\0')
    with pytest.raises(ValueError, match='Changed artifact'):
        F.load(path, digest)

    # Replay uses the recorded fits and archived predictions: no model is fitted again.
    for target in (S.pred.comp.FORMULA, S.n.MetaXGB):
        monkeypatch.setattr(target, 'fit', lambda *a, **k: pytest.fail('replay fitted a model'))
    again = F.fit(arm, table, p, F.Budget(F.reg.protocol(), budget.entries), S.Trees(arrays))
    assert F.records.content_digest(dict(spec=again[0], locks=again[1])) == \
        F.records.content_digest(dict(spec=spec, locks=locks))


def test_the_acceptance_gate_refuses_an_incomplete_freeze(monkeypatch, capsys):
    arm = lambda **k: {**dict(specification=dict(procedure='x'), stopped_at=None, counts={'formula': 3},  # noqa: E731
                              seconds=1.0), **k}
    art = dict(path='models/pr45/c6_x/a.joblib', sha256='0' * 64, bytes=1)
    good = {F.FIT: dict(arms=dict(glass=arm(), blackbox=arm(counts={'trees': 37}))),
            F.FREEZE: dict(artifacts=dict(glass=art, blackbox=art),
                           production_checks={a: dict(scores_reproduced=True) for a in ('glass', 'blackbox')})}
    monkeypatch.setattr(F, 'verify_pin', lambda pin, root: None)
    monkeypatch.setattr(F, 'read', lambda run_id: good)
    F.accept('c6_x')
    assert 'accepted' in capsys.readouterr().out
    bad = {F.FIT: dict(arms=dict(glass=arm(specification=dict(failure='TimeoutError: x')),
                                 blackbox=arm(counts={'trees': 43}))),
           F.FREEZE: dict(artifacts=dict(blackbox=art), production_checks=dict(blackbox=dict(scores_reproduced=False)))}
    monkeypatch.setattr(F, 'read', lambda run_id: bad)
    with pytest.raises(SystemExit, match='glass: TimeoutError') as exc:
        F.accept('c6_x')
    assert all(t in str(exc.value) for t in ('glass: no artifact', "{'trees': 43}", 'did not reproduce'))
