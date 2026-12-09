"""PR 46 Commit 6, Step 6C: comparison specification amendment 1.1.0.

Its bindings and changes are checked against the committed 1.0.0 and protocol 1.0.1. Its references are checked
against a checkpoint sealed here under simulated availability (as in test_pr46_checkpoint), which binds the same
accepted records; the accepted checkpoint itself is authenticated by default where its record is present."""
import copy
import json

import pytest

from feature_research import arbiter_refinement as R
from feature_research import pr46_amendment as A
from feature_research import pr46_checkpoint as C
from feature_research import pr46_figures as P

SIMULATED = dict(state='passed', detail='simulated')


@pytest.fixture(scope='module')
def standin(tmp_path_factory):
    root = tmp_path_factory.mktemp('checkpoint')
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(C, 'authenticators', lambda recs: dict.fromkeys(('step2b', 'step3b', 'step4a', 'step4b'), SIMULATED))
        mp.setattr(C, 'artifacts', lambda recs: {a: SIMULATED for a in C.ARMS})
        run_id, saved = C.run(root=root, runner=lambda command: 0)
    expected = dict(content_sha256=saved['content_sha256'],
                    record_sha256=C.sha256_file(root / run_id / (C.NAME + '.json')))
    return P.read(run_id, root=root, expected=expected)


def test_the_amendment_binds_1_0_0_and_protocol_1_0_1_and_changes_only_what_it_names():
    value, base = A.read()
    assert value['amendment']['amends']['canonical_sha256'] == C.COMPARISON['canonical_sha256'] == \
        '4f36b4d4ed1082cccc0ebe296a04d6d55712dd0a35342a562c0b5665bbc0ad75'
    assert value['parent_protocol']['canonical_sha256'] == \
        'ba7fc0486dcae7e0cdfbfe401daa468248260c5e3a5084961398f84b9cd40ead'
    assert [c['path'] for c in value['changes']] == list(A.CHANGED)
    spec = A.specification()
    assert spec['version'] == '1.1.0' and base['version'] == '1.0.0'
    assert [C.at(spec, p) for p in A.CHANGED] == [c['v1_1_0'] for c in value['changes']]
    for path in A.CHANGED:
        parent, _, leaf = path.rpartition('.')
        C.at(spec, parent)[leaf] = C.at(base, path)
    assert {**spec, 'version': '1.0.0'} == base                  # nothing else differs from 1.0.0
    assert value['changes'][2]['v1_1_0'].startswith(base['evidence_tiers']['full_refit_transfer'].split(':')[0])


def test_read_refuses_a_changed_file_or_a_change_not_read_from_1_0_0(tmp_path, monkeypatch):
    value = json.loads(A.AMENDMENT.read_text(encoding='utf-8'))
    path = tmp_path / A.AMENDMENT.name
    path.write_text(json.dumps(value, indent=2) + ' ', encoding='utf-8')
    monkeypatch.setattr(A, 'AMENDMENT', path)
    A.read()                                                     # whitespace leaves the canonical digest unchanged
    edited = copy.deepcopy(value)
    edited['changes'][0]['v1_0_0'] = 'PR 46 candidates; reported apart from every role above.'
    path.write_text(json.dumps(edited, indent=2), encoding='utf-8')
    with pytest.raises(ValueError, match='Changed comparison amendment'):
        A.read()
    monkeypatch.setattr(A, 'AMENDMENT_SHA256', R.canonical(path))
    with pytest.raises(ValueError, match='roles.pr46: the amendment does not amend 1.0.0 as written'):
        A.read()


def test_the_references_are_the_checkpoints_and_bound_to_it_alone(standin):
    value, _ = A.read()
    with pytest.raises(ValueError, match='bound to another checkpoint'):
        A.references(value, standin)                             # the stand-in is never the accepted checkpoint
    rebound = copy.deepcopy(value)
    rebound['evidence']['checkpoint'] = dict(run=standin['run'], record=C.NAME,
                                             content_sha256=standin['checkpoint']['content_sha256'],
                                             record_sha256=standin['record_sha256'])
    refs = A.references(rebound, standin)                        # same accepted records, so the same references
    assert refs['glass'] == dict(architecture='glass.B', cut=0.40572009452268815, review=None,
                                 deployment_validated=False,
                                 transfer=dict(sensitivity='failed', exact_frozen_policy='inconclusive'))
    assert refs['blackbox'] == dict(architecture='blackbox.meta', cut=0.5, review=None, deployment_validated=False,
                                    transfer=dict(sensitivity='inconclusive', exact_frozen_policy='inconclusive'))
    for edit in (('pr46_references', 'glass', 'cut'), ('architecture_references', 'blackbox', 'stages'),
                 ('review_policies', 'glass', 'promotion')):
        changed = copy.deepcopy(rebound)
        changed[edit[0]][edit[1]][edit[2]] = 'promoted' if edit[2] == 'promotion' else 0.4 if edit[2] == 'cut' else []
        with pytest.raises(ValueError, match=f'{edit[1]} .* differs'):
            A.references(changed, standin)


def test_the_amendment_keeps_the_cascades_the_roles_and_the_limitations_and_requires_1_2_0():
    value, base = A.read()
    assert 'not cascade architectures' in value['changes'][0]['v1_1_0']
    assert all(r['status'].startswith('unchanged by PR 46') for r in value['architecture_references'].values())
    assert all('not adoption as the cascade architecture' in r['role'] for r in value['pr46_references'].values())
    assert [value['review_policies'][a]['adopted'] for a in C.ARMS] == [None, None]
    assert value['preserved_roles']['unchanged'] == [r for r in base['roles'] if r != 'pr46']
    assert {'pr39', 'pr45', 'pr46'} <= set(value['preserved_roles'])
    assert value['limitations'][0].startswith('F39: ')
    assert any('deployment-validated' in x for x in value['limitations'])
    future = value['prospective_amendment']
    assert future['version'] == '1.2.0' and 'test-side evaluation of a PR 47 architecture' in future['required_before']
    assert 'requires the prospective amendment' in value['changes'][1]['v1_1_0']
    assert value['amendment']['retroactive'].startswith('None.')


def test_the_accepted_checkpoint_authenticates_the_amendment_by_default(capsys):
    if not (C.ROOT / P.CHECKPOINT['run'] / (C.NAME + '.json')).is_file():
        pytest.skip('the accepted Step 6A checkpoint record is not in this checkout')
    assert A.main(['--authenticate']) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert out['canonical_sha256'] == A.AMENDMENT_SHA256 and out['checkpoint'] == P.CHECKPOINT['run']
    assert out['changes'] == list(A.CHANGED) and out['prospective_amendment'] == '1.2.0'
