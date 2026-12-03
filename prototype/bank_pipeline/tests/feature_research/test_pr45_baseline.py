import json

import pytest

from feature_research import arbiter_baseline as B


def test_comparison_specification_is_registered_and_immutable(tmp_path, monkeypatch):
    spec = B.comparison()
    assert spec['version'] == '1.0.0' and 'g = 0.10, 0.11, ..., 1.00' in spec['selective_metrics']['grid']
    assert {'pr46', 'pr49'} <= set(spec['contrasts'])
    assert 'never acts as an additional arbiter' in spec['results_schema']['application']
    assert {'procedures', 'locking', 'locked_conditions', 'descriptive_matching'} <= set(spec['selective_metrics'])
    assert 'without the fold-SD condition' in spec['margins']['test_side']
    assert 'benefit = reference minus candidate' in spec['contrasts']['orientation']
    assert {'issued_decisions', 'comparison_populations'} <= set(spec['populations'])
    changed = tmp_path / 'comparison.json'
    changed.write_text(json.dumps(dict(spec, version='1.0.1')), encoding='utf-8')
    monkeypatch.setattr(B, 'COMPARISON', changed)
    with pytest.raises(ValueError, match='Changed comparison specification'):
        B.comparison()


def test_baseline_freezes_accepted_dispositions_and_replays(tmp_path):
    run = B.run(root=tmp_path)                       # parents are read from the repository; records go to tmp
    assert B.run(verify=run, root=tmp_path) == run
    body = B.records.read_run_record(run, B.BASELINE, root=tmp_path)
    for arm, transfer in (('glass', 'failed'), ('blackbox', 'inconclusive')):
        stage4 = body['stage4'][arm]
        assert stage4['adopted_policy']['name'] == 'native full coverage' and stage4['adopted_policy']['review_band'] is None
        assert stage4['adopted_policy']['transfer'] == transfer and not stage4['deployment_validated']
        assert not stage4['registered_primary']['deployment_validated']
        assert not any(p['deployment_validated'] for p in stage4['presets'].values())
    assert body['research_comparators']['linear']['dispositions'] == dict(glass='rejected', blackbox='rejected')
    assert body['research_comparators']['normalized']['disposition'] == 'comparable'
    handoff = body['pr46_handoff']
    assert handoff['transfer']['blackbox_native']['nested_choices'] == [2, 9, 4, 2, 8]
    assert handoff['transfer']['blackbox_native']['pool_choice'] == 6
    assert len(handoff['abstention']['outer_compliance']['compliant']) == 3
    assert handoff['abstention']['outer_compliance']['evaluated'] == 63
    assert body['fits'] == 0
    registration = B.records.read_run_record(run, B.REGISTRATION, root=tmp_path)
    assert registration['baseline'] == dict(record=B.BASELINE, run='this run', content_sha256=body['content_sha256'])
    assert registration['comparison']['canonical_sha256'] == B.COMPARISON_SHA256


def test_changed_parent_blocks_the_baseline(monkeypatch):
    run, digest = B.STEP5B['transfer_evaluation']
    monkeypatch.setitem(B.STEP5B, 'transfer_evaluation', (run, '0' * 64))
    with pytest.raises(ValueError, match='Changed parent'):
        B.parents()
