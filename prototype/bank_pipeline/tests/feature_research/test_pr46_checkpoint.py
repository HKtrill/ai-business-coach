"""PR 46 Commit 6, Step 6A: the fit-free checkpoint on the committed accepted records.

Git-ignored archives and artifacts may be absent (sandbox) or present (Windows): their checks must then be
unavailable or passed, never failed. Replays are simulated here; ``--run`` executes them on Windows."""
import copy
import json
import shutil
from pathlib import Path

import pytest

from feature_research import pr46_checkpoint as C
from feature_research import research_records as records

ALLOWED = ('passed', 'unavailable')


@pytest.fixture(scope='module')
def accepted():
    recs, inventory = C.load_records()
    return recs, inventory, C.build(replay=False)


def _listing():
    return sorted(p.name for p in C.ROOT.iterdir())


def test_check_authenticates_every_record_pin_and_finding_and_writes_nothing(accepted):
    recs, inventory, body = accepted
    before = _listing()
    assert C.main(['--check']) == 0
    assert _listing() == before
    assert set(inventory) == set(C.RUNS) == set(C.RECORDS)
    assert all(set(v['records']) == set(C.RECORDS[k]) for k, v in inventory.items())
    assert all(x['equal'] for x in body['pins']['commit6'].values()) and len(body['pins']['commit6']) == 10
    assert all(x['equal'] for x in body['pins']['modules'].values())
    freeze = recs['step5b']['exact_freeze']['arms']
    assert body['pins']['unbound'] == {'step5b': {
        f'{a}_full_coverage.json': dict(sha256=freeze[a]['freeze']['sha256'], bound_by='exact_freeze', arm=a)
        for a in C.ARMS}}
    assert body['status']['findings'] == 'authenticated' and body['status']['integrity'] != 'failed'
    assert not [c for c in body['agreement'] if not c['passed']]
    assert all(v['state'] in ALLOWED for v in (*body['authenticators'].values(), *body['artifacts'].values()))
    assert body['replays'] is None and all(h['status'] in (C.PREFLIGHT, 'unverified: inputs unavailable here')
                                           for h in body['handoff'].values())


def _copy_runs(tmp_path, monkeypatch):
    """The accepted record files (no archives) under tmp_path, with RUNS pointed at the copies."""
    runs = {}
    for key, (root, run) in C.RUNS.items():
        target = tmp_path / Path(root).name / run
        target.mkdir(parents=True)
        for f in Path(root, run).iterdir():
            if f.name.endswith(C.RECORD_FILES):
                shutil.copy2(f, target / f.name)
        runs[key] = (target.parent, run)
    monkeypatch.setattr(C, 'RUNS', runs)
    return {k: Path(r) / run for k, (r, run) in runs.items()}


def test_only_the_bound_policy_files_may_lack_a_sidecar_and_nothing_required_may_be_missing(tmp_path, monkeypatch):
    folders = _copy_runs(tmp_path, monkeypatch)
    _, inventory = C.load_records()
    assert set(inventory['step5b']['unbound']) == {'glass_full_coverage.json', 'blackbox_full_coverage.json'}
    assert not any(v['unbound'] for k, v in inventory.items() if k != 'step5b')
    policy, side = folders['step5b'] / 'glass_full_coverage.json', folders['step2b'] / 'headroom.json.sha256'
    original = {p: p.read_bytes() for p in (policy, side, folders['step5a'] / 'outer_selection.json')}
    cases = [
        (lambda: (folders['step3a'] / 'notes.json').write_text('{}'), 'Unexpected record files.*step3a: notes.json'),
        (lambda: (folders['step5b'] / 'glass_full_coverage.json.sha256').write_text('0' * 64),
         'step5b: glass_full_coverage.json.sha256'),
        (lambda: side.unlink(), 'step2b: required record files missing.*headroom.json.sha256'),
        (lambda: (folders['step5a'] / 'outer_selection.json').unlink(), 'step5a: required.*outer_selection.json'),
        (lambda: policy.write_bytes(original[policy] + b' '), 'glass_full_coverage.json differs from the SHA-256'),
        (lambda: policy.unlink(), 'glass frozen policy glass_full_coverage.json is not the file'),
    ]
    for change, message in cases:
        change()
        with pytest.raises(ValueError, match=message):
            C.load_records()
        for extra in (folders['step3a'] / 'notes.json', folders['step5b'] / 'glass_full_coverage.json.sha256'):
            extra.unlink(missing_ok=True)
        for path, data in original.items():
            path.write_bytes(data)
        C.load_records()


def test_the_findings_state_the_accepted_outcomes_and_the_stability_units(accepted):
    _, _, body = accepted
    f = {x['id']: x for x in body['findings']}
    assert f['glass.review_population']['evidence'] == dict(reviewed=126, sent=dict(fp=112, fn=0, tp=14, tn=0))
    assert f['glass.auto_reject_cheaper']['evidence']['auto_reject_loss'] < f['glass.auto_reject_cheaper'][
        'evidence']['review_loss']
    assert f['glass.transfer_sensitivity_failed']['evidence'] == dict(transfer='failed')
    assert f['glass.exact_transfer_inconclusive']['evidence']['exact_artifact_transfer'] == 'inconclusive'
    assert f['glass.exact_transfer_inconclusive']['evidence']['pool_cut'] != f['glass.cut']['evidence']['cut']
    assert f['blackbox.zero_reviewed']['evidence']['reviewed'] == dict(primary=0, sensitivity=0)
    assert f['blackbox.cut']['evidence']['cut'] == 0.5
    s = body['numerical_stability']
    assert s['probability']['max_abs_difference_raw_probability'] == pytest.approx(0.000576138, abs=1e-9)
    assert s['terms']['max_abs_difference_log_odds'] == pytest.approx(0.002331785, abs=1e-9)
    assert s['cross_batch_max_abs_difference_log_odds'] == pytest.approx(0.002331785, abs=1e-9)
    assert s['units']['probability'].startswith('probability') and s['units']['terms'].startswith('log-odds')
    assert s['probability']['rows_differing'] == s['terms']['rows_differing'] == 2 and s['rows'] == 256
    m = body['matrix']
    assert m['glass']['transfer']['sensitivity'] == 'failed' and m['glass']['transfer']['exact_frozen_policy'] == \
        'inconclusive' and m['glass']['operating_policy']['cut'] == 0.40572009452268815
    assert all(m[a]['existing_architecture']['stages'] == C.ARCHITECTURES[a] and
               'not adoption as the cascade architecture' in m[a]['selected_procedure']['role'] for a in C.ARMS)


def test_agreement_attributes_each_changed_action_or_disposition_to_its_arm(accepted):
    recs = copy.deepcopy(accepted[0])
    recs['step5b']['glass_disposition']['nested_cuts'][0] += 1e-12
    recs['step4b']['reliability_handoff']['arms']['blackbox']['promotion']['decision'] = 'promoted'
    recs['step5b']['exact_freeze']['arms']['blackbox']['freeze']['sha256'] = '0' * 64
    failed = {(c['check'], tuple(c['arms'])) for c in C.agreement(recs) if not c['passed']}
    assert failed == {('step5b.disposition_equals_freeze', ('glass',)), ('step4b.handoff', ('blackbox',)),
                      ('step5b.policy_file', ('blackbox',)), ('step5b.disposition_equals_freeze', ('blackbox',))}


def _available(monkeypatch, codes=None):
    """Simulate Windows availability: every authenticator and artifact passes; replays exit as given."""
    simulated = dict(state='passed', detail='simulated')
    steps = ('step2b', 'step3b', 'step4a', 'step4b')
    monkeypatch.setattr(C, 'authenticators', lambda recs: dict.fromkeys(steps, simulated))
    monkeypatch.setattr(C, 'artifacts', lambda recs: {a: dict(state='passed', detail='simulated') for a in C.ARMS})
    calls = []

    def runner(command):
        calls.append(command[2:])
        step = next(k for k, v in C.REPLAYS.items() if command[2] == v[0])
        return (codes or {}).get(step, 0)
    return calls, runner


def test_run_seals_one_record_with_every_replay_and_verify_reproduces_it(tmp_path, monkeypatch):
    calls, runner = _available(monkeypatch)
    preflight = C.build(replay=False)
    assert preflight['status']['integrity'] == 'passed' and not preflight['status']['unavailable']
    assert all(h['status'] == C.PREFLIGHT for h in preflight['handoff'].values())
    run_id, saved = C.run(root=tmp_path, runner=runner)
    assert [p.name for p in tmp_path.iterdir()] == [run_id] and run_id.startswith('c6_')
    names = sorted(p.name for p in (tmp_path / run_id).iterdir())
    assert names == ['pr46_checkpoint.json', 'pr46_checkpoint.json.sha256']
    assert [c[-1] for c in calls] == [C.RUNS[s][1] for s in C.REPLAYS]
    assert [tuple(c[:-1]) for c in calls] == list(C.REPLAYS.values())
    assert saved['replays']['step5a']['command'] == \
        'python -m feature_research.arbiter_selection --pr46-outer --verify c5_20261208_030307'
    assert saved['status'] == dict(integrity='passed', unavailable=[], findings='authenticated', replayed=True)
    assert all(h['status'] == 'verified research reference' for h in saved['handoff'].values())
    assert C.authenticate(run_id, tmp_path)['content_sha256'] == saved['content_sha256']
    assert C.verify(run_id, tmp_path, runner)['content_sha256'] == saved['content_sha256']
    with pytest.raises(ValueError, match='Checkpoint replay mismatch'):
        C.verify(run_id, tmp_path, _available(monkeypatch, codes=dict(step3b=1))[1])


def test_run_refuses_while_an_input_is_unavailable(tmp_path, monkeypatch):
    _, runner = _available(monkeypatch)
    monkeypatch.setattr(C, 'artifacts', lambda recs: dict(glass=dict(state='unavailable', reason='absent here: x'),
                                                          blackbox=dict(state='passed', detail='simulated')))
    with pytest.raises(ValueError, match='Unavailable inputs .nothing written.: artifact.glass'):
        C.run(root=tmp_path, runner=runner)
    assert not list(tmp_path.iterdir())


def test_a_failure_is_sealed_and_blocks_only_its_scope(tmp_path, monkeypatch, accepted):
    recs = copy.deepcopy(accepted[0])
    recs['step5b']['exact_freeze']['arms']['glass']['freeze']['cut'] = 0.4
    recs['step4b']['reliability_evaluation']['arms']['glass']['policies']['primary']['sent']['tp'] = 15
    monkeypatch.setattr(C, 'load_records', lambda: (recs, accepted[1]))
    _, runner = _available(monkeypatch)
    run_id, saved = C.run(root=tmp_path, runner=runner)
    assert saved['handoff']['glass']['status'] == 'blocked' and saved['handoff']['glass']['blocked_by'] == [
        'step5b.disposition_equals_freeze', 'step5b.policy_file', 'finding.glass.review_population',
        'finding.glass.cut']
    assert saved['handoff']['blackbox'] == dict(status='verified research reference', blocked_by=[], role=C.ROLE)
    assert saved['status']['integrity'] == 'failed'
    assert saved['status']['findings'] == 'not supported: glass.review_population, glass.cut'
    assert C._exit(saved) == C.SCIENTIFIC_FAILURE
    recs['step5b']['exact_freeze']['arms']['glass']['freeze']['cut'] = 0.40572009452268815
    _, failing = _available(monkeypatch, codes=dict(step4b=3))
    body = C.build(replay=True, runner=failing)
    assert body['replays']['step4b'] == dict(command='python -m feature_research.reliability_execution --verify '
                                             'c4_20261207_221216', exit=3, state='failed')
    assert all(h['status'] == 'blocked' and h['blocked_by'] == ['step4b', 'finding.glass.review_population'][
        :1 + (a == 'glass')] for a, h in body['handoff'].items())


def test_an_unsupported_finding_alone_blocks_its_arm(monkeypatch, accepted):
    recs = copy.deepcopy(accepted[0])
    recs['step4b']['reliability_evaluation']['arms']['glass']['policies']['primary']['sent']['tp'] = 15
    monkeypatch.setattr(C, 'load_records', lambda: (recs, accepted[1]))
    _, runner = _available(monkeypatch)
    for replay in (False, True):
        body = C.build(replay=replay, runner=runner)
        assert body['status']['integrity'] == 'passed' and C._exit(body) == C.SCIENTIFIC_FAILURE
        assert body['status']['findings'] == 'not supported: glass.review_population'
        assert body['handoff']['glass']['status'] == 'blocked' and \
            body['handoff']['glass']['blocked_by'] == ['finding.glass.review_population']
        assert body['handoff']['blackbox']['status'] == ('verified research reference' if replay else C.PREFLIGHT)


def test_the_record_is_canonical_json(tmp_path, monkeypatch):
    _, runner = _available(monkeypatch)
    run_id, saved = C.run(root=tmp_path, runner=runner)
    raw = json.loads((tmp_path / run_id / 'pr46_checkpoint.json').read_text(encoding='utf-8'))
    assert raw['run']['commit'] == 6 and records.content_digest(
        {k: v for k, v in raw.items() if k not in records.VOLATILE_KEYS}) == raw['content_sha256']
