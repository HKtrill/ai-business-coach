"""Decision boundaries on the actual tracked evidence; archive authentication runs through the CLI."""
import pytest

from feature_research import arbiter_selection as selection, reliability_execution as re


def evaluation(name, run_id):
    return re.records.read_run_record(run_id, name, root=re.ROOT)


@pytest.fixture(scope='module')
def parents():
    predictive = evaluation('arbitration_evaluation', re.RG.STEP3B['run'])
    carried = evaluation('arbitration_handoff', re.RG.STEP3B['run'])
    review = evaluation('reliability_evaluation', selection.OUTER_RUN)
    offered = evaluation('reliability_handoff', selection.OUTER_RUN)
    prior = selection.selection_record('c5_20261202_174851')
    return predictive, carried, review, offered, prior


def test_family_with_missing_slot_fails(parents):
    predictive = parents[0]
    with pytest.raises(ValueError, match='family'):
        selection.outer_family(predictive, predictive['family']['slots'][:-1])


@pytest.mark.parametrize('arm', ['glass', 'blackbox'])
def test_outer_decision_and_incompatible_handoff(parents, arm):
    pe, ph, ev, hand, prior = parents
    args = (arm, re.P.registration(), re.RG.registration(), pe['arms'][arm], ev['arms'][arm], ph['arms'][arm])
    offered, native = hand['arms'][arm], prior['native'][arm]
    row = selection.outer_arm(*args, offered, native)
    assert row['selected']['policy'] == 'full coverage'
    assert row['selected']['review_locks'] is None
    assert row['native_fallback']['pooled']['coverage'] == 1
    assert row['upstream_control_contrasts']
    if arm == 'glass':
        assert row['selected']['pathway']['step'] == 2
        assert row['selected']['full_coverage_point']['tp'] == 2578
        assert row['review']['dispositions']['glass.joint']['disposition'] == 'blocked companion'
        assert row['predictive']['contrasts']['B.loss']['family']['verdict'] == 'noninferior'
    else:
        assert row['selected']['architecture'] == 'blackbox.meta'
        assert not row['predictive']['safeguards']['C']['partial_aurc']['passed']
    with pytest.raises(ValueError, match='Review eligibility'):
        selection.outer_arm(*args, dict(offered, candidate='unregistered promotion'), native)


def test_historical_transfer_is_scoped_to_the_tested_policy(parents):
    history = re.records.read_run_record(selection.HISTORY_RUN, selection.HANDOFF, root=re.PR45)
    native_meta = parents[-1]['native']['blackbox']['full_coverage']
    # Even incompatible cuts pass the preliminary name and coverage checks.
    cases = [('blackbox', 'blackbox.meta', [cut + .1 for cut in native_meta['cuts']], True, 'meta', 'inconclusive'),
             ('glass', 'glass.B', parents[1]['arms']['glass']['cuts'], False, 'formula', 'failed')]
    for arm, architecture, cuts, name_matches, historical_procedure, historical_transfer in cases:
        selected = dict(architecture=architecture, policy='full coverage', cuts=cuts)
        row = selection.outer_handoff(arm, selected, history['arms'][arm])
        assert row['preliminary_match'] == dict(procedure_name=name_matches, full_coverage=True)
        assert row['exact_policy_identity'].startswith('unverified')
        assert row['historical_procedure'] == historical_procedure
        assert row['historical_native_policy']['transfer'] == historical_transfer
        assert row['historical_pool'] == 'spent'
        assert all(row[k] == 'pending Step 5B' for k in
                   ('exact_policy_transfer', 'artifact_freeze', 'executability', 'deployment_validation'))
        assert row['deployment_validated'] is False
