"""PR 46 Commit 6, Step 6C: comparison specification amendment 1.1.0, authenticated fit-free.

``research_logs/pr46/comparison_amendment_v1_1.json`` amends comparison specification 1.0.0
(``research_logs/pr45/stage4_comparison_v1.json``, kept unchanged) under protocol 1.0.1. ``read`` checks the
amendment's canonical digest, its bindings to 1.0.0 and the protocol, and every changed definition against an exact
read of 1.0.0. ``references`` checks every PR 46 research reference, architectural reference, review disposition and
transfer disposition against the accepted Step 6A checkpoint and the records it binds (``pr46_figures.read``).
``specification`` returns the effective 1.1.0 definitions: 1.0.0 with the named changes applied. Nothing is fitted,
replayed or recomputed, no test row is read, and no record is written.

CLI (from ``prototype/bank_pipeline``):
    python -m feature_research.pr46_amendment --authenticate     the amendment against the accepted checkpoint
"""
import argparse
import copy
import json
import sys

from feature_research import arbiter_baseline as B, arbiter_refinement as R, arbiter_registration as reg
from feature_research import pr46_checkpoint as C, pr46_figures as P

AMENDMENT = C.ROOT / 'comparison_amendment_v1_1.json'
# Canonical digest (arbiter_refinement.canonical), as 1.0.0 and the PR 45 supplement are pinned
AMENDMENT_SHA256 = '4ec6df5e425ba42436aae4d6ce51415a37202632934a5118f4f6a726e9119ef2'
CHANGED = ('roles.pr46', 'contrasts.pr49', 'evidence_tiers.full_refit_transfer')


def read():
    """The amendment and 1.0.0, after checking the amendment's identity, bindings and every changed definition."""
    C.require(R.canonical(AMENDMENT) == AMENDMENT_SHA256, 'Changed comparison amendment: register a new version')
    value = json.loads(AMENDMENT.read_text(encoding='utf-8'))
    base = json.loads(B.COMPARISON.read_text(encoding='utf-8'))
    amends, protocol = value['amendment']['amends'], value['parent_protocol']
    C.require(R.canonical(B.COMPARISON) == B.COMPARISON_SHA256 == amends['canonical_sha256'] and
              value['id'] == base['id'] and amends['version'] == base['version'] == '1.0.0' and
              value['version'] == '1.1.0', 'The amendment is not bound to comparison specification 1.0.0')
    C.require(protocol['version'] == '1.0.1' and protocol['canonical_sha256'] == reg.DIGEST,
              'The amendment is not bound to protocol 1.0.1')
    changes = value['changes']
    C.require(tuple(c['path'] for c in changes) == CHANGED, 'The changed definitions differ from those registered')
    for c in changes:
        C.require(C.at(base, c['path']) == c['v1_0_0'] != c['v1_1_0'] and c['reason'],
                  f"{c['path']}: the amendment does not amend 1.0.0 as written")
    preserved = value['preserved_roles']['unchanged']
    C.require(sorted(preserved + ['pr46']) == sorted(base['roles']), 'A 1.0.0 role is neither preserved nor amended')
    return value, base


def specification():
    """The effective 1.1.0 definitions: 1.0.0 with every named change applied."""
    value, base = read()
    spec = copy.deepcopy(base)
    for c in value['changes']:
        parent, _, leaf = c['path'].rpartition('.')
        (C.at(spec, parent) if parent else spec)[leaf] = c['v1_1_0']
    spec['version'] = value['version']
    return spec


def references(value, ev):
    """The references and dispositions the amendment records, against the authenticated checkpoint and records."""
    cp, recs, bound = ev['checkpoint'], ev['records'], value['evidence']
    C.require(dict(run=ev['run'], record=C.NAME, content_sha256=cp['content_sha256'],
                   record_sha256=ev['record_sha256']) == bound['checkpoint'],
              'The amendment is bound to another checkpoint')
    for key, step in (('selection', 'step5a'), ('freeze', 'step5b')):
        names = {k: v for k, v in bound[key].items() if k != 'run'}
        C.require(bound[key]['run'] == C.RUNS[step][1] and
                  all(recs[step][n]['content_sha256'] == v for n, v in names.items()), f'Evidence {key} differs')
    findings = {f['id']: f['holds'] for f in cp['findings']}
    hand = recs['step4b']['reliability_handoff']['arms']
    out = {}
    for arm in C.ARMS:
        m = cp['matrix'][arm]
        C.require(value['pr46_references'][arm] == dict(
            architecture=m['selected_procedure']['architecture'], role=m['selected_procedure']['role'],
            pathway=m['selected_procedure']['pathway']['labels'], policy=m['operating_policy']['policy'],
            cut=m['operating_policy']['cut'], review=m['operating_policy']['review'],
            policy_file=m['artifact']['policy'], policy_sha256=m['artifact']['policy_sha256'],
            model=m['artifact']['model'], transfer=m['transfer'], scoring_scope=m['scoring_scope']['scope']),
            f'The {arm} research reference differs from the checkpoint')
        architecture = value['architecture_references'][arm]
        C.require(architecture['stages'] == m['existing_architecture']['stages'] and
                  architecture['status'] == m['existing_architecture']['status'],
                  f'The {arm} architectural reference differs from the checkpoint')
        review = value['review_policies'][arm]
        C.require(review['adopted'] is None and m['operating_policy']['review'] is None and
                  review['promotion'] == hand[arm]['promotion']['decision'] == 'not promoted' and
                  findings[f'{arm}.no_review_promoted'], f'The {arm} review disposition differs from the records')
        out[arm] = dict(architecture=m['selected_procedure']['architecture'], cut=m['operating_policy']['cut'],
                        review=None, transfer=dict(sensitivity=m['transfer']['sensitivity'],
                                                   exact_frozen_policy=m['transfer']['exact_frozen_policy']),
                        deployment_validated=m['transfer']['deployment_validated'])
    C.require(findings['glass.transfer_sensitivity_failed'] and findings['glass.exact_transfer_inconclusive'] and
              findings['blackbox.transfer_inconclusive'], 'The transfer dispositions differ from the findings')
    return out


def authenticate(ev=None):
    """The amendment, 1.0.0 and the protocol, and every recorded reference against the accepted checkpoint."""
    value, _ = read()
    refs = references(value, P.read() if ev is None else ev)
    return dict(id=value['id'], version=value['version'], canonical_sha256=AMENDMENT_SHA256,
                amends=value['amendment']['amends'], protocol=value['parent_protocol']['canonical_sha256'],
                checkpoint=value['evidence']['checkpoint']['run'], changes=list(CHANGED),
                preserved_roles=value['preserved_roles']['unchanged'], references=refs,
                prospective_amendment=value['prospective_amendment']['version'])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    cli.add_argument('--authenticate', action='store_true', required=True,
                     help='the amendment against 1.0.0, protocol 1.0.1 and the accepted checkpoint')
    cli.parse_args(argv)
    print(json.dumps(authenticate(), sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
