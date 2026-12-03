"""PR 45 Commit 5 Step 5C: freeze the PR 45 research baseline and register the comparison specification.

Fit-free. One ``c5_*`` run writes ``baseline_specification`` and then ``comparison_registration``. Every value is
read from an authenticated record (JSON only; no archive is opened) or from a registered file. Large prediction
archives and configurations are referenced by identity and digest, never copied. ``--verify RUN_ID`` rebuilds
both records and must reproduce their content digests, neither of which depends on the run ID.
"""
import argparse
import hashlib
import json
from math import isclose

from feature_research import arbiter_landscape as land, arbiter_operating as op, arbiter_refinement as R
from feature_research import arbiter_selection as S

n, reg, records, require = op.n, op.reg, op.records, op.require
COMPARISON = reg.ROOT / 'stage4_comparison_v1.json'
COMPARISON_SHA256 = '4f36b4d4ed1082cccc0ebe296a04d6d55712dd0a35342a562c0b5665bbc0ad75'
BASELINE, REGISTRATION = 'baseline_specification', 'comparison_registration'
UPSTREAM = ('c2_20261201_151552', 'final_upstream_inputs',
            '2603263407e4e4fb0f331f3859cec565ec89dbfc9c27b6802d360e59ea6877d7')
STEP5B = dict(selection=('c5_20261202_174851', '606418370fa17bab001687cc637a57b0d65b46225e684c39c238c3bc0f2b3038'),
              crossover=('c5_20261202_174851', '4aac80c57e66fe6dce10e2e608fd6bee6be39460c689c83ad5bf1149b3129eaa'),
              transfer_locks=('c5_20261202_174927', 'c90029f02b7c5b349bad40c392ae515ed24693eacb8c3ea9bd1e2ee9c27b9492'),
              transfer_evaluation=('c5_20261202_174927',
                                   '98ceca1c70dfc556a221c5f1f72f37aa3326863df293da7a311c7c1c730369fa'),
              step5b_handoff=('c5_20261202_174927', 'bdf56c30619d3363f7eea573250766bd9de635fd0931b84269c4148e1e4a0fac'))
CODE = (*S.CODE, 'feature_research/arbiter_baseline.py', 'research_logs/pr45/stage4_comparison_v1.json')
ARMS = dict(glass=dict(stage1='stage1.lr', stage2='stage2.glass_router', stage3='stage3.ebm', stage4='formula'),
            blackbox=dict(stage1='stage1.mlp', stage2='stage2.rf_router', stage3='stage3.xgb', stage4='meta'))


def comparison():
    value = json.loads(COMPARISON.read_text(encoding='utf-8'))
    require(R.canonical(COMPARISON) == COMPARISON_SHA256, 'Changed comparison specification: register a new version')
    return value


def read(run_id, name, digest, root=None):
    saved = records.read_run_record(run_id, name, root=root or reg.ROOT)
    require(saved['content_sha256'] == digest, f'Changed parent {run_id}/{name}')
    return saved


def parents():
    """Every parent authenticated against its pin, and the chain between the Step 5A and 5B records."""
    rules = S.rules()
    supplement = R.supplement()
    R.parents(supplement)                                   # Commit 3 seal and full coverage, Commit 4, Step 4B
    step5a = {name: read(run, R.REGISTRATION if name == 'registration' else name, digest)
              for name, (run, digest) in rules['parents']['step5a'].items()}
    step5b = {name: read(run, name, digest) for name, (run, digest) in STEP5B.items()}
    require(step5b['selection']['parents']['rules']['canonical_sha256'] == S.RULES_SHA256 and
            step5b['transfer_locks']['selection']['content_sha256'] == STEP5B['selection'][1] and
            step5b['transfer_evaluation']['transfer_locks'] == STEP5B['transfer_locks'][1] and
            step5b['step5b_handoff']['selection'] == STEP5B['selection'][1] and
            step5b['step5b_handoff']['transfer_evaluation'] == STEP5B['transfer_evaluation'][1] and
            step5b['crossover']['selection'] == STEP5B['selection'][1] and
            step5a['refinement_evaluation']['refinement_locks'] == step5a['refinement_locks']['content_sha256'],
            'Step 5A/5B record chain')
    upstream = read(*UPSTREAM)
    for path, digest in upstream['source_records'].items():            # PR 39 pins, run record and crossover
        require(hashlib.sha256((reg.ROOT.parents[1] / path).read_bytes()).hexdigest() == digest, 'Changed ' + path)
    pr39 = json.loads((reg.ROOT.parents[1] / 'research_logs/pr39/c4_20261115_204125/run_record.json')
                      .read_text(encoding='utf-8'))
    full = records.read_run_record(op.RUN, 'full_coverage', root=reg.ROOT)
    seal = records.read_run_record(op.RUN, 'predictive_seal', root=reg.ROOT)
    require(full['content_sha256'] == op.FULL and seal['content_sha256'] == op.SEAL, 'Commit 3 parents')
    commit4 = {name: records.read_run_record(R.OPERATING, name, root=reg.ROOT) for name in ('operating_evaluation',)}
    identities = dict(
        protocol=reg.DIGEST, supplement=dict(version=supplement['version'], canonical_sha256=R.SUPPLEMENT_SHA256,
                                             supersedes=supplement['amendment']['supersedes']),
        selection_rules=dict(version=rules['version'], canonical_sha256=S.RULES_SHA256),
        upstream=dict(run=UPSTREAM[0], record=UPSTREAM[1], content_sha256=UPSTREAM[2]),
        commit3=dict(run=op.RUN, predictive_seal=op.SEAL, full_coverage=op.FULL),
        commit4_and_step4b={k: v for k, v in supplement['parents'].items() if '/c4_' in k},
        step5a={k: v for k, v in rules['parents']['step5a'].items()},
        step5b={k: list(v) for k, v in STEP5B.items()},
        pr39=upstream['source_records'], pr43_v1_policy=reg.protocol()['historical_policy'])
    return dict(identities=identities, upstream=upstream, pr39=pr39, full=full, seal=seal, commit4=commit4,
                step5a=step5a, step5b=step5b)


# --------------------------------------------------------------------------- baseline
def upstream_stages(upstream, pr39):
    """Stages 1-3 by reference: producer artifacts, contracts, folds and routing profiles as already recorded."""
    contracts, configuration = pr39['identities']['feature_contracts'], pr39['identities']['configuration']
    stage = lambda name, role, **extra: dict(role=role, artifact=upstream['roles'][role], **extra)  # noqa: E731
    out = {}
    for arm, roles in ARMS.items():
        out[arm] = dict(
            stage1=stage('stage1', roles['stage1'], contract=contracts['stage1'],
                         calibration=configuration['stage1_calibration_family'] if arm == 'glass' else
                         'as recorded in the pinned MLP sidecar',
                         fold_plan=pr39['identities']['population']['stage1_fold_plan']),
            stage2=stage('stage2', roles['stage2'], contract=contracts['stage2']['sha256'],
                         profile=configuration['frozen_records']['glass_profile' if arm == 'glass' else 'rf_profile'],
                         stage2_contract=configuration['frozen_records']['contract'],
                         evaluation_protocol=configuration['frozen_records']['protocol'],
                         feature_pathway=configuration['feature_pathway'], binning=pr39['identities']['stage2_binning'],
                         route_states=['pass1', 'pass2', 'uncertain'],
                         stage4_inputs='router_score, route and router_base_rate (route-specific base rate)'),
            stage3=stage('stage3', roles['stage3'], contract=contracts['stage3']['sha256'],
                         ordered_features=contracts['stage3']['ordered'],
                         interactions=upstream['ebm_pairs'] if arm == 'glass' else None),
            sidecars={k: v for k, v in upstream['versioned_sidecars'].items()
                      if any(t in k for t in (('mlp', 'xgb') if arm == 'blackbox' else ('ebm',)))})
    return dict(arms=out, population=upstream['population'], feature_contracts=upstream['feature_contracts'],
                tables_sha256=upstream['tables_sha256'], saga=upstream['saga'], decision=upstream['decision'],
                regeneration_fits=upstream['regeneration_fits'], frozen_inputs=upstream['frozen_inputs'],
                status='Frozen for PR 46. A change needs a separately justified investigation of an established '
                       'upstream limitation.')


def stage4(p):
    """The selected PR 45 Stage 4 procedures, their adopted and registered policies, and every disposition."""
    selection, locks = p['step5b']['selection'], p['step5b']['transfer_locks']
    handoff, seal = p['step5b']['step5b_handoff']['arms'], p['seal']['folds']
    out = {}
    for arm in n.UPSTREAMS:
        native, h = selection['native'][arm], handoff[arm]
        pool = (locks['arms'][arm]['locks'] or {}).get('pool') or {}
        nested = [seal[f'{arm}.{k}']['locks'][land.REFERENCE[arm]] for k in range(5)]
        if arm == 'glass':
            procedure = dict(name='original formula', configuration=n.FORMULA,
                             learned_per_fit='voter cuts and weights on the fitting rows (Stage 1 and Stage 3 voter '
                                             'cuts, router vote), routing gate as sealed',
                             nested=dict(record=f'{op.RUN}/predictive_seal', configurations='locks.formula.configurations'),
                             score='signed weighted vote margin m (ranking-only, no probability claim)')
        else:
            procedure = dict(name='searched Meta-XGBoost', proposals='twelve registered PR 43 proposals '
                             '(c2_20261125_142638/nested_references)', selection='mean inner F2 at 0.5, ties to the '
                             'earliest proposal', features=list(n.STAGE4_FEATURES),
                             nested_choices=[lock['candidate'] for lock in nested],
                             pool_choice=locks['arms'][arm]['specification'].get('chosen'),
                             score='raw class-balanced score (ranking-only, no probability claim)')
        adopted = native['adopted']
        out[arm] = dict(
            procedure=procedure, role='selected PR 45 research baseline (native reference retained)',
            adopted_policy=dict(name='native full coverage', rule=adopted['rule'], review_band=None,
                                nested_cuts=adopted.get('cuts'), pool_cut=(pool.get('native') or {}).get('cut'),
                                pooled_outer=dict((k, adopted['pooled'][k]) for k in (
                                    'coverage', 'effective_recall', 'precision', 'accuracy', 'f1', 'f2', 'loss')),
                                outer_support=adopted['outer_support'], transfer=h['adopted_policy']['transfer'],
                                deployment_validated=h['adopted_policy']['deployment_validated']),
            registered_primary=dict(profile=S.PROFILE, budget=S.BUDGET, status=native['primary']['status'],
                                    own_recall=native['primary']['own_recall'],
                                    pooled_outer=native['primary'].get('pooled'),
                                    transfer=h['registered_primary']['transfer'],
                                    deployment_validated=False),
            presets={name: dict(profile=name, budget=S.BUDGET, recall_offset=R.PROFILES[name], status=v['status'],
                                own_recall=v['own_recall'], transfer=h['presets'][name]['transfer'],
                                deployment_validated=False) for name, v in native['presets'].items()},
            policy_rules=dict(
                two_cut='supplement 1.1.0 policy: call s >= u, auto-reject s <= l, review l < s < u; full-coverage '
                        'policies keep the native tie rule',
                targets={k: f'R_ref - {v:g}' for k, v in R.PROFILES.items()}, budgets=list(R.BUDGETS),
                nested_cuts=f'{S.STEP5A}/refinement_locks partitions.*.policies',
                pool_cuts=f'{STEP5B["transfer_locks"][0]}/transfer_locks arms.{arm}.locks'),
            confidence=dict(adopted='none: full coverage defers nothing', two_cut='distance from the implied class '
                            'threshold (band midpoint, or the full-coverage cut)', winning_vote='retired; historical '
                            'construction only' if arm == 'glass' else None),
            transfer=dict(native_freeze=h['native_freeze'], fits=h['fits'],
                          statuses={k: v['status'] for k, v in p['step5b']['transfer_evaluation']['results'][arm].items()
                                    if isinstance(v, dict) and 'status' in v},
                          specification_scope=h['specification'].get('matched_outer_partitions')),
            deployment_validated=False)
    return out


def comparators(p):
    candidates = p['step5b']['selection']['candidates']
    return dict(
        linear=dict(variant='global Linear Arbiter L0 (unit weights, identity, ridge 0.01), selected in every partition',
                    dispositions={arm: candidates[arm]['linear']['disposition'] for arm in n.UPSTREAMS},
                    role='research comparator for PR 46 and PR 49', records=[f'{op.RUN}/predictive_seal',
                                                                             f'{S.STEP5A}/refinement_locks']),
        routing_variants=dict(variants=['L1', 'L2s', 'L2u (diagnostic)'], advanced=sorted(
            {v['selected'] for v in p['step5a']['refinement_locks']['partitions'].values()}),
            role='experimental; no variant advanced', record=f'{S.STEP5A}/refinement_locks'),
        normalized=dict(disposition=candidates['glass']['normalized']['disposition'], role='secondary GLASS comparator',
                        record=f'{op.RUN}/predictive_seal'),
        crossover=dict(cells=list(S.CELLS), role='controlled 2 x 2, full coverage',
                       record=f'{STEP5B["crossover"][0]}/crossover', streams=f'{op.RUN}/predictive_seal'),
        operating_profiles=dict(role='operating-policy sensitivities', record=f'{S.STEP5A}/refinement_evaluation'),
        historical_abstention=dict(pr43_v1=reg.protocol()['historical_policy'],
                                   commit4=p['identities']['commit4_and_step4b'],
                                   pr39_crossover='research_logs/pr39/c5_20261116_153459/crossover_baseline.json'))


def handoff(p):
    """The evidence PR 46 starts from, each value read from its authenticated record."""
    full, ev5a, sel = p['full'], p['step5a']['refinement_evaluation'], p['step5b']['selection']
    tev, locks5b = p['step5b']['transfer_evaluation'], p['step5b']['transfer_locks']
    pick = lambda c: {k: c[k] for k in ('benefit', 'interval', 'sd', 'verdict') if k in c}  # noqa: E731
    contrast = lambda arm, cand, ref, profile: pick(ev5a['comparisons'][S.label(arm, cand, ref, profile)])  # noqa: E731
    mech = ev5a['mechanisms']['observed_fitting_local']
    compliant = [f'{key}.{prof}.{b}' for key, s in ev5a['streams'].items() for prof, g in s.get('policies', {}).items()
                 for b, e in g.items() if 'outer' in e and e['outer']['compliant']]
    total = sum(1 for s in ev5a['streams'].values() for g in s.get('policies', {}).values() for e in g.values()
                if 'outer' in e)
    variants = [v for part in p['step5a']['refinement_locks']['partitions'].values() for s, v in part['variants'].items()
                if s in R.SELECTABLE]
    glass_native = tev['results']['glass']['native']
    columns = glass_native.get('columns', [])
    breach = lambda d: (max(abs(x) for x in d[:3]) >= .05 or abs(d[3]) >= .005 or d[4] < -.02  # noqa: E731
                        or max(d[5:]) > .1)                    # arbiter_transfer.transfer_statistics thresholds
    failing = {k: dict(zip(columns, c['delta'])) for k, c in glass_native.get('contrasts', {}).items()
               if breach(c['delta'])}
    deferral = {key: sel['deferral_only'][f'{key}.{S.PROFILE}.0.02']['pooled']
                for key in (f'{arm}.{land.REFERENCE[arm]}' for arm in n.UPSTREAMS)}
    return dict(
        predictive_arbitration=dict(
            linear_commit3_ap={arm: pick(full['paired_ap'][f'{arm}.linear / {arm}.{ref}'])
                               for arm, ref in (('glass', 'formula'), ('blackbox', 'meta'))},
            linear_matched_recall_loss={arm: {prof: contrast(arm, 'linear', land.REFERENCE[arm], prof)
                                              for prof in ('recall_oriented', 'balanced')} for arm in n.UPSTREAMS},
            linear_improvement_criterion='not met: matched-recall loss noninferior or comparable, never improved',
            partial_aurc={f'{arm}.{c}': sel['candidates'][arm][c]['safeguards']['partial_aurc']['difference']
                          for arm, c, _ in S.PAIRS},
            normalized=sel['candidates']['glass']['normalized']['disposition'],
            routing_variants=dict(advanced=0,
                                  max_inner_ap_gain=max(v['ap_gain'] for v in variants if v['ap_gain'] is not None),
                                  max_inner_loss_gain=max(v['balanced_loss_gain'] for v in variants
                                                          if v['balanced_loss_gain'] is not None), threshold=.005)),
        abstention=dict(
            winning_vote_correctness_auroc={k: dict(pooled=v['formula']['correctness_auroc'],
                                                    issued_positive=v['formula']['issued_positive']['correctness_auroc'],
                                                    issued_negative=v['formula']['issued_negative']['correctness_auroc'])
                                            for k, v in mech.items()},
            native_recall_shortfalls={arm: sel['native'][arm]['primary']['own_recall'] for arm in n.UPSTREAMS},
            fallbacks={arm: sel['native'][arm]['adopted']['policy'] for arm in n.UPSTREAMS},
            budgets='0, 2% and 5% per class are narrow experimental profiles, not limits on PR 46. At 2% the review '
                    'band mostly holds rows that would otherwise be correct rejections (deferral_only).',
            deferral_only=deferral,
            outer_compliance=dict(compliant=compliant, evaluated=total),
            chow_rule_effective_recall={k: v['linear_L0']['chow_rule']['effective_recall'] for k, v in mech.items()},
            objective_conflict='Cost-optimal deferral (FP 1, FN 2, review 0.25) removes low-confidence positive calls '
                               'and lowers effective recall; recall-constrained bands fall among correct rejections.',
            open_question='Whether any mechanism improves retained accuracy and selective risk meaningfully across '
                          'the 10-100% coverage grid, net of effective recall, class retention and random deferral.'),
        transfer=dict(
            glass_native=dict(status=glass_native['status'], matched_partitions=locks5b['arms']['glass']['specification']
                              ['matched_outer_partitions'], failing_contrasts=failing,
                              cells={k: {m: glass_native['cells'][k][m] for m in ('loss', 'effective_recall', 'coverage')}
                                     for k in ('full.full', 'average.average')}),
            blackbox_native=dict(status=tev['results']['blackbox']['native']['status'],
                                 reason=tev['results']['blackbox']['native'].get('reason'),
                                 nested_choices=locks5b['arms']['blackbox']['specification']['nested_choices'],
                                 pool_choice=locks5b['arms']['blackbox']['specification']['chosen']),
            policies={arm: {k: v['status'] for k, v in tev['results'][arm].items() if isinstance(v, dict) and 'status' in v}
                      for arm in n.UPSTREAMS},
            pools='Both registered pools are spent (GLASS 8 formula fits; black-box 42 Meta-XGBoost fits); never rerun.'),
        boundaries='Stages 1-3 frozen; GLASS interpretability and traceable decisions required; PR 46 registers its '
                   'candidates and criteria before evaluating them and is not limited to the PR 45 mechanisms.')


def baseline(p):
    commit3 = p['full']['metrics']
    body = dict(
        parents=p['identities'], version='1.0.0',
        role='PR 45 accepted research baseline: the reference for PR 46. Not a deployment-validated architecture and '
             'not necessarily the final production Stage 4 architecture.',
        upstream=upstream_stages(p['upstream'], p['pr39']),
        stage4=stage4(p),
        full_coverage={k: {m: commit3[k]['pooled'][m] for m in ('ap', 'roc_auc', 'precision', 'recall', 'f1', 'f2', 'loss')}
                       for k in (f'{arm}.{name}' for arm in n.UPSTREAMS for name in R.CANDIDATES[arm])},
        research_comparators=comparators(p),
        pr46_handoff=handoff(p),
        developer_configuration='documentation/developer_configuration.md',
        evidence=dict(examined='Every PR 45 Stage 4 result (Commits 3-5) was examined during development on the '
                               'training side and the PR 43 simulated holdout.',
                      test_split='The 8,238-row test split was exposed in earlier PRs; no PR 45 Stage 4 result has '
                                 'been computed on it.',
                      independent='No genuinely independent data exists for this dataset.'),
        fits=0, transfer_pools='both spent in Step 5B; none used here')
    for arm in n.UPSTREAMS:
        require(not body['stage4'][arm]['deployment_validated'] and
                not body['stage4'][arm]['adopted_policy']['transfer'].startswith('cleared'), 'Baseline transfer claim')
        require(isclose(body['stage4'][arm]['adopted_policy']['pooled_outer']['effective_recall'],
                        commit3[f'{arm}.{land.REFERENCE[arm]}']['pooled']['recall'], abs_tol=1e-12),
                'Adopted policy differs from the sealed native decisions')
    return body


def run(verify=None, root=None):
    """Write (or with ``verify`` rebuild and check) the baseline and comparison registration records."""
    spec = comparison()
    p = parents()
    root = root or reg.ROOT
    if verify:
        run_id = verify
    else:
        current = records.start_run(commit=5, seeds={}, notebook=n.NOTEBOOK, root=root, code_files=CODE)
        run_id = current.run_id

    def checkpoint(name, body):
        if not verify:
            records.write_run_record(current, name, body)
        saved = records.read_run_record(run_id, name, root=root)
        require(saved['content_sha256'] == records.content_digest(body), name + ' replay mismatch')
        return saved['content_sha256']
    frozen = checkpoint(BASELINE, baseline(p))
    registered = checkpoint(REGISTRATION, dict(
        comparison=dict(path='research_logs/pr45/stage4_comparison_v1.json', id=spec['id'], version=spec['version'],
                        canonical_sha256=COMPARISON_SHA256),
        baseline=dict(record=BASELINE, run='this run', content_sha256=frozen), parents=p['identities'],
        scope=spec['scope'], provenance=spec['provenance'], fits=0,
        executed='No comparison of the specification has been executed.'))
    print(run_id, frozen, registered)
    return run_id


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--register', action='store_true', help='Freeze the baseline and register the specification')
    cli.add_argument('--verify', metavar='RUN_ID', help='Rebuild both records and check their digests')
    args = cli.parse_args()
    if args.register or args.verify:
        run(args.verify)
