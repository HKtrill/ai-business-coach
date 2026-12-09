"""PR 46 Commit 6, Step 6A: one fit-free checkpoint of the accepted PR 46 research evidence.

Nothing here fits, reads a test row or adds a reader. It orchestrates the accepted ones and records what they
establish in one record, ``pr46_checkpoint``, in one ``c6_*`` run:

- ``records``: every record each accepted run wrote (``RECORDS``, the names its own module writes) through
  ``research_records.read_run_record`` (sidecar, format, content digest). A missing record or sidecar, or any other
  record file in an accepted run folder, stops the checkpoint. The one exception is the two frozen policy files of
  Step 5B, which have no sidecar: each must be the file the pinned ``exact_freeze`` names, with the SHA-256 it binds.
- ``pins``: the identities named for Commit 6 (Step 5A and Step 5B), comparison specification 1.0.0, protocol 1.0.1,
  and the accepted run each producing module is bound to.
- ``authenticators``: each step's own authentication without replay, archives included (Steps 2B, 3B, 4A and 4B; the
  PR 45 landscape archive; the Step 5B transfer-score archive). Step 2B's also re-checks every Step 2A dependency now
  (the PR 45 archives and the PR 39 artifacts).
- ``agreement``: actions and dispositions agree across steps: the Step 4B handoff, the Step 5A selection and handoff,
  the Step 5B plan, preflight, policies, dispositions and freeze, the reused PR 45 artifact, fit accounting and the
  spent allocation.
- ``findings``: the scientific summaries of the Commit 6 request, each evaluated against the fields that state it.
- ``artifacts``: each frozen policy and its model by bytes, opened through ``shared.stage4.full_coverage.load``.
- ``replays`` (``--run``, ``--verify``): each accepted step's own fit-free ``--verify``, as a subprocess.
- ``matrix``: per arm, the selection and limitation evidence for the PR 46 README.

Each check is passed, unavailable (an input absent here) or failed. ``--check`` reports unavailable inputs;
``--run`` refuses to write while any input is unavailable. A failed integrity check, or a finding that does not hold,
is sealed and blocks the affected arm's handoff (a shared check or finding blocks both); either makes ``--run`` and
``--verify`` exit 3. An arm is a verified research reference only in a replayed record (``--run``, ``--verify``) in
which every replay passed and nothing blocks it; ``--check`` can at most authenticate it before the replays.
Nothing is relaxed, regenerated or replaced, and no accepted record is modified.

CLI (from ``prototype/bank_pipeline``):
    python -m feature_research.pr46_checkpoint --check              everything but the replays; writes nothing
    python -m feature_research.pr46_checkpoint --run                check, replay, write one c6_* run
    python -m feature_research.pr46_checkpoint --verify RUN_ID      recompute the record (replays included)
    python -m feature_research.pr46_checkpoint --authenticate RUN_ID    the record, without recomputation
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from feature_research import arbiter_baseline as B, arbiter_freeze as F, arbiter_landscape as land
from feature_research import arbiter_operating as op, arbiter_refinement as R, arbiter_registration as reg
from feature_research import arbiter_selection as SEL, exact_policy_freeze as EF, predictive_arbitration as PA
from feature_research import predictive_registration as P3, reliability_execution as X
from feature_research import reliability_registration as RG, research_records as records
from feature_research import stage_value as S2, stage_value_inputs as V
from shared.stage4 import full_coverage as serving

ROOT, PR45, BANK = RG.ROOT, RG.PR45, F.BANK
NAME = 'pr46_checkpoint'
SCIENTIFIC_FAILURE = 3
ARMS = ('glass', 'blackbox')
BOTH = ARMS
RUNS = {                                                     # Commit 6 request, section 4; the PR 45 artifact parent
    'pr45.seal': (PR45, 'c3_20261202_013515'),
    'pr45.landscape': (PR45, 'c4_20261202_130211'),
    'pr45.freeze': (PR45, 'c6_20261202_230202'),
    'step2a': (ROOT, 'c2_20261205_142337'),
    'step2b': (ROOT, 'c2_20261205_190212'),
    'step3a': (ROOT, 'c3_20261206_193423'),
    'step3b': (ROOT, 'c3_20261207_001604'),
    'step4a': (ROOT, 'c4_20261207_161037'),
    'step4b': (ROOT, 'c4_20261207_221216'),
    'step5a': (ROOT, 'c5_20261208_030307'),
    'step5b': (ROOT, 'c5_20261208_114845'),
}
RECORDS = {                                     # the records each accepted run wrote, named by their writers
    'pr45.seal': ('predictive_plan', 'predictive_seal', 'full_coverage'),            # arbiter_predictive
    'pr45.landscape': (land.LOCKS, land.NAME),
    'pr45.freeze': (F.FIT, F.FREEZE),
    'step2a': (*V.CONTENT, V.RUNTIME),
    'step2b': (*S2.RECORDS, S2.RUNTIME),
    'step3a': (P3.NAME,),
    'step3b': (*PA.RECORDS, PA.RUNTIME, PA.FIT_RUNTIME),
    'step4a': RG.NAMES,
    'step4b': (*X.RECORDS, X.RUNTIME),
    'step5a': SEL.OUTER_RECORDS,
    'step5b': (EF.PLAN, 'exact_preflight', 'execution_readiness', EF.LOCKS, EF.SCORES,
               *(arm + '_disposition' for arm in ARMS), EF.RESULT),
}
RECORD_FILES = ('.json', '.json.sha256')
PREFLIGHT = 'authenticated before the replays; not verified (--check)'
PINS = {
    'step5a': dict(outer_selection='974727a2289886362b409cd376688a83916f8fa2c875faecd9624b7d76993b30',
                   exact_policy_handoff='6a97f214ae5ac720bfcdf7d2af492a4e4189d0b6447e414d65549c6fa3202fe5'),
    'step5b': dict(exact_policy_plan='d5c903c96903cfca1db4190cc7011d1f12137a3291951a9e5978af5149c24d4b',
                   exact_preflight='ae6b36a1bb710147aed1a7f1e79ec2ce0fac5e6ff2cb2017f37546b2a5739965',
                   execution_readiness='ae6b36a1bb710147aed1a7f1e79ec2ce0fac5e6ff2cb2017f37546b2a5739965',
                   exact_transfer_locks='b56c674a92897da7f923640f2c8e8cbb275cbf29d5a7472816b2d99604d7ed79',
                   exact_transfer_scores='2b8246631611a4ff5aa59e277807401cc140a26ab850564b7c54032136e62902',
                   glass_disposition='b6a9792fc2861ba7daa034481735058f49e47d10509f12e4160c1dbd39e5adf0',
                   blackbox_disposition='4cd34e25534f28c51bd022e8d8f88d5b4b658a4af0cb3476e4cab74624d7bce3',
                   exact_freeze='8e4fb5d03e7cd70979a7e9af096517bd9b90d01cfca7a8a218553e5850f8a7f2'),
}
COMPARISON = dict(file='research_logs/pr45/stage4_comparison_v1.json', version='1.0.0',
                  canonical_sha256='4f36b4d4ed1082cccc0ebe296a04d6d55712dd0a35342a562c0b5665bbc0ad75')
REPLAYS = {                                                  # each accepted step's own fit-free replay
    'step2a': ('feature_research.stage_value_inputs', '--verify'),
    'step2b': ('feature_research.stage_value', '--verify'),
    'step3a': ('feature_research.predictive_registration', '--verify'),
    'step3b': ('feature_research.predictive_arbitration', '--verify'),
    'step4a': ('feature_research.reliability_registration', '--verify'),
    'step4b': ('feature_research.reliability_execution', '--verify'),
    'step5a': ('feature_research.arbiter_selection', '--pr46-outer', '--verify'),
    'step5b': ('feature_research.exact_policy_freeze', '--verify'),
}
ARCHITECTURES = dict(
    glass=['Stage 1: logistic regression', 'Stage 2: two-pass symbolic ILP router',
           'Stage 3: explainable boosting machine', 'Stage 4: weighted-confidence numerical arbiter'],
    blackbox=['Stage 1: MLP', 'Stage 2: two-pass random-forest router', 'Stage 3: XGBoost',
              'Stage 4: Meta-XGBoost arbiter'])
ROLE = ('experimental research reference: a research selection under the PR 46 registrations, not adoption as the '
        'cascade architecture, which stays the existing four-stage implementation and reproduction path')
STABILITY_UNITS = dict(
    terms='log-odds: the largest difference of one EBM term contribution on the additive raw-score (logit) scale',
    cross_batch='log-odds: the largest |logit(raw probability, full batch) - additive raw score (sample batch)|',
    probability='probability: the largest difference of the raw (uncalibrated) EBM probability',
    engineered='feature units: the largest difference of an engineered feature (ULP distance alongside)')
CODE = ('feature_research/pr46_checkpoint.py', 'shared/stage4/full_coverage.py', *EF.CODE)
CLAIM = ('Fit-free verification of accepted training-side research evidence: record, archive, policy and artifact '
         'integrity and cross-step agreement. It establishes no predictive, selective, transfer or deployment claim '
         'beyond what the accepted records state, and no test row is read.')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def at(record, path):
    """The value at a dotted path; list positions are integers."""
    value = record
    for key in path.split('.'):
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _outcome(fn, *args):
    """Run one check: passed with its detail; unavailable when a Git-ignored input is absent here; failed otherwise."""
    try:
        return dict(state='passed', detail=fn(*args))
    except FileNotFoundError as exc:
        return dict(state='unavailable', reason='absent here: ' + Path(exc.filename or str(exc)).name)
    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
        return dict(state='failed', reason=f'{type(exc).__name__}: {exc}')


# --------------------------------------------------------------------------- records and pins
def load_records():
    """Every accepted run's records (``RECORDS``) through sidecar and content digest. A missing record or sidecar,
    or any other record file in an accepted run folder, stops here; the only file without a sidecar allowed is a
    frozen policy that the pinned ``exact_freeze`` names and binds by SHA-256."""
    recs, out = {}, {}
    for key, (root, run) in RUNS.items():
        folder = Path(root) / run
        expected = {n + suffix for n in RECORDS[key] for suffix in RECORD_FILES}
        missing = sorted(f for f in expected if not (folder / f).is_file())
        require(not missing, f'{key}: required record files missing in {run}: ' + ', '.join(missing))
        recs[key] = {n: records.read_run_record(run, n, root=root) for n in RECORDS[key]}
        extra = sorted(p.name for p in folder.iterdir() if p.name.endswith(RECORD_FILES) and p.name not in expected)
        out[key] = dict(run=run, records={n: r['content_sha256'] for n, r in recs[key].items()}, unbound={},
                        extra=extra)
    freeze, folder = recs['step5b'][EF.RESULT], Path(RUNS['step5b'][0]) / RUNS['step5b'][1]
    require(freeze['content_sha256'] == PINS['step5b'][EF.RESULT], 'exact_freeze differs from its Commit 6 pin')
    for arm in ARMS:
        fr = freeze['arms'][arm]['freeze']
        name = fr.get('policy')
        require(name == arm + '_full_coverage.json' and name in out['step5b']['extra'],
                f'step5b: the {arm} frozen policy {name} is not the file exact_freeze binds, or it is missing')
        actual = sha256_file(folder / name)
        require(actual == fr['sha256'], f'step5b: {name} differs from the SHA-256 exact_freeze binds')
        out['step5b']['unbound'][name] = dict(sha256=actual, bound_by=EF.RESULT, arm=arm)
        out['step5b']['extra'].remove(name)
    stray = {k: v.pop('extra') for k, v in out.items()}
    require(not any(stray.values()), 'Unexpected record files in accepted run folders: ' +
            '; '.join(f'{k}: {", ".join(v)}' for k, v in stray.items() if v))
    return recs, out


def pins(recs, inventory):
    """The Commit 6 identities, the governing specification and protocol, and each module's bound run."""
    named = {f'{k}.{n}': dict(expected=v, recorded=recs[k][n]['content_sha256'],
                              equal=recs[k][n]['content_sha256'] == v)
             for k, table in PINS.items() for n, v in table.items()}
    require(all(x['equal'] for x in named.values()), 'Commit 6 identity mismatch: ' +
            ', '.join(k for k, x in named.items() if not x['equal']))
    require(B.COMPARISON_SHA256 == COMPARISON['canonical_sha256'] == R.canonical(B.COMPARISON),
            'Comparison specification 1.0.0 changed')
    require(records.content_digest(dict(protocol=reg.protocol())) == reg.DIGEST, 'Protocol 1.0.1 changed')
    bound = {'arbiter_operating.RUN': (op.RUN, 'pr45.seal'), 'arbiter_refinement.STEP4B': (R.STEP4B, 'pr45.landscape'),
             'stage_value_inputs.COMMIT6': (V.COMMIT6['run'], 'pr45.freeze'),
             'exact_policy_freeze.FULL': (EF.FULL, 'pr45.freeze'), 'stage_value.STEP2A': (S2.STEP2A['run'], 'step2a'),
             'predictive_registration.STEP2B': (P3.STEP2B['run'], 'step2b'),
             'predictive_arbitration.STEP3A': (PA.STEP3A['run'], 'step3a'),
             'reliability_registration.STEP3B': (RG.STEP3B['run'], 'step3b'),
             'reliability_execution.STEP4A': (X.STEP4A['run'], 'step4a'),
             'arbiter_selection.OUTER_RUN': (SEL.OUTER_RUN, 'step4b'),
             'exact_policy_freeze.STEP5A': (EF.STEP5A, 'step5a')}
    modules = {k: dict(run=v, accepted=RUNS[key][1], equal=v == RUNS[key][1]) for k, (v, key) in bound.items()}
    require(all(x['equal'] for x in modules.values()), 'A module is bound to another run: ' +
            ', '.join(k for k, x in modules.items() if not x['equal']))
    return dict(commit6=named, comparison=dict(COMPARISON, verified=True),
                protocol=dict(version='1.0.1', canonical_sha256=reg.DIGEST, verified=True), modules=modules,
                unbound={k: v['unbound'] for k, v in inventory.items() if v['unbound']})


# --------------------------------------------------------------------------- the accepted authenticators
def _step2b():
    out = S2.authenticate(RUNS['step2b'][1], root=ROOT, parent_root=ROOT, current=True)
    now = out['current']
    if not now['boundary_holds']:
        reason = now['reason']
        if 'changed' in reason:
            raise ValueError(reason)
        raise FileNotFoundError(reason.split(': ', 1)[-1])
    return dict(archive=out['historical']['archive']['arrays'], dependencies='every Step 2A dependency holds now',
                restrictions=now['restrictions'])


def _step3b():
    return PA.authenticate(RUNS['step3b'][1], ROOT)['archives']


def _step4a():
    return dict(contract=RG.authenticate(RUNS['step4a'][1], ROOT)['contract'])


def _step4b():
    out = X.authenticate(RUNS['step4b'][1], ROOT)
    return dict(archive=out['archive'], complete=out['execution_complete'], scientific=out['scientific_recorded'])


def _landscape():
    return dict(arrays=len(land.read(RUNS['pr45.landscape'][1])[1]))


def _transfer_scores(recs):
    manifest = recs['step5b']['exact_transfer_scores']['arrays']
    land._archive(ROOT / RUNS['step5b'][1], 'exact_transfer_scores.npz', None, manifest, write=False)
    return dict(arrays=len(manifest))


def authenticators(recs):
    return {'step2b': _outcome(_step2b), 'step3b': _outcome(_step3b), 'step4a': _outcome(_step4a),
            'step4b': _outcome(_step4b), 'pr45.landscape': _outcome(_landscape),
            'step5b.transfer_scores': _outcome(_transfer_scores, recs)}


# --------------------------------------------------------------------------- cross-step agreement
def agreement(recs):
    """Each check: the arms it concerns, the values compared and whether they agree."""
    ev, hand4 = recs['step4b']['reliability_evaluation'], recs['step4b']['reliability_handoff']
    sel, hand5 = recs['step5a']['outer_selection'], recs['step5a']['exact_policy_handoff']
    plan, freeze = recs['step5b']['exact_policy_plan'], recs['step5b']['exact_freeze']
    pr45 = recs['pr45.freeze']['artifact_freeze']
    folder = ROOT / RUNS['step5b'][1]
    checks = []

    def check(name, arms, ok, **values):
        checks.append(dict(check=name, arms=list(arms), passed=bool(ok), values=values))

    check('step4b.scientific_verification', BOTH, ev['scientific_verification']['status'] == 'passed',
          status=ev['scientific_verification']['status'])
    check('step5b.chain', BOTH, freeze['step5a'] == RUNS['step5a'][1] and
          freeze['plan'] == plan['content_sha256'] and
          freeze['preflight'] == recs['step5b']['exact_preflight']['content_sha256'] ==
          recs['step5b']['execution_readiness']['content_sha256'] and
          hand5['selection'] == sel['content_sha256'],
          step5a=freeze['step5a'], plan=freeze['plan'], preflight=freeze['preflight'], selection=hand5['selection'])
    receipt = ROOT / ('allocation_' + RUNS['step5a'][1] + '.txt')
    spent = receipt.is_file() and receipt.read_text(encoding='ascii').strip() == RUNS['step5b'][1]
    check('step5b.allocation_spent', BOTH, spent, receipt=receipt.name, names=RUNS['step5b'][1])
    for arm in ARMS:
        h4, s, h5 = hand4['arms'][arm], sel['arms'][arm], hand5['arms'][arm]
        d, fz = recs['step5b'][arm + '_disposition'], freeze['arms'][arm]
        fr = fz['freeze']
        policy = json.loads((folder / fr['policy']).read_text(encoding='utf-8'))
        check('step4b.handoff', [arm], h4['promotion']['decision'] == 'not promoted' and h4['candidate'] is None and
              h4['fallback'] is not None, decision=h4['promotion']['decision'], fallback=h4['fallback'])
        check('step5a.review_not_promoted', [arm], not any(
            step['passed'] for chain in s['review']['chains'].values() for step in chain),
              dispositions=s['review'].get('dispositions'))
        check('step5a.selection_equals_handoff', [arm], s['selected'] == h5['selected'],
              architecture=s['selected']['architecture'])
        check('step5b.disposition_equals_freeze', [arm], {k: v for k, v in d.items() if k not in records.VOLATILE_KEYS}
              == fz, architecture=fz['architecture'])
        check('step5b.architecture_and_cuts', [arm], fz['architecture'] == s['selected']['architecture'] and
              fz['nested_cuts'] == s['selected']['cuts'], architecture=fz['architecture'], nested=fz['nested_cuts'])
        check('step5b.policy_file', [arm], sha256_file(folder / fr['policy']) == fr['sha256'] and
              policy['cut'] == fr['cut'] and policy['model'] == fr['model'] and policy['review'] is None and
              fz['review'] is None and fz['policy'] == 'full coverage' and
              policy['selection_parent'] == sel['content_sha256'] and policy['architecture'] == fz['architecture'],
              policy=fr['policy'], sha256=fr['sha256'], cut=fr['cut'], review=fz['review'], policy_kind=fz['policy'])
        check('step5b.fit_accounting', [arm], fz['attempted_fits'] == fz['completed_fits'] == fz['upstream_fits'] == 0
              and not fz['fit_journal'], attempted=fz['attempted_fits'], upstream=fz['upstream_fits'])
        exact = arm == 'glass' and fz['pool_cut_equals_artifact_cut']
        cleared = bool(exact and fz['transfer']['status'] == 'cleared' and fz['transfer']['own_recall']['met'])
        check('step5b.deployment_rule', [arm], fz['deployment_validated'] == cleared and fz['executability'] ==
              fr['executable'], deployment_validated=fz['deployment_validated'], executable=fz['executability'],
              transfer=fz['transfer']['status'], exact_artifact_transfer=fz['exact_artifact_transfer'])
        if arm == 'blackbox':
            check('pr45.artifact_reused', [arm], fr['model']['sha256'] == pr45['artifacts']['blackbox']['sha256'] and
                  fr['model']['bytes'] == pr45['artifacts']['blackbox']['bytes'] and
                  fr['model']['path'] == pr45['artifacts']['blackbox']['path'], model=fr['model'])
        else:
            producer = recs['step4a']['raw_stage3_contract']['producer']
            check('step4a.producer_frozen', [arm], all(fr['model'][k] == producer[k] for k in ('path', 'bytes',
                                                                                               'sha256')),
                  model=fr['model'])
    tree = recs['step4a']['reliability_registration']['tree']
    ledger3, ledger4 = recs['step3b']['arbitration_fits']['ledger'], recs['step4b']['reliability_fits']['ledger']
    fits = dict(step2b=recs['step2b']['step2b_runtime']['fits'], step5a=sel['fits'],
                step3b={arm: dict(charged=ledger3['charged'][arm], cap=ledger3['caps'][arm]) for arm in ARMS},
                step4b={arm: dict(charged=ledger4['arms'][arm]['charged'], registered=tree[arm]['total'],
                                  upstream=ledger4['arms'][arm]['upstream_fits']) for arm in ARMS})
    check('fit_accounting', BOTH, fits['step2b']['upstream_fits'] == fits['step2b']['test_rows_read'] == 0 and
          fits['step5a'] == 0 and all(v['charged'] <= v['cap'] for v in fits['step3b'].values()) and
          all(v['charged'] <= v['registered'] and v['upstream'] == 0 for v in fits['step4b'].values()), **fits)
    return checks


# --------------------------------------------------------------------------- the scientific summaries
def findings(recs):
    """Each summary of the Commit 6 request against the fields that state it; nothing is recomputed."""
    ev, hand4 = recs['step4b']['reliability_evaluation'], recs['step4b']['reliability_handoff']
    sel, freeze = recs['step5a']['outer_selection'], recs['step5b']['exact_freeze']
    out = []

    def finding(fid, arm, statement, holds, **evidence):
        out.append(dict(id=fid, arm=arm, statement=statement, holds=bool(holds), evidence=evidence))

    for arm in ARMS:
        s, fz = sel['arms'][arm], freeze['arms'][arm]
        fr, gate = fz['freeze'], s['stage_value_gate']
        finding(f'{arm}.stage_value_gate', arm, 'The historical Stage 4 procedure did not establish incremental value '
                'over its strongest upstream control under the registered stage-value gate.',
                gate['status'] == 'not supported', status=gate['status'], ap=gate['ap_classification'],
                loss=gate['loss_classification'], rule=gate['rule'])
        finding(f'{arm}.no_review_promoted', arm, 'No review policy was promoted.',
                hand4['arms'][arm]['promotion']['decision'] == 'not promoted' and fz['review'] is None,
                decision=hand4['arms'][arm]['promotion']['decision'], frozen_review=fz['review'])
        finding(f'{arm}.full_coverage_freeze', arm, 'The selected procedure was frozen with full coverage.',
                fz['policy'] == 'full coverage', policy=fz['policy'], cut=fr['cut'], architecture=fz['architecture'])
        finding(f'{arm}.executable', arm, 'Stage 4 scoring executability was established with caller-aligned '
                'upstream outputs.', fz['executability'] and 'caller-aligned' in fr['fixture']['scope'],
                scope=fr['fixture']['scope'], rows=fr['fixture']['rows'])
        finding(f'{arm}.not_deployment_validated', arm, 'Deployment validation was not established.',
                fz['deployment_validated'] is False, deployment_validated=fz['deployment_validated'])
    g, gs, gp = sel['arms']['glass'], ev['arms']['glass'], ev['arms']['glass']['policies']['primary']
    gz = freeze['arms']['glass']
    finding('glass.simplification', 'glass', 'Raw EBM B qualified through noninferior simplification, not qualifying '
            'superiority.', g['selected']['architecture'] == 'glass.B' and g['predictive']['routes']['B']['qualifies']
            and not g['predictive']['routes']['A']['qualifies'] and
            g['selected']['pathway']['labels'][0].startswith('simplification'),
            architecture=g['selected']['architecture'], pathway=g['selected']['pathway']['labels'],
            routes={k: dict(qualifies=v['qualifies'], slots=v['slots']) for k, v in g['predictive']['routes'].items()})
    finding('glass.fusion', 'glass', 'The richer numerical fusion procedure (superiority route A, candidate C) did not '
            'establish sufficient incremental value.', not g['predictive']['routes']['A']['qualifies'],
            slots=g['predictive']['routes']['A']['slots'])
    finding('glass.review_population', 'glass', 'The experimental reliability-based review policy deferred 126 rows: '
            '112 false positives and 14 true positives.', gp['reviewed'] == 126 and gp['sent'] == dict(
                fp=112, fn=0, tp=14, tn=0), reviewed=gp['reviewed'], sent=gp['sent'])
    finding('glass.review_failed', 'glass', 'Review failed the practical-improvement and deferral-value requirements.',
            gs['contrasts']['glass.review']['family']['verdict'] != 'improved' and
            gs['safeguards']['deferral_value']['passed'] is False,
            verdict=gs['contrasts']['glass.review']['family']['verdict'],
            deferral_value=gs['safeguards']['deferral_value']['passed'])
    review, reject = gp['loss'][X.scenario(.25, 'perfect')], gp['counterfactuals']['auto_reject']['loss']
    finding('glass.auto_reject_cheaper', 'glass', 'Automatic rejection of the same population was slightly less '
            'expensive than perfect review under the registered costs.', reject < review,
            review_loss=review, auto_reject_loss=reject, disabled_loss=gp['counterfactuals']['disabled']['loss'])
    finding('glass.cut', 'glass', 'Frozen with full coverage at classification cut 0.40572009452268815.',
            gz['freeze']['cut'] == 0.40572009452268815, cut=gz['freeze']['cut'])
    finding('glass.transfer_sensitivity_failed', 'glass', 'Its registered transfer sensitivity failed.',
            gz['transfer']['status'] == 'failed', transfer=gz['transfer']['status'])
    finding('glass.exact_transfer_inconclusive', 'glass', 'Its final frozen cut differs from the tested fitting-pool '
            'cut, leaving exact frozen-policy transfer inconclusive.', gz['pool_cut_equals_artifact_cut'] is False and
            gz['exact_artifact_transfer'] == 'inconclusive', pool_cut=gz['transfer']['pool']['cut'],
            artifact_cut=gz['freeze']['cut'], exact_artifact_transfer=gz['exact_artifact_transfer'])
    b, bs = sel['arms']['blackbox'], ev['arms']['blackbox']
    bz = freeze['arms']['blackbox']
    finding('blackbox.reference', 'blackbox', 'Native Meta-XGBoost remained the retained research reference.',
            b['selected']['architecture'] == 'blackbox.meta' and not b['eligible_predictive_routes'],
            architecture=b['selected']['architecture'], eligible_routes=b['eligible_predictive_routes'])
    ap = b['predictive']['contrasts']['A.ap']
    finding('blackbox.challenger', 'blackbox', 'The predictive challenger (superiority route A, candidate C) improved '
            'average precision descriptively but failed the registered partial-AURC safeguard.',
            ap['benefit'] > 0 and ap['family']['verdict'] != 'improved' and
            b['predictive']['safeguards']['C']['partial_aurc']['passed'] is False,
            ap_benefit=ap['benefit'], ap_verdict=ap['family']['verdict'],
            partial_aurc_increase=b['predictive']['safeguards']['C']['partial_aurc']['increase'])
    raw, control = bs['estimates']['raw']['pooled'], bs['estimates']['control']['pooled']
    finding('blackbox.reliability_estimation', 'blackbox', 'Independent score-only reliability estimation '
            'substantially improved probability estimation (recalibration of the class-balanced raw score).',
            control['log_loss'] < raw['log_loss'] and control['ece'] < raw['ece'],
            raw=dict(log_loss=raw['log_loss'], ece=raw['ece']),
            control=dict(log_loss=control['log_loss'], ece=control['ece']))
    finding('blackbox.zero_reviewed', 'blackbox', 'Zero rows were reviewed at either registered review capacity.',
            all(m['reviewed'] == 0 for m in bs['policies'].values() if m),
            reviewed={k: m['reviewed'] for k, m in bs['policies'].items() if m})
    finding('blackbox.cut', 'blackbox', 'Native Meta-XGBoost was frozen at its existing classification cut 0.5 with '
            'full coverage.', bz['freeze']['cut'] == 0.5 and bz['policy'] == 'full coverage', cut=bz['freeze']['cut'])
    finding('blackbox.artifact_reused', 'blackbox', 'The PR 45 artifact was reused without additional estimator '
            'fitting.', bz['freeze']['selection']['scope'] == 'PR45 full-training artifact reused' and
            bz['attempted_fits'] == 0, scope=bz['freeze']['selection']['scope'], fits=bz['attempted_fits'])
    finding('blackbox.transfer_inconclusive', 'blackbox', 'Historical native Meta transfer remains inconclusive.',
            bz['transfer']['status'] == 'inconclusive', transfer=bz['transfer']['status'],
            exact_artifact_transfer=bz['exact_artifact_transfer'])
    return out


def stability(recs):
    """The Step 4A batch-sensitivity observation with the unit of every magnitude."""
    obs = recs['step4a']['raw_stage3_contract']['observations']['batch_sensitivity']
    features = obs['engineered']['features']
    return dict(rows=obs['rows'], invariant=obs['invariant'], status=obs['status'], units=STABILITY_UNITS,
                engineered=dict(rows_differing=obs['engineered']['rows_differing'],
                                features={k: dict(max_abs_difference=v.get('max_abs_difference'),
                                                  max_ulps=v.get('max_ulps'), rows=v['rows'])
                                          for k, v in features.items()}),
                terms=dict(rows_differing=obs['terms']['rows_differing'], names=obs['terms']['names'],
                           max_abs_difference_log_odds=obs['terms']['max_abs_difference']),
                cross_batch_max_abs_difference_log_odds=obs['cross_batch_max_abs_difference'],
                probability=dict(rows_differing=obs['probability']['rows_differing'],
                                 max_abs_difference_raw_probability=obs['probability']['max_abs_difference']),
                calibrated_scale='not measured', deferred=recs['step5a']['exact_policy_handoff']['numerical_stability'][
                    'deferred']['phase'])


# --------------------------------------------------------------------------- artifacts and replays
def artifacts(recs):
    """Each frozen policy file and its model by bytes, opened through the accepted serving loader."""
    freeze, folder = recs['step5b']['exact_freeze'], ROOT / RUNS['step5b'][1]
    out = {}
    for arm in ARMS:
        fr = freeze['arms'][arm]['freeze']

        def opened(fr=fr):
            policy, model = serving.load(folder / fr['policy'], fr['sha256'], BANK)
            return dict(policy=fr['policy'], model=dict(fr['model']), loaded=type(model).__name__,
                        architecture=policy['architecture'])
        out[arm] = _outcome(opened)
    return out


def _subprocess(command):
    print('replay:', ' '.join(command[1:]), flush=True)
    return subprocess.run(command, cwd=BANK).returncode


def replays(runner=_subprocess):
    """Each accepted step's own fit-free --verify; exit 0 reproduced every digest it checks."""
    out = {}
    for step, (module, *flags) in REPLAYS.items():
        code = runner([sys.executable, '-m', module, *flags, RUNS[step][1]])
        out[step] = dict(command=' '.join(('python', '-m', module, *flags, RUNS[step][1])), exit=int(code),
                         state='passed' if code == 0 else 'failed')
    return out


# --------------------------------------------------------------------------- the selection and limitation matrix
def matrix(recs):
    ev, sel, freeze = recs['step4b']['reliability_evaluation'], recs['step5a']['outer_selection'], \
        recs['step5b']['exact_freeze']
    fits4, fits3 = recs['step4b']['reliability_fits']['ledger']['arms'], recs['step3b']['arbitration_fits']['ledger']
    rt2, rt3, rt4 = (recs['step2b']['step2b_runtime'], recs['step3b']['step3b_runtime'],
                     recs['step4b']['step4b_runtime'])
    out = {}
    for arm in ARMS:
        s, fz = sel['arms'][arm], freeze['arms'][arm]
        fr = fz['freeze']
        out[arm] = dict(
            existing_architecture=dict(stages=ARCHITECTURES[arm], status='unchanged by PR 46: the reference baseline '
                                       'and historical reproduction path'),
            selected_procedure=dict(architecture=s['selected']['architecture'], pathway=s['selected']['pathway'],
                                    role=ROLE),
            operating_policy=dict(policy=fz['policy'], review=fz['review'], cut=fr['cut'],
                                  cut_scope=s['selected']['cut_scope'], nested_cuts=fz['nested_cuts'],
                                  pool_cut=(fz['transfer'].get('pool') or {}).get('cut')),
            alternatives=dict(
                native_fallback=dict(kind=s['native_fallback']['kind'],
                                     **{k: s['native_fallback']['pooled'][k] for k in ('loss', 'effective_recall',
                                                                                       'precision', 'coverage')}),
                predictive_routes={k: dict(qualifies=v['qualifies'], slots=v['slots'], safeguards=v['safeguards'])
                                   for k, v in s['predictive']['routes'].items()},
                review=s['review'].get('dispositions'),
                historical_experimental={k: dict(adoption=v.get('adoption'), transfer=v.get('transfer'))
                                         for k, v in (('primary', s['historical_experimental']['primary']),
                                                      *s['historical_experimental']['presets'].items())}),
            incremental_value=dict(
                stage_value_gate={k: s['stage_value_gate'][k] for k in (
                    'status', 'ap_classification', 'ap_ci95', 'loss_classification', 'loss_ci95', 'rule')},
                predictive_labels=s['predictive']['labels'], review_labels=ev['arms'][arm]['labels']),
            transfer=dict(sensitivity=fz['transfer']['status'], exact_frozen_policy=fz['exact_artifact_transfer'],
                          pool_cut_equals_artifact_cut=fz['pool_cut_equals_artifact_cut'],
                          historical_pool=fz['historical_pool'], deployment_validated=fz['deployment_validated']),
            artifact=dict(policy=fr['policy'], policy_sha256=fr['sha256'], model=fr['model']),
            scoring_scope=dict(executable=fz['executability'], scope=fr['fixture']['scope'],
                               fixture_rows=fr['fixture']['rows']),
            accounting=dict(
                fits=dict(step2b=rt2['fits'],
                          step3b=dict(charged=fits3['charged'][arm], cache_hits=fits3['cache_hits'][arm],
                                      cap=fits3['caps'][arm]),
                          step4b={k: fits4[arm][k] for k in ('charged', 'attempted', 'cache_hits', 'cap')},
                          step5a=sel['fits'],
                          step5b=dict(attempted=fz['attempted_fits'], upstream=fz['upstream_fits'])),
                seconds=dict(step2b=sum(rt2['seconds'].values()), step3b=rt3['seconds']['session'],
                             step4b=rt4['seconds']['arms'][arm], step5b=fz['runtime']['seconds']),
                warnings=dict(step2b=rt2['warnings']['count'], step3b=rt3['warnings']['count'],
                              step4b=rt4['warnings']['count'], step5b=len(fz['runtime']['warnings']))))
    return out


# --------------------------------------------------------------------------- the record
def build(replay=False, runner=_subprocess):
    """The checkpoint body. ``replay`` adds the accepted replays (``--run``, ``--verify``)."""
    recs, inventory = load_records()
    body = dict(runs={k: dict(run=v['run'], root=Path(RUNS[k][0]).name, records=v['records'])
                      for k, v in inventory.items()},
                pins=pins(recs, inventory), authenticators=authenticators(recs), agreement=agreement(recs),
                artifacts=artifacts(recs), findings=findings(recs), numerical_stability=stability(recs),
                matrix=matrix(recs), replays=replays(runner) if replay else None)
    shared = [k for k, v in {**body['authenticators'], **(body['replays'] or {})}.items() if v['state'] == 'failed']
    failed = {arm: list(shared) for arm in ARMS}
    for c in body['agreement']:
        for arm in c['arms']:
            if not c['passed']:
                failed[arm].append(c['check'])
    for arm, outcome in body['artifacts'].items():
        if outcome['state'] == 'failed':
            failed[arm].append('artifact')
    inputs = {**body['authenticators'], **{f'artifact.{arm}': v for arm, v in body['artifacts'].items()}}
    unavailable = sorted(k for k, v in inputs.items() if v['state'] == 'unavailable')
    unsupported = [f for f in body['findings'] if not f['holds']]
    blocked = {arm: failed[arm] + ['finding.' + f['id'] for f in unsupported if f['arm'] in (arm, None)]
               for arm in ARMS}
    missing = {arm: [k for k in unavailable if not k.startswith('artifact.') or k == 'artifact.' + arm]
               for arm in ARMS}
    # Verified only after every registered replay ran and passed; --check authenticates at most.
    replayed = bool(replay) and set(body['replays'] or ()) == set(REPLAYS) and \
        all(v['state'] == 'passed' for v in body['replays'].values())
    body['handoff'] = {arm: dict(status='blocked' if blocked[arm] else 'unverified: inputs unavailable here'
                                 if missing[arm] else 'verified research reference' if replayed else PREFLIGHT,
                                 blocked_by=blocked[arm], role=ROLE) for arm in ARMS}
    body['status'] = dict(integrity='failed' if any(failed.values()) else 'unavailable inputs' if unavailable else
                          'passed', unavailable=unavailable, findings='authenticated' if not unsupported else
                          'not supported: ' + ', '.join(f['id'] for f in unsupported), replayed=replay)
    body['claim'] = CLAIM
    return body


def _exit(body):
    """0 unless an integrity check failed or a finding is not supported (unavailable inputs: ``--check`` only)."""
    return SCIENTIFIC_FAILURE if body['status']['integrity'] == 'failed' or \
        body['status']['findings'] != 'authenticated' else 0


def check():
    """Everything but the replays; writes nothing."""
    body = build(replay=False)
    return body, _exit(body)


def run(root=ROOT, runner=_subprocess):
    """Refuses while an input is unavailable; otherwise replays and writes one c6_* run with one record."""
    preflight = build(replay=False)
    require(not preflight['status']['unavailable'], 'Unavailable inputs (nothing written): ' +
            ', '.join(preflight['status']['unavailable']))
    body = build(replay=True, runner=runner)
    current = records.start_run(commit=6, seeds={}, notebook='feature_research/training_research.ipynb', root=root,
                                code_files=CODE)
    records.write_run_record(current, NAME, body)
    saved = records.read_run_record(current.run_id, NAME, root=root)
    require(saved['content_sha256'] == records.content_digest(body), 'Checkpoint write mismatch')
    return current.run_id, saved


def authenticate(run_id, root=ROOT):
    saved = records.read_run_record(run_id, NAME, root=root)
    require(saved['run']['commit'] == 6 and saved['run']['run_id'] == run_id, 'Not a Commit 6 checkpoint')
    return saved


def verify(run_id, root=ROOT, runner=_subprocess):
    """Recompute the record, replays included, and reproduce its content digest."""
    saved = authenticate(run_id, root)
    body = build(replay=True, runner=runner)
    require(records.content_digest(body) == saved['content_sha256'], 'Checkpoint replay mismatch')
    return saved


def summary(body, run_id=None):
    return dict(run=run_id, status=body['status'], handoff={a: h['status'] for a, h in body['handoff'].items()},
                blocked_by={a: h['blocked_by'] for a, h in body['handoff'].items() if h['blocked_by']},
                findings={f['id']: f['holds'] for f in body['findings']},
                authenticators={k: v['state'] for k, v in body['authenticators'].items()},
                artifacts={k: v['state'] for k, v in body['artifacts'].items()},
                replays=None if body['replays'] is None else {k: v['exit'] for k, v in body['replays'].items()},
                agreement_failed=[c['check'] + ':' + ','.join(c['arms']) for c in body['agreement'] if not c['passed']])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true', help='everything but the replays; write nothing')
    group.add_argument('--run', action='store_true', help='check, replay and write one c6_* checkpoint run')
    group.add_argument('--verify', metavar='RUN_ID', help='recompute the checkpoint, replays included')
    group.add_argument('--authenticate', metavar='RUN_ID', help='the checkpoint record without recomputation')
    args = cli.parse_args(argv)
    if args.check:
        body, code = check()
        print(json.dumps(records._canonical(summary(body)), sort_keys=True))
        return code
    if args.run:
        run_id, saved = run()
        print(run_id, saved['content_sha256'])
    else:
        run_id = args.verify or args.authenticate
        saved = verify(run_id) if args.verify else authenticate(run_id)
    print(json.dumps(records._canonical(summary(saved, run_id)), sort_keys=True))
    return _exit(saved)


if __name__ == '__main__':
    sys.exit(main())
