"""PR 46 Commit 4, Step 4A: register and authenticate the prospective reliability and review-policy procedure.

``research_logs/pr46/reliability_policy_v1_1.json`` (version 1.1.0) is the registration. Its canonical SHA-256 is pinned
here (``REGISTRATION_SHA256``).

Records level (``check``; runs anywhere, opens no artifact or archive, fits nothing):

- the governing files through their pinned readers: comparison specification, protocol 1.0.1, the Step 2B
  registration and supplement, and the Step 3A registration;
- the accepted Step 2A, Step 2B, Step 3A and Step 3B records against their pins, the PR 45 receipts as records, and
  the Commit 3 handoff (carried classifier, members and locked cuts, equal to the sealed fit record's choices);
- the population identities;
- eligibility: dispositions, gaps, screens and stops equal the decision table. Every component uses only advancing
  (R6) or not-stopped (R7) directions of its arm, supported gaps and registered inputs that are reliability-eligible
  in the Step 2A inventory; an arm whose added evidence blocks are stopped reads its own score only;
- the exact fit tree recomputed from the components and the classifier subfit plan, the family and chains, and the
  ``review_reliability`` constants, grids and trace sizes against the registration;
- the classifier subfits: their plan, procedures, reproduction rules and half-fold seed against the code, and OPAQUE's
  fixed configurations against the bound PR 45 seal record;
- the raw Stage 3 contract at records level.

Windows level (``boundary`` and ``contract``; used by ``--register`` and ``--verify``): authenticates the sealed
numerical evidence through the accepted readers (Step 2A boundary, Step 3B records and archive, the PR 45 seal's Meta
inner rankings and formula inner predictions, the reproduction references), records every partition's half-folds, and
completes the raw Stage 3 new-row contract on the pinned EBM artifact and the training rows: its additive trace
compares like-for-like engineered inputs (``raw_trace``), and the numerical batch sensitivity of the engineering is
recorded beside the checks, never as one (``batch_sensitivity``). It fits nothing (no reliability fit and no classifier
subfit) and reads no test field.

CLI:

- ``--check`` prints the records-level evidence and writes nothing.
- ``--boundary`` and ``--contract`` print the Windows-level receipts and write nothing.
- ``--register`` writes one write-once ``c4_*`` run with the records ``reliability_registration``,
  ``reliability_boundary`` and ``raw_stage3_contract``, then verifies them. It refuses to seal a failed raw contract
  unless ``--allow-failed-contract`` is given, after review; the refusal writes nothing.
- ``--verify RUN_ID`` recomputes all three records and requires identical content digests.
- ``--authenticate RUN_ID`` checks the three records' sidecars, digests and pins without recomputing them.
- ``--tree`` prints the fit tree and accounting table.

Exit code 2 means the raw Stage 3 contract failed, which blocks every GLASS fit of Step 4B (OPAQUE does not read
``stage3_raw``). After ``--contract``, or ``--register`` without the authorization, nothing has been written; after
``--register --allow-failed-contract`` the records were written and verified, and ``--verify`` or ``--authenticate``
reports the sealed failure.
"""
import argparse
import json
import sys
from fractions import Fraction
from io import BytesIO
from math import inf
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit

from feature_research import anchored_fusion as A, arbiter_freeze, arbiter_refinement
from feature_research import f10_registration as f10, predictive_arbitration as PA, predictive_registration as P
from feature_research import review_reliability as RR, stage4_nested as nested, stage_value as S
from feature_research import stage_value_inputs as V
from feature_research.arbiter_refinement import canonical
from shared.pinned_artifacts import PinnedFile, read_verified
from shared.stage3.artifact import Stage3Artifact
from shared.stage3.estimator import Stage3ServingModel, _apply_calibrator, positive_proba

records, require = V.records, V.require
ROOT = V.ROOT                                              # research_logs/pr46
PR45 = P.PR45                                              # research_logs/pr45
BANK = V.BANK
REGISTRATION = ROOT / 'reliability_policy_v1_1.json'
REGISTRATION_SHA256 = '20dd79af660317d80f1da2d82daa379dc886d25741386c4db4dcc3b994fe7944'
ID, VERSION = 'pr46_reliability_policy', '1.1.0'
NAMES = ('reliability_registration', 'reliability_boundary', 'raw_stage3_contract')
STEP3B = dict(run='c3_20261207_001604',
              arbitration_plan='27767582429aad438ac9df1c6fca04313c729d97be0e5760acdac16a1978625e',
              arbitration_fits='befff51ed000e6d59f2f8f85fdea89450e514de69a61c36f204bcc1e3b1e9562',
              arbitration_evaluation='afd3df24bbc78e9ce68648763bf5558bd20d8082b3960a84591a88dd06e2c2fd',
              arbitration_handoff='f999ea753c3af84bb5e9547a0b926babe331540f963030a27ed692414cdb5436',
              step3b_fit_runtime='1f32ad9e0ae75b7e465a5ff456dd01f1c01841695edeba141844d097bcff40a9',
              step3b_runtime='338fb64e86e7051e63b0299c96ea6ec7c981684a8de168fdda18c9d9b0261322')
ARMS = P.ARMS
OWN_SCORE = dict(glass='stage3_raw', blackbox='meta_score')
SLOTS = ('glass.review', 'blackbox.review', 'glass.reliability')
CHAINS = {'glass.review': ['glass.joint'], 'blackbox.review': [],
          'glass.reliability': ['glass.reliability_operational']}
CONTRACT_CHECKS = ('identity', 'inference_path', 'oof_alignment', 'features', 'reproduction', 'raw_vs_calibrated',
                   'typing', 'reload', 'invalid_inputs', 'trace', 'stage4_compatibility')
CONTRACT_OBSERVATIONS = ('batch_sensitivity',)                  # recorded beside the checks; never pass conditions
CONTRACT_CLAIMS = ('mathematical_traceability', 'frozen_artifact_reproducibility', 'numerical_batch_invariance',
                   'deployment_stability')
TEST_FIELDS = ('index_test', 'y_test', "'test_", 'fold_mean', 'test_oracle')      # never read (raw contract)
SAMPLE = 256                                               # EBM additive-trace rows (raw_stage3_contract.checks.trace)
POSITIONS = 50                                             # positions listed per batch-sensitivity finding
TRACE_TOLERANCE = 1e-9
R5_PLAN = dict(run='c4_20261128_213225',
               content_sha256='3e902529bdf1ed02e580cc862a8815650ee54c04bded9966009c516286d62f66')
FITS = dict(estimator_fits=0, calibration_fits=0, classifier_subfits=0, upstream_fits=0, test_rows_read=0)
FORMULA_INPUTS = ('y', 'stage1_proba', 'stage3_proba', 'router_score', 'route', 'router_base_rate')
META_INPUTS = ('y', 'stage1_proba', 'router_score', 'route', 'stage3_proba')
CODE = tuple(dict.fromkeys((*PA.CODE, 'feature_research/review_reliability.py',
                            'feature_research/reliability_registration.py',
                            'research_logs/pr46/reliability_policy_v1_1.json')))
CLAIM = ('Fit-free, outcome-free registration of the Step 4B procedure, with the authentication of its inputs and the '
         'raw Stage 3 serving-path receipt. It selects, adopts and freezes nothing.')


# --------------------------------------------------------------------------- registration, governing files, parents
def registration(path=REGISTRATION):
    """The registration, refused unless its canonical digest is the pinned one."""
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    require(canonical(Path(path)) == REGISTRATION_SHA256, 'Changed reliability registration: register a new version')
    require(value['id'] == ID and value['version'] == VERSION, 'Registration identity')
    return value


def governing(p):
    """The Step 3A governing files through Step 3A's readers, and the Step 3A registration through its own."""
    g = p['governing']
    out = P.governing(dict(governing={k: v for k, v in g.items() if k != 'step3a_registration'}))
    step3a = P.registration()
    require(g['step3a_registration']['canonical_sha256'] == P.REGISTRATION_SHA256 and
            g['step3a_registration']['version'] == step3a['version'] == P.VERSION, 'Governing Step 3A registration')
    return dict(out, step3a_registration=dict(version=P.VERSION, canonical_sha256=P.REGISTRATION_SHA256))


def parents(p, parent_root=ROOT, pr45_root=PR45):
    """Step 2A, Step 2B and PR 45 through Step 3A's reader; then the Step 3A record and the Step 3B run."""
    pa = p['parents']
    step2a, step2b, pr45 = P.parents(p, parent_root, pr45_root)
    require(pa['step3a'] == dict(PA.STEP3A), 'Step 3A parent differs from the accepted pins')
    step3a = PA.step3a(parent_root)
    require(pa['step3b'] == STEP3B, 'Step 3B parent differs from the accepted pins')
    step3b = PA.run_records(STEP3B['run'], root=parent_root)
    for name, rec in step3b.items():
        require(rec['content_sha256'] == STEP3B[name], 'Step 3B record ' + name)
    return step2a, step2b, pr45, step3a, step3b


def handoff(p, step3b):
    """The registered Commit 3 handoff equals the accepted one, and the cuts equal the sealed fit record's choices."""
    reg, rec = p['commit3']['handoff'], step3b['arbitration_handoff']['arms']
    g = rec['glass']
    for key in ('carried', 'members', 'cuts', 'decision', 'operating_point', 'probability_claim', 'streams',
                'raw_stage3_contract'):
        require(g[key] == reg['glass'][key], 'Commit 3 GLASS handoff field ' + key)
    require(rec['blackbox'] == reg['blackbox'] and rec['blackbox']['carried'] is None, 'Commit 3 OPAQUE handoff')
    choices = step3b['arbitration_fits']['arms']['glass']['references']['simple_reference']['choices']
    require([c['cut'] for c in choices] == g['cuts'] and [c['s_ap'] for c in choices] == g['members'] and
            all(c['matched'] == 'attained' for c in choices), 'Handoff cuts differ from the sealed fit record')
    require(any('raw_stage3_contract' in item for item in step3b['arbitration_handoff']['commit4']),
            'Commit 4 obligations of the handoff')
    return dict(glass=dict(carried=g['carried'], members=g['members'], cuts=g['cuts']),
                blackbox=dict(carried=None))


def targets(p, step2b):
    """T_k and R_ref per arm from the accepted Step 2B stage_value record (bound by reference)."""
    out = {}
    for arm in ARMS:
        a = step2b['stage_value']['arms'][arm]
        require(a['R_ref'] == p['arms'][arm]['R_ref'], f'{arm}: R_ref')
        require(len(a['targets']) == 5 and all(t is not None and 0 < t <= 1 for t in a['targets']), f'{arm}: T_k')
        out[arm] = dict(reference=a['reference'], R_ref=a['R_ref'], T_k=a['targets'])
    return out


# --------------------------------------------------------------------------- eligibility
def _components(p, arm):
    return {k: c for k, c in p['components'][arm].items() if isinstance(c, dict)}


def _inventory(step2a, arm):
    return {item['id']: item for item in step2a[V.INVENTORY]['arms'][arm]['items']}


def eligibility(p, summary, step2a):
    """Dispositions, gaps, screens and stops equal the decision table; components use only what their arm allows."""
    out = {}
    for arm in ARMS:
        table = summary['arms'][arm]
        directions = table['directions']
        require(p['dispositions'][arm] == directions, f'{arm}: registered dispositions differ from the decision table')
        gaps = dict({g: table[g] for g in P.GAPS}, **table['hypotheses'])
        require(p['dispositions']['gaps'][arm] == gaps, f'{arm}: registered gaps differ from the decision table')
        ev = table['evidence']
        screens = dict(ev['registered_items'], C_y=ev['concordance']['C_y'], C_e=ev['concordance']['C_e'])
        require(p['dispositions']['screens'][arm] == screens, f'{arm}: registered screens differ')
        require(p['dispositions']['stops'][arm] == table['stops'], f'{arm}: registered stops differ')
        require(set(p['directions'][arm]) == set(directions), f'{arm}: every direction needs a registered use')
        stopped = sorted(d for d, v in directions.items() if v == 'stop')
        for d in stopped:
            require(p['directions'][arm][d].startswith('stopped'), f'{arm}: {d} must be registered as stopped')
        inventory, inputs, used, named = _inventory(step2a, arm), p['evidence']['inputs'], set(), {}
        allowed = {'issued_class', OWN_SCORE[arm]} | ({'stage3_proba'} if arm == 'glass' else set())
        for name, c in _components(p, arm).items():
            for d in c['directions']:
                v = directions[d]
                require(v == 'advance' or v.startswith('not stopped'), f'{arm}.{name}: {d} is {v}')
                used.add(d)
            for g in c['gaps']:
                require(table[g] == 'supported', f'{arm}.{name}: gap {g} is {table[g]}')
            if 'hypothesis' in c:
                require(table['hypotheses'][c['hypothesis']] == 'supported', f'{arm}.{name}: {c["hypothesis"]}')
            if c['kind'] == 'regions':
                require(directions['R6_independent_reliability'] == 'advance', f'{arm}.{name}: R6 must advance')
            for i in c['inputs']:
                spec = inputs[i]
                require(arm in spec['arms'], f'{arm}.{name}: input {i} is not registered for the arm')
                if 'inventory' in spec:
                    rel = inventory[spec['inventory']]['eligibility']['reliability']
                    ok = rel == 'eligible' or (spec['inventory'] == 'stage3_raw' and rel.startswith('conditional')
                                               and directions['R4_raw_stage3_evidence'] == 'advance'
                                               and arm in p['raw_stage3_contract']['arms'])
                    require(ok, f'{arm}.{name}: {i} is not reliability-eligible ({rel})')
                if table['stops']['added_evidence_blocks']:
                    require(i in allowed, f'{arm}.{name}: {i} is an added evidence block, which Step 2B stopped')
            named[name] = dict(kind=c['kind'], directions=c['directions'], gaps=c['gaps'], inputs=c['inputs'])
        require(not used & set(stopped), f'{arm}: a stopped direction is used')
        rich = sorted(n for n, c in _components(p, arm).items() if c['kind'] == 'regions')
        out[arm] = dict(components=named, used=sorted(used), stopped=stopped, rich=rich,
                        inputs=sorted({i for c in named.values() for i in c['inputs']}), stops=table['stops'])
    return out


# --------------------------------------------------------------------------- fit tree, constants, family
def fit_tree(p):
    """The exact per-arm tree recomputed from the components, against the registered tree, caps and time caps."""
    b = p['budget']
    parts, folds = b['partitions'], b['inner_folds']
    require((parts, folds) == (5, nested.INNER_FOLDS), 'Budget primitives')
    tree = {}
    for arm in ARMS:
        out, total = {}, 0
        for name, c in _components(p, arm).items():
            if c['kind'] == 'control':
                e = dict(inner=parts * c['inner'], outer=parts * c['outer'])
            elif c['kind'] == 'regions':
                finite = [k for k in c['kappas'] if k != 'inf']
                require(c['kappas'][0] == 'inf' and len(finite) == len(c['kappas']) - 1, f'{arm}.{name}: kappas')
                e = dict(inner=parts * c['inner'] * len(finite), outer=parts * c['outer'])
                e['cache_hits'] = dict(inner=parts * c['inner'], outer=parts * c['outer'])
            elif c['kind'] == 'reused':
                out[name] = dict(total=0, reused=parts * (c['reused']['inner'] + c['reused']['outer']))
                continue
            else:
                require(c['kind'] == 'fit-free', f'{arm}.{name}: unknown kind')
                continue
            e['total'] = e['inner'] + e['outer']
            out[name] = {k: e[k] for k in ('inner', 'outer', 'total', 'cache_hits') if k in e}
            total += e['total']
        for name, c in b['subfits'][arm].items():
            per = sum(RR.SUBFITS[arm][role] for role in c['roles'])
            out[name] = dict(inner=parts * per, outer=0, total=parts * per)
            total += parts * per
        require(sorted(r for c in b['subfits'][arm].values() for r in c['roles']) == sorted(RR.SUBFITS[arm]),
                f'{arm}: every registered subfit role is charged once')
        out['total'] = total
        require(total <= b['caps'][arm] <= 300, f'{arm}: {total} fits exceed the cap {b["caps"][arm]}')
        require(b['unused'][arm] == b['caps'][arm] - total, f'{arm}: unused budget')
        tree[arm] = out
    require(tree == b['tree'], 'Registered fit tree differs from its components')
    sec = b['seconds']
    require(sec['fits_per_arm'] * len(ARMS) + sec['evaluation'] <= sec['total'] <= 7200 and
            sec['roadmap_ceiling_per_arm'] == 10800, 'Time caps')
    return tree


def accounting(p, tree=None):
    """Rows of the fit accounting table: arm, component, inner, outer, cache hits, reused, total and cap."""
    tree = tree or fit_tree(p)
    rows = []
    for arm in ARMS:
        for name, e in tree[arm].items():
            if name == 'total':
                continue
            hits = e.get('cache_hits', {})
            role = (p['components'][arm].get(name) or p['budget']['subfits'][arm][name])['role']
            rows.append(dict(arm=arm, component=name, role=role,
                             inner=e.get('inner', 0), outer=e.get('outer', 0),
                             cache_hits=sum(hits.values()) if hits else 0, reused=e.get('reused', 0),
                             total=e['total']))
        rows.append(dict(arm=arm, component='total', role='', inner=sum(r['inner'] for r in rows if r['arm'] == arm),
                         outer=sum(r['outer'] for r in rows if r['arm'] == arm),
                         cache_hits=sum(r['cache_hits'] for r in rows if r['arm'] == arm),
                         reused=sum(r['reused'] for r in rows if r['arm'] == arm), total=tree[arm]['total'],
                         cap=p['budget']['caps'][arm]))
    return rows


def _kappa(v):
    return inf if v == 'inf' else v


def constants(p):
    """The registered procedure equals the review_reliability code that Step 4B will execute."""
    est, rv = p['reliability']['estimators'], p['review']
    require(est['EPS'] == RR.EPS == A.EPS, 'EPS (the Step 3A raw-contract clip)')
    require(est['control']['signs'] == {str(k): int(v) for k, v in RR.SIGNS.items()}, 'Slope signs')
    require({k: est['solver'][k] for k in RR.SOLVER} == RR.SOLVER, 'Solver')
    require(tuple(_kappa(k) for k in est['regions']['kappa']) == RR.KAPPAS, 'Kappa grid')
    for arm in ARMS:
        for name, c in _components(p, arm).items():
            if c['kind'] == 'regions':
                require(tuple(_kappa(k) for k in c['kappas']) == RR.KAPPAS, f'{arm}.{name}: kappas')
    costs = rv['costs']
    require(dict(fp=float(costs['fp']), fn=float(costs['fn'])) == RR.COST and tuple(costs['review']) ==
            RR.REVIEW_COSTS and costs['primary'] == RR.PRIMARY_COST, 'Costs')
    require({k: tuple(rv['reviewers'][k]) for k in RR.REVIEWERS} == RR.REVIEWERS and
            rv['reviewers']['primary'] == RR.PRIMARY_REVIEWER, 'Reviewer scenarios')
    cap = rv['capacity']
    require(Fraction(cap['primary']) == RR.CAPS['primary'] and Fraction(cap['sensitivity']) == RR.CAPS['sensitivity']
            and RR.CAPS['primary'] == S.BUDGETS['primary'] and RR.CAPS['sensitivity'] == S.BUDGETS['scenario'],
            'Review capacity')
    require(rv['recall']['tolerance'] == RR.RECALL_TOLERANCE and
            rv['selection']['fallback_gain'] == RR.FALLBACK_GAIN == S.MARGIN, 'Recall tolerance and fallback gain')
    grid = rv['family']['grid']
    for side in ('positive', 'negative'):
        require([Fraction(v) for v in grid['values'][side]] == list(RR.GRID[side]), f'Review grid ({side})')
    require(grid['pairs'] == len(RR.GRID['positive']) * len(RR.GRID['negative']), 'Review grid size')
    require(len(S.GRID) == 91 and rv['grids']['supplementary']['points'] == len(RR.FINE_GRID) == 31,
            'Coverage grids')
    trace = p['traceability']['glass']['row_trace']
    require((trace['numeric'], trace['text'], trace['flags']) == (len(RR.TRACE), len(RR.TEXT), len(RR.FLAGS)) and
            tuple(trace['fields']) == RR.TRACE and tuple(trace['text_fields']) == RR.TEXT and
            tuple(trace['flag_fields']) == RR.FLAGS, 'Row trace')
    seeds = p['lineage']['seeds']
    require(seeds['inner_folds'] == nested.INNER_SEED and seeds['bootstrap'] == S.SEED, 'Seeds')
    require(f'{S.REPLICATES:,} replicates, seed {S.SEED}' in p['family']['draws'], 'Bootstrap draws')
    return dict(EPS=RR.EPS, kappas=['inf' if k == inf else k for k in RR.KAPPAS], solver=dict(RR.SOLVER),
                signs={str(k): int(v) for k, v in RR.SIGNS.items()}, costs=dict(RR.COST),
                review_costs=list(RR.REVIEW_COSTS), primary_cost=RR.PRIMARY_COST,
                reviewers={k: list(v) for k, v in RR.REVIEWERS.items()}, primary_reviewer=RR.PRIMARY_REVIEWER,
                caps={k: str(v) for k, v in RR.CAPS.items()}, recall_tolerance=RR.RECALL_TOLERANCE,
                fallback_gain=RR.FALLBACK_GAIN, grid={k: [str(f) for f in v] for k, v in RR.GRID.items()},
                fine_grid=[str(RR.FINE_GRID[0]), str(RR.FINE_GRID[-1]), len(RR.FINE_GRID)],
                historical_grid=len(S.GRID), row_trace=dict(numeric=len(RR.TRACE), text=len(RR.TEXT),
                                                            flags=len(RR.FLAGS)),
                inner_seed=nested.INNER_SEED, bootstrap=dict(seed=S.SEED, replicates=S.REPLICATES, chunk=S.CHUNK))


def lock_configurations(seal):
    """OPAQUE's sealed lock per partition (candidate, cut, inner key, parameters) and their digests."""
    out = {}
    for k in range(5):
        lock = seal['folds'][f'blackbox.{k}']['locks']['meta']
        cfg = dict(candidate=lock['candidate'], cut=lock['cut'], inner_key=lock['inner_key'], params=lock['params'])
        out[str(k)] = dict(cfg, sha256=RR.configuration_digest(cfg))
    return out


def subfits(p, boundary, pr45_root=PR45):
    """The registered classifier subfits against the code, OPAQUE's fixed configurations against the bound seal, and a
    registered score source, paired with its calls, at every reliability level of both arms."""
    reg, scores = p['lineage']['subfits'], p['lineage']['scores']
    require(scores['checks'] == list(RR.SCORE_CHECKS), 'Score checks differ from the code')
    for arm in ARMS:
        require(all(isinstance(scores[arm].get(level), dict) and scores[arm][level].get('score') and
                    scores[arm][level].get('call') for level in RR.LEVELS),
                f'{arm}: a score source and its call are required at every level')
    bound = boundary['bound']['seal']
    seal = records.read_run_record(bound['record'].split('/')[0], 'predictive_seal', root=pr45_root)
    require(seal['content_sha256'] == bound['content_sha256'], 'PR 45 seal record differs from the bound seal')
    require(reg['half_folds']['seed'] == RR.HALF_SEED, 'Half-fold seed')
    require(reg['glass']['configuration'] == dict(nested.FORMULA), 'Formula configuration')
    for arm in ARMS:
        require(reg[arm]['per_partition'] == RR.SUBFITS[arm], f'{arm}: subfit plan')
        spec = reg['reproduction'][arm]
        require(spec['exact'] == list(RR.REPRODUCTION[arm]['exact']) and
                spec['tolerance'] == RR.REPRODUCTION[arm]['tolerance'], f'{arm}: reproduction rule')
    locks = lock_configurations(seal)
    require(all(c['cut'] == .5 and c['inner_key'] == 'meta.inner' for c in locks.values()), 'Sealed Meta locks')
    require(reg['blackbox']['configurations'] == {k: c['sha256'] for k, c in locks.items()} and
            reg['blackbox']['candidates'] == [locks[str(k)]['candidate'] for k in range(5)],
            'OPAQUE fixed configurations differ from the sealed locks')
    for k in range(5):
        formula = seal['folds'][f'glass.{k}']['locks']['formula']
        require(formula['inner_key'] == 'formula.inner' and len(formula['configurations']) == 4,
                f'glass.{k}: sealed formula configurations')
    return dict(per_partition={a: dict(RR.SUBFITS[a]) for a in ARMS}, half_seed=RR.HALF_SEED,
                formula=dict(nested.FORMULA), meta={k: c['sha256'] for k, c in locks.items()},
                reproduction={a: dict(exact=list(v['exact']), tolerance=v['tolerance'])
                              for a, v in RR.REPRODUCTION.items()},
                scores=dict(levels=list(RR.LEVELS), checks=list(RR.SCORE_CHECKS)))


def chains(p):
    """Three slots, one chain each; companions follow their slot and add no promotion opportunity."""
    family = p['family']
    require(family['m'] == len(family['slots']) == len(SLOTS) and tuple(family['slots']) == SLOTS, 'Primary family')
    require(family['chains'] == CHAINS, 'Registered chains')
    labels = family['labels']
    require(labels['review_value']['requires'] == ['<arm>.review'] and
            labels['promotion']['glass'] == ['glass.review', 'glass.joint', 'safeguards'] and
            labels['promotion']['blackbox'] == ['blackbox.review', 'safeguards'] and
            labels['reliability_incremental_value']['requires'] == ['glass.reliability'] and
            labels['operational_reliability_value']['requires'] == ['glass.reliability',
                                                                    'glass.reliability_operational'],
            'Registered labels')
    level = .05 / family['m'] / 2
    require(f'{level:.6f}' in family['level'] and f'{1 - level:.6f}' in family['level'], 'Bonferroni level')
    endpoints = p['endpoints']
    require(endpoints['reliability']['primary']['name'] == 'glass.reliability' and
            endpoints['operational']['joint']['name'] == 'glass.joint' and
            endpoints['operational']['reliability_operational']['name'] == 'glass.reliability_operational',
            'Endpoint names')
    for e in (endpoints['reliability']['primary'], endpoints['operational']['review'],
              endpoints['operational']['joint'], endpoints['operational']['reliability_operational']):
        require(e['margin'] == S.MARGIN, 'Endpoint margin')
    return dict(slots=list(family['slots']), chains=family['chains'], labels=sorted(labels), level=level)


def raw_contract_records(p, boundary, step3a_registration):
    """Records-level evidence for the raw Stage 3 contract (no artifact is opened)."""
    c = p['raw_stage3_contract']
    require(set(c['checks']) == set(CONTRACT_CHECKS), 'Raw contract checks')
    require(tuple(c['observations']) == CONTRACT_OBSERVATIONS and tuple(c['claims']) == CONTRACT_CLAIMS and
            p['deferred']['numerical_stability']['scope'], 'Raw contract observations, claims and the deferred task')
    require(c['arms'] == ['glass'] and set(c['arms']) == set(step3a_registration['raw_stage3_contract']['arms']),
            'Raw contract arms')
    pin, got = c['producer'], boundary['producers']['roles']['stage3.ebm']
    require(pin['role'] == 'stage3.ebm' and (pin['path'], pin['sha256'], pin['bytes']) ==
            (got['path'], got['sha256'], got['bytes']), 'Stage 3 producer pin')
    a = boundary['bound']['seal']['arrays'][c['bound']['array']]
    require(a['sha256'] == c['bound']['sha256'] and a['shape'] == [c['bound']['rows']] and
            a['dtype'] == c['bound']['dtype'], 'Bound raw array')
    require(step3a_registration['raw_stage3_contract']['validation'].get('commit4'), 'Step 3A Commit 4 obligation')
    for method in ('engineer', 'predict_proba_raw', 'predict_proba_calibrated'):
        require(callable(getattr(Stage3ServingModel, method, None)), 'Stage3ServingModel lacks ' + method)
    require(tuple(arbiter_refinement.INPUTS) == ('stage1_proba', 'stage3_proba', 'route', 'router_score',
                                                 'router_base_rate') and
            'router_base_rate is the full-population rate' in arbiter_freeze.CONTRACT, 'Stage 4 input contract')
    return dict(arms=list(c['arms']), producer=dict(role=pin['role'], sha256=pin['sha256'], bytes=pin['bytes']),
                bound={c['bound']['array']: a['sha256']}, checks=list(CONTRACT_CHECKS),
                observations=list(CONTRACT_OBSERVATIONS), claims=list(CONTRACT_CLAIMS),
                extension=[*arbiter_refinement.INPUTS, 'stage3_raw'], level='records; no artifact or archive opened')


# --------------------------------------------------------------------------- the records-level body
def check(parent_root=ROOT, pr45_root=PR45, path=REGISTRATION):
    """The fit-free Step 4A registration record body. Deterministic: the same files give the same digest."""
    p = registration(path)
    gov = governing(p)
    step2a, step2b, pr45, step3a, step3b = parents(p, parent_root, pr45_root)
    boundary = step2a[V.BOUNDARY]
    summary = S.summary(P.STEP2B['run'], root=parent_root)
    tree = fit_tree(p)
    return dict(
        registration=dict(id=ID, version=VERSION, file='research_logs/pr46/reliability_policy_v1_1.json',
                          canonical_sha256=REGISTRATION_SHA256),
        governing=gov,
        parents=dict(step2a=dict(S.STEP2A), step2b=dict(P.STEP2B), step3a=dict(PA.STEP3A), step3b=dict(STEP3B),
                     pr45={k: dict(run=v['run'], content_sha256=v['content_sha256'])
                           for k, v in p['parents']['pr45'].items()}),
        population=P.population(p, boundary, pr45['final_upstream_inputs']),
        eligibility=eligibility(p, summary, step2a),
        handoff=handoff(p, step3b),
        targets=targets(p, step2b),
        tree=tree,
        subfits=subfits(p, boundary, pr45_root),
        caps=dict(p['budget']['caps']),
        family=chains(p),
        constants=constants(p),
        raw_contract=raw_contract_records(p, boundary, P.registration()),
        fits=FITS,
        claim=CLAIM)


# --------------------------------------------------------------------------- Windows level: the sealed evidence
def sealed_meta(view, logs=PR45):
    """The PR 45 Meta reference's sealed inner OOF rankings and class cuts, each array checked against the seal."""
    bound = view.boundary['bound']['seal']
    run = bound['record'].split('/')[0]
    seal = records.read_run_record(run, 'predictive_seal', root=logs)
    require(seal['content_sha256'] == bound['content_sha256'], 'PR 45 seal record differs from the bound seal')
    path = Path(logs) / run / seal['predictions']['file']
    require(path.is_file(), 'PR 45 seal archive unavailable: ' + path.name)
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in range(5):
            lock = seal['folds'][f'blackbox.{k}']['locks']['meta']
            name = f"blackbox.{k}.{lock['inner_key']}.ranking"
            source = seal['aliases'].get(name, name)
            spec = seal['predictions']['arrays'].get(source)
            require(spec is not None and source in z.files, 'Sealed Meta inner ranking missing: ' + name)
            value = z[source]
            require(nested._array_digest(value) == spec['sha256'], 'Sealed array changed: ' + source)
            out[k] = dict(ranking=value, cut=lock['cut'], name=name, source=source, sha256=spec['sha256'])
    return out


def sealed_formula(view, logs=PR45):
    """The PR 45 formula's sealed inner predictions and fitted configurations (the GLASS reproduction references),
    each array checked against the seal."""
    bound = view.boundary['bound']['seal']
    run = bound['record'].split('/')[0]
    seal = records.read_run_record(run, 'predictive_seal', root=logs)
    require(seal['content_sha256'] == bound['content_sha256'], 'PR 45 seal record differs from the bound seal')
    path = Path(logs) / run / seal['predictions']['file']
    require(path.is_file(), 'PR 45 seal archive unavailable: ' + path.name)
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in range(5):
            lock = seal['folds'][f'glass.{k}']['locks']['formula']
            columns, digests = {}, {}
            for c in ('decision', 'ranking', 'confidence', 'terms'):
                name = f"glass.{k}.{lock['inner_key']}.{c}"
                source = seal['aliases'].get(name, name)
                spec = seal['predictions']['arrays'].get(source)
                require(spec is not None and source in z.files, 'Sealed formula inner array missing: ' + name)
                columns[c] = z[source]
                require(nested._array_digest(columns[c]) == spec['sha256'], 'Sealed array changed: ' + source)
                digests[c] = spec['sha256']
            out[k] = dict(columns=columns, sha256=digests, configurations=lock['configurations'][:3])
    return out


def subfit_inputs(p, view, logs=PR45):
    """Fit-free: the reproduction references and inputs Step 4B's classifier subfits read, and the half-folds."""
    formula, meta, rows = sealed_formula(view, logs), sealed_meta(view, logs), {}
    for arm, cols in (('glass', FORMULA_INPUTS), ('blackbox', META_INPUTS)):
        missing = [c for c in cols if c not in view.tables[arm].columns]
        require(not missing, f'{arm}: subfit inputs missing {missing}')
        rows[arm] = list(cols)
        require(view.tables[arm].index.is_unique, f'{arm}: one unique row identifier per row (row identity)')
    partitions = []
    for k in range(5):
        fold, label = np.asarray(view.inner[k]['fold']), np.asarray(view.inner[k]['label']).astype(int)
        f = formula[k]['columns']
        require(np.array_equal(np.asarray(f['decision']).astype('i1'), np.asarray(view.inner[k]['glass']).astype('i1'))
                and all(len(v) == len(fold) for v in f.values()), f'glass.{k}: sealed formula inner predictions')
        require(len(meta[k]['ranking']) == len(fold), f'blackbox.{k}: sealed Meta inner rankings')
        halves = RR.half_folds(label, fold)
        cells = [dict(fold=b, half=h, rows=int(np.sum((fold == b) & (halves == h))),
                      positives=int(np.sum((fold == b) & (halves == h) & (label == 1))))
                 for b in RR.FOLDS for h in (0, 1)]
        partitions.append(dict(partition=k, formula=formula[k]['sha256'], meta=meta[k]['sha256'],
                               half_folds=dict(sha256=nested._array_digest(halves), cells=cells)))
    return dict(inputs=rows, partitions=partitions, fits=0)


def _er(y, d):
    return float(np.sum((d == 1) & (y == 1)) / np.sum(y == 1))


def boundary_evidence(p, root=ROOT, logs=PR45):
    """Authenticate every array Step 4B reads through the accepted readers; reconstruct B; check Meta's calls.
    Returns the receipt and the authenticated Step 2A view (for the raw contract)."""
    view = S.boundary(S.STEP2A, root=root)
    step2b = S.run_records(P.STEP2B['run'], root=root)
    data = PA.arm_inputs(view, step2b)
    auth = PA.authenticate(STEP3B['run'], root=root)
    fits = PA.run_records(STEP3B['run'], root=root)['arbitration_fits']
    manifest = fits['archive']['arrays']
    with np.load(Path(root) / STEP3B['run'] / PA.PREDICTIONS, allow_pickle=False) as z:
        keys = ['glass.B.score', 'glass.B.decision', 'glass.B.confidence', 'glass.F.outer.eta',
                *[f'glass.{k}.C.inner.inf.eta' for k in range(5)]]
        arrays = {k: z[k] for k in keys}
    g, b = data['glass'], data['blackbox']
    cuts = np.asarray(p['commit3']['handoff']['glass']['cuts'], float)
    cut = cuts[g['fold']]
    glass = dict(
        score_is_stage3_raw=bool(np.array_equal(arrays['glass.B.score'], g['r3'])),
        decision_is_locked_cut=bool(np.array_equal(arrays['glass.B.decision'], (g['r3'] >= cut).astype('i1'))),
        confidence_is_distance=bool(np.array_equal(arrays['glass.B.confidence'], np.abs(g['r3'] - cut))),
        F_outer_finite=bool(np.isfinite(arrays['glass.F.outer.eta']).all()),
        F_inner=[dict(rows=int(len(arrays[f'glass.{k}.C.inner.inf.eta'])),
                      aligned=bool(len(arrays[f'glass.{k}.C.inner.inf.eta']) == int(np.sum(g['fold'] != k))),
                      finite=bool(np.isfinite(arrays[f'glass.{k}.C.inner.inf.eta']).all())) for k in range(5)],
        routes=bool(np.isin(g['route'], RR.STATES).all()),
        effective_recall=_er(g['y'], arrays['glass.B.decision'].astype(int)))
    formula = view.streams['glass.formula']['decision'].astype(int)
    glass['formula_effective_recall'] = _er(g['y'], formula)
    require(abs(glass['formula_effective_recall'] - p['arms']['glass']['R_ref']) <= 1e-12, 'Formula R_ref')
    for key, ok in glass.items():
        if isinstance(ok, bool):
            require(ok, 'GLASS boundary check failed: ' + key)
    require(all(f['aligned'] and f['finite'] for f in glass['F_inner']), 'Sealed F inner OOF')
    meta = sealed_meta(view, logs)
    inner = []
    for k in range(5):
        decisions = np.asarray(view.inner[k]['blackbox']).astype('i1')
        RR.meta_calls(meta[k]['ranking'], decisions, meta[k]['cut'])          # paired scores and calls, refused if not
        require(len(decisions) == int(np.sum(b['fold'] != k)), f'blackbox.{k}: inner rows')
        inner.append(dict(partition=k, rows=int(len(decisions)), cut=meta[k]['cut'], source=meta[k]['source'],
                          sha256=meta[k]['sha256'], decisions_match=True, scores_paired=True))
    outer = view.streams['blackbox.meta']
    RR.meta_calls(outer['ranking'], np.asarray(outer['decision']).astype('i1'), .5)
    meta_er = _er(b['y'], outer['decision'].astype(int))
    require(abs(meta_er - p['arms']['blackbox']['R_ref']) <= 1e-12, 'Meta R_ref')
    receipt = dict(
        step2a=dict(run=S.STEP2A['run'], restrictions=view.restrictions),
        step3b=dict(auth, arrays={k: manifest[k]['sha256'] for k in keys}),
        glass=dict(glass, cuts=list(map(float, cuts)), T_k=g['targets']),
        blackbox=dict(inner=inner, outer_decisions_match=True, effective_recall=meta_er, T_k=b['targets']),
        subfits=subfit_inputs(p, view, logs),
        status='authenticated', fits=FITS)
    return receipt, view


# --------------------------------------------------------------------------- Windows level: the raw Stage 3 contract
def _check(passed, **evidence):
    return dict(passed=bool(passed), **evidence)


def _attempt(fn):
    try:
        fn()
    except RR.InvalidInput as exc:
        return 'refused: ' + str(exc)
    except Exception as exc:                                   # recorded, not hidden
        return f'error: {type(exc).__name__}'
    return 'accepted'


def _additive(model, engineered, as_array):
    """The EBM's additive reconstruction of engineered rows: intercept plus the sum of its term contributions."""
    data = np.asarray(engineered, dtype=float) if as_array else engineered
    terms = np.asarray(model.eval_terms(data), dtype=float)
    return float(np.asarray(model.intercept_, float).ravel()[0]) + terms.sum(axis=1), terms


def _logit(p):
    return logit(np.clip(p, 1e-15, 1 - 1e-15))


def _positions(flags):
    return [int(i) for i in np.flatnonzero(flags)[:POSITIONS]]


def batch_sensitivity(full, sample, terms_full, terms_sample, p_full, p_sample, additive_sample, names=None):
    """The same raw rows engineered in the full training batch and as their own sample batch, compared value by value:
    engineered features (with ULP distances), EBM term contributions, probabilities, and the cross-batch gap
    |logit(p_full) - additive(sample)| that a cross-batch trace would test. Recorded evidence, not a contract check."""
    a = (full if isinstance(full, pd.DataFrame) else pd.DataFrame(np.asarray(full))).reset_index(drop=True)
    b = (sample if isinstance(sample, pd.DataFrame) else pd.DataFrame(np.asarray(sample))).reset_index(drop=True)
    require(a.shape == b.shape and list(a.columns) == list(b.columns), 'Engineered batches differ in shape')
    features, rows = {}, np.zeros(len(a), bool)
    for col in a.columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        if np.issubdtype(x.dtype, np.number) and np.issubdtype(y.dtype, np.number):
            x, y = x.astype(float), y.astype(float)
            differ = ~((x == y) | (np.isnan(x) & np.isnan(y)))
            if differ.any():
                u, w = x[differ], y[differ]
                comparable = np.isfinite(u) & np.isfinite(w) & (np.signbit(u) == np.signbit(w))
                ulps = np.abs(u[comparable].view(np.int64) - w[comparable].view(np.int64))
                features[str(col)] = dict(rows=int(differ.sum()), positions=_positions(differ),
                                          max_abs_difference=float(np.max(np.abs(u - w))),
                                          max_ulps=int(ulps.max()) if len(ulps) else None)
        else:
            differ = ~(pd.Series(x, dtype=object).eq(pd.Series(y, dtype=object)).to_numpy() |
                       (pd.isna(x) & pd.isna(y)))
            if differ.any():
                features[str(col)] = dict(rows=int(differ.sum()), positions=_positions(differ))
        rows |= differ
    changed = terms_full != terms_sample
    term_rows, p_rows = changed.any(axis=1), p_full != p_sample
    names = list(names) if names is not None else [str(i) for i in range(changed.shape[1])]
    return dict(rows=len(a), invariant=not (rows.any() or term_rows.any() or p_rows.any()),
                engineered=dict(rows_differing=int(rows.sum()), positions=_positions(rows), features=features),
                terms=dict(rows_differing=int(term_rows.sum()), positions=_positions(term_rows),
                           names=[str(names[j]) for j in np.flatnonzero(changed.any(axis=0))],
                           max_abs_difference=float(np.max(np.abs(terms_full - terms_sample)))),
                probability=dict(rows_differing=int(p_rows.sum()),
                                 max_abs_difference=float(np.max(np.abs(p_full - p_sample)))),
                cross_batch_max_abs_difference=float(np.max(np.abs(_logit(p_full) - additive_sample))),
                status='recorded, not a contract check: batch invariance is not established by the trace')


def raw_trace(serving, X, raw, n=SAMPLE):
    """The registered additive trace on like-for-like inputs, and the numerical batch sensitivity, recorded apart.

    Full batch: the training rows engineered as one batch, the representation of the full-training reproduction: its
    probabilities must equal the reproduced raw scores exactly, and on its first ``n`` rows logit(raw) must equal the
    intercept plus the term contributions of those same engineered rows within ``TRACE_TOLERANCE``. Sample batch: the
    first ``n`` raw rows engineered as their own batch; the serving path's probabilities must equal the model's on that
    representation exactly, and the same additive identity must hold within ``TRACE_TOLERANCE``. The check passes only
    if both hold. The comparison across the two batches is returned separately (``batch_sensitivity``)."""
    model, as_array = serving.model, serving.as_array
    full = serving.engineer(X)
    full_same = np.array_equal(positive_proba(model, full, as_array), raw)
    head = full.iloc[:n] if isinstance(full, pd.DataFrame) else np.asarray(full)[:n]
    additive_full, terms_full = _additive(model, head, as_array)
    gap_full = float(np.max(np.abs(_logit(raw[:n]) - additive_full)))
    sample = serving.engineer(X.iloc[:n])
    served = np.asarray(serving.predict_proba_raw(X.iloc[:n]), dtype=float)
    sample_same = np.array_equal(positive_proba(model, sample, as_array), served)
    additive_sample, terms_sample = _additive(model, sample, as_array)
    gap_sample = float(np.max(np.abs(_logit(served) - additive_sample)))
    check = _check(full_same and sample_same and gap_full <= TRACE_TOLERANCE and gap_sample <= TRACE_TOLERANCE,
                   rows=n, terms=int(terms_full.shape[1]), tolerance=TRACE_TOLERANCE,
                   max_abs_difference=max(gap_full, gap_sample),
                   full_batch=dict(rows=len(raw), representation=bool(full_same), max_abs_difference=gap_full),
                   sample_batch=dict(rows=n, representation=bool(sample_same), max_abs_difference=gap_sample))
    return check, batch_sensitivity(head, sample, terms_full, terms_sample, raw[:n], served, additive_sample,
                                    getattr(model, 'term_names_', None))


def contract_evidence(p, view):
    """Complete the raw Stage 3 new-row contract on the pinned artifact and the training rows. Fit-free.

    Reads only the artifact fields the contract names (features, index_train, y_train, oof proba and the refit's
    serving model, train_proba and train_proba_calibrated); never a test field."""
    from feature_research.training_side import draw_training_side
    c = p['raw_stage3_contract']
    pin = PinnedFile(c['producer']['role'], c['producer']['path'], c['producer']['sha256'], c['producer']['bytes'])
    blob = read_verified(pin, BANK)
    art = joblib.load(BytesIO(blob))
    checks = {}
    serving = art.refit['serving_model']
    checks['identity'] = _check(isinstance(art, Stage3Artifact) and str(art.model_family).lower() == 'ebm',
                                sha256=pin.sha256, bytes=len(blob), model_family=str(art.model_family))
    checks['inference_path'] = _check(isinstance(serving, Stage3ServingModel),
                                      serving=type(serving).__name__, model=type(serving.model).__name__,
                                      as_array=bool(serving.as_array))
    plan = records.read_run_record(R5_PLAN['run'], 'r5_plan', root=f10.ROOT)
    require(plan['content_sha256'] == R5_PLAN['content_sha256'], 'PR 44 R5 plan record')
    contract_features = plan['binding']['contracts']['baseline']['features']
    checks['features'] = _check(list(serving.features) == list(art.features) == list(contract_features),
                                features=len(contract_features))
    side = draw_training_side(verbose=False, indices_only=True)
    require({k: side.identities[k] for k in V.EXPECTED} == dict(V.EXPECTED), 'Training identities')
    order = list(art.index_train)
    table = view.tables['glass']
    X, y = side.X_train.loc[order], side.y_train.loc[order].astype(int)
    columns = list(side.X_train.columns)
    oof = np.ascontiguousarray(np.asarray(art.oof['proba'], dtype=float))
    checks['oof_alignment'] = _check(
        nested._array_digest(oof) == c['bound']['sha256'] and list(table.index) == order and
        np.array_equal(oof, table['stage3_raw'].to_numpy(float)) and y.tolist() == list(art.y_train) and
        np.array_equal(y.to_numpy(), table['y'].to_numpy().astype(int)), sha256=nested._array_digest(oof),
        rows=len(order))
    raw = RR.raw_scores(serving, X, columns).to_numpy()
    train = np.asarray(art.refit['train_proba'], dtype=float)
    differ = raw != train
    checks['reproduction'] = _check(np.array_equal(raw, train), rows_differing=int(differ.sum()),
                                    max_abs_difference=float(np.max(np.abs(raw - train))) if len(raw) else None,
                                    sha256=nested._array_digest(np.ascontiguousarray(raw)))
    calibrated = np.asarray(serving.predict_proba_calibrated(X), dtype=float)
    checks['raw_vs_calibrated'] = _check(
        np.array_equal(calibrated, np.asarray(art.refit['train_proba_calibrated'], dtype=float)) and
        np.array_equal(calibrated, _apply_calibrator(serving.calibrator, raw)),
        sha256=nested._array_digest(np.ascontiguousarray(calibrated)))
    clipped = int(np.sum((raw < RR.EPS) | (raw > 1 - RR.EPS)))
    checks['typing'] = _check(raw.dtype == np.float64 and raw.shape == (len(order),) and np.isfinite(raw).all() and
                              bool(((raw >= 0) & (raw <= 1)).all()), dtype=str(raw.dtype), clipped=clipped)
    again = joblib.load(BytesIO(blob)).refit['serving_model'].predict_proba_raw(X)
    buffer = BytesIO()
    joblib.dump(serving, buffer)
    buffer.seek(0)
    round_trip = joblib.load(buffer).predict_proba_raw(X)
    checks['reload'] = _check(np.array_equal(again, raw) and np.array_equal(round_trip, raw))
    head = X.iloc[:4]
    numeric = next(col for col in columns if np.issubdtype(X[col].dtype, np.number))
    missing_value = head.copy()
    missing_value[numeric] = missing_value[numeric].astype(float)
    missing_value.loc[missing_value.index[0], numeric] = np.nan
    cases = dict(
        not_a_frame=_attempt(lambda: RR.raw_scores(serving, head.to_numpy(), columns)),
        empty=_attempt(lambda: RR.raw_scores(serving, head.iloc[:0], columns)),
        duplicated_index=_attempt(lambda: RR.raw_scores(serving, head.iloc[[0, 0]], columns)),
        missing_column=_attempt(lambda: RR.raw_scores(serving, head.drop(columns=columns[0]), columns)))
    recorded = _attempt(lambda: RR.raw_scores(serving, missing_value, columns))
    checks['invalid_inputs'] = _check(all(v.startswith('refused') for v in cases.values()), cases=cases,
                                      missing_value=dict(column=numeric, outcome=recorded))
    checks['trace'], batch = raw_trace(serving, X[columns], raw)          # same-input trace; batch effects apart
    checks['stage4_compatibility'] = _check(
        tuple(arbiter_refinement.INPUTS) == ('stage1_proba', 'stage3_proba', 'route', 'router_score',
                                             'router_base_rate') and
        'router_base_rate is the full-population rate' in arbiter_freeze.CONTRACT,
        extension=[*arbiter_refinement.INPUTS, 'stage3_raw'], base_rate_rule='unchanged')
    require(set(checks) == set(CONTRACT_CHECKS), 'Every registered contract check is evaluated')
    checks = {k: checks[k] for k in CONTRACT_CHECKS}
    status = 'passed' if all(v['passed'] for v in checks.values()) else 'failed'
    observations = dict(batch_sensitivity=batch)
    require(tuple(observations) == CONTRACT_OBSERVATIONS, 'Every registered contract observation is recorded')
    return dict(status=status, checks=checks, observations=observations,
                producer=dict(c['producer']), rows=len(order), columns=columns, sample=SAMPLE, fits=FITS,
                test_fields_read=0)


# --------------------------------------------------------------------------- register, verify, authenticate
def bodies(parent_root=ROOT, pr45_root=PR45):
    """All three record bodies; nothing is written. Any authentication failure raises before a record exists."""
    body = check(parent_root, pr45_root)
    p = registration()
    boundary, view = boundary_evidence(p, parent_root, pr45_root)
    contract = contract_evidence(p, view)
    return dict(zip(NAMES, (body, boundary, contract)))


class UnauthorizedFailedContract(ValueError):
    """A failed raw Stage 3 contract reaches a sealed run only with explicit authorization."""


def register(root=ROOT, parent_root=ROOT, pr45_root=PR45, allow_failed_contract=False):
    """One write-once c4_* run holding the three Step 4A records, verified after writing.

    A failed raw Stage 3 contract is sealed only with ``allow_failed_contract=True`` (CLI ``--allow-failed-contract``),
    given after review; otherwise nothing is written. A sealed failure keeps the registered disposition: every GLASS
    fit of Step 4B is blocked, OPAQUE is not (registration ``failures.contract``)."""
    built = bodies(parent_root, pr45_root)
    if built[NAMES[2]]['status'] != 'passed' and not allow_failed_contract:
        raise UnauthorizedFailedContract('The raw Stage 3 contract failed: nothing is registered. A failed receipt is '
                                         'sealed only with explicit authorization (--allow-failed-contract) after '
                                         'review.')
    run = records.start_run(commit=4, seeds=dict(inner_folds=nested.INNER_SEED, bootstrap=S.SEED),
                            notebook=nested.NOTEBOOK, root=root, code_files=CODE)
    for name in NAMES:
        records.write_run_record(run, name, built[name])
    saved = verify(run.run_id, root, parent_root, pr45_root)
    return run.run_id, {n: saved[n]['content_sha256'] for n in NAMES}, built[NAMES[2]]['status']


def authenticate(run_id, root=ROOT):
    """The three records through their sidecars and content digests, bound to this registration; no recomputation."""
    saved = {n: records.read_run_record(run_id, n, root=root) for n in NAMES}
    for rec in saved.values():
        require(rec['run']['run_id'] == run_id and rec['run']['commit'] == 4, 'Not a Step 4A record')
    require(saved[NAMES[0]]['registration']['canonical_sha256'] == REGISTRATION_SHA256, 'Bound to another registration')
    require(saved[NAMES[1]]['status'] == 'authenticated', 'Boundary not authenticated')
    return dict(run=run_id, records={n: saved[n]['content_sha256'] for n in NAMES},
                contract=saved[NAMES[2]]['status'], authenticated=True, recomputed=False)


def verify(run_id, root=ROOT, parent_root=ROOT, pr45_root=PR45):
    """Recompute all three records from the registration, the parents, the archives and the artifact."""
    authenticate(run_id, root)
    saved = {n: records.read_run_record(run_id, n, root=root) for n in NAMES}
    built = bodies(parent_root, pr45_root)
    for name in NAMES:
        require(saved[name]['content_sha256'] == records.content_digest(built[name]),
                f'Step 4A record {name} differs from its recomputation')
    return saved


def summarize(body=None, boundary=None, contract=None):
    """Compact JSON summary for the console and the Windows wrapper."""
    out = {}
    if body is not None:
        out.update(registration=body['registration']['canonical_sha256'],
                   parents={k: v['run'] for k, v in body['parents'].items() if 'run' in v},
                   population={k: body['population'][k] for k in ('train_rows', 'train_positives',
                                                                  'stage_io_split_fingerprint')},
                   eligibility={a: dict(used=e['used'], stopped=e['stopped'], rich=e['rich'], inputs=e['inputs'])
                                for a, e in body['eligibility'].items()},
                   carried=body['handoff']['glass']['carried'], cuts=body['handoff']['glass']['cuts'],
                   fits={a: body['tree'][a]['total'] for a in ARMS}, caps=body['caps'],
                   family=dict(m=len(body['family']['slots']), slots=body['family']['slots']),
                   raw_contract=body['raw_contract']['bound'], test_rows_read=0)
    if boundary is not None:
        out['boundary'] = dict(status=boundary['status'], step3b=boundary['step3b']['authenticated'],
                               glass_effective_recall=boundary['glass']['effective_recall'],
                               meta_inner=[r['rows'] for r in boundary['blackbox']['inner']],
                               subfits=dict(references=len(boundary['subfits']['partitions']),
                                            fits=boundary['subfits']['fits']))
    if contract is not None:
        batch = contract.get('observations', {}).get('batch_sensitivity')
        out['contract'] = dict(status=contract['status'],
                               checks={k: v['passed'] for k, v in contract['checks'].items()},
                               batch_sensitivity=None if batch is None else dict(
                                   invariant=batch['invariant'], rows=batch['rows'],
                                   engineered_rows=batch['engineered']['rows_differing'],
                                   term_rows=batch['terms']['rows_differing'],
                                   cross_batch_max_abs_difference=batch['cross_batch_max_abs_difference']))
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true', help='records-level evidence as JSON; write nothing')
    group.add_argument('--boundary', action='store_true', help='authenticate the sealed evidence; write nothing')
    group.add_argument('--contract', action='store_true', help='the full raw Stage 3 contract receipt; write nothing')
    group.add_argument('--register', action='store_true', help='write one c4_* run with the three Step 4A records')
    group.add_argument('--verify', metavar='RUN_ID', help='recompute the Step 4A records and compare digests')
    group.add_argument('--authenticate', metavar='RUN_ID', help='check the Step 4A records without recomputing')
    group.add_argument('--tree', action='store_true', help='print the exact fit tree and accounting table')
    cli.add_argument('--allow-failed-contract', action='store_true',
                     help='with --register only, after review: seal a failed raw Stage 3 contract')
    args = cli.parse_args(argv)
    if args.allow_failed_contract and not args.register:
        cli.error('--allow-failed-contract applies to --register only')
    status = None
    if args.tree:
        for row in accounting(registration()):
            print(json.dumps(row))
        return 0
    if args.check:
        print(json.dumps(summarize(check()), sort_keys=True))
    elif args.boundary:
        receipt, _ = boundary_evidence(registration())
        print(json.dumps(summarize(boundary=receipt), sort_keys=True))
    elif args.contract:
        _, view = boundary_evidence(registration())
        receipt = contract_evidence(registration(), view)
        status = receipt['status']
        print(json.dumps(records._canonical(dict(contract=receipt)), sort_keys=True))   # exactly what would be sealed
    elif args.register:
        try:
            run_id, digests, status = register(ROOT, allow_failed_contract=args.allow_failed_contract)
        except UnauthorizedFailedContract as refused:
            print(refused, file=sys.stderr)
            return 2
        print(run_id, json.dumps(digests, sort_keys=True))
    elif args.verify:
        saved = verify(args.verify)
        status = saved[NAMES[2]]['status']
        print(args.verify, json.dumps({n: saved[n]['content_sha256'] for n in NAMES}, sort_keys=True))
        print(json.dumps(summarize(*[{k: v for k, v in saved[n].items() if k not in records.VOLATILE_KEYS}
                                     for n in NAMES]), sort_keys=True))
    elif args.authenticate:
        out = authenticate(args.authenticate)
        status = out['contract']
        print(json.dumps(out, sort_keys=True))
    return 2 if status == 'failed' else 0


if __name__ == '__main__':
    sys.exit(main())
