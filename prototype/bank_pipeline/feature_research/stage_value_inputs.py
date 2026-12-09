"""PR 46 Commit 2, Step 2A: authenticate the frozen Stage 4 inputs, inventory the evidence and register Step 2B.

Fit-free and training-side only. One ``c2_*`` run under ``research_logs/pr46`` writes, in order:

- ``input_boundary``: one authenticated replay of every needed archive. The six producers go through
  ``final_upstream_inputs.verified_inputs`` and must reproduce the accepted PR 45 Commit 2 receipt. The Commit 3 seal
  goes through ``arbiter_predictive_report.load`` (predictions, fit journal, PR 43 nested archive), the Step 4B
  landscape through ``arbiter_landscape.read`` and the Commit 6 artifacts through ``arbiter_freeze.load``. It checks
  alignment, folds, base rates and score semantics, reproduces the adopted native decisions, and binds by digest every
  array Step 2B may read. It copies none (protocol 1.0.1 ``reuse.retention``: no duplicate historical arrays).
- ``evidence_inventory``: per arm, every evidence item with its source, semantics, alignment, target exposure,
  availability, new-row behaviour, cost, interpretability and eligibility, with label-free properties only.
- ``diagnostic_registration``: ``stage_value_diagnostics_v1.json`` by canonical SHA-256, bound to both records, the
  comparison specification and the PR 45 baseline. No Step 2B diagnostic is computed.

A fourth record, ``step2a_runtime``, holds wall-clock accounting and is not part of replay.

``input_boundary.dependencies`` is the run's dependency manifest: every record, specification, archive, artifact and
file the boundary rests on, with its source, identity, parents, whether Step 2A required it, its Step 2A status, how
Step 2B uses it and what its absence restricts. ``read_boundary`` re-checks it on every read and keeps the recorded
Step 2A status apart from the current one: a changed dependency or a missing required one fails closed, a missing
optional one becomes a current restriction.

``--check`` lists the local inputs and what each restricts, opening nothing. ``--run`` authenticates and registers.
``--verify RUN_ID`` repeats the authentication and must reproduce the three content digests. ``--read RUN_ID`` exercises
the Step 2B reader and prints a JSON summary of recorded and current status.

``matched_cut`` and ``oracle`` implement registered Step 2B procedures. Step 2A runs neither on training data.
"""
import argparse
import json
from dataclasses import dataclass, field
from math import isclose, isfinite
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from feature_research import arbiter_freeze as F, arbiter_landscape as land, final_upstream_inputs as upstream
from feature_research import frozen_references as refs
from glass_pipeline.glass_arbiter.router_evidence import fold_base_rates
from glass_pipeline.glass_router.pipeline import fold_fingerprint
from shared.pinned_artifacts import sha256_file
from shared.stage2.diagnostics.boundary import TRANSFORM_ATOL

B, n, reg, records, require, op, R, S, predictive = F.B, F.n, F.reg, F.records, F.require, F.op, F.R, F.S, F.predictive
BANK = F.BANK
ROOT = reg.ROOT.parent / 'pr46'
REGISTRATION = ROOT / 'stage_value_diagnostics_v1.json'
REGISTRATION_SHA256 = 'c7c94156866d0f27c643b4a1220b4dc05b859fa8be820c8b1f47ffbaf0c9787a'
BOUNDARY, INVENTORY, REGISTERED, RUNTIME = ('input_boundary', 'evidence_inventory', 'diagnostic_registration',
                                            'step2a_runtime')
CONTENT = (BOUNDARY, INVENTORY, REGISTERED)
ARMS = dict(glass='GLASS', blackbox='OPAQUE')
ROLES = dict(glass=dict(stage1='stage1.lr', stage2='stage2.glass_router', stage3='stage3.ebm'),
             blackbox=dict(stage1='stage1.mlp', stage2='stage2.rf_router', stage3='stage3.xgb'))
STREAMS = land.CANDIDATES
COLUMNS = ('decision', 'ranking', 'confidence', 'terms', 'logit')
TABLE = tuple(F.upstream_baselines.COLUMNS)
EXPECTED = dict(train_rows=32950, train_positives=3712, train_label_fingerprint='b984d2a50527',
                stage1_fold_fingerprint='e4da0b4442f71ecf', shared_fold_fingerprint='8aea082fcaf371b7',
                router_split_fingerprint='fc3e73a5ef91aea4')
LANDSCAPE = dict(run=R.STEP4B, record=land.NAME,
                 content_sha256='c67d0495806c382fd48d84127cde6fa0f16533f7a5d1eceac8b09b8603ddee3d')
COMMIT6 = dict(run='c6_20261202_230202',
               full_population_fit='060cfc07124ad78c29debac32d1afee7d85b67760c275eb44581f729cd5f7b13',
               artifact_freeze='c7c45d21d041360b599a9875f7d8c826e1c96de6cc9bd998bf8576162a795666')
CODE = tuple(dict.fromkeys((*F.CODE, *n.PRODUCER_CODE, 'feature_research/final_upstream_inputs.py',
                             'feature_research/stage_value_inputs.py',
                             'research_logs/pr46/stage_value_diagnostics_v1.json')))
FITS = dict(estimator_fits=0, upstream_fits=0, calibration_fits=0, test_rows_read=0)
CLAIM = ('Random-split, training-side OOF evidence conditional on the frozen upstream producers; examined during '
         'development; not independent generalization.')

STEP2B = ('D1_stagewise', 'D2_error_tables', 'D3_voter_recovery', 'D4_hard_selector', 'D5_deferral_references',
          'D6_band_screen', 'D7_decision_table')
# Which registered Step 2B diagnostics (and later commits) each optional local input restricts when absent.
RESTRICTS = dict(
    landscape=dict(step2b=['D5_deferral_references: reused locked curves, exploratory curves and exact frontiers',
                           'D5 ordering_capture and cost_recall_conflict', 'D6 score-only frontier context',
                           'D7 G3_error_ordering and G4_cost_recall_conflict (insufficient evidence)'],
                   later=['Commit 4 Step 4B: PR 45 historical landscape comparators']),
    artifacts=dict(step2b=[], later=['Commit 5 Step 5B: reuse of a compatible PR 45 artifact and the new-row fixture',
                                     'Inventory new-row behaviour stays declared from the tracked artifact_freeze '
                                     'record, not checked against the artifact bytes']),
    sidecars=dict(step2b=[], later=['nothing: ancillary producer exports, read by no registered diagnostic']))


# --------------------------------------------------------------------------- inputs and parents
def registration():
    """The Step 2B registration, refused unless its canonical digest is the registered one."""
    value = json.loads(REGISTRATION.read_text(encoding='utf-8'))
    require(R.canonical(REGISTRATION) == REGISTRATION_SHA256, 'Changed Step 2B registration: register a new version')
    spec = value['governing_specification']
    require(spec['canonical_sha256'] == B.COMPARISON_SHA256 and spec['version'] == B.comparison()['version'],
            'Step 2B registration names another comparison specification')
    require(sorted(value['diagnostics']) == sorted(STEP2B), 'Step 2B diagnostics')
    return value


def local_inputs():
    """Every local input Step 2A opens, by presence only. Blocking inputs stop the run before anything is opened."""
    up = B.read(*B.UPSTREAM)
    nested = records.read_run_record(*S.NESTED, root=n.LOGS)
    freeze = records.read_run_record(COMMIT6['run'], 'artifact_freeze', root=reg.ROOT)
    every = dict(step2b=['all: no authenticated boundary'], later=['Commits 3-6'])
    pr39 = dict(pr='PR 39', run=up['upstream_run'], manifest=refs.PINS_FILE)
    seal, scape = f'research_logs/pr45/{op.RUN}', f"research_logs/pr45/{LANDSCAPE['run']}"
    record = lambda pr, run, name, digest: dict(pr=pr, run=run, record=name, content_sha256=digest)  # noqa: E731
    rows = [('training_data', 'data/raw/bank-additional-full.csv', 'training data', every,
             dict(pr='PR 39', note='tracked UCI file'), dict(identities='input_boundary.population')),
            *((f'producer.{role}', e['path'], role, every, pr39, dict(sha256=e['sha256'], bytes=e['bytes']))
              for role, e in sorted(up['roles'].items())),
            ('block_cache', refs.BLOCK_CACHE, 'Stage 3 block cache (hashed, never deserialized)', every, pr39,
             dict(sha256=up['block_cache_sha256'])),
            *((f'sidecar.{rel}', rel, 'versioned producer sidecar', RESTRICTS['sidecars'], pr39, dict(sha256=d))
              for rel, d in sorted(up['versioned_sidecars'].items())),
            ('archive.seal_predictions', f'{seal}/nested_predictions.npz', 'Commit 3 seal predictions', every,
             record('PR 45', op.RUN, 'predictive_seal', op.SEAL), dict(arrays='predictive_seal.predictions')),
            ('archive.seal_journal', f'{seal}/predictive_attempts.jsonl', 'Commit 3 fit journal', every,
             record('PR 45', op.RUN, 'predictive_seal', op.SEAL), dict(reconciled='predictive_seal accounting')),
            ('archive.pr43_nested', f"research_logs/pr43/{S.NESTED[0]}/{nested['predictions']['file']}",
             'PR 43 nested archive (seal selection replay)', every,
             record('PR 43', S.NESTED[0], S.NESTED[1], nested['content_sha256']),
             dict(arrays='nested_references.predictions')),
            ('archive.landscape', f"{scape}/{LANDSCAPE['record']}.npz", 'Step 4B operating landscape',
             RESTRICTS['landscape'],
             record('PR 45', LANDSCAPE['run'], LANDSCAPE['record'], LANDSCAPE['content_sha256']),
             dict(arrays='operating_landscape.arrays')),
            *((f'artifact.{arm}', a['path'], f'Commit 6 {arm} Stage 4 artifact', RESTRICTS['artifacts'],
               record('PR 45', COMMIT6['run'], 'artifact_freeze', COMMIT6['artifact_freeze']),
               dict(sha256=a['sha256'], bytes=a['bytes'], schema=a['schema']))
              for arm, a in sorted(freeze['artifacts'].items()))]
    return [dict(id=key, path=path, role=what, blocking=restricts is every, present=(BANK / path).is_file(),
                 step2b=list(restricts['step2b']), later=list(restricts['later']), source=source, identity=identity)
            for key, path, what, restricts, source, identity in rows]


def parents():
    """The accepted PR 45 chain through Commit 6, from tracked records only (``arbiter_freeze.parents``)."""
    p = F.parents()
    six = {name: B.read(COMMIT6['run'], name, COMMIT6[name]) for name in ('full_population_fit', 'artifact_freeze')}
    same = lambda a, b: records.content_digest(dict(v=a)) == records.content_digest(dict(v=b))  # noqa: E731
    require(six['artifact_freeze']['full_population_fit']['content_sha256'] == COMMIT6['full_population_fit'] and
            all(same(r['parents'], p['identities']) for r in six.values()), 'Commit 6 chain')
    frozen = p['upstream']['frozen_inputs']
    p['frozen_inputs'] = B.read(frozen['run_id'], 'frozen_inputs', frozen['content_sha256'], root=n.LOGS)
    p['commit6'] = six
    p['identities'] = dict(p['identities'], commit6=dict(COMMIT6),
                           pr43_frozen_inputs=dict(run=frozen['run_id'], content_sha256=frozen['content_sha256']))
    return p


# --------------------------------------------------------------------------- authenticated replays
def producers(p):
    """The six producers through ``final_upstream_inputs.verified_inputs``: the accepted receipt must reproduce.

    Ancillary versioned sidecars may be absent (recorded, as that receipt does); every other section must match."""
    tables, evidence = upstream.verified_inputs()
    accepted = p['upstream']
    mine = records.compare_records(evidence, accepted)
    changed = sorted({r['section'] for r in mine if not r['same'] and r['section'] != 'versioned_sidecars'})
    require(not changed, f'Producer replay differs from the accepted PR 45 Commit 2 receipt: {changed}')
    sidecars = {}
    for rel, digest in accepted['versioned_sidecars'].items():
        got = evidence['versioned_sidecars'].get(rel)
        require(got in (digest, 'absent'), 'Changed versioned sidecar ' + rel)
        sidecars[rel] = 'verified' if got == digest else 'absent'
    check_population(evidence['population'], accepted['population'], expected=EXPECTED)
    for arm, table in tables.items():
        require(tuple(table.columns) == TABLE and n._digest(table) == accepted['tables_sha256'][arm],
                'Producer table ' + arm)
    receipt = dict(run=B.UPSTREAM[0], record=B.UPSTREAM[1], content_sha256=B.UPSTREAM[2],
                   reproduced=records.content_digest(evidence) == B.UPSTREAM[2],
                   compared='every section; versioned_sidecars may be absent, never changed')
    return tables, evidence, dict(receipt=receipt, sidecars=sidecars)


def check_population(found, accepted, expected=EXPECTED):
    """Training identities equal the registered values and the accepted receipt (never trusted from the prompt)."""
    for key, value in expected.items():
        require(found[key] == value == accepted[key], f'Training identity {key}')
    require(found == accepted, 'Training identities differ from the accepted receipt')


def check_alignment(tables, a, sealed, accepted_tables, expected=EXPECTED):
    """Producer tables, the sealed tables and their digests agree row by row; folds are the registered plans."""
    first = None
    for arm in ARMS:
        seal = pd.DataFrame({c: a['y' if c == 'y' else f'{arm}.{c}'] for c in TABLE}, index=a['row_id'])
        digest = n._digest(seal)
        require(digest == sealed['inputs']['tables_sha256'][arm] == accepted_tables[arm] == n._digest(tables[arm]),
                'Sealed table differs from the producer table ' + arm)
        require(np.array_equal(a['row_id'], tables[arm].index.to_numpy()) and
                np.array_equal(a['y'], tables[arm].y.to_numpy()), 'Row order or labels ' + arm)
        require(np.array_equal(a['outer_fold'], seal.stage3_fold) and
                np.array_equal(seal.stage2_fold, seal.stage3_fold), 'Shared five folds ' + arm)
        for c in ('stage1_proba', 'stage3_proba', 'router_score', 'router_confidence'):
            v = seal[c].to_numpy(float)
            require(bool(np.all(np.isfinite(v) & (v >= 0) & (v <= 1))), f'{arm}.{c}: outside [0, 1]')
        require(bool(seal.route.isin(('pass1', 'pass2', 'uncertain')).all()), arm + ': route tokens')
        if first is None:
            first = seal
        require(all(np.array_equal(seal[c], first[c]) for c in ('y', 'stage1_fold', 'stage2_fold', 'stage3_fold')),
                'Arms differ in labels or fold plans')
    folds = dict(shared=fold_fingerprint(a['outer_fold']), stage1=fold_fingerprint(first.stage1_fold))
    require(folds['shared'] == expected['shared_fold_fingerprint'] and
            folds['stage1'] == expected['stage1_fold_fingerprint'], 'Fold fingerprints')
    return dict(rows=len(first), positives=int(first.y.sum()), fingerprints=folds,
                outer='shared five-fold plan (Stage 2/3 producer folds) = Commit 3 outer folds, both arms',
                inner='three stratified inner folds per partition (seed 42); arbiter_predictive_report.load verifies',
                stage1='ten-fold Stage 1 plan, differs from the outer folds (stage4_nested.LIMITATIONS[0])')


def base_rates(tables, new_rate):
    """OOF rows carry their producing fold's training rate; new rows the stored full-population rate."""
    out = {}
    for arm, t in tables.items():
        y, fold = t.y.to_numpy(), t.stage2_fold.to_numpy()
        expected, got = fold_base_rates(y, fold), t.router_base_rate.to_numpy(float)
        require(np.array_equal(got, expected), arm + ': OOF router base rates are not the producing folds\' rates')
        uncertain = t.route.eq('uncertain').to_numpy()
        require(np.all(np.abs(t.router_score.to_numpy(float)[uncertain] - got[uncertain]) <= TRANSFORM_ATOL) and
                np.all(t.router_confidence.to_numpy(float)[uncertain] == 0), arm + ': uncertain router evidence')
        out[arm] = {str(int(k)): float(expected[fold == k][0]) for k in np.unique(fold)}
    require(out['glass'] == out['blackbox'], 'Arms differ in fold base rates')
    return dict(oof=dict(rule='glass_arbiter.router_evidence.fold_base_rates(y, stage2_fold): the positive rate of '
                              'the rows each producing fold router trained on', per_fold=out['glass'],
                         checked='router_base_rate equals it exactly on every row; uncertain rows score at it '
                                 f'(|difference| <= {TRANSFORM_ATOL:g}) with zero confidence'),
                new_rows=dict(rate=new_rate, source='train positives / train rows, equal to the PR 39 GLASS Arbiter '
                              'router threshold (arbiter_freeze.router_rate) and to each verified Commit 6 artifact',
                              rule='arbiter_freeze.score(..., new_rows=True) applies it and refuses other rates'),
                never='A fold rate is never used for a new row, nor the stored rate for an OOF row.')


def stream_semantics(a, sealed, fold):
    """Every sealed Stage 4 stream: decision rule parity, score range and probability claim (label-free)."""
    out = {}
    for arm, names in STREAMS.items():
        for name in names:
            frames, pooled = land._outer(a, arm, name, fold)
            locks = [sealed['folds'][f'{arm}.{k}']['locks'][name] for k in range(5)]
            probability = {bool(lock['probability']) for lock in locks}
            require(len(probability) == 1, f'{arm}.{name}: probability claim differs between partitions')
            probability = probability.pop()
            s, d = np.asarray(pooled['ranking'], float), np.asarray(pooled['decision'])
            require(np.isfinite(s).all() and np.isin(d, (0, 1)).all(), f'{arm}.{name}: incomplete stream')
            cuts = [lock['cut'] for lock in locks]
            if name in land.FORMULAS:
                land.decision_score(name, pooled)                       # vote parity, winning confidence
                require(all(c is None for c in cuts), f'{arm}.{name}: formula with a scalar cut')
                rule = 'positive when positive weighted votes strictly outweigh negative (ties negative)'
            else:
                require(all(np.array_equal(d[fold == k], s[fold == k] >= cuts[k]) for k in range(5)),
                        f'{arm}.{name}: decisions differ from the sealed cut')
                rule = 'positive at ranking >= the sealed partition cut'
            if probability:
                require(bool(np.all((s >= 0) & (s <= 1))), f'{arm}.{name}: probability outside [0, 1]')
            if name == 'normalized':
                require(np.array_equal(s, np.asarray(land._outer(a, arm, 'formula', fold)[1]['ranking'], float)),
                        'normalized ranking differs from the formula ranking')
            score = ('signed weighted vote margin; ranking-only' if name in land.FORMULAS else
                     'identity (L0) probability; valid probability claim' if probability else
                     'raw class-balanced Meta-XGBoost score; ranking-only')
            out[f'{arm}.{name}'] = dict(score=score, probability=probability, rule=rule, cuts=cuts,
                                        columns=sorted(k for k in COLUMNS if f'{arm}.0.{name}.outer.{k}' in a),
                                        role=role(arm, name))
    return out


def role(arm, name):
    if name == land.REFERENCE[arm]:
        return 'reference: PR 45 adopted native full coverage'
    return {'linear': 'research comparator (Linear L0, rejected for adoption)',
            'normalized': 'secondary GLASS comparator (identical ranking)',
            'meta': 'controlled crossover cell (searched Meta on GLASS)',
            'formula': 'controlled crossover cell (formula on OPAQUE)'}[name]


def adopted(a, fold, baseline):
    """The bound reference streams reproduce the accepted adopted-policy values (no new outcome is computed)."""
    out = {}
    for arm, name in land.REFERENCE.items():
        y = a['y']
        s = land.summarize(y, S.native_decision(a, fold, arm), np.ones(len(y), bool))   # as Step 5B computed it
        recorded = baseline[arm]['adopted_policy']['pooled_outer']
        require(all(isclose(s[k], v, rel_tol=0, abs_tol=1e-12) for k, v in recorded.items()),
                arm + ': bound streams do not reproduce the adopted policy')
        out[arm] = dict(stream=f'{arm}.{name}', policy='native full coverage', reproduced=sorted(recorded),
                        effective_recall=recorded['effective_recall'],
                        source='baseline_specification.stage4.<arm>.adopted_policy.pooled_outer')
    return out


def voter_cuts(sealed):
    """D3 voter cuts: the last (outer refit) configuration of each partition's sealed formula lock."""
    out = {}
    for arm in ARMS:
        out[arm] = []
        for k in range(5):
            config = sealed['folds'][f'{arm}.{k}']['locks']['formula']['configurations'][-1]
            require(set(config) >= {'lr', 'ebm'} and all(np.isfinite([config['lr'], config['ebm']])),
                    f'{arm}.{k}: formula voter cuts')
            out[arm].append(dict(stage1=config['lr'], stage3=config['ebm']))
    return out


def production_thresholds(frozen):
    """Stage 1 and Stage 3 production thresholds from the authenticated PR 43 frozen inputs record."""
    out = {}
    for arm, roles in ROLES.items():
        one = frozen['upstreams'][roles['stage1']]['accepted_configuration']
        three = frozen['upstreams'][roles['stage3']]['accepted_configuration']
        out[arm] = dict(stage1=dict(cut=one['threshold'], score='stage1_proba (calibrated)',
                                    source=one['threshold_source'], cross_fitted=one['threshold_is_cross_fitted']),
                        stage3=dict(cut=three['threshold'], score='stage3_raw', source='global raw F2'))
    return out


def seal_keys(sealed, a):
    """Every seal array Step 2B may read, bound by the digest its authenticated manifest records."""
    manifest, aliases = sealed['predictions']['arrays'], sealed['aliases']
    keys = ['row_id', 'y', 'outer_fold']
    keys += [f'{arm}.{c}' for arm in ARMS for c in TABLE if c != 'y']
    for k in range(5):
        keys += [f'inner_{part}.{k}' for part in ('row', 'label', 'fold')]
        for arm, names in STREAMS.items():
            keys += [f'{arm}.{k}.{name}.outer.{c}' for name in names for c in COLUMNS
                     if f'{arm}.{k}.{name}.outer.{c}' in a]
            keys.append(f'{arm}.{k}.{land.REFERENCE[arm]}.inner.decision')
    out = {}
    for key in keys:
        source = aliases.get(key, key)
        require(source in manifest, 'Seal array missing ' + key)
        out[key] = dict(source=source, **{f: manifest[source][f] for f in ('sha256', 'dtype', 'shape')
                                           if f in manifest[source]})
    return out


def landscape(present):
    """The Step 4B archive through ``arbiter_landscape.read`` (array by array), or the restriction it leaves."""
    if not present:
        return dict(status='absent', restricts=RESTRICTS['landscape'], content_sha256=LANDSCAPE['content_sha256'],
                    record=f"{LANDSCAPE['run']}/{LANDSCAPE['record']}"), None
    record, arrays = land.read(LANDSCAPE['run'])
    require(record['content_sha256'] == LANDSCAPE['content_sha256'], 'Changed Step 4B landscape')
    streams = {f'{arm}.{name}' for arm, names in STREAMS.items() for name in names}
    bound = {k: dict(source=k, **record['arrays'][k]) for k in sorted(arrays)
             if k.split('.')[0] in ('frontier', 'locked', 'outer') and '.'.join(k.split('.')[1:3]) in streams}
    return dict(status='verified', record=f"{LANDSCAPE['run']}/{LANDSCAPE['record']}",
                content_sha256=record['content_sha256'], arrays_verified=len(arrays), file=LANDSCAPE['record'] + '.npz',
                arrays=bound, scope='Exploratory and locked PR 45 curves and exact frontiers; reused, never recomputed'
                ), arrays


def artifacts(freeze, rate, present):
    """Commit 6 artifacts through ``arbiter_freeze.load`` (bytes, schema), with their new-row contract."""
    out = {}
    for arm, entry in sorted(freeze['artifacts'].items()):
        base = dict(path=entry['path'], sha256=entry['sha256'], bytes=entry['bytes'], schema=entry['schema'],
                    transfer=entry['status']['transfer'], deployment_validated=entry['status']['deployment_validated'],
                    stage4_scoring=freeze.get('production_checks', {}).get(arm, {}).get('inference'))
        if not present.get(entry['path']):
            out[arm] = dict(base, status='absent', restricts=RESTRICTS['artifacts'])
            continue
        art = F.load(BANK / entry['path'], entry['sha256'])
        require(art['arm'] == arm and art['adopted_policy'] == 'native' and art['inputs'] == list(R.INPUTS) and
                art['contract'] == F.CONTRACT and art['status'] == entry['status'] and art['router_base_rate'] == rate,
                arm + ': Commit 6 artifact contract')
        out[arm] = dict(base, status='verified', score=art['score'], inputs=list(R.INPUTS), router_base_rate=rate,
                        contract=F.CONTRACT, run=art['run'])
    return out


# --------------------------------------------------------------------------- lineage and calibration structure
def lineage(a):
    """Label-free facts behind registration ``lineage``: what directly and what indirectly shapes partition k."""
    outer, stage1, rows = a['outer_fold'], np.asarray(a['glass.stage1_fold']), a['row_id']
    parts = {}
    for k in range(5):
        fit = outer != k
        require(np.array_equal(a[f'inner_row.{k}'], rows[fit]) and np.array_equal(a[f'inner_label.{k}'], a['y'][fit]),
                f'Partition {k}: inner rows are not its outer-training rows')
        seen = [int(np.count_nonzero((outer == k) & (stage1 != s))) for s in np.unique(stage1)]
        parts[str(k)] = dict(
            fitting_rows=int(fit.sum()), outer_rows=int((~fit).sum()), inner_rows_equal_fitting_rows=True,
            fitting_rows_whose_stage23_producer_was_fitted_with_fold_k=int(np.count_nonzero(fit & (outer != k))),
            stage1_producers=len(seen), stage1_producers_fitted_with_fold_k_rows=sum(v > 0 for v in seen),
            fewest_fold_k_rows_in_a_stage1_producer=min(seen))
    return dict(
        partitions=parts,
        direct='Partition k fixes its locked quantities from rows with outer fold != k (scores, labels, inner '
               'decisions). Checked: inner rows and labels equal the outer-training rows and labels.',
        inherited='Stage 2/3 evidence of a row in fold j comes from a producer fitted on folds != j, which include '
                  'fold k; its router base rate averages those labels. Every Stage 1 producer was fitted on rows of '
                  'fold k (counts above). Fold k labels reach fold k locked quantities only through frozen scores.',
        historical_threshold='Stage 1 and Stage 3 production thresholds were selected on all training labels, '
                             'including fold k: tier historical_threshold.',
        unresolved='The size of the inherited dependence is not measured here (PR 51, F39); removing it needs upstream '
                   'refitting, outside the frozen boundary. Commit 4 risk models inherit it through their training '
                   'errors.')


def calibration_structure(tables):
    """Label-free E5 preconditions per arm and producing fold: map applied, monotone, eligible tie groups."""
    out = {}
    for arm, t in tables.items():
        folds = {}
        for k in np.unique(t.stage3_fold.to_numpy()):
            at = t.stage3_fold.to_numpy() == k
            raw, cal = t.stage3_raw.to_numpy(float)[at], t.stage3_proba.to_numpy(float)[at]
            order = np.lexsort((cal, raw))
            r, c = raw[order], cal[order]
            same_raw = r[1:] == r[:-1]
            monotone = bool(np.all(np.diff(c) >= 0) and np.all(c[1:][same_raw] == c[:-1][same_raw]))
            groups = pd.Series(raw).groupby(cal).nunique()
            eligible = groups[groups >= 2]
            applied = not np.array_equal(raw, cal)
            folds[str(int(k))] = dict(map_applied=applied, monotone=monotone, calibrated_values=int(len(groups)),
                                      eligible_groups=int(len(eligible)) if applied and monotone else 0,
                                      rows_in_eligible_groups=int(np.isin(cal, eligible.index).sum())
                                      if applied and monotone else 0)
        out[arm] = folds
    return dict(arms=out, rule='E5 groups: one calibrated value within one fold whose map was applied (calibrated '
                               'differs from raw) and is a non-decreasing function of raw; at least 2 distinct raw '
                               'values. Fold maps are not stored; the current producer code stores the inner OOF '
                               'scores that determine them (oof.inner_proba_by_fold), which the boundary extractors do '
                               'not expose.')


# --------------------------------------------------------------------------- registered Step 2B procedures
def matched_cut(score, y, target, fixed=(0, 0)):
    """The registered matching rule (registration ``matching``; C1, C20), on one partition's fitting rows.

    ``score`` and ``y`` are the movable rows; ``fixed`` is (true positives, positives) of rows whose decisions do not
    move (C_gate's routed rows). Candidates are every distinct score and +infinity; the cut is the largest candidate
    whose positive set {s >= v}, with the fixed rows, reaches effective recall >= ``target``, ties whole. Never relaxed:
    an unattainable or undefined target is infeasible. +infinity is reported as ``cut=None``, boundary all_negative.
    """
    s, y = np.asarray(score, float), np.asarray(y)
    require(s.ndim == 1 and s.shape == y.shape and np.isfinite(s).all() and np.isin(y, (0, 1)).all(),
            'Matching inputs')
    require(isfinite(target) and 0 <= target <= 1, 'Matching target outside [0, 1]')
    fixed_tp, fixed_pos = (int(v) for v in fixed)
    require(0 <= fixed_tp <= fixed_pos, 'Fixed contributions')
    positives = fixed_pos + int(y.sum())
    if positives == 0:
        return dict(status='infeasible', reason='no fitting positives: effective recall undefined', cut=None,
                    boundary=None, target=target)
    values = np.unique(s)[::-1]                                           # candidate cuts, descending
    tp = np.cumsum(np.bincount(np.searchsorted(-values, -s), weights=y, minlength=len(values)))
    called = np.cumsum(np.bincount(np.searchsorted(-values, -s), minlength=len(values)))
    recall = np.r_[fixed_tp, fixed_tp + tp] / positives                  # index 0: +infinity
    counts = np.r_[0, called].astype(int)
    hit = np.flatnonzero(recall >= target - 1e-12)                       # float tolerance only
    if not len(hit):
        return dict(status='infeasible', reason='unattainable: the all-positive set falls below the target',
                    cut=None, boundary=None, target=target, max_recall=float(recall[-1]))
    i = int(hit[0])
    boundary = 'all_negative' if i == 0 else 'all_positive' if i == len(values) else 'interior'
    out = dict(status='attained', cut=None if i == 0 else float(values[i - 1]), boundary=boundary, target=target,
               recall=float(recall[i]), residual=float(recall[i] - target), called=int(counts[i]))
    if i > 0:
        out['bracket'] = dict(cut=None if i == 1 else float(values[i - 2]), recall=float(recall[i - 1]),
                              called=int(counts[i - 1]))
    return out


def apply_cut(score, matched):
    """Decisions of a matched cut on evaluation rows: s >= cut; all negative at the +infinity boundary."""
    require(matched['status'] == 'attained', 'An infeasible match has no decisions')
    s = np.asarray(score, float)
    return np.zeros(len(s), 'i1') if matched['cut'] is None else (s >= matched['cut']).astype('i1')


def oracle(y, d, m, caps=None, tp_floor=0):
    """Outcome-informed deferral reference at exactly ``m`` deferrals of fixed calls ``d`` (registration D5).

    Maximizes removed error cost (FN 2, FP 1), then retained true positives. ``caps`` = (most positives, most
    negatives deferred) and ``tp_floor`` (least retained true positives) give the safeguarded oracle; without them it is
    unrestricted. Within a class, deferring an error before a correct decision never lowers removed cost or retained
    true positives and keeps class counts (exchange argument), so only the number of deferred positives p is free and
    it is enumerated exactly. Optimal for these count constraints only. Returns per-category counts or infeasible.
    """
    y, d = np.asarray(y), np.asarray(d)
    require(y.shape == d.shape and np.isin(y, (0, 1)).all() and np.isin(d, (0, 1)).all(), 'Oracle inputs')
    TP, FN = int(np.sum((d == 1) & (y == 1))), int(np.sum((d == 0) & (y == 1)))
    FP, TN = int(np.sum((d == 1) & (y == 0))), int(np.sum((d == 0) & (y == 0)))
    P, Q = TP + FN, FP + TN
    require(0 <= int(m) <= P + Q, 'Deferral count outside [0, N]')
    cap_p, cap_q = (P, Q) if caps is None else (min(P, int(caps[0])), min(Q, int(caps[1])))
    p = np.arange(max(0, m - cap_q), min(cap_p, m) + 1)
    fn = np.minimum(FN, p)
    tp, fp = p - fn, np.minimum(FP, m - p)
    tn = (m - p) - fp
    ok = TP - tp >= tp_floor
    if not ok.any():
        return dict(status='infeasible', m=int(m), caps=None if caps is None else [cap_p, cap_q], tp_floor=tp_floor)
    cost, kept_tp = 2 * fn + fp, TP - tp
    i = np.flatnonzero(ok)[np.lexsort((p[ok], -kept_tp[ok], -cost[ok]))[0]]
    deferred = dict(tp=int(tp[i]), fn=int(fn[i]), fp=int(fp[i]), tn=int(tn[i]))
    return dict(status='feasible', m=int(m), deferred=deferred,
                retained=dict(tp=TP - deferred['tp'], fn=FN - deferred['fn'], fp=FP - deferred['fp'],
                              tn=TN - deferred['tn']),
                removed_errors=deferred['fn'] + deferred['fp'], removed_cost=int(cost[i]))


# --------------------------------------------------------------------------- inventory
def _properties(values):
    v = np.asarray(values)
    if v.dtype.kind in 'fiub':
        f = v.astype(float)
        ok = np.isfinite(f)
        return dict(dtype=v.dtype.str, rows=int(len(v)), finite=int(ok.sum()), distinct=int(len(np.unique(f[ok]))),
                    min=float(f[ok].min()) if ok.any() else None, max=float(f[ok].max()) if ok.any() else None)
    return dict(dtype='str', rows=int(len(v)), distinct=sorted(map(str, np.unique(v))))


def properties(table):
    """Label-free description of each boundary column: type, range, distinct values and definition by route."""
    route = table.route.to_numpy()
    out = {c: _properties(table[c].to_numpy()) for c in TABLE if c != 'y'}
    out['route']['rows_by_state'] = {s: int(np.count_nonzero(route == s)) for s in ('pass1', 'pass2', 'uncertain')}
    routed = route != 'uncertain'
    groups = pd.DataFrame(dict(f=table.stage2_fold.to_numpy(), r=route, c=table.router_confidence.to_numpy()))[routed]
    out['rule_or_band_proxy'] = dict(groups=int(len(groups.drop_duplicates())),
                                     groups_per_fold_and_state={f'{k[0]}.{k[1]}': int(v) for k, v in
                                                                groups.groupby(['f', 'r']).c.nunique().items()},
                                     defined_on='routed rows only')
    out['router_base_rate']['constant_within_fold'] = bool(
        table.groupby('stage2_fold').router_base_rate.nunique().eq(1).all())
    return out


FIELDS = ('id', 'block', 'source', 'semantics', 'representation', 'alignment', 'target_exposure', 'availability',
          'new_rows', 'missingness', 'inference', 'interpretability', 'eligibility')
USES = ('diagnostic', 'predictive', 'reliability')


def _item(identifier, block, **fields):
    item = dict(id=identifier, block=block, **fields)
    require(tuple(item) == FIELDS and tuple(item['eligibility']) == USES, 'Incomplete inventory item ' + identifier)
    if block in ('retrospective', 'bookkeeping'):          # never decision-time information
        require(item['eligibility']['predictive'].startswith('ineligible'), 'Retrospective inference feature')
    return item


def declarations(arm, ids):
    """Static, arm-specific declarations. Labels and realized errors are never inference features."""
    glass = arm == 'glass'
    s1, s2, s3 = (ROLES[arm][k] for k in ('stage1', 'stage2', 'stage3'))
    trace = (lambda text: text) if glass else (lambda text: 'not required (OPAQUE)')
    contract = 'in the Commit 6 new-row contract (arbiter_freeze.CONTRACT)'
    oof3 = ('OOF on the shared five folds; per-fold feature engineering and fold-nested ECE-gated isotonic '
            'calibration. Three target-derived Stage 2-3 sources use other rows\' labels, including later contacts '
            '(PR 42).')
    return [
        _item('stage1_proba', 'scores', source=dict(producer=s1, sha256=ids[s1]),
              semantics='calibrated probability (sigmoid, nested cross-fit); valid probability claim',
              representation='float, column stage1_proba',
              alignment='authenticated row_id order; produced under the ten-fold Stage 1 plan, not the outer folds',
              target_exposure='OOF under the Stage 1 ten-fold plan: the row\'s own label never enters. Other rows\' '
                              'labels, including later contacts, enter through target-derived encodings (PR 42). A '
                              'Stage 1 producer of an outer-evaluation row saw other outer-evaluation rows.',
              availability='every row', new_rows='full-population Stage 1 producer; ' + contract,
              missingness='none; no fallback needed', inference='already computed for Stage 4; zero incremental',
              interpretability=trace('LR coefficients through a sigmoid calibration map: traceable'),
              eligibility=dict(diagnostic=True, predictive='eligible', reliability='eligible')),
        _item('stage3_proba', 'scores', source=dict(producer=s3, sha256=ids[s3]),
              semantics='calibrated probability (ECE-gated isotonic); valid probability claim; isotonic ties',
              representation='float, column stage3_proba', alignment='authenticated row_id order; shared five folds',
              target_exposure=oof3, availability='every row', new_rows='full-population Stage 3 producer; ' + contract,
              missingness='none', inference='already computed; zero incremental',
              interpretability=trace('EBM additive terms through a monotone isotonic map: traceable'),
              eligibility=dict(diagnostic=True, predictive='eligible', reliability='eligible')),
        _item('stage3_raw', 'scores', source=dict(producer=s3, sha256=ids[s3]),
              semantics='raw Stage 3 score before the ECE-gated isotonic map (recorded OOF ECE before calibration '
                        'about 0.27 EBM, 0.26 XGBoost); ranking-only, no probability claim. Not consumed by Stage 4.',
              representation='float, column stage3_raw', alignment='authenticated row_id order; shared five folds',
              target_exposure=oof3, availability='every row',
              new_rows='emitted by the full-population Stage 3 producer; outside the Stage 4 contract (extension '
                       'needed)', missingness='none', inference='zero compute; contract extension',
              interpretability=trace('EBM additive log-odds: traceable'),
              eligibility=dict(diagnostic=True, predictive='conditional: needs a named Step 2B gap and a new-row '
                               'contract extension', reliability='conditional: as predictive')),
        _item('route', 'routing', source=dict(producer=s2, sha256=ids[s2]),
              semantics='router state pass1 / pass2 / uncertain under the frozen routing contract',
              representation='str, column route', alignment='authenticated row_id order; shared five folds (outer '
              'cross-fit)', target_exposure='outer cross-fit: the row\'s own label is excluded',
              availability='every row; Stage 2 issues a decision on routed rows only',
              new_rows='full-population router; ' + contract, missingness='none (uncertain is a state, not missing)',
              inference='zero incremental', interpretability=trace('explicit IF-THEN rules (two passes)'),
              eligibility=dict(diagnostic=True, predictive='eligible', reliability='eligible')),
        _item('router_confidence', 'routing', source=dict(producer=s2, sha256=ids[s2]),
              semantics=('in-sample precision of the first matching rule of the producing fold\'s GLASS fit '
                         '(optimistic: selected rules)' if glass else
                         'band precision on the producing fold router\'s inner OOF') + '; 0 on uncertain; no '
                        'probability claim',
              representation='float, column router_confidence', alignment='authenticated row_id order; shared five '
              'folds', target_exposure='computed from the producing fold\'s training-row labels; never the row\'s own',
              availability='routed rows (0 on uncertain)',
              new_rows='recoverable exactly from route, router_score and the stored rate (router_evidence transform); '
                       'full-population router precision on all training rows',
              missingness='structural 0 on uncertain rows', inference='zero incremental (derived from the contract)',
              interpretability=trace('rule precision: traceable'),
              eligibility=dict(diagnostic=True, predictive='eligible', reliability='eligible')),
        _item('router_score', 'routing', source=dict(producer=s2, sha256=ids[s2]),
              semantics='router-native transform of route, confidence and base rate (pass1 b(1-c), pass2 '
                        'b+(1-b)c, uncertain b); not calibrated',
              representation='float, column router_score; Meta reads it as stage2_proba with NaN on uncertain',
              alignment='authenticated row_id order', target_exposure='as router_confidence, plus the base rate',
              availability='every row', new_rows='full-population router at the stored rate; ' + contract,
              missingness='Meta: NaN on uncertain by design', inference='zero incremental',
              interpretability=trace('deterministic transform of rule precision'),
              eligibility=dict(diagnostic=True, predictive='eligible', reliability='eligible')),
        _item('router_base_rate', 'routing', source=dict(producer=s2, rule='fold_base_rates(y, stage2_fold)'),
              semantics='OOF: producing fold training rate b_k; new rows: stored full-population rate',
              representation='float, column router_base_rate; one value per fold',
              alignment='constant within each shared fold', target_exposure='label mean of the other four folds',
              availability='every row', new_rows='stored full-population rate (Commit 6 artifacts)',
              missingness='none', inference='constant',
              interpretability=trace('reference point of the router evidence'),
              eligibility=dict(diagnostic=True, predictive='ineligible as a feature: encodes fold identity and is '
                               'constant on new rows; used only inside the router transform',
                               reliability='ineligible as a feature (same reason)')),
        _item('rule_or_band_proxy', 'routing', source=dict(derived_from=['stage2_fold', 'route', 'router_confidence']),
              semantics=('label-free group of rows sharing fold, route and rule precision: approximates the first '
                         'matching rule within one fold (rules with equal precision merge). Fold-specific rule sets '
                         'make it incomparable across folds.' if glass else
                         'flat bands: one band per pass per fold, so the group is (fold, route)'),
              representation='derived group id', alignment='within one shared fold only',
              target_exposure='as router_confidence', availability='routed rows only',
              new_rows='none: it depends on the fold; a new row has no fold', missingness='undefined on uncertain rows',
              inference='not applicable', interpretability=trace('rule-level, within one fold'),
              eligibility=dict(diagnostic=True, predictive='ineligible: fold-dependent proxy; diagnostic only until '
                               'a valid new-row representation is established',
                               reliability='ineligible: as predictive')),
        _item('rule_or_band_identity', 'routing', source=dict(producer=s2, sha256=ids[s2]),
              semantics='exact first-matching rule (GLASS) or band (OPAQUE) identity: a possible future feature, '
                        'distinct from the precision value (router_confidence) and from the fold-dependent proxy',
              representation='not in the authenticated OOF fields', alignment='would need fold-comparable identities',
              target_exposure='as router_confidence', availability='not available',
              new_rows='would need the full-population router to emit it and a Stage 4 contract extension',
              missingness='not applicable', inference='contract extension',
              interpretability=trace('explicit rules: traceable'),
              eligibility=dict(diagnostic=False, predictive='conditional: a fold-comparable identity with an '
                               'authenticated new-row representation, registered before use',
                               reliability='conditional: as predictive')),
        _item('voter_votes', 'disagreement', source=dict(derived_from=['stage1_proba', 'stage3_proba', 'route'],
                                                           cuts='sealed formula voter cuts per partition'),
              semantics='hard votes: Stage 1 and Stage 3 at the fitting-local formula cuts, router by route '
                        '(registration D3, C6)', representation='derived binary votes; router absent on uncertain',
              alignment='cuts fitted on each partition\'s outer-training rows, applied to its outer rows',
              target_exposure='cuts learned from outer-training labels only', availability='every row (router: '
              'routed rows)', new_rows='full-population formula cuts (PR 39 GLASS Arbiter; crossover formula on '
              'OPAQUE)', missingness='router vote absent on uncertain', inference='comparisons; negligible',
              interpretability=trace('threshold votes: traceable'),
              eligibility=dict(diagnostic=True, predictive='eligible', reliability='eligible')),
        _item('voter_disagreement', 'disagreement', source=dict(derived_from=['voter_votes', 'stage1_proba',
                                                                                'stage3_proba']),
              semantics='Stage 1 / Stage 3 vote disagreement, votes opposing the issued class, |logit p1 - logit '
                        'p3| (registration E1, E2, E4)', representation='derived', alignment='as voter_votes',
              target_exposure='as voter_votes', availability='every row', new_rows='from contract inputs',
              missingness='none', inference='negligible', interpretability=trace('functions of traceable votes'),
              eligibility=dict(diagnostic=True, predictive='eligible', reliability='eligible')),
        _item('calibration_residual', 'scores', source=dict(derived_from=['stage3_raw', 'stage3_proba',
                                                                              'stage3_fold']),
              semantics='fold-local: raw-score position within one calibrated tie group of one producing fold whose '
                        'isotonic map was applied (registration E5, C21); the ranking that map merges',
              representation='retrospective statistic: the group median comes from the group\'s own rows',
              alignment='within one producing Stage 3 fold; groups never span folds',
              target_exposure='as Stage 3; each fold map was fitted on its training rows\' inner OOF scores and labels',
              availability='rows of eligible groups (input_boundary.calibration)',
              new_rows='none as computed: a new row has no group. Fold maps are not stored; the full-population map '
                       'is stored with the refit producer',
              missingness='not eligible in identity-map folds and single-valued groups', inference='not applicable',
              interpretability=trace('traceable, but adds an interpretive step'),
              eligibility=dict(diagnostic=True, predictive='ineligible as computed (retrospective). Candidate '
                               'representations: stage3_raw itself, or a map-segment position after an authenticated, '
                               'registered reconstruction of the fold maps (registration E5_procedure.eligibility)',
                               reliability='ineligible as computed: as predictive')),
        _item('stage4_reference', 'margins', source=dict(record=f'{op.RUN}/predictive_seal', stream=f'{arm}.'
                                                         f'{land.REFERENCE[arm]}', content_sha256=op.SEAL),
              semantics=('signed weighted vote margin, per-voter signed terms and winning-vote confidence; '
                         'ranking-only' if glass else 'raw class-balanced Meta-XGBoost score and its distance to '
                         'the sealed cut; ranking-only'),
              representation='sealed outer ranking, decision, confidence' + (', terms' if glass else ''),
              alignment='locked outer: each partition scores its outer rows once',
              target_exposure='each partition\'s fit used outer-training labels only; upstream inputs are the OOF '
                              'tables', availability='every row',
              new_rows='Commit 6 full-population artifact (' + ('reused PR 39 GLASS Arbiter cuts and weights'
                       if glass else 'searched Meta refit') + '); scores rescored exactly',
              missingness='none', inference='Stage 4 scoring cost as measured in Commit 6 (input_boundary.artifacts.'
                                             '<arm>.stage4_scoring)',
              interpretability=trace('per-voter decomposition: traceable'),
              eligibility=dict(diagnostic=True, predictive='eligible as a baseline and stacking input',
                               reliability='eligible')),
        _item('stage4_comparators', 'margins', source=dict(record=f'{op.RUN}/predictive_seal',
                                                           streams=[f'{arm}.{x}' for x in STREAMS[arm]
                                                                    if x != land.REFERENCE[arm]]),
              semantics='Linear L0 identity probability (valid) and logit; '
                        + ('normalized formula (identical ranking); searched Meta on GLASS (crossover)' if glass
                           else 'formula on OPAQUE (crossover)'),
              representation='sealed outer streams', alignment='locked outer',
              target_exposure='as stage4_reference', availability='every row',
              new_rows='training-side streams only: Linear has no full-population fit (artifact_freeze.support); a '
                       'crossover cell is not this arm\'s architecture',
              missingness='none', inference='an extra Stage 4 model per comparator',
              interpretability=trace('Linear and formula traceable; the Meta crossover cell is not'),
              eligibility=dict(diagnostic=True, predictive='comparators only; never a hidden feature',
                               reliability='comparators only')),
        _item('stage3_feature_block', 'stage3_inputs', source=dict(contract='shared 13-feature Stage 3 block',
                                                                   cache=refs.BLOCK_CACHE),
              semantics='raw and engineered Stage 3 features (feature contract recorded in the baseline)',
              representation='not in the authenticated Stage 4 boundary',
              alignment='needs fitting-local construction: target-derived features refit within folds',
              target_exposure='three target-derived sources use other rows\' labels, including later contacts '
                              '(PR 42)', availability='not available in Commit 2 (fit-free): the block cache holds '
                              'both splits and is hashed, never deserialized',
              new_rows='production Stage 3 feature engineering; outside the Stage 4 contract',
              missingness='per contract', inference='already computed for Stage 3; contract extension',
              interpretability=trace('named additive features: traceable'),
              eligibility=dict(diagnostic=False, predictive='conditional (Commit 3): with a matched feature-only '
                               'control and a fitting-local refitted Stage 3 research control within the cap',
                               reliability='conditional: as predictive')),
        _item('stage1_and_stage2_inputs', 'stage3_inputs', source=dict(contract='Stage 1 features v2 and the '
                                                                       'ordered 29 Stage 2 bins'),
              semantics='Stage 1 encodings and Stage 2 binary predicates', representation='not in the boundary',
              alignment='fitting-local construction required',
              target_exposure='Stage 1 target encodings use other rows\' labels (PR 42)',
              availability='not available in Commit 2', new_rows='production feature engineering',
              missingness='per contract', inference='contract extension',
              interpretability=trace('named features and predicates'),
              eligibility=dict(diagnostic=False, predictive='conditional: as stage3_feature_block',
                               reliability='conditional: as stage3_feature_block')),
        _item('fold_identities', 'bookkeeping', source=dict(columns=['stage1_fold', 'stage2_fold', 'stage3_fold',
                                                                     'outer_fold', 'inner_fold.k']),
              semantics='partition bookkeeping', representation='int',
              alignment='defines the evaluation design', target_exposure='none (stratified on labels)',
              availability='training rows only', new_rows='absent', missingness='none', inference='none',
              interpretability='not applicable',
              eligibility=dict(diagnostic=True, predictive='ineligible: not decision-time information',
                               reliability='ineligible')),
        _item('labels_and_errors', 'retrospective', source=dict(columns=['y'], derived=['d != y', 'oracle '
                                                                                       'indicators', 'recoverable']),
              semantics='target, realized errors and oracle quantities', representation='int',
              alignment='row_id order', target_exposure='is the target', availability='training rows only',
              new_rows='absent at decision time', missingness='none', inference='not available',
              interpretability='not applicable',
              eligibility=dict(diagnostic=True, predictive='ineligible as a feature; outcome only',
                               reliability='target only: Commit 4 trains on errors of honest out-of-fit calls')),
    ]


def inventory(tables, boundary):
    """Per arm: declarations bound to authenticated identities, plus label-free properties."""
    ids = {role: e['sha256'] for role, e in boundary['producers']['roles'].items()}
    arms = {}
    for arm in ARMS:
        items = declarations(arm, ids)
        props = properties(tables[arm].drop(columns='y'))
        props['calibration_residual'] = boundary['calibration']['arms'][arm]
        for item in items:
            if item['id'] in props:
                item['properties'] = props[item['id']]
        arms[arm] = dict(label=ARMS[arm], items=items, stage4_inputs=list(R.INPUTS),
                         meta_features=list(F.STAGE4_FEATURES) if arm == 'blackbox' else None)
    return dict(arms=arms, required_fields=list(FIELDS), eligibility_uses=list(USES),
                rules=dict(inference='Only decision-time quantities are candidate inference features. Labels, realized '
                                     'errors, oracle indicators and fold identities never are.',
                           scope='The inventory establishes availability and eligibility only; Step 2B supplies '
                                 'empirical justification, and later fits must name a Step 2B gap.',
                           properties='Label-free: computed without y.'),
                boundary=dict(record=BOUNDARY))


# --------------------------------------------------------------------------- dependency manifest
#: How Step 2B uses a local file and what its absence then means. Every other file is not read again.
STEP2B_USE = {'archive.seal_predictions': ('read: bound arrays', 'fail closed'),
              'archive.landscape': ('read: bound arrays', 'restricted')}
CHANGED = 'fail closed'


def tracked(p, spec):
    """Tracked records and specifications the boundary rests on, each authenticated by ``parents`` or ``build``."""
    def rec(key, pr, root, run, name, digest, parents=()):
        return dict(id=key, kind='record', source=dict(pr=pr, root=root, run=run, record=name),
                    identity=dict(content_sha256=digest), parents=list(parents))
    pr45, pr43 = 'research_logs/pr45', 'research_logs/pr43'
    frozen = p['identities']['pr43_frozen_inputs']
    nested = reg.protocol()['parents']['pr43/' + '/'.join(S.NESTED)]
    return [
        rec('record.pr43.frozen_inputs', 'PR 43', pr43, frozen['run'], 'frozen_inputs', frozen['content_sha256']),
        rec('record.pr43.nested_references', 'PR 43', pr43, *S.NESTED, nested, ['record.pr43.frozen_inputs']),
        rec('record.pr45.final_upstream_inputs', 'PR 45', pr45, *B.UPSTREAM, ['record.pr43.frozen_inputs']),
        rec('record.pr45.predictive_seal', 'PR 45', pr45, op.RUN, 'predictive_seal', op.SEAL,
            ['record.pr45.final_upstream_inputs', 'record.pr43.nested_references']),
        rec('record.pr45.operating_landscape', 'PR 45', pr45, LANDSCAPE['run'], LANDSCAPE['record'],
            LANDSCAPE['content_sha256'], ['record.pr45.predictive_seal']),
        rec('record.pr45.baseline_specification', 'PR 45', pr45, F.STEP5C['run'], B.BASELINE, F.STEP5C['baseline'],
            ['chain.pr45']),
        rec('record.pr45.comparison_registration', 'PR 45', pr45, F.STEP5C['run'], B.REGISTRATION,
            F.STEP5C['registration'], ['record.pr45.baseline_specification', 'specification.pr45.comparison']),
        rec('record.pr45.full_population_fit', 'PR 45', pr45, COMMIT6['run'], F.FIT, COMMIT6['full_population_fit'],
            ['chain.pr45']),
        rec('record.pr45.artifact_freeze', 'PR 45', pr45, COMMIT6['run'], F.FREEZE, COMMIT6['artifact_freeze'],
            ['record.pr45.full_population_fit']),
        dict(id='specification.pr45.comparison', kind='specification',
             source=dict(pr='PR 45', path='research_logs/pr45/stage4_comparison_v1.json'),
             identity=dict(canonical_sha256=B.COMPARISON_SHA256, version=spec['governing_specification']['version']),
             parents=[]),
        dict(id='registration.pr46.stage_value_diagnostics', kind='specification',
             source=dict(pr='PR 46', path='research_logs/pr46/stage_value_diagnostics_v1.json'),
             identity=dict(canonical_sha256=REGISTRATION_SHA256, version=spec['version']),
             parents=['specification.pr45.comparison', 'record.pr45.comparison_registration']),
        dict(id='chain.pr45', kind='record_chain', source=dict(pr='PR 45', definition='arbiter_freeze.parents'),
             identity=dict(location='input_boundary.parents'), parents=[])]


def dependencies(p, spec, rows, replay, frontier, built):
    """The run's dependency manifest: identity, parents, requirement, Step 2A status and Step 2B reuse terms."""
    status = {'archive.landscape': frontier['status'], **{f'artifact.{arm}': a['status'] for arm, a in built.items()},
              **{f'sidecar.{rel}': state for rel, state in replay['sidecars'].items()}}
    out = [dict(entry, required=True, step2a=dict(status='verified'),
                step2b=dict(use='re-checked by read_boundary', missing='fail closed', changed=CHANGED),
                restricts=dict(step2b=['all'], later=['Commits 3-6'])) for entry in tracked(p, spec)]
    for row in rows:
        use, missing = STEP2B_USE.get(row['id'], ('not read', 'reported'))
        source = row['source']
        parent = (f"record.{source['pr'].lower().replace(' ', '')}.{source['record']}" if 'record' in source
                  else 'record.pr45.final_upstream_inputs')
        out.append(dict(id=row['id'], kind='file', source=source, identity=dict(path=row['path'], **row['identity']),
                        parents=[parent], required=row['blocking'],
                        step2a=dict(status=status.get(row['id'], 'verified' if row['present'] else 'absent'),
                                    via=row['role']),
                        step2b=dict(use=use, missing=missing, changed=CHANGED),
                        restricts=dict(step2b=row['step2b'], later=row['later'])))
    ids = {e['id'] for e in out}
    require(len(ids) == len(out) and all(set(e['parents']) <= ids for e in out), 'Dependency manifest parents')
    return out


def current_status(manifest, logs=None):
    """Re-check every dependency now. Changed content or a missing fail-closed dependency raises; a missing
    restricted dependency becomes a current restriction; anything else is reported. The record is never edited."""
    logs = Path(logs or reg.ROOT)
    where = lambda rel: logs / Path(rel).relative_to('research_logs/pr45') \
        if rel.startswith('research_logs/pr45/') else BANK / rel  # noqa: E731
    now, failures, restricted = {}, [], []
    for dep in manifest:
        kind, ident = dep['kind'], dep['identity']
        if kind == 'record':
            src = dep['source']
            root = logs if src['root'] == 'research_logs/pr45' else BANK / src['root']
            try:
                state = ('verified' if records.read_run_record(src['run'], src['record'], root=root)['content_sha256']
                         == ident['content_sha256'] else 'changed')
            except FileNotFoundError:
                state = 'absent'
        elif kind == 'specification':
            path = BANK / dep['source']['path']
            state = 'absent' if not path.is_file() else (
                'verified' if R.canonical(path) == ident['canonical_sha256'] else 'changed')
        elif kind == 'file':
            path = where(ident['path'])
            if not path.is_file():
                state = 'absent'
            elif 'sha256' in ident:
                state = 'verified' if sha256_file(path) == ident['sha256'] else 'changed'
            else:
                state = 'present: arrays checked on read' if dep['step2b']['use'].startswith('read') else \
                    'present: not re-authenticated (not read by Step 2B)'
        else:
            state = 'verified with its records'
        now[dep['id']] = state
        if state == 'changed':
            failures.append(f"{dep['id']}: changed since Step 2A")
        elif state == 'absent':
            if dep['step2b']['missing'] == 'fail closed':
                failures.append(f"{dep['id']}: missing")
            elif dep['step2b']['missing'] == 'restricted':
                restricted.extend(dep['restricts']['step2b'])
    require(not failures, 'Step 2A boundary no longer holds: ' + '; '.join(failures))
    newly = sorted(k for k, v in now.items() if v == 'absent' and
                   next(d for d in manifest if d['id'] == k)['step2a']['status'] not in ('absent',))
    return dict(status=now, restrictions=sorted(set(restricted)), newly_unavailable=newly)


# --------------------------------------------------------------------------- run
def check():
    """Every local input, what it restricts, and whether the run can start. Nothing is opened."""
    rows = local_inputs()
    for row in rows:
        mark = 'present' if row['present'] else ('MISSING (blocking)' if row['blocking'] else 'missing (restricts)')
        print(f"{mark:22s} {row['role']}: {row['path']}")
        if not row['present']:
            for text in row['step2b'] + row['later']:
                print(f"{'':22s}   restricts {text}")
    blocking = [r['path'] for r in rows if r['blocking'] and not r['present']]
    return rows, blocking


def build(p, timings):
    """All three content records, from one authenticated replay of every needed archive."""
    clock = perf_counter()
    rows = local_inputs()
    blocking = [r['path'] for r in rows if r['blocking'] and not r['present']]
    if blocking:
        raise FileNotFoundError('Required local inputs are missing; nothing was opened or written:\n  ' +
                                '\n  '.join(blocking))
    present = {r['path']: r['present'] for r in rows}
    spec = registration()
    held = current_status(tracked(p, spec))                    # every tracked record and specification, now
    require(all(v.startswith('verified') for v in held['status'].values()), 'Tracked dependencies')
    timings['parents_and_registration'] = perf_counter() - clock

    clock = perf_counter()
    tables, evidence, replay = producers(p)
    timings['producers'] = perf_counter() - clock
    clock = perf_counter()
    sealed, a = predictive.load(op.RUN)
    require(sealed['content_sha256'] == op.SEAL, 'Changed Commit 3 seal')
    timings['seal'] = perf_counter() - clock

    clock = perf_counter()
    fold = a['outer_fold']
    alignment = check_alignment(tables, a, sealed, p['upstream']['tables_sha256'], expected=EXPECTED)
    rate = F.router_rate(p)
    semantics = stream_semantics(a, sealed, fold)
    baseline = p['step5c'][B.BASELINE]['stage4']
    reference = adopted(a, fold, baseline)
    frontier, _ = landscape(present[f"research_logs/pr45/{LANDSCAPE['run']}/{LANDSCAPE['record']}.npz"])
    built = artifacts(p['commit6']['artifact_freeze'], rate, present)
    manifest = dependencies(p, spec, rows, replay, frontier, built)
    timings['checks_landscape_artifacts'] = perf_counter() - clock

    restricted = sorted({t for r in rows if not r['present'] for t in r['step2b']})
    bound = dict(seal=dict(record=f'{op.RUN}/predictive_seal', content_sha256=op.SEAL,
                           file=sealed['predictions']['file'], arrays=seal_keys(sealed, a)),
                 landscape=frontier)
    boundary = dict(
        step='PR 46 Commit 2 Step 2A', claim=CLAIM, parents=p['identities'],
        registration=dict(path='research_logs/pr46/stage_value_diagnostics_v1.json', id=spec['id'],
                          version=spec['version'], canonical_sha256=REGISTRATION_SHA256),
        population=dict(expected=EXPECTED, verified={k: evidence['population'][k] for k in sorted(EXPECTED)},
                        positive_rate=evidence['population']['train_positive_rate'],
                        source='training_side.draw_training_side(indices_only=True) inside verified_inputs; test rows '
                               'never bound'),
        producers=dict(upstream_run=evidence['upstream_run'], roles=evidence['roles'], replay=replay,
                       tables_sha256=evidence['tables_sha256'], feature_contracts=evidence['feature_contracts'],
                       block_cache_sha256=evidence['block_cache_sha256'], ebm_pairs=evidence['ebm_pairs'],
                       saga=evidence['saga'], columns=list(TABLE)),
        folds=alignment, lineage=lineage(a), base_rates=base_rates(tables, rate),
        calibration=calibration_structure(tables), production_thresholds=production_thresholds(p['frozen_inputs']),
        stage4=dict(streams=semantics, adopted=reference, voter_cuts=voter_cuts(sealed),
                    seal=dict(record=f'{op.RUN}/predictive_seal', content_sha256=op.SEAL,
                              replay='arbiter_predictive_report.load: registration, fit journal and accounting, every '
                                     'partition\'s selection replay (PR 43 nested archive), sealed tables and folds')),
        artifacts=built, bound=bound, dependencies=manifest,
        availability=dict(step2b_restricted=restricted,
                          step2b='complete' if not restricted else 'restricted: named diagnostics are insufficient '
                                 'evidence; the rest proceed'),
        reuse=dict(entry='feature_research.stage_value_inputs.read_boundary(RUN_ID)',
                   requires='The three content records unchanged (sidecars and content digests), the registration '
                            'canonical digest, every dependency re-checked by current_status and every bound array '
                            'digest-checked on read.',
                   extension='A later commit needing an input this run does not bind authenticates it in its own '
                             'run and names this run as its parent; this record is never edited.'),
        fits=FITS, replays=['final_upstream_inputs.verified_inputs (six producers, block cache hash, sidecars)',
                            'arbiter_predictive_report.load (Commit 3 seal)', 'arbiter_landscape.read (Step 4B)',
                            'arbiter_freeze.load (Commit 6 artifacts)'])
    return spec, tables, boundary


def run(verify=None, root=None):
    """Write (or with ``verify`` rebuild and compare) the three Step 2A content records."""
    root = Path(root or ROOT)
    timings, start = {}, perf_counter()
    p = parents()
    spec, tables, boundary = build(p, timings)
    if verify:
        run_id = verify
    else:
        current = records.start_run(commit=2, seeds={}, notebook=n.NOTEBOOK, root=root, code_files=CODE)
        run_id = current.run_id

    def checkpoint(name, body):
        if not verify:
            records.write_run_record(current, name, body)
        saved = records.read_run_record(run_id, name, root=root)
        require(saved['content_sha256'] == records.content_digest(body), name + ' replay mismatch')
        return saved['content_sha256']

    boundary_digest = checkpoint(BOUNDARY, boundary)
    inventory_digest = checkpoint(INVENTORY, inventory(tables, boundary))
    registered = checkpoint(REGISTERED, dict(
        registration=boundary['registration'],
        comparison=dict(id=B.comparison()['id'], version=spec['governing_specification']['version'],
                        canonical_sha256=B.COMPARISON_SHA256),
        baseline=dict(run=F.STEP5C['run'], baseline_specification=F.STEP5C['baseline'],
                      comparison_registration=F.STEP5C['registration']),
        input_boundary=boundary_digest, evidence_inventory=inventory_digest,
        diagnostics=sorted(spec['diagnostics']), added_conventions=[c['id'] for c in spec['added_conventions']],
        restricted=boundary['availability']['step2b_restricted'], tiers=sorted(spec['evidence_tier']),
        outcomes='No Step 2B diagnostic has been computed. Nothing here selects a candidate, cut or policy.',
        fits=FITS, handoff=dict(reader='feature_research.stage_value_inputs.read_boundary', run='this run')))
    if not verify:
        records.write_run_record(current, RUNTIME, dict(seconds=dict(timings, total=perf_counter() - start),
                                                        content=dict(input_boundary=boundary_digest,
                                                                     evidence_inventory=inventory_digest,
                                                                     diagnostic_registration=registered)))
    print(run_id, boundary_digest, inventory_digest, registered, f'{perf_counter() - start:.1f}s')
    return run_id


# --------------------------------------------------------------------------- Step 2B reader
@dataclass
class Boundary:
    """What Step 2B may read: authenticated records and digest-checked arrays, nothing reconstructed.

    ``recorded_restrictions`` come from the immutable Step 2A record; ``current`` holds this read's re-check of every
    dependency and the restrictions it adds. Step 2B applies their union and records both."""
    run_id: str
    records: Dict[str, Any]
    registration: Dict[str, Any]
    tables: Dict[str, pd.DataFrame]
    outer_fold: np.ndarray
    streams: Dict[str, Dict[str, np.ndarray]]
    inner: Dict[int, Dict[str, np.ndarray]]
    landscape: Optional[Dict[str, np.ndarray]] = None
    recorded_restrictions: list = field(default_factory=list)
    current: Dict[str, Any] = field(default_factory=dict)

    @property
    def boundary(self):
        return self.records[BOUNDARY]

    @property
    def restrictions(self):
        return sorted(set(self.recorded_restrictions) | set(self.current.get('restrictions', [])))


def _arrays(path, bound):
    """The bound arrays of one archive, each checked against the digest Step 2A recorded."""
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for key, spec in bound.items():
            value = z[spec['source']]
            require(n._array_digest(value) == spec['sha256'], 'Bound array changed: ' + key)
            out[key] = value
    return out


def read_boundary(run_id, root=None, logs=None):
    """Step 2B entry point: the Step 2A records, the registration and the bound arrays, all authenticated now."""
    root, logs = Path(root or ROOT), Path(logs or reg.ROOT)
    recs = {name: records.read_run_record(run_id, name, root=root) for name in CONTENT}
    linked = recs[REGISTERED]
    require(linked['input_boundary'] == recs[BOUNDARY]['content_sha256'] and
            linked['evidence_inventory'] == recs[INVENTORY]['content_sha256'], 'Step 2A record chain')
    spec = registration()
    require(linked['registration']['canonical_sha256'] == REGISTRATION_SHA256, 'Step 2A registration identity')
    b = recs[BOUNDARY]
    current = current_status(b['dependencies'], logs)           # fails closed before any array is read
    bound = b['bound']
    seal_run = bound['seal']['record'].split('/')[0]
    a = _arrays(logs / seal_run / bound['seal']['file'], bound['seal']['arrays'])
    fold = a['outer_fold']
    tables = {}
    for arm in ARMS:
        tables[arm] = pd.DataFrame({c: a['y' if c == 'y' else f'{arm}.{c}'] for c in TABLE}, index=a['row_id'])
        require(n._digest(tables[arm]) == b['producers']['tables_sha256'][arm], 'Bound table ' + arm)
    streams = {}
    for arm, names in STREAMS.items():
        for name in names:
            streams[f'{arm}.{name}'] = {}
            for c in b['stage4']['streams'][f'{arm}.{name}']['columns']:
                parts = [a[f'{arm}.{k}.{name}.outer.{c}'] for k in range(5)]
                pooled = np.empty((len(fold),) + parts[0].shape[1:], parts[0].dtype)
                for k, v in enumerate(parts):
                    pooled[fold == k] = v
                streams[f'{arm}.{name}'][c] = pooled
    inner = {k: {**{part: a[f'inner_{part}.{k}'] for part in ('row', 'label', 'fold')},
                 **{arm: a[f'{arm}.{k}.{land.REFERENCE[arm]}.inner.decision'] for arm in ARMS}} for k in range(5)}
    frontier, scape = None, bound['landscape']
    if scape['status'] == 'verified' and current['status'].get('archive.landscape', '').startswith('present'):
        frontier = _arrays(logs / scape['record'].split('/')[0] / scape['file'], scape['arrays'])
    return Boundary(run_id=run_id, records=recs, registration=spec, tables=tables, outer_fold=fold, streams=streams,
                    inner=inner, landscape=frontier,
                    recorded_restrictions=list(b['availability']['step2b_restricted']), current=current)


def summary(view, root=None):
    """Machine-readable view of a read: recorded Step 2A status kept apart from current status."""
    b = view.boundary
    out = dict(run_id=view.run_id, content={name: view.records[name]['content_sha256'] for name in CONTENT},
               registration=REGISTRATION_SHA256, fits=b['fits'],
               producer_receipt_reproduced=b['producers']['replay']['receipt']['reproduced'],
               adopted_effective_recall={arm: v['effective_recall'] for arm, v in b['stage4']['adopted'].items()},
               new_row_rate=b['base_rates']['new_rows']['rate'],
               recorded=dict(step2b_restricted=view.recorded_restrictions,
                             status={d['id']: d['step2a']['status'] for d in b['dependencies']}),
               current=dict(view.current, landscape_arrays=None if view.landscape is None else len(view.landscape)),
               effective_restrictions=view.restrictions,
               tables={arm: list(t.shape) for arm, t in view.tables.items()}, streams=len(view.streams))
    try:
        out['runtime_seconds'] = records.read_run_record(view.run_id, RUNTIME, root=Path(root or ROOT))['seconds']
    except FileNotFoundError:
        out['runtime_seconds'] = None
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check', action='store_true', help='List local inputs and restrictions; open nothing')
    cli.add_argument('--run', action='store_true', help='Authenticate the inputs and register Step 2B')
    cli.add_argument('--verify', metavar='RUN_ID', help='Repeat the authentication; reproduce all content digests')
    cli.add_argument('--read', metavar='RUN_ID', help='Read the boundary as Step 2B will')
    args = cli.parse_args()
    if args.check:
        _, gaps = check()
        if gaps:
            raise SystemExit(f'{len(gaps)} blocking input(s) missing; nothing was opened.')
        print('All blocking inputs are present.')
    elif args.run or args.verify:
        run(args.verify)
    elif args.read:
        print(json.dumps(summary(read_boundary(args.read)), sort_keys=True))
    else:
        cli.print_help()
