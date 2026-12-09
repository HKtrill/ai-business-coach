"""PR 46 Step 5B. Register, execute once, or replay exact-policy transfer and freeze."""
import argparse
import hashlib
import json
import warnings
from io import BytesIO
from time import perf_counter
from zipfile import BadZipFile, ZipFile

import joblib
import numpy as np
import pandas as pd

from feature_research import arbiter_freeze as F, reliability_registration as RG
from feature_research import review_reliability as RR, training_side
from shared.stage4 import full_coverage as serving

S, T, V, rr, require = F.S, F.T, RG.V, F.records, F.require
ROOT, LOGS, BANK = RG.ROOT, RG.PR45, F.BANK
STEP5A = 'c5_20261208_030307'
PINS = {
    'outer_selection': ('974727a2289886362b409cd376688a83916f8fa2c875faecd9624b7d76993b30',
                        '61d8573e17244d0e48e256cf43c9562964d4e8da1c6dd2c3d85834b41efc528e'),
    'exact_policy_handoff': ('6a97f214ae5ac720bfcdf7d2af492a4e4189d0b6447e414d65549c6fa3202fe5',
                             '44e8a9367e13f775dde1707971a9be518938fb9eaa59cda3470f992182841808')}
FULL = 'c6_20261202_230202'
FREEZE_PIN = 'c7c45d21d041360b599a9875f7d8c826e1c96de6cc9bd998bf8576162a795666'
CODE = ('feature_research/exact_policy_freeze.py', 'shared/stage4/full_coverage.py',
        'feature_research/arbiter_transfer.py', 'feature_research/arbiter_freeze.py',
        'feature_research/arbiter_selection.py', 'feature_research/review_reliability.py',
        'feature_research/stage4_holdout.py', 'feature_research/stage_value_inputs.py')
PLAN, LOCKS, SCORES, RESULT = 'exact_policy_plan', 'exact_transfer_locks', 'exact_transfer_scores', 'exact_freeze'
digest = F.n._array_digest


def accepted(root=ROOT):
    result = []
    for name, (content, raw) in PINS.items():
        record = F.B.read(STEP5A, name, content, root)
        require(F.sha256_file(root / STEP5A / (name + '.json')) == raw and
                record['run']['run_id'] == STEP5A, 'Authoritative Windows file: ' + name)
        result.append(record)
    sel, hand = result
    require(hand['selection'] == sel['content_sha256'] and all(
        row['selected'] == sel['arms'][arm]['selected'] for arm, row in hand['arms'].items()), 'Step 5A lineage')
    return sel, hand


def historic():
    sel, hand = accepted()
    for stage in ('step2a', 'step2b', 'step3b', 'step4a', 'step4b'):
        pins = sel['parents'][stage]
        for name, pin in pins.items():
            if name != 'run':
                F.B.read(pins['run'], name, pin, ROOT)
    three_a = sel['parents']['step3a']
    F.B.read(three_a['run'], RG.P.NAME, three_a['content_sha256'], ROOT)
    for name, parent in sel['parents']['pr45'].items():
        F.B.read(parent['run'], name, parent['content_sha256'])
    contract = F.B.read(sel['parents']['step4a']['run'], 'raw_stage3_contract',
                        sel['parents']['step4a']['raw_stage3_contract'], ROOT)
    require(contract['status'] == 'passed' and all(contract['producer'][k] == v
                for k, v in hand['raw_contract']['producer'].items()) and
            contract['checks']['oof_alignment']['sha256'] == hand['raw_contract']['bound']['glass.stage3_raw'], 'Raw contract')
    old = {}
    for name in ('transfer_locks', 'transfer_evaluation', 'step5b_handoff'):
        run, pin = F.B.STEP5B[name]
        old[name] = F.B.read(run, name, pin)
    require(old['transfer_evaluation']['transfer_locks'] == old['transfer_locks']['content_sha256'] and
            old['step5b_handoff']['transfer_evaluation'] == old['transfer_evaluation']['content_sha256'] ==
            F.B.STEP5B['transfer_evaluation'][1], 'Historical transfer chain')
    freeze = F.B.read(FULL, F.FREEZE, FREEZE_PIN)
    fit = F.B.read(FULL, F.FIT, freeze['full_population_fit']['content_sha256'])
    history = T.hold.verify(T.HISTORY['glass'], 'glass')
    require(history['content_sha256'] == old['transfer_locks']['arms']['glass']['source'], 'PR43 fitting pool')
    r5 = F.B.read(RG.R5_PLAN['run'], 'r5_plan', RG.R5_PLAN['content_sha256'], RG.f10.ROOT)
    settings = r5['binding']['settings']['EBM']
    require(settings['artifact_sha256'] == contract['producer']['sha256'] and
            settings['params'] == history['settings']['stage3'] and
            r5['binding']['contracts']['baseline']['features'] == history['settings']['features'],
            'PR43 raw EBM producer configuration and ordered feature contract')
    return sel, hand, contract, old, freeze, fit, history


def meta_identity(selected, fit, pool, evaluation):
    full, local = fit['specification'], pool['specification']
    require(selected['architecture'] == 'blackbox.meta' and selected['policy'] == 'full coverage' and
            selected['review_locks'] is None and selected['cuts'] == [fit['locks']['native']['cut']] * 5 and
            fit['locks']['native'] == pool['locks']['pool']['native'] == dict(kind='native', cut=.5) and
            selected['score_contract'] == {'native': 'raw Meta score'} and
            full['procedure'] == local['procedure'] == 'searched Meta-XGBoost' and
            full['chosen'] == local['chosen'] and full['params'] == local['params'] and
            full['features'] == list(F.STAGE4_FEATURES) and full['nested_choices'] == local['nested_choices'] and
            full['matches']['nested'] == local['matched_outer_partitions'] == [] and
            evaluation['scope'] == local and evaluation['status'] == 'inconclusive', 'Native Meta scope mismatch')
    return dict(full_choice=full['chosen'], pool_choice=local['chosen'], parameters=full['params'],
                inputs=full['features'], score=full['score'], cut=fit['locks']['native'], review=None,
                nested_choices=full['nested_choices'], matched_outer_partitions=full['matches']['nested'],
                historical_transfer=evaluation['status'], reason=evaluation['reason'],
                local_native_locks=[v['native'] for v in pool['locks']['local']],
                scope='Same selected configuration and native lock; separately fitted pool and full models.')


def plan(parents):
    sel, hand, contract, old, freeze, fit, history = parents
    protocol = F.reg.protocol()
    F.B.comparison()
    registration = RG.registration()
    require(RG.governing(registration) == sel['governing'], 'Governing registrations')
    rules = S.rules()['transfer']
    pool = old['transfer_locks']['arms']['blackbox']
    native = old['transfer_evaluation']['results']['blackbox']['native']
    upstream = F.B.read(*F.B.UPSTREAM)
    cache_root = F.n.LOGS / 'holdout_cache/glass'
    paths = dict(pool=[(LOGS / F.op.RUN / 'nested_predictions.npz'), LOGS / S.HISTORY_RUN / 'transfer_locks.npz',
                       *(cache_root / f"stage3_{v['producer']}" / name for v in history['ledger']['stage3']
                         for name in ('receipt.json', 'scores.npz'))],
                 freeze_glass=[BANK / contract['producer']['path'], LOGS / FULL / 'full_population_fit.npz'],
                 freeze_meta=[BANK / freeze['artifacts']['blackbox']['path']])
    identity = meta_identity(hand['arms']['blackbox']['selected'], fit['arms']['blackbox'], pool, native)
    return dict(step5a=dict(run=STEP5A, pins=PINS), governing=sel['governing'], population=sel['population'],
                reviewers='All rows issued; no reviewer, review threshold or confidence gate.',
                historical=dict(run=S.HISTORY_RUN, spent=['glass.formula', 'blackbox.meta'],
                                records={k: v['content_sha256'] for k, v in old.items()},
                                formula=old['transfer_evaluation']['results']['glass']['native']['status'],
                                meta=identity), raw_contract=contract['content_sha256'],
                glass=dict(procedure='glass.B', member='stage3_raw', producer=contract['producer'],
                           stream=contract['checks']['oof_alignment']['sha256'], sensitivity=1, full_selections=1,
                           rule='Fixed accepted member. Largest observed cut meeting local native formula recall; '
                                'keep score ties whole. Pool/full targets use archived inner OOF formula decisions; '
                                'replicas use their archived validation decisions on that Stage 3 validation fold.',
                           sources=[S.HISTORY_RUN + '/transfer_locks.npz', FULL + '/full_population_fit.npz'],
                           cache=dict(run=T.HISTORY['glass'], record=history['content_sha256'], split=history['split'],
                                      binding=history['binding'], stage3=history['ledger']['stage3'],
                                      settings=history['settings']['stage3'], features=history['settings']['features']),
                           cells='Raw upstream full or mean of five raw replicas. Stage 4 is identity on each, '
                                 'so the two arbiter columns coincide. Compare learned cuts separately.',
                           clearance='Record sensitivity for the tested raw procedure and pool lock. A different '
                                     'full-population cut has no exact-lock clearance from this experiment.',
                           freeze='One matched cut on all ordered OOF rows independent of transfer outcomes.'),
                blackbox=dict(procedure='blackbox.meta', sensitivity=0, full_selections=0,
                              reuse=freeze['artifacts']['blackbox'], freeze_parent=FREEZE_PIN,
                              fit_parent=fit['content_sha256']),
                upstream_receipt=dict(run=F.B.UPSTREAM[0], content_sha256=F.B.UPSTREAM[2],
                                      roles=upstream['roles'], ordered_tables=upstream['tables_sha256']),
                archive_paths={k: [path.relative_to(BANK).as_posix() for path in v] for k, v in paths.items()},
                full_population_inputs=dict(readers=['stage_value_inputs.producers', 'arbiter_freeze.tables'],
                                            columns=list(V.TABLE), raw_stream='glass.stage3_raw'),
                execution_scope='Full-coverage Stage 4 decisions on caller-aligned upstream outputs',
                readiness='Authenticate both freeze paths and the raw sensitivity inputs before the single spend. '
                          'A dependency-blocked run seals its preflight disposition without taking the allocation.',
                own_recall='Full-refit held-out effective recall must reach the same B full-coverage classifier '
                           'at its independently applied locked pool cut minus 0.02 for deployment validation.',
                criteria=protocol['transfer'], assessment=rules['assessment'],
                allocation=dict(seconds_per_arm=7200, estimator_fits=0, upstream_fits=0,
                                seeds=dict(split=4305, bootstrap=4504), replicates=12000),
                stops='Missing dependencies block the affected operation; missing required cells are inconclusive. '
                      'Authentication failures stop execution. No replacement or second allocation.',
                implementation=F.records.code_identity(code_files=CODE)['files_sha256_lf'])


def member(run, name, record, key):
    with np.load(LOGS / run / (name + '.npz'), allow_pickle=False) as z:
        value = z[key]
    require(digest(value) == record['arrays'][key]['sha256'], name + ': ' + key)
    return value


def match(raw, y, reference):
    raw, y, reference = np.asarray(raw), np.asarray(y), np.asarray(reference)
    require(raw.shape == y.shape == reference.shape and np.isin(reference, (0, 1)).all() and
            np.isfinite(raw).all() and ((0 <= raw) & (raw <= 1)).all(), 'Invalid raw or reference stream')
    return RR.matched_on(raw, y, reference, np.ones(len(y), bool))


def raw_reader(history, entry, held_count):
    """Authenticate opaque ZIP bytes. Decode only the requested NPY segment after checking its header."""
    k = entry['producer']
    path = F.n.LOGS / 'holdout_cache/glass' / f'stage3_{k}'
    receipt = json.loads((path / 'receipt.json').read_bytes())
    pin = receipt.pop('digest')
    require(T.hold.digest(receipt) == pin == entry['checkpoint'] and receipt['binding'] == history['binding']
            and receipt['stage'] == 'stage3' and receipt['fold'] == k, 'Raw cache receipt')
    blob = (path / 'scores.npz').read_bytes()
    require(hashlib.sha256(blob).hexdigest() == receipt['archive'], 'Raw cache bytes')
    count = entry['validation_rows']
    total = count + held_count

    def segment(archive, name, offset, size):
        with archive.open(name) as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError('Unsupported raw cache NPY header')
            require(shape == (total,) and dtype.kind == 'f' and
                    archive.getinfo(name).file_size == stream.tell() + total * dtype.itemsize, 'Raw member layout')
            stream.seek(offset * dtype.itemsize, 1)
            return np.frombuffer(stream.read(size * dtype.itemsize), dtype=dtype, count=size)

    def read(offset, size):
        with ZipFile(BytesIO(blob)) as archive:
            names = [n for n in archive.namelist() if n in ('raw.npy', 'stage3_raw.npy')]
            require(names and len(set(names)) == len(names), 'Missing or duplicate raw EBM cache member')
            values = [segment(archive, name, offset, size) for name in names]
        raw = values[0]
        require(all(np.array_equal(raw, v) for v in values[1:]) and np.isfinite(raw).all() and
                ((0 <= raw) & (raw <= 1)).all(), 'Invalid or inconsistent raw cache segment')
        return raw

    # For the full refit count is zero: only metadata is decoded on the fitting side.
    return read(0, count), lambda: read(count, held_count)


def pool_inputs(history):
    _, y, held, release = T.transfer_split()
    fold = F.n.FoldPlan.build(y, 5, 42).fold_id
    require(digest(fold) == history['folds']['stage3'], 'Stage 3 pool folds')
    for field, index in [('fit_ids', y.index), ('holdout_ids', held)]:
        require(digest(pd.util.hash_pandas_object(index).to_numpy()) == history['split'][field], field)
    take, readers = np.empty(len(y)), {}
    for entry in history['ledger']['stage3']:
        k = entry['producer']
        at = fold == k
        require(k not in readers and entry['validation_rows'] == int(at.sum()) and
                entry['holdout_rows'] == len(held), 'Raw OOF alignment')
        take[at], readers[k] = raw_reader(history, entry, len(held))
    require(set(readers) == {-1, 0, 1, 2, 3, 4}, 'Raw producer inventory')

    def held_scores():
        return readers[-1](), [(k, readers[k]()) for k in range(5)]

    return y.to_numpy(), fold, take, held_scores, release


def pool_locks(y, fold, raw, historical, references=None):
    def calls(key):
        return references[key] if references is not None else member(S.HISTORY_RUN, S.LOCKS, historical, key)
    pool = match(raw, y, calls('glass.inner.decision'))
    local = [match(raw[fold == k], y[fold == k], calls(f'glass.validation.{k}.decision')) for k in range(5)]
    return dict(pool=pool, local=local, producer='PR43 isolated raw EBM', operation='identity, >= cut',
                review=None, fallback='historical native formula, reference only')


def actions(full, replicas, locks):
    average = np.mean([raw for _, raw in sorted(replicas)], axis=0)
    values = {'full.full': full, 'full.average': full, 'average.average': average, 'average.full': average}
    scores = dict(raw_full=full, raw_average=average, own_full_coverage=V.apply_cut(full, locks['pool']))
    for name, value in values.items():
        scores[name] = V.apply_cut(value, locks['pool'])
    for k, lock in enumerate(locks['local']):
        scores[f'fold{k}.local'] = V.apply_cut(full, lock)
        scores[f'fold{k}.joint_reference'] = V.apply_cut(average, lock)
    return scores


def assessment(y, scores):
    pairs = [('average.full', 'full.full'), ('average.average', 'full.average'), ('full.average', 'full.full'),
             ('average.average', 'average.full'), ('average.average', 'full.full')]
    for k in range(5):
        pairs.extend([(f'fold{k}.local', 'full.full'), (f'fold{k}.joint_reference', 'full.full')])
    calls = {k: (v, np.ones(len(y), bool)) for k, v in scores.items() if not k.startswith('raw_') and k != 'own_full_coverage'}
    report = T.transfer_statistics(y, calls, pairs)
    for contrast in report['contrasts'].values():
        for field in ('delta', 'lower', 'upper'):
            contrast[field] = contrast[field].tolist()
    positive = np.asarray(y) == 1
    require(positive.any(), 'Undefined own full-coverage recall')
    reference = float(scores['own_full_coverage'][positive].mean())
    observed = report['cells']['full.full']['effective_recall']
    report['own_recall'] = dict(reference=reference, observed=observed, floor=reference - .02,
                                policy='raw B at its sealed pool cut on full-refit scores, every row issued',
                                met=observed >= reference - .02)
    return report


def raw_artifact(upstream, table, registration):
    source = BANK / upstream['path']
    blob = source.read_bytes()
    require(len(blob) == upstream['bytes'] and hashlib.sha256(blob).hexdigest() == upstream['sha256'],
            'Raw EBM producer')
    ebm = joblib.load(BytesIO(blob))
    raw = table.stage3_raw.to_numpy(float)
    require(digest(raw) == registration['glass']['stream'] and
            np.array_equal(raw, ebm.oof['proba']) and list(table.index) == list(ebm.index_train) and
            np.array_equal(table.y, ebm.y_train), 'Ordered raw OOF evidence')
    require(callable(ebm.refit['serving_model'].predict_proba_raw), 'Raw new-row producer')
    return ebm


def meta_artifact(upstream, spec, rate, table_digest):
    arm, inputs = 'blackbox', list(serving.INPUTS)
    art = F.load(BANK / upstream['path'], upstream['sha256'])
    require(art['run'] == FULL and art['arm'] == arm and art['training']['upstream_table_sha256'] ==
            table_digest and art['inputs'] == inputs and art['contract'] == F.CONTRACT
            and art['router_base_rate'] == rate and art['score'] == spec['specification']['score']
            and art['predictor']['features'] == spec['specification']['features']
            and art['predictor']['params'] == spec['specification']['params'] and art['locks'] == spec['locks']
            and art['schema'] == F.SCHEMA and art['predictor']['kind'] == 'meta_xgb'
            and art['adopted_policy'] == 'native' and art['status'] == upstream['status'], 'Meta reuse contract')
    return art


def freeze_arm(arm, table, parents, registration, folder, replay, prepared=None):
    sel, hand, contract, _, freeze, fit, _ = parents
    pop = sel['population']
    require(tuple(table.columns) == V.TABLE and len(table) == pop['train_rows'] and
            int(table.y.sum()) == pop['train_positives'] and F.n._digest(table) == fit['population']['tables_sha256'][arm], 'Full-population alignment')
    rate = pop['train_positives'] / pop['train_rows']
    inputs = list(serving.INPUTS)
    fixture = table.loc[:, inputs].iloc[:16].copy()
    # A Stage 4 contract fixture: an uncertain new-row router returns the full-population rate.
    fixture['route'] = 'uncertain'
    fixture['router_score'] = fixture['router_base_rate'] = rate
    art, trace = None, None
    if arm == 'glass':
        upstream = contract['producer']
        ebm = prepared['raw_ebm'] if prepared is not None else raw_artifact(upstream, table, registration)
        raw = table.stage3_raw.to_numpy(float)
        reference = prepared['full_reference'] if prepared is not None else member(FULL, F.FIT, fit, 'glass.inner.decision')
        receipt = match(raw, table.y.to_numpy(), reference)
        if receipt['status'] != 'attained':
            return dict(status='blocked', reason=receipt, executable=False)
        cut = receipt['cut']
        inputs.append('stage3_raw')
        if prepared is not None:
            X = prepared['fixture']
        else:
            side = training_side.draw_training_side(verbose=False, indices_only=True)
            require(all(side.identities[k] == v for k, v in pop.items()), 'Fixture population')
            X = side.X_train.loc[fixture.index, contract['columns']]
        model = ebm.refit['serving_model']
        fixture['stage3_raw'] = RR.raw_scores(model, X, contract['columns'])
        expected = fixture.stage3_raw.to_numpy()
        trace, _ = RG.raw_trace(model, X, expected, n=len(X))
        require(trace['passed'], 'Same-batch EBM trace')
        selection = dict(scope='all training OOF', receipt=receipt, raw=digest(raw), reference=digest(reference))
    else:
        upstream = freeze['artifacts'][arm]
        spec = fit['arms'][arm]
        art = (prepared['native_meta'] if prepared is not None else
               meta_artifact(upstream, spec, rate, fit['population']['tables_sha256'][arm]))
        cut = art['locks']['native']['cut']
        frame = F.score(art, table)
        issued, retained = S.act(arm, frame, art['locks']['native'], 'native')
        native_actions = dict(decision=digest(issued.astype('i1')), retained=digest(retained))
        require(digest(frame['ranking']) == spec['full_scores']['ranking'] and
                native_actions == spec['in_sample_actions']['native'],
                'Reloaded Meta scores and actions')
        expected = F.score(art, fixture, new_rows=True)['ranking']
        selection = dict(scope='PR45 full-training artifact reused', specification=spec['specification'])

    selected = hand['arms'][arm]['selected']
    policy = dict(schema='pr46_full_coverage/1', architecture=selected['architecture'], inputs=inputs, cut=cut,
                  score='stage3_raw' if arm == 'glass' else art['score'], review=None, router_base_rate=rate,
                  model={k: upstream[k] for k in ('path', 'bytes', 'sha256')},
                  source=selection, selection_parent=sel['content_sha256'])
    path = folder / (arm + '_full_coverage.json')
    payload = (json.dumps(policy, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
    if not replay:
        with path.open('xb') as out:
            out.write(payload)
    stored = path.read_bytes()
    require(stored == payload, 'Frozen policy identity')
    loaded, loaded_model = serving.load(path, hashlib.sha256(payload).hexdigest(), BANK)
    if arm == 'glass':
        fixture['stage3_raw'] = RR.raw_scores(loaded_model.refit['serving_model'], X, contract['columns'])
    scored = serving.score(loaded, fixture, loaded_model if arm == 'blackbox' else None)
    target = np.zeros(len(fixture), 'i1') if cut is None else (expected >= cut).astype('i1')
    require(np.array_equal(scored.score, expected) and np.array_equal(scored.decision, target) and
            scored.retained.all() and scored.index.equals(fixture.index), 'Ordinary scoring parity')
    return dict(status='frozen', policy=path.name, sha256=hashlib.sha256(stored).hexdigest(), model=policy['model'],
                cut=cut, selection=selection, executable=True, fixture=dict(scope='Stage 4 scoring on caller-aligned upstream outputs from a training-side fixture',
                rows=len(scored), inputs=F.n._digest(fixture), scores=digest(expected), decisions=digest(target),
                coverage=1, same_batch_trace=trace))


def checkpoint(current, name, body, replay):
    if not replay:
        rr.write_run_record(current, name, body)
    saved = rr.read_run_record(current.run_id, name, root=current.root)
    require(saved['run']['run_id'] == current.run_id and saved['content_sha256'] == rr.content_digest(body),
            name + ' differs on replay')
    return saved['content_sha256']


def readiness(parents, body):
    """Authenticate dependencies only. Return reusable fitting-side inputs; no cut or held-out value is computed."""
    sel, _, contract, old, freeze, fit, history = parents
    data, errors = {}, {}
    inventory = {group: {path: (BANK / path).is_file() for path in paths}
                 for group, paths in body['archive_paths'].items()}
    upstream = F.B.read(*F.B.UPSTREAM)
    producer_files = {k: (BANK / v['path']).is_file() for k, v in upstream['roles'].items()}
    method = 'producers' if all(producer_files.values()) else 'sealed tables'
    def check(key, read):
        try:
            data[key] = read()
        except (OSError, BadZipFile, EOFError, ValueError, KeyError, RuntimeError) as exc:
            errors[key] = dict(type=type(exc).__name__, detail=missing(exc))

    def tables():
        frames = V.producers(dict(upstream=upstream))[0] if method == 'producers' else F.tables(upstream)
        for arm, frame in frames.items():
            require(tuple(frame.columns) == V.TABLE and F.n._digest(frame) ==
                    fit['population']['tables_sha256'][arm], 'PR45 ordered table ' + arm)
        return frames

    check('tables', tables)
    check('pool', lambda: pool_inputs(history))
    keys = ['glass.inner.decision', *(f'glass.validation.{k}.decision' for k in range(5))]
    check('pool_references', lambda: {k: member(S.HISTORY_RUN, S.LOCKS, old['transfer_locks'], k) for k in keys})
    check('full_reference', lambda: member(FULL, F.FIT, fit, 'glass.inner.decision'))
    rate = sel['population']['train_positives'] / sel['population']['train_rows']
    check('native_meta', lambda: meta_artifact(freeze['artifacts']['blackbox'], fit['arms']['blackbox'], rate,
                                              fit['population']['tables_sha256']['blackbox']))
    if 'tables' in data:
        check('raw_ebm', lambda: raw_artifact(contract['producer'], data['tables']['glass'], body))
        def fixture_rows():
            side = training_side.draw_training_side(verbose=False, indices_only=True)
            require(all(side.identities[k] == v for k, v in sel['population'].items()), 'Fixture population')
            return side.X_train.loc[data['tables']['glass'].index[:16], contract['columns']]
        check('fixture', fixture_rows)
    else:
        check('raw_producer_pin', lambda: F.verify_pin(F.PinnedFile(**contract['producer']), BANK))
    report = dict(plan=rr.content_digest(body), available=inventory, producer_files=producer_files,
                  table_reader=method, checked=sorted(data), errors=errors, ready=not errors)
    return report, data


def register():
    parents = historic()
    body = plan(parents)
    current = rr.start_run(commit=5, seeds=dict(split=4305, bootstrap=4504), notebook=F.n.NOTEBOOK,
                           root=ROOT, code_files=CODE)
    checkpoint(current, PLAN, body, False)
    report, _ = readiness(parents, body)
    checkpoint(current, 'exact_preflight', report, False)
    print(current.run_id)
    return current.run_id


def missing(exc):
    path = str(getattr(exc, 'filename', None) or str(exc)).replace('\\', '/')
    return path.removeprefix(BANK.as_posix() + '/')


def transfer(parents, current, replay, deadline, prepared=None):
    historical = parents[-1]
    old = parents[3]['transfer_locks']
    try:
        y, fold, raw, held_scores, release = prepared['pool'] if prepared is not None else pool_inputs(historical)
        locks = pool_locks(y, fold, raw, old, prepared['pool_references'] if prepared is not None else None)
    except FileNotFoundError as exc:
        # Portable dependency identity (including individual producer checkpoints).
        reason = missing(exc)
        locks = dict(status='blocked', reason=reason)
    parent = checkpoint(current, LOCKS, dict(plan=current.run_id, plan_digest=rr.read_run_record(
        current.run_id, PLAN, root=current.root)['content_sha256'], locks=locks), replay)
    if 'status' in locks:
        return dict(**locks, lock_record=parent)
    if any(l['status'] != 'attained' for l in [locks['pool'], *locks['local']]):
        return dict(status='inconclusive', reason='A required fitting-local cut is unavailable', locks=locks)
    deadline('before held-out scoring')
    try:
        full, replicas = held_scores()
    except FileNotFoundError as exc:
        return dict(status='inconclusive', reason=missing(exc), lock_record=parent,
                    pool=locks['pool'], local=locks['local'])
    streams = actions(full, replicas, locks)
    manifest = F.land._manifest(streams)
    F.land._archive(current.folder, 'exact_transfer_scores.npz', streams, manifest, not replay)
    # The receipt and archive are both authenticated before the outcome accessor can be called.
    seal = checkpoint(current, SCORES, dict(locks=parent, rows=historical['split']['holdout_ids'],
                                            arrays=manifest), replay)
    deadline('before release of held-out labels')
    report = assessment(release(), streams)
    return dict(report, pool=locks['pool'], local=locks['local'], seal=seal,
                scope='Isolated PR43 raw EBM upstream and the registered pool/replica matched-cut procedure')


def execute(run_id, replay=False):
    parents = historic()
    registration = plan(parents)
    saved = rr.read_run_record(run_id, PLAN, root=ROOT)
    require(saved['run']['run_id'] == run_id and saved['content_sha256'] == rr.content_digest(registration),
            'Execution differs from registered plan')
    preflight = rr.read_run_record(run_id, 'exact_preflight', root=ROOT)
    require(preflight['plan'] == saved['content_sha256'], 'Preflight plan')
    meta = saved['run']
    current = rr.Run(run_id, 5, meta['notebook'], saved['seeds'], meta['started_utc'], saved['code'],
                     saved['environment'], ROOT, [PLAN])
    # Recheck at execution even when the earlier registration passed. A blocked receipt finalizes
    # this run without a spend; a later registration can use repaired inputs until a real spend exists.
    ready_name = 'execution_readiness'
    if replay:
        receipt = rr.read_run_record(run_id, ready_name, root=ROOT)
        require(receipt['plan'] == saved['content_sha256'], 'Readiness plan')
        if not receipt['ready']:
            return finish_blocked(current, receipt, True)
    report, prepared = readiness(parents, registration)
    checkpoint(current, ready_name, report, replay)
    if not report['ready']:
        return finish_blocked(current, report, replay)
    if not replay:
        # One spend for this accepted selection even if two plan records are created concurrently.
        with (ROOT / ('allocation_' + STEP5A + '.txt')).open('x', encoding='ascii') as token:
            token.write(run_id + '\n')
    else:
        require((ROOT / ('allocation_' + STEP5A + '.txt')).read_text().strip() == run_id, 'Allocation receipt')
    try:
        return adjudicate(parents, registration, preflight, saved, current, replay, prepared)
    except Exception as exc:
        if not replay:
            checkpoint(current, 'execution_failure', dict(plan=saved['content_sha256'],
                       completed_records=list(current.written), error=type(exc).__name__, detail=str(exc)), False)
        raise


def finish_blocked(current, receipt, replay):
    require(receipt['errors'] and not receipt['ready'], 'Missing blocked evidence')
    arms = {arm: dict(transfer=dict(status='blocked' if arm == 'glass' else 'inconclusive'),
                      freeze=dict(status='blocked'), executability=False, deployment_validated=False)
            for arm in ('glass', 'blackbox')}
    body = dict(status='dependency preflight blocked combined execution', arms=arms,
                readiness=rr.content_digest(receipt), errors=receipt['errors'], sensitivity_spent=False,
                estimator_fits=0, upstream_fits=0)
    checkpoint(current, RESULT, body, replay)
    print(current.run_id)
    return current.run_id


def adjudicate(parents, registration, preflight, saved, current, replay, prepared):
    run_id = current.run_id
    prior = rr.read_run_record(run_id, RESULT, root=ROOT) if replay else None
    hand = parents[1]
    output, tables = {}, prepared['tables']
    for arm in ('glass', 'blackbox'):
        start = perf_counter()

        stop_at = None
        previous = prior['arms'][arm]['runtime'] if replay else None

        def deadline(point):
            nonlocal stop_at
            if ((previous and previous['timeout_at'] == point) or
                    (not replay and perf_counter() - start >= registration['allocation']['seconds_per_arm'])):
                stop_at = point
                raise TimeoutError('Two-hour arm allocation exhausted at ' + point)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            experiment = dict(status='inconclusive', scope=registration['historical']['meta'])
            if arm == 'glass':
                try:
                    experiment = transfer(parents, current, replay, deadline, {
                        key: prepared[key] for key in ('pool', 'pool_references')})
                    deadline('after transfer assessment')
                except (ArithmeticError, TimeoutError) as exc:
                    experiment = dict(status='inconclusive', reason=f'{type(exc).__name__}: {exc}')
            try:
                if stop_at:
                    raise TimeoutError('Allocation exhausted before artifact freeze')
                deadline('before full-population inputs')
                deadline('before full-population lock')
                artifact = freeze_arm(arm, tables[arm], parents, registration, current.folder, replay, prepared)
                deadline('after artifact verification')
            except FileNotFoundError as exc:
                artifact = dict(status='blocked', executable=False, reason=missing(exc))
            except (ArithmeticError, TimeoutError) as exc:
                artifact = dict(status='blocked', executable=False, reason=f'{type(exc).__name__}: {exc}')
        exact = (arm == 'glass' and artifact['executable'] and experiment.get('pool') is not None and
                 experiment['pool']['cut'] == artifact['cut'])
        status = experiment['status']
        cleared = bool(exact and status == 'cleared' and experiment['own_recall']['met'])
        observed = dict(seconds=perf_counter() - start, timeout_at=stop_at, warnings=[str(w.message) for w in caught])
        output[arm] = dict(architecture=hand['arms'][arm]['selected']['architecture'], policy='full coverage',
                           review=None, transfer=experiment, freeze=artifact, executability=artifact['executable'],
                           pool_cut_equals_artifact_cut=bool(exact) if arm == 'glass' and artifact['executable']
                           and 'pool' in experiment else None,
                           nested_cuts=hand['arms'][arm]['selected']['cuts'],
                           exact_artifact_transfer=(status if arm == 'blackbox' or exact else
                                                    'blocked' if status == 'blocked' else 'inconclusive'),
                           deployment_validated=cleared, historical_pool='spent',
                           historical=dict(procedure=hand['arms'][arm]['historical_procedure'],
                                           policy=hand['arms'][arm]['historical_native_policy']),
                           attempted_fits=0, completed_fits=0, upstream_fits=0, fit_journal=[],
                           runtime=prior['arms'][arm]['runtime'] if replay else observed)
        checkpoint(current, arm + '_disposition', output[arm], replay)
    body = dict(plan=saved['content_sha256'], preflight=preflight['content_sha256'], arms=output, step5a=STEP5A,
                governing_record=PINS['outer_selection'][0], raw_limit=hand['numerical_stability'],
                fallbacks_and_experiments='outer_selection.arms: native_fallback, historical_experimental and review',
                claim=hand['scope'], external_test_rows=0)
    checkpoint(current, RESULT, body, replay)
    print(run_id)
    return run_id


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    actions_cli = cli.add_mutually_exclusive_group(required=True)
    actions_cli.add_argument('--register', action='store_true')
    actions_cli.add_argument('--execute', metavar='PLAN_RUN')
    actions_cli.add_argument('--verify', metavar='RUN')
    args = cli.parse_args()
    if args.register:
        register()
    else:
        execute(args.execute or args.verify, replay=bool(args.verify))
