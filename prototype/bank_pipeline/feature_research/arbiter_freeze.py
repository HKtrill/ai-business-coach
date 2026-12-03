"""PR 45 Commit 6: fit the selected Stage 4 procedures on the complete training population and freeze the baseline.

Registered procedure. Protocol 1.0.1 ``nesting``: "Reapply identical inner procedure on all training rows for
deployment"; ``budget.later``: one final pooled selection per upstream under the per-partition caps (4 formula fits,
42 tree fits) and ``budget.seconds.pooled_deployment_per_upstream``. The rows are the 32,950 training rows with the
frozen upstream OOF inputs sealed in Commit 3. Three stratified inner folds (seed 42) supply fitting-local predictions,
and every policy is locked on them with the Step 5B rules (``arbiter_selection.two_cut``), before any artifact exists.

- GLASS, original formula. Nothing is selected, and the full-population fit already exists: the PR 39 GLASS Arbiter
  (crossover pin) is this formula fitted on these rows and inputs, reproduced exactly by PR 43 Step 2C. Its cuts and
  weights are reused from the tracked crossover record; three inner fits supply the fitting-local predictions.
- Black-box, searched Meta-XGBoost: the twelve registered proposals x three inner fits, chosen by mean inner F2 at 0.5
  (ties to the earliest), then one refit of the winner on all rows. The native class cut comes from the registered
  thresholds on the winner's inner predictions. The choice may differ from every nested choice and from the Step 5B
  pool's; no transfer clearance follows from it.

One ``c6_*`` run writes ``full_population_fit`` (procedures, fits, locks; Git-ignored archive
``full_population_fit.npz``), then the Git-ignored artifacts ``models/pr45/<run>/<arm>_stage4_baseline.joblib``, then
``artifact_freeze`` (artifact identities, production-path reload and rescoring, inventory, comparison support and
status). Every pinned file and accepted archive is authenticated before the first fit. No test row is read.
``--preflight`` lists the local inputs; ``--verify RUN_ID`` rebuilds both records without fitting, from the archive and
the saved artifacts; ``--accept RUN_ID`` refuses an incomplete freeze (missing artifact, fitting failure or stop,
spending over the caps, or a rescoring that does not reproduce).
"""
import argparse
import hashlib
import json
from io import BytesIO
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from blackbox_pipeline.models.meta_xgb.config import STAGE4_FEATURES
from shared.pinned_artifacts import PinnedFile, sha256_file, verify_pin
from feature_research import arbiter_baseline as B, arbiter_landscape as land, arbiter_selection as S
from feature_research import arbiter_transfer as T, upstream_baselines

n, reg, records, require, op, R, pred, predictive = B.n, B.reg, B.records, B.require, B.op, B.R, S.pred, S.predictive
STEP5C = dict(run='c5_20261202_193237',
              baseline='64b4e92c21c56e51efc4f4a510d0caf6277836fece590f258e8063113eb3ddd3',
              registration='75d63fcae110e2d171d6306ba3f682d6504acffcd7c9b22886b18b5b2e32722f')
FIT, FREEZE, SCHEMA = 'full_population_fit', 'artifact_freeze', 'pr45_stage4_baseline/1'
CROSSOVER = 'research_logs/pr39/c5_20261116_153459/crossover_baseline.json'
CODE = (*B.CODE, 'feature_research/arbiter_freeze.py')
BANK = reg.ROOT.parents[1]
STATUS = ('Technically loadable and executable research baseline. Not deployment-validated: a full-population fit does '
          'not resolve the native transfer disposition.')


def models_dir(run_id):
    return BANK / 'models' / 'pr45' / run_id


# --------------------------------------------------------------------------- inputs
def local_inputs():
    """Every local, Git-ignored file the run opens, by presence only; ``authenticate`` checks their bytes."""
    upstream = B.read(*B.UPSTREAM)
    cross = json.loads((BANK / CROSSOVER).read_text(encoding='utf-8'))
    nested = records.read_run_record(*S.NESTED, root=n.LOGS)
    files = [reg.ROOT / op.RUN / 'nested_predictions.npz', reg.ROOT / op.RUN / 'predictive_attempts.jsonl',
             n.LOGS / S.NESTED[0] / nested['predictions']['file'],
             *(reg.ROOT / R.STEP4B / f'{name}.npz' for name in ('landscape_locks', 'operating_landscape')),
             *(reg.ROOT / S.STEP5A / f'{name}.npz' for name in (R.LOCKS, R.NAME)),
             *(reg.ROOT / B.STEP5B['transfer_locks'][0] / f'{name}.npz' for name in ('transfer_locks',
                                                                                  'transfer_evaluation')),
             *(BANK / role['path'] for role in upstream['roles'].values()),
             *(BANK / cross['arbiters'][name]['path'] for name in ('glass_arbiter', 'glass_arbiter_on_blackbox'))]
    return [str(f.relative_to(BANK)) for f in files if not f.is_file()]


def parents():
    """Every accepted parent through Step 5C, authenticated against its pin."""
    p = B.parents()
    step5c = {name: B.read(STEP5C['run'], name, STEP5C[key])
              for name, key in ((B.BASELINE, 'baseline'), (B.REGISTRATION, 'registration'))}
    registration = step5c[B.REGISTRATION]
    require(registration['baseline']['content_sha256'] == STEP5C['baseline'] and
            registration['comparison']['canonical_sha256'] == B.COMPARISON_SHA256, 'Step 5C chain')
    B.comparison()
    p['identities']['step5c'] = dict(run=STEP5C['run'], baseline_specification=STEP5C['baseline'],
                                     comparison_registration=STEP5C['registration'],
                                     comparison_specification=B.COMPARISON_SHA256)
    p['step5c'] = step5c
    return p


def tables(upstream):
    """Both arms' frozen upstream OOF tables for every training row, from the authenticated Commit 3 seal."""
    sealed, a = predictive.load(op.RUN)
    out = {}
    for arm in n.UPSTREAMS:
        table = pd.DataFrame({c: a['y' if c == 'y' else f'{arm}.{c}'] for c in upstream_baselines.COLUMNS},
                             index=a['row_id'])
        require(n._digest(table) == sealed['inputs']['tables_sha256'][arm] == upstream['tables_sha256'][arm],
                'Frozen upstream table ' + arm)
        out[arm] = table
    population = upstream['population']
    require(len(table) == population['train_rows'] and int(table.y.sum()) == population['train_positives'],
            'Training population')
    return out


def crossover(p):
    """The PR 39 crossover record, through its accepted digest."""
    raw = (BANK / CROSSOVER).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == p['identities']['pr39'][CROSSOVER], 'PR 39 crossover record')
    return json.loads(raw)


def router_rate(p):
    """The full-population router base rate: the training positive rate, as the PR 39 GLASS Arbiter recorded it."""
    population = p['upstream']['population']
    rate = population['train_positives'] / population['train_rows']
    recorded = crossover(p)['results']['cells']['glass_arbiter']['configuration']['thresholds']['glass']
    require(abs(rate - recorded) <= 1e-15, 'Full-population router base rate')
    return rate


def authenticate(p):
    """
    Before any fit: the six pinned producers and the PR 39 formula arbiters (the reused GLASS Arbiter and the crossover
    formula on black-box) by size and SHA-256 (``shared.pinned_artifacts.verify_pin``), each arbiter's upstream files
    and run against the accepted Commit 2 identities, and the accepted Step 4B, 5A and 5B archives array by array.
    """
    upstream, cross = p['upstream'], crossover(p)
    require(cross['upstream_run'] == upstream['upstream_run'], 'PR 39 crossover upstream run')
    pins = {role: PinnedFile(role, e['path'], e['sha256'], e['bytes']) for role, e in upstream['roles'].items()}
    for name in ('glass_arbiter', 'glass_arbiter_on_blackbox'):
        a = cross['arbiters'][name]
        require(all({k: f[k] for k in ('path', 'sha256', 'bytes')} == pins[f['role']].record()
                    for f in a['upstream_files'].values()), name + ' was not fitted on the accepted producers')
        pins['stage4.' + name] = PinnedFile('stage4.' + name, a['path'], a['sha256'], a['bytes'])
    for pin in pins.values():
        verify_pin(pin, BANK)
    archives = [archive_check(run, name) for run, name in (
        (R.STEP4B, 'landscape_locks'), (R.STEP4B, 'operating_landscape'), (S.STEP5A, R.LOCKS), (S.STEP5A, R.NAME),
        (B.STEP5B['transfer_locks'][0], 'transfer_locks'), (B.STEP5B['transfer_locks'][0], 'transfer_evaluation'))]
    return dict(pins={role: dict(pin.record(), verified=True) for role, pin in pins.items()}, archives=archives)


def glass_full(p):
    """The PR 39 GLASS Arbiter's cuts and weights: the original formula on these rows and inputs (PR 43 Step 2C)."""
    cross = crossover(p)
    artifact, cfg = cross['arbiters']['glass_arbiter'], cross['results']['cells']['glass_arbiter']['configuration']
    nested = records.read_run_record(*S.NESTED, root=n.LOGS)
    require(nested['content_sha256'] == reg.protocol()['parents']['pr43/' + '/'.join(S.NESTED)], 'PR 43 Step 2C record')
    reproduced = nested['reference_reproduction']['glass_arbiter']
    require(reproduced['max_abs_difference'] == 0.0 and reproduced['upstream'] == 'glass' and
            artifact['upstream'] == 'glass' and cfg['thresholds']['target_recall'] == n.FORMULA['target_recall'],
            'PR 39 formula is not the registered full-population fit')
    model = dict(lr=cfg['thresholds']['lr'], ebm=cfg['thresholds']['ebm'],
                 weights={k: cfg['weights'][k] for k in ('lr', 'ebm', 'glass')})
    source = dict(reused='PR 39 GLASS Arbiter: the original formula fitted on all 32,950 training rows on the same '
                         'six producers', artifact={k: artifact[k] for k in ('path', 'sha256', 'bytes', 'schema')},
                  configuration=f'{CROSSOVER} results.cells.glass_arbiter.configuration',
                  reproduction=dict(record='/'.join(S.NESTED), content_sha256=nested['content_sha256'], **reproduced),
                  not_reused='its historical min-confidence abstention; the adopted policy is native full coverage')
    return model, source


class Budget(T.TransferBudget):
    """The registered deployment allocation: per-partition fit caps and ``pooled_deployment_per_upstream`` seconds."""
    def __init__(self, protocol, replay):
        super().__init__(protocol, replay)
        self.seconds = protocol['budget']['seconds']['pooled_deployment_per_upstream']


# --------------------------------------------------------------------------- fit
def fit(arm, table, p, budget, trees):
    """Fitting-local predictions, the full-population model and every lock for one arm."""
    y = table.y.to_numpy()
    ids = n.FoldPlan.build(y, 3, 42).fold_id
    parts = [np.ones(len(y), bool), *(ids == j for j in range(3))]
    rows = table.drop(columns='y')
    if arm == 'glass':
        model, source = glass_full(p)
        pieces = [pred.formula(budget.fit('formula', str(j), pred.comp.FORMULA.fit, n.FORMULA, table[ids != j]),
                               rows[ids == j], False) for j in range(3)]
        order = np.argsort(np.concatenate([np.flatnonzero(ids == j) for j in range(3)]))
        inner = {c: np.concatenate([q[c] for q in pieces])[order] for c in pieces[0]}
        scores = S.formula_scores(model, rows, 'glass.full')
        spec = dict(procedure='original formula', configuration=n.FORMULA, full_model=source, fitted=model,
                    score='signed weighted vote margin (ranking-only, no probability claim)')
        arrays = {f'glass.{side}.{c}': np.asarray(v) for side, frame in (('inner', inner), ('full', scores))
                  for c, v in frame.items()}
    else:
        params = S.proposals()
        raw = np.full((len(params), len(y)), np.nan)
        for i, q in enumerate(params):
            for j in range(3):
                budget.fit('trees', f'{i}.{j}', trees.fit, f'{i}.{j}', q, table[ids != j])
                raw[i, ids == j] = trees.predict(f'{i}.{j}', rows[ids == j], f'blackbox.inner.{i}.{j}')
        chosen, objective = n.MetaXGB(params).select([pd.DataFrame(dict(ranking=r), index=table.index) for r in raw],
                                                     y, ids)
        budget.fit('trees', 'full', trees.fit, 'full', params[chosen], table)
        inner, scores = dict(ranking=raw[chosen]), dict(ranking=trees.predict('full', rows, 'blackbox.full.ranking'))
        transfer = p['step5b']['transfer_locks']['arms']['blackbox']['specification']
        spec = dict(procedure='searched Meta-XGBoost', chosen=int(chosen), params=params[chosen], objective=objective,
                    features=list(STAGE4_FEATURES), nested_choices=[S.sealed_cut_candidate(k) for k in range(5)],
                    step5b_pool_choice=transfer['chosen'],
                    score='raw class-balanced Meta-XGBoost score (ranking-only, no probability claim)')
        spec['matches'] = dict(nested=[k for k, c in enumerate(spec['nested_choices']) if c == chosen],
                               step5b_pool=chosen == transfer['chosen'])
        model, arrays = trees.models.get('full'), {}
    locks = S.two_cut(y, inner, arm, parts, S.native_lock(arm, y, inner))
    return spec, locks, arrays, model, scores


def actions(arm, frame, locks):
    """Array digests of every locked policy's decisions and retention on one prediction stream."""
    out = {}
    for name in S.POLICIES:
        if locks.get(name) is None:
            out[name] = None
            continue
        d, keep = S.act(arm, frame, locks[name], name)
        out[name] = dict(decision=n._array_digest(np.asarray(d, 'i1')), retained=n._array_digest(np.asarray(keep)))
    return out


# --------------------------------------------------------------------------- artifacts
CONTRACT = ('New rows: the full-population producers\' outputs, stage1_proba and stage3_proba (calibrated), route '
            '(pass1, pass2, uncertain) and router_score (the router\'s stored positive score, RouterView.router_score). '
            'router_base_rate is the full-population rate recorded here, never a training fold\'s rate; score(..., '
            'new_rows=True) applies it and refuses router evidence at another rate.')


def bundle(arm, run_id, spec, locks, model, table_digest, status, rate):
    if arm == 'glass':
        predictor = dict(kind='formula', configuration=model, registered=n.FORMULA,
                         scorer='glass_pipeline.glass_arbiter.arbiter.meta_arbiter (allow_abstain=False)')
    else:
        predictor = dict(kind='meta_xgb', params=spec['params'], features=list(STAGE4_FEATURES), model=model,
                         scorer='blackbox_pipeline.models.meta_xgb.estimator.MetaXGBEstimator.positive_proba')
    return dict(schema=SCHEMA, arm=arm, run=run_id, procedure=spec['procedure'], predictor=predictor,
                inputs=list(R.INPUTS), router_base_rate=rate, contract=CONTRACT,
                score=spec['score'], adopted_policy='native', locks=locks, status=status,
                training=dict(rows=32950, positives=3712, upstream_table_sha256=table_digest, inputs='frozen OOF'),
                boundary='Fitted on training rows only; no test row was read.')


def load(path, digest):
    """An artifact through its pinned bytes, refused unless they and its schema match."""
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, 'Changed artifact ' + path.name)
    art = joblib.load(BytesIO(raw))
    require(isinstance(art, dict) and art.get('schema') == SCHEMA, 'Not a ' + SCHEMA + ' artifact')
    return art


def score(art, rows, new_rows=False):
    """
    Production scoring paths: the GLASS Arbiter vote and the Meta-XGBoost estimator on the production block.

    Training OOF rows carry their fold router's base rate. New rows come from the full-population router, which
    scores every row at the training base rate recorded in the artifact (``CONTRACT``): ``new_rows`` sets that rate
    and refuses router evidence at another (an uncertain row's score is its router's base rate).
    """
    if new_rows:
        rate, rows = art['router_base_rate'], rows.copy()
        uncertain = rows.route.eq('uncertain').to_numpy()
        require(rows.route.isin(('pass1', 'pass2', 'uncertain')).all() and
                np.allclose(rows.router_score.to_numpy(float)[uncertain], rate, rtol=0, atol=1e-12) and
                ('router_base_rate' not in rows or np.allclose(rows.router_base_rate, rate, rtol=0, atol=1e-12)),
                'Router evidence is not at the full-population base rate')
        rows['router_base_rate'] = rate
    if art['predictor']['kind'] == 'formula':
        return S.formula_scores(art['predictor']['configuration'], rows, art['arm'] + '.reload')
    X = n.meta_features(rows)
    require(list(X.columns) == art['predictor']['features'] == list(STAGE4_FEATURES), 'Meta feature contract')
    return dict(ranking=n.MetaXGB([]).estimator.positive_proba(art['predictor']['model'], X))


def production_check(arm, art, rows, expected, locks, prior):
    """Reload, rescore every training row through the production path and reapply every lock; time the scoring."""
    seconds = []
    for _ in range(3):
        start = perf_counter()
        frame = score(art, rows)
        seconds.append(perf_counter() - start)
    same = all(n._array_digest(np.asarray(frame[c])) == expected[c] for c in expected)
    require(same, arm + ': reloaded artifact does not reproduce its scores')
    replayed = actions(arm, frame, locks)
    cost = prior or dict(rows=len(rows), best_seconds=min(seconds), microseconds_per_row=1e6 * min(seconds) / len(rows),
                         scope='Stage 4 scoring only, single process, training rows; upstream producers not timed')
    return dict(scores_reproduced=same, actions=replayed, inference=cost)


# --------------------------------------------------------------------------- inventory and support
def inventory(p, artifacts):
    full = p['identities']['pr39']
    cross = crossover(p)['arbiters']
    pin = lambda name: {k: cross[name][k] for k in ('path', 'sha256', 'bytes', 'schema', 'upstream')}  # noqa: E731
    return dict(
        nested_research_producers=dict(
            description='Locked outer predictions of the five Commit 3 partitions; models not retained.',
            record=f'{op.RUN}/predictive_seal', content_sha256=op.SEAL, archive='nested_predictions.npz'),
        simulated_fitting_pool=dict(
            description='PR 43 simulated holdout (26,360 fitting rows) and the Step 5B pools; transfer evidence only.',
            pr43='research_logs/pr43/c5_20261126_104038, c5_20261126_184203',
            step5b='/'.join(B.STEP5B['transfer_locks'])),
        complete_training_population=dict(
            glass=dict(role='selected GLASS Stage 4 (reused)', **pin('glass_arbiter')),
            blackbox=dict(role='selected black-box Stage 4 (new in this run)', **artifacts.get('blackbox', {})),
            crossover_formula_on_blackbox=dict(role='crossover control, same procedure, reproduced exactly',
                                               **pin('glass_arbiter_on_blackbox')),
            pr39_meta_fixed=dict(role='not compatible: PR 39 fixed hyperparameters, not the searched procedure',
                                 artifacts=[pin('meta_xgb'), pin('meta_xgb_on_glass')]),
            record=dict(path=CROSSOVER, sha256=full[CROSSOVER])),
        loadable_and_executable={arm: dict(path=a['path'], sha256=a['sha256']) for arm, a in artifacts.items()},
        deployment_validated=[])


def archive_check(run_id, name):
    record = records.read_run_record(run_id, name, root=reg.ROOT)
    with np.load(reg.ROOT / run_id / f'{name}.npz', allow_pickle=False) as z:
        stored = {k: n._array_digest(z[k]) for k in z.files}
    require(stored == {k: v['sha256'] for k, v in record['arrays'].items()}, f'{run_id}/{name} archive')
    return dict(record=f'{run_id}/{name}', content_sha256=record['content_sha256'], arrays=len(stored))


def support(artifacts, checked):
    """Whether the frozen records, archives and artifacts serve the registered baseline comparisons without fitting."""
    streams = dict(
        seal=dict(record=f'{op.RUN}/predictive_seal', content_sha256=op.SEAL, archive='authenticated by '
                  'arbiter_predictive_report.load (predictions, attempt journal, PR 43 nested archive)'),
        archives=checked['archives'])
    have = lambda *keys: 'available' if all(k in artifacts for k in keys) else 'unavailable'  # noqa: E731
    training = {
        'Q1-Q5 baseline, comparators, crossover and normalized (training side)': ('available', 'seal'),
        'routing variants and operating profiles': ('available', 'step5a'),
        'historical abstention mechanisms': ('available', 'step4b and Commit 4 records'),
        'transfer dispositions': ('available', 'step5b'),
        'coverage grid 10-100% on locked outer streams': ('available', 'seal; locks fitted under the specification'),
    }
    test = {
        'PR 45 baseline cascades (GLASS, black-box)': (have('glass', 'blackbox'), 'Stage 4 artifacts of this run with '
                                                       'the six pinned producers'),
        'normalized-formula contrasts': (have('glass'), 'fit-free from the GLASS artifact'),
        'crossover: formula on black-box upstream': ('available', 'PR 39 artifact, same procedure, exact'),
        'crossover: searched Meta on GLASS upstream': ('requires registration', 'no full-population fit exists; '
                                                       'outside the one pooled selection per upstream'),
        'training-side cuts applied unchanged to test': (have('glass', 'blackbox'), 'locks of this run'),
    }
    return dict(streams=streams, producers=checked['pins'],
                pr46_training_side={k: dict(status=s, source=w) for k, (s, w) in training.items()},
                pr49_test_side={k: dict(status=s, source=w) for k, (s, w) in test.items()},
                not_required=dict(linear_full_fit='Linear is a training-side research comparator; the registered PR 49 '
                                                  'contrasts do not include it.'),
                test_rows_read=0)


# --------------------------------------------------------------------------- run
def run(verify=None):
    """Write (or with ``verify`` rebuild and check without fitting) the fit, the artifacts and the freeze."""
    missing = local_inputs()
    if missing:
        raise FileNotFoundError('Required local inputs are missing; nothing was written:\n  ' + '\n  '.join(missing))
    p = parents()
    upstream = p['upstream']
    frames = tables(upstream)
    checked, rate = authenticate(p), router_rate(p)                      # before any fit
    protocol = reg.protocol()
    prior = archive = None
    if verify:
        run_id = verify
        prior = {name: records.read_run_record(verify, name, root=reg.ROOT) for name in (FIT, FREEZE)}
        with np.load(reg.ROOT / verify / f'{FIT}.npz', allow_pickle=False) as z:
            archive = {k: z[k] for k in z.files}
    else:
        current = records.start_run(commit=6, seeds=dict(inner=42), notebook=n.NOTEBOOK, root=reg.ROOT,
                                    code_files=CODE)
        run_id = current.run_id
    folder = reg.ROOT / run_id

    def checkpoint(name, body):
        if not verify:
            records.write_run_record(current, name, body)
        saved = records.read_run_record(run_id, name, root=reg.ROOT)
        require(saved['content_sha256'] == records.content_digest(body), name + ' replay mismatch')
        return saved['content_sha256']

    baseline = p['step5c'][B.BASELINE]['stage4']
    arms, fitted, scores, arrays = {}, {}, {}, {}
    for arm in n.UPSTREAMS:
        old = prior[FIT]['arms'][arm] if prior else None
        if old and 'failure' in old['specification']:
            arms[arm] = old
            continue
        budget, trees, failure = Budget(protocol, old['fits'] if old else None), S.Trees(archive), None
        if old:
            budget.replay_stop = old['stopped_at']
        with threadpool_limits(limits=1):
            try:
                spec, locks, extra, model, full = fit(arm, frames[arm], p, budget, trees)
            except (T.TransferFitFailure, TimeoutError, S.ScoringFailure) as exc:
                failure = f'{type(exc).__name__}: {exc}'
        seconds = old['seconds'] if old else perf_counter() - budget.started
        if failure:
            spec, locks = dict(failure=failure), None
        else:
            arrays.update(extra)
            arrays.update(trees.arrays)
            fitted[arm] = model
            scores[arm] = {c: n._array_digest(np.asarray(v)) for c, v in full.items()}
        arms[arm] = dict(specification=spec, locks=locks, fits=budget.entries, counts=dict(budget.counts),
                         stopped_at=budget.stopped_at, seconds=seconds, full_scores=scores.get(arm),
                         in_sample_actions=actions(arm, full, locks) if not failure else None)
    manifest = land._manifest(arrays)
    fit_body = dict(
        parents=p['identities'], protocol=reg.DIGEST, rules=S.RULES_SHA256,
        procedure='Protocol 1.0.1: identical inner procedure reapplied on all training rows; one pooled selection per '
                  'upstream under the per-partition caps and pooled_deployment_per_upstream seconds.',
        population=dict(rows=32950, positives=3712, label_fingerprint=upstream['population']['train_label_fingerprint'],
                        tables_sha256=upstream['tables_sha256'], inner_folds=dict(count=3, seed=42, plan='stratified '
                        'FoldPlan on all training rows'), outer_fold_fingerprint=upstream['population'][
                            'shared_fold_fingerprint']),
        arms=arms, arrays=manifest, test_rows_read=0,
        caution='In-sample full-model scores verify reloading only; they are not performance evidence.')
    fit_digest = checkpoint(FIT, fit_body)
    land._archive(folder, f'{FIT}.npz', arrays, manifest, not verify)

    # Artifacts follow the authenticated fit record; replay reads them, never rewrites them.
    artifacts, checks = {}, {}
    for arm in n.UPSTREAMS:
        if arms[arm]['locks'] is None:
            continue
        path = models_dir(run_id) / f'{arm}_stage4_baseline.joblib'
        status = dict(adopted_policy='native full coverage', transfer=baseline[arm]['adopted_policy']['transfer'],
                      deployment_validated=False, note=STATUS)
        if not verify:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, 'xb') as fh:
                joblib.dump(bundle(arm, run_id, arms[arm]['specification'], arms[arm]['locks'], fitted[arm],
                                   upstream['tables_sha256'][arm], status, rate), fh)
            digest = sha256_file(path)
        else:
            digest = prior[FREEZE]['artifacts'][arm]['sha256']
        art = load(path, digest)
        same = lambda a, b: records.content_digest(dict(v=a)) == records.content_digest(dict(v=b))  # noqa: E731
        require(art['run'] == run_id and same(art['locks'], arms[arm]['locks']) and art['status'] == status,
                arm + ' artifact content')
        old = prior[FREEZE]['production_checks'][arm]['inference'] if prior else None
        checks[arm] = production_check(arm, art, frames[arm].drop(columns='y'), arms[arm]['full_scores'],
                                       arms[arm]['locks'], old)
        require(checks[arm]['actions'] == arms[arm]['in_sample_actions'], arm + ' reloaded decisions')
        artifacts[arm] = dict(path=str(path.relative_to(BANK)).replace('\\', '/'), sha256=digest,
                              bytes=path.stat().st_size, schema=SCHEMA, status=status)
    freeze = dict(
        full_population_fit=dict(run=run_id, content_sha256=fit_digest), parents=p['identities'],
        artifacts=artifacts, production_checks=checks, inventory=inventory(p, artifacts),
        support=support(artifacts, checked),
        selected={arm: dict(procedure=baseline[arm]['procedure']['name'], adopted_policy='native full coverage',
                            transfer=baseline[arm]['adopted_policy']['transfer'],
                            registered_primary=baseline[arm]['registered_primary']['transfer'],
                            presets={k: v['transfer'] for k, v in baseline[arm]['presets'].items()},
                            deployment_validated=False) for arm in n.UPSTREAMS},
        expenditure={arm: dict(fits=arms[arm]['counts'], seconds=arms[arm]['seconds'],
                               caps=dict(formula=4, trees=42, seconds=protocol['budget']['seconds'][
                                   'pooled_deployment_per_upstream'])) for arm in n.UPSTREAMS},
        saga=dict(production=upstream['saga'], scope='Verified nonactivation of the pinned production LR full fit '
                  '(19 iterations, cap 5000). The activated-path correction is covered by tests; the PR 42 warning '
                  'summary does not identify every historical emission.'),
        replay=dict(command=f'python -m feature_research.arbiter_freeze --verify {run_id}', local=[
            f'research_logs/pr45/{run_id}/{FIT}.npz', *(a['path'] for a in artifacts.values())]),
        transfer_pools='both spent in Step 5B; none used here', test_rows_read=0)
    digest = checkpoint(FREEZE, freeze)
    print(run_id, fit_digest, digest)
    return run_id


def read(run_id):
    """The authenticated fit and freeze records, their chain and the fit archive, checked array by array."""
    out = {name: records.read_run_record(run_id, name, root=reg.ROOT) for name in (FIT, FREEZE)}
    require(out[FREEZE]['full_population_fit']['content_sha256'] == out[FIT]['content_sha256'], 'Commit 6 chain')
    archive_check(run_id, FIT)
    return out


def accept(run_id):
    """
    The acceptance gate before notebook registration and packaging: both artifacts exist with their recorded bytes,
    no fit failed or stopped, fits and seconds are within the registered allocation, and both production rescorings
    reproduced. A failure stays recorded and replayable; it is refused here.
    """
    r, budget, problems = read(run_id), Budget(reg.protocol(), None), []
    for arm in n.UPSTREAMS:
        a, art = r[FIT]['arms'][arm], r[FREEZE]['artifacts'].get(arm)
        if 'failure' in a['specification'] or a['stopped_at'] is not None:
            problems.append(f"{arm}: {a['specification'].get('failure') or 'stopped at ' + str(a['stopped_at'])}")
        over = {k: v for k, v in a['counts'].items() if v > budget.caps[k]}
        if over or a['seconds'] > budget.seconds:
            problems.append(f"{arm}: outside the allocation {over or a['seconds']}")
        if not art:
            problems.append(arm + ': no artifact')
            continue
        verify_pin(PinnedFile(arm, art['path'], art['sha256'], art['bytes']), BANK)
        if not r[FREEZE]['production_checks'][arm]['scores_reproduced']:
            problems.append(arm + ': production rescoring did not reproduce')
    if problems:
        raise SystemExit(f'{run_id} is not an acceptable freeze:\n  ' + '\n  '.join(problems))
    print(run_id, 'accepted: both artifacts authenticated, fits', {a: r[FIT]['arms'][a]['counts'] for a in n.UPSTREAMS},
          'within the allocation, no failure or stop, both rescorings reproduced')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preflight', action='store_true', help='List the required local inputs and stop')
    cli.add_argument('--fit', action='store_true', help='Fit, write the artifacts and freeze the baseline')
    cli.add_argument('--verify', metavar='RUN_ID', help='Rebuild both records without fitting')
    cli.add_argument('--accept', metavar='RUN_ID', help='Refuse an incomplete freeze before registration and packaging')
    args = cli.parse_args()
    if args.preflight:
        gaps = local_inputs()
        if gaps:
            raise SystemExit('Missing (nothing was opened or fitted):\n  ' + '\n  '.join(gaps))
        print('All required local inputs are present.')
    elif args.accept:
        accept(args.accept)
    elif args.fit or args.verify:
        run(args.verify)
