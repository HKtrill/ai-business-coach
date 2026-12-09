"""PR 46 Commit 3, Step 3B: execute, evaluate and seal the registered predictive arbitration.

Registration ``research_logs/pr46/predictive_arbitration_v1.json`` 1.0.0, accepted in the Step 3A run
``c3_20261206_193423``. Every quantity here follows that registration. Nothing is chosen from outer-fold outcomes.

One write-once ``c3_*`` run. Each phase is sealed before the next:

1. ``arbitration_plan``: the authenticated inputs and the planned procedure, written before any fit.
2. ``arbitration_fits`` with ``arbitration_predictions.npz``, per arm and partition, sealed before any evaluation
   label is read:
   - C's inner screen, its pooled inner-OOF selection, fitting-local cuts and locks;
   - A0 and F;
   - the fit-free references: each member's matched cut, S*_AP, S*_L (B = S*_AP) and the sealed Linear's matched cut;
   - the fit ledger: charged fits, failures and exact cache hits by fit identity, against the caps and the tree;
   - every inner and outer prediction, decision and confidence.
3. ``arbitration_evaluation`` with ``arbitration_evaluation.npz`` (the bootstrap replicates):
   - metrics of every stream;
   - paired contrasts on the Step 2B draws, fixed-sequence chains and labels;
   - safeguards, routes, capacity and the carry decision.
4. ``arbitration_handoff``: the carried classifier per arm and its Commit 4 obligations.

The registration names one archive. The predictions are sealed with the fits so that a resumed evaluation starts
from an authenticated boundary; the replicates follow in a second archive. Both manifests are listed in
``arbitration_evaluation``.

``step3b_fit_runtime`` (sealed with the fits) and ``step3b_runtime`` hold seconds, warnings, stops and inference
cost, outside replay.

CLI modes:

- ``--check`` authenticates every input and prints the plan, writing nothing.
- ``--run`` executes.
- ``--resume RUN_ID`` continues a run whose plan, fits and fit runtime are sealed and replay exactly, and whose
  evaluation was never written, with the same code and environment. It never refits and never overwrites.
- ``--verify RUN_ID`` replays without refitting (``replay_fits``): the registered selection and component specs,
  availability, fit identities, every inner and outer prediction, cut, lock digest, decision, confidence and trace, the
  unavailable sentinels, the archive's key set, the fit-free choices and the fit journal against the registered
  sequence of fits. It then recomputes the evaluation and handoff and requires identical content digests. A recorded
  bootstrap stop is replayed as a stop. Only this mode reports ``replayed: true``.
- ``--authenticate RUN_ID`` checks records, archives and binding only (``replayed: false``).
- ``--summary RUN_ID`` prints the records' results.
"""
import argparse
import json
import re
import warnings
from math import inf, isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score

from feature_research import anchored_fusion as A, arbiter_landscape as land, arbiter_predictors as pred
from feature_research import predictive_registration as P, stage4_nested as nested, stage4_policy as policy
from feature_research import stage_value as S, stage_value_inputs as V
from feature_research.arbiter_refinement import verdict

records, require, op = V.records, V.require, V.op
ROOT = V.ROOT
STEP3A = dict(run='c3_20261206_193423',
              content_sha256='2dd13389131fea1b8fc7a8ff641c94c7798c78c950efdae87b0ed6565598864a',
              record_sha256='9a441a54a8b1644a47b53954f409b2ce44ea96d804a72e452e52c6c8df4b9404')
RECORDS = ('arbitration_plan', 'arbitration_fits', 'arbitration_evaluation', 'arbitration_handoff')
RUNTIME, FIT_RUNTIME = 'step3b_runtime', 'step3b_fit_runtime'
PREDICTIONS, EVALUATION = 'arbitration_predictions.npz', 'arbitration_evaluation.npz'
ARMS = P.ARMS
FAMILY = .05 / 8
LEVELS = dict(family=(FAMILY / 2, 1 - FAMILY / 2), secondary=(.025, .975))
TIE, FLOOR = 1e-12, .5
STATES = S.STATES
TYPES = dict(formula='formula margin (signed weighted vote; ranking-only)', normalized='normalized formula margin '
             '(ranking-only)', meta='raw Meta-XGBoost score (ranking-only, class-balanced)',
             linear='Linear identity probability (valid probability claim in PR 45)')
CODE = tuple(dict.fromkeys((*P.CODE, 'feature_research/predictive_arbitration.py')))
CLAIM = ('Training-side nested OOF evidence, conditional on the frozen Stage 1-3 producers (inherited F39 '
         'dependence). Not independent generalization; carrying is not adoption (Commit 5 adjudicates).')


def _f(x):
    return None if x is None or not isfinite(float(x)) else float(x)


def slug(name):
    """Archive key: letters, digits, '.', '_' and '-' only."""
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', name)


def lam_name(lam):
    return 'inf' if lam == inf else repr(float(lam))


def lam_value(name):
    return inf if name == 'inf' else float(name)


def components(p, arm):
    return [c for c, spec in P._components(p, arm).items() if spec.get('applicable') is not False]


def anchor_of(arm, component):
    return A.ABLATION_ANCHOR[arm] if component == 'A0' else A.ANCHORS[arm]


def model_from(d):
    """A recorded ``Fusion.to_dict`` back to the model (exact: JSON keeps every float)."""
    tr = d['transform']
    return A.Fusion(anchor=d['anchor'], lam=lam_value(d['lam']) if isinstance(d['lam'], str) else d['lam'],
                    intercept=d['intercept'], alpha=d['alpha'], theta=tuple(d['theta']),
                    transform=None if tr is None else A.Transform(**tr), rows=d['rows'], positives=d['positives'],
                    iterations=d['iterations'], calibration_in_the_large=d['calibration_in_the_large'],
                    identity=d['identity'])


# --------------------------------------------------------------------------- inputs
def step3a(root=ROOT):
    """The accepted Step 3A record: bytes pinned by its sidecar, content recomputed by predictive_registration."""
    sidecar = (Path(root) / STEP3A['run'] / f'{P.NAME}.json.sha256').read_text(encoding='utf-8').split()[0]
    require(sidecar == STEP3A['record_sha256'], 'Step 3A record bytes differ from the accepted record')
    saved = P.verify(STEP3A['run'], root=root)
    require(saved['content_sha256'] == STEP3A['content_sha256'], 'Step 3A content differs from the accepted record')
    return saved


def arm_inputs(view, step2b, expected=V.EXPECTED):
    """Per-arm authenticated arrays with the fold contract re-derived (stage4_nested) and T_k checked (Step 2B)."""
    outer, inner = nested.nested_folds(view.tables)
    require(np.array_equal(outer, view.outer_fold), 'Outer folds differ from the bound folds')
    out = {}
    for arm in ARMS:
        data = S.arm_data(view, arm)
        rows = view.tables[arm].index.to_numpy()
        require(len(rows) == expected['train_rows'] and int(data['y'].sum()) == expected['train_positives'],
                'Training population')
        for k in range(5):
            fit = data['fold'] != k
            require(np.array_equal(np.asarray(view.inner[k]['fold']), inner[k]) and
                    np.array_equal(np.asarray(view.inner[k]['row']), rows[fit]) and
                    np.array_equal(np.asarray(view.inner[k]['label']).astype(int), data['y'][fit]),
                    f'Inner folds of partition {k}')
        require(data['targets'] == step2b['stage_value']['arms'][arm]['targets'], f'{arm}: T_k differ from Step 2B')
        data['inner'] = inner
        out[arm] = data
    return out


def sealed_pr45(view, logs=P.PR45):
    """The PR 45 seal record (digest-bound by Step 2A) and Linear's sealed inner OOF rankings, each array checked
    against the seal's digest. A missing archive or array makes that partition's matched Linear control unavailable."""
    bound = view.boundary['bound']['seal']
    run = bound['record'].split('/')[0]
    seal = records.read_run_record(run, 'predictive_seal', root=logs)
    require(seal['content_sha256'] == bound['content_sha256'], 'PR 45 seal record differs from the bound seal')
    path = Path(logs) / run / seal['predictions']['file']
    linear, status = {}, {}
    if not path.exists():
        return seal, linear, dict(archive='unavailable: ' + path.name)
    with np.load(path, allow_pickle=False) as z:
        for arm in ARMS:
            for k in range(5):
                name = f"{arm}.{k}.{seal['folds'][f'{arm}.{k}']['locks']['linear']['inner_key']}.ranking"
                spec = seal['predictions']['arrays'].get(name)
                if spec is None or name not in z.files:
                    status[f'{arm}.{k}'] = 'unavailable: ' + name
                    continue
                value = z[name]
                require(nested._array_digest(value) == spec['sha256'], 'Sealed array changed: ' + name)
                linear[f'{arm}.{k}'] = value
                status[f'{arm}.{k}'] = 'authenticated'
    return seal, linear, status


def authenticated(root=ROOT, logs=P.PR45):
    """Everything Step 3B reads, authenticated now, before any fit."""
    p = P.registration()
    saved = step3a(root)
    step2b = S.run_records(P.STEP2B['run'], root=root)
    require({n: r['content_sha256'] for n, r in step2b.items()} == {n: v for n, v in P.STEP2B.items() if n != 'run'},
            'Step 2B records differ from the accepted pins')
    view = S.boundary(S.STEP2A, root=root)
    data = arm_inputs(view, step2b)
    seal, linear, status = sealed_pr45(view, logs)
    return dict(p=p, step3a=saved, view=view, data=data, seal=seal, linear=linear, linear_status=status)


def binding(inp):
    """What the run is bound to. The governing files were authenticated against these pins by the Step 3A check."""
    b = inp['view'].boundary
    return dict(registration=dict(id=P.ID, version=P.VERSION, canonical_sha256=P.REGISTRATION_SHA256),
                governing={k: v['canonical_sha256'] for k, v in inp['p']['governing'].items()},
                step3a=dict(STEP3A), step2a=dict(S.STEP2A), step2b=dict(P.STEP2B),
                pr45_seal=dict(record=b['bound']['seal']['record'],
                               content_sha256=b['bound']['seal']['content_sha256']),
                tables=b['producers']['tables_sha256'], comparison=V.B.COMPARISON_SHA256)


def plan(inp):
    p, data = inp['p'], inp['data']
    folds = {arm: dict(outer=nested._array_digest(np.asarray(d['fold'])),
                       inner={str(k): nested._array_digest(np.asarray(d['inner'][k])) for k in range(5)})
             for arm, d in data.items()}
    return dict(binding=binding(inp), population={k: p['population'][k] for k in p['population']},
                folds=folds, targets={arm: d['targets'] for arm, d in data.items()},
                components={arm: components(p, arm) for arm in ARMS}, tree=p['budget']['tree'],
                caps=p['budget']['caps'], seconds=p['budget']['seconds'],
                candidate_space=p['procedure']['candidate_space'],
                chains=p['family']['chains'], draws=dict(seed=S.SEED, replicates=S.REPLICATES, chunk=S.CHUNK),
                linear_inner=inp['linear_status'], claim=CLAIM)


# --------------------------------------------------------------------------- the fit ledger
class Stopped(Exception):
    """A registered fit or time cap was reached: no further fit is launched; the scope is recorded."""


class Ledger:
    """Charged fits per arm against the registered caps, time limits and tree; exact reuse by fit identity within an
    arm (no transfer between arms); no retries. Exceeding the tree is not a cap stop: the registered procedure cannot
    do it, so it is refused."""

    def __init__(self, budget, start):
        self.caps, self.seconds, self.start = {a: budget['caps'][a] for a in ARMS}, budget['seconds'], start
        self.tree = {a: budget['tree'][a] for a in ARMS}
        self.counts, self.cache, self.events, self.began = {a: 0 for a in ARMS}, {}, [], {}

    def begin(self, arm):
        self.began[arm] = perf_counter()

    def check(self, arm):
        now = perf_counter()
        if now - self.began[arm] > self.seconds['fits_per_arm']:
            raise Stopped(f'{arm}: fit time cap {self.seconds["fits_per_arm"]} s')
        if now - self.start > self.seconds['total']:
            raise Stopped(f'total time cap {self.seconds["total"]} s')

    def fit(self, arm, key, rows, y, anchor, lam):
        identity = A.fit_identity(rows, y, anchor, lam)
        if (arm, identity) in self.cache:
            source, model = self.cache[arm, identity]
            self.events.append(dict(arm=arm, key=key, identity=identity, status='cache hit', source=source,
                                    charged=False))
            return model
        self.check(arm)
        if self.counts[arm] >= self.caps[arm]:
            raise Stopped(f'{arm}: fit cap {self.caps[arm]}')
        require(self.counts[arm] < self.tree[arm]['total'], f'{arm}: a fit beyond the registered tree')
        self.counts[arm] += 1
        event = dict(arm=arm, key=key, identity=identity, status='started', charged=True)
        self.events.append(event)
        t0 = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                model = A.fit(rows, y, anchor, lam)
                event.update(status='completed', iterations=model.iterations)
            except A.FitFailure as exc:
                model = None
                event.update(status='failed', reason=str(exc))
        event['seconds'] = perf_counter() - t0
        event['warnings'] = sorted({f'{w.category.__name__}: {w.message}' for w in caught})
        self.cache[arm, identity] = (key, model)
        return model

    def record(self):
        """Deterministic part of the ledger (seconds go to the runtime record)."""
        events = [{k: v for k, v in e.items() if k != 'seconds'} for e in self.events]
        return dict(events=events, **ledger_counts(events, self.caps, self.tree))


def ledger_counts(events, caps, tree):
    """Counts derived from the fit journal, per arm and per component (charged inner and outer fits, cache hits), with
    the caps and the planned tree beside them. Replay recomputes them from the journal."""
    out = dict(charged={}, cache_hits={}, failed={}, components={}, caps={a: caps[a] for a in ARMS},
               tree={a: tree[a]['total'] for a in ARMS})
    for a in ARMS:
        mine = [e for e in events if e['arm'] == a]
        out['charged'][a] = sum(e['charged'] for e in mine)
        out['cache_hits'][a] = sum(not e['charged'] for e in mine)
        out['failed'][a] = sum(e['status'] == 'failed' for e in mine)
        comps = out['components'][a] = {}
        for e in mine:
            c = comps.setdefault(e['key'].split('.')[0], dict(inner=0, outer=0, cache_hits=0))
            c[('outer' if e['key'].endswith('.outer') else 'inner') if e['charged'] else 'cache_hits'] += 1
    return out


# --------------------------------------------------------------------------- nested fitting
def choose(screen):
    """Registered inner objective: the best pooled inner OOF AP; ties within 1e-12 go to the larger lam."""
    ap = {name: s['ap'] for name, s in screen.items() if s['available']}
    if not ap:
        return None
    best = max(ap.values())
    return next(name for name in map(lam_name, A.LAMBDAS) if name in ap and ap[name] >= best - TIE)


def _inner_eta(models, rows, inner):
    eta = np.full(len(rows), np.nan)
    for j, m in enumerate(models):
        if m is not None:
            eta[inner == j] = A.score(m, rows[inner == j])['logit']
    return eta


def _cuts(eta, y, target):
    p = expit(eta)
    matched = (V.matched_cut(p, y, target) if target is not None else
               dict(status='infeasible', reason='T_k undefined', cut=None, boundary=None, target=None))
    return matched, pred.full_cut(y, p)


def _outer(arm, comp, k, lam, model, fit_rows, eval_rows, matched, native):
    """Locks before labels: the outer scores, decisions, locks, ranking diagnostics and the trace replay."""
    sc = A.score(model, eval_rows)
    locks = dict(native=A.Lock(model, native))
    out = dict(eta=sc['logit'], native=V.apply_cut(sc['probability'], dict(status='attained', cut=native)))
    if matched['status'] == 'attained':
        locks['matched'] = A.Lock.matched(model, matched)
        out['matched'] = V.apply_cut(sc['probability'], matched)
        require(np.array_equal(out['matched'], (sc['probability'] >= locks['matched'].threshold).astype('i1')),
                'Matched decisions differ from the locked comparison')
        out['confidence'] = np.abs(sc['probability'] - locks['matched'].threshold)   # inf at the all-negative cut
    lock = locks.get('matched', locks['native'])
    replay = A.reconstruct(lock, A.trace(lock, eval_rows), eval_rows)
    entry = dict(model=model.to_dict(), locks={n: dict(cut=l.cut, digest=l.digest) for n, l in locks.items()},
                 ranking=A.ranking(model, eval_rows), complexity=A.complexity(lock),
                 trace=dict(lock=n_lock(locks), exact=replay['exact'], mismatched=replay['mismatched'],
                            consistency=replay['consistency']))
    return entry, out


def n_lock(locks):
    return 'matched' if 'matched' in locks else 'native'


def fit_component(arm, comp, k, lam, fit_rows, y_fit, inner, eval_rows, target, ledger, given=None):
    """Inner OOF (three fits, or ``given`` models), cuts on the pooled inner OOF, outer refit, locks, decisions."""
    anchor = anchor_of(arm, comp)
    name = lam_name(lam)
    models = list(given) if given is not None else [
        ledger.fit(arm, f'{comp}.{k}.{name}.inner{j}', fit_rows[inner != j], y_fit[inner != j], anchor, lam)
        for j in range(3)]
    eta = _inner_eta(models, fit_rows, inner)
    entry = dict(lam=name, kind=A.kind_of(lam), anchor=anchor,
                 inner=[None if m is None else m.to_dict() for m in models],
                 inner_ranking=[None if m is None else A.ranking(m, fit_rows[inner == j])
                                for j, m in enumerate(models)])
    if any(m is None for m in models):
        return dict(entry, available=False, reason='an inner fit failed'), eta, None
    matched, native = _cuts(eta, y_fit, target)
    entry.update(matching=matched, native_cut=native)
    model = ledger.fit(arm, f'{comp}.{k}.{name}.outer', fit_rows, y_fit, anchor, lam)
    if model is None:
        return dict(entry, available=False, reason='the outer refit failed'), eta, None
    outer_entry, out = _outer(arm, comp, k, lam, model, fit_rows, eval_rows, matched, native)
    entry.update(outer_entry, available=True)
    return entry, eta, out


def fit_partition(arm, k, data, p, ledger, arrays, pooled):
    """One partition. Its arrays and pooled outer values are kept only when the partition completes: a stop inside it
    leaves its charged fits in the journal and keeps nothing else of it."""
    y, fold, t = data['y'], data['fold'], data['table']
    fit, at = fold != k, fold == k
    fit_rows, y_fit, inner = t[fit], y[fit], np.asarray(data['inner'][k])
    eval_rows = t[at].drop(columns='y')                       # outer labels never reach a fit, cut or lock
    target = data['targets'][k]
    part = dict(partition=k, rows=dict(fitting=int(fit.sum()), outer=int(at.sum())), target=target, components={})
    screen, local, outs = {}, {}, {}
    for lam in A.LAMBDAS:
        name = lam_name(lam)
        models = [ledger.fit(arm, f'C.{k}.{name}.inner{j}', fit_rows[inner != j], y_fit[inner != j], A.ANCHORS[arm],
                             lam) for j in range(3)]
        eta = _inner_eta(models, fit_rows, inner)
        ok = all(m is not None for m in models)
        screen[name] = dict(available=ok, models=models,
                            ap=float(average_precision_score(y_fit, eta)) if ok else None)
        local[f'{arm}.{k}.C.inner.{name}.eta'] = eta
    selected = choose(screen)
    part['screen'] = {n: dict(available=s['available'], ap=s['ap'],
                              failed=[j for j, m in enumerate(s['models']) if m is None],
                              models=[None if m is None else m.to_dict() for m in s['models']],
                              rankings=screen_rankings(s['models'], fit_rows, inner))
                      for n, s in screen.items()}
    part['selected'] = selected
    for comp in components(p, arm):
        if comp == 'C':
            if selected is None:
                part['components'][comp] = dict(available=False, reason='every spec failed in an inner fold')
                continue
            entry, _, out = fit_component(arm, 'C', k, lam_value(selected), fit_rows, y_fit, inner, eval_rows,
                                          target, ledger, given=screen[selected]['models'])
            entry['inner_source'] = f'{arm}.{k}.C.inner.{selected}.eta'
        elif comp == 'A0':
            if selected is None:
                part['components'][comp] = dict(available=False, reason="C's selected lam is unavailable")
                continue
            entry, eta, out = fit_component(arm, 'A0', k, lam_value(selected), fit_rows, y_fit, inner, eval_rows,
                                            target, ledger)
            local[f'{arm}.{k}.A0.inner.eta'] = eta
            entry['inner_source'] = f'{arm}.{k}.A0.inner.eta'
        else:                                                   # F: C's lam = inf member, reused by identity
            entry, _, out = fit_component(arm, 'F', k, inf, fit_rows, y_fit, inner, eval_rows, target, ledger)
            entry['inner_source'] = f'{arm}.{k}.C.inner.inf.eta'
        part['components'][comp] = entry
        if out is not None:
            outs[comp] = out
    arrays.update(local)
    for comp, out in outs.items():
        for col, values in out.items():
            pooled[comp][col][at] = values
    return part


def screen_rankings(models, fit_rows, inner):
    """Ranking diagnostics and degenerate-anchor flag of every screened inner model, on the inner rows it scored."""
    return [None if m is None else A.ranking(m, fit_rows[inner == j]) for j, m in enumerate(models)]


def fit_phase(inp, start):
    p, data = inp['p'], inp['data']
    ledger = Ledger(p['budget'], start)
    arrays, arms = {}, {}
    for arm in ARMS:
        N = len(data[arm]['y'])
        refs = references(arm, data[arm], inp['view'], p, inp['linear'], arrays)     # fit-free, before any fit
        pooled = {c: dict(eta=np.full(N, np.nan), matched=np.full(N, -1, 'i1'), native=np.full(N, -1, 'i1'),
                          confidence=np.full(N, np.nan)) for c in components(p, arm)}
        parts, stop = [], None
        ledger.begin(arm)
        for k in range(5):
            try:
                parts.append(fit_partition(arm, k, data[arm], p, ledger, arrays, pooled))
            except Stopped as exc:
                stop = dict(reason=str(exc), partition=k,
                            scope=f'partitions {k}-4 of {arm}: their components are unavailable; the fits charged in '
                                  f'partition {k} stay in the journal and nothing else of it is kept')
                break
        for comp, v in pooled.items():
            for col, a in v.items():
                arrays[f'{arm}.{comp}.outer.{col}'] = a
        arms[arm] = dict(partitions=parts, stop=stop, references=refs)
    return arms, arrays, ledger


def fits_record(inp, arms, ledger, manifest):
    return dict(binding=binding(inp), arms=arms, ledger=ledger.record(),
                archive=dict(file=PREDICTIONS, arrays=manifest),
                complete=all(a['stop'] is None for a in arms.values()), claim=CLAIM)


# --------------------------------------------------------------------------- fit-free references
STEP2B_MEMBER = dict(stage3_raw='stage3.b', stage1_proba='stage1.b', c_mean='c_mean.b', c_logit='c_logit.b')


MEMBER = dict(stage3_proba=lambda c: c['p3'], stage3_raw=lambda c: c['r3'], stage1_proba=lambda c: c['p1'],
              c_mean=lambda c: (c['p1'] + c['p3']) / 2,
              c_logit=lambda c: expit((S.clipped_logit(c['p1']) + S.clipped_logit(c['p3'])) / 2))


def member_scores(data):
    """The simple-reference members' fit-free scores (stage_value.members' formulas; evaluation requires equality)."""
    return {m: score(data) for m, score in MEMBER.items()}


def references(arm, data, view, p, linear, arrays):
    """The fit-free controls' fitting-local choices, made in the fit phase and sealed with the fits before any
    evaluation label is read (nesting.locks_before_labels): every member's matched cut (target T_k), S*_AP and S*_L
    per partition (registration simple_reference), B = S*_AP, and the sealed Linear's matched cut. Outer decisions
    come from scores and the locked cuts alone."""
    y, fold, N = data['y'], data['fold'], len(data['y'])
    members = p['simple_reference']['members'][arm]
    scores = member_scores(data)
    receipts = {m: S._matched(scores[m], data)[1] for m in members}
    decisions = {m: np.full(N, -1, 'i1') for m in members}
    score, d_ap, d_l, cut = np.full(N, np.nan), np.full(N, -1, 'i1'), np.full(N, -1, 'i1'), np.full(N, np.nan)
    choices = []
    for k in range(5):
        fit, at = fold != k, fold == k
        loss = {}
        for m in members:
            if receipts[m][k]['status'] == 'attained':
                decisions[m][at] = V.apply_cut(scores[m][at], receipts[m][k])
                d_fit = V.apply_cut(scores[m][fit], receipts[m][k])
                loss[m] = float(S.row_loss(y[fit], d_fit, np.ones(int(fit.sum()), bool)).mean())
        ap = {m: float(average_precision_score(y[fit], scores[m][fit])) for m in members}
        s_ap = next(m for m in members if ap[m] >= max(ap.values()) - TIE)
        s_l = next((m for m in members if m in loss and loss[m] <= min(loss.values()) + TIE), None)
        score[at], d_ap[at] = scores[s_ap][at], decisions[s_ap][at]
        if s_ap in loss:
            cut[at] = inf if receipts[s_ap][k]['cut'] is None else receipts[s_ap][k]['cut']
        if s_l is not None:
            d_l[at] = decisions[s_l][at]
        choices.append(dict(partition=k, ap=ap, loss=loss, s_ap=s_ap, s_l=s_l, cut=receipts[s_ap][k].get('cut'),
                            matched=receipts[s_ap][k]['status']))
    for m in members:
        arrays[f'{arm}.S.{m}.matched'] = decisions[m]
    lin, lin_receipts = linear_matched(arm, data, view, linear)
    arrays.update({f'{arm}.B.score': score, f'{arm}.B.decision': d_ap, f'{arm}.B.confidence': np.abs(score - cut),
                   f'{arm}.S_L.decision': d_l, f'{arm}.linear.matched': lin})
    return dict(simple_reference=dict(choices=choices, mixed_selection=len({c['s_ap'] for c in choices}) > 1),
                matching=receipts, linear=lin_receipts)


def linear_matched(arm, data, view, linear):
    """Matched decisions of the sealed Linear: its sealed inner ranking per partition, target T_k (fitting-local)."""
    y, fold = data['y'], data['fold']
    outer = np.asarray(view.streams[f'{arm}.linear']['ranking'], float)
    d, receipts = np.full(len(y), -1, 'i1'), []
    for k in range(5):
        fit, at = fold != k, fold == k
        inner = linear.get(f'{arm}.{k}')
        if inner is None or data['targets'][k] is None:
            receipts.append(dict(partition=k, status='unavailable'))
            continue
        require(len(inner) == int(fit.sum()), f'{arm}.{k}: sealed Linear inner ranking length')
        m = V.matched_cut(inner, y[fit], data['targets'][k])
        receipts.append(dict(m, partition=k))
        if m['status'] == 'attained':
            d[at] = V.apply_cut(outer[at], m)
    return d, receipts


def check_members(arm, data, ms, arrays, p):
    """The references' member scores and decisions equal the Step 2B members' (stage_value.members), exactly."""
    scores = member_scores(data)
    for m, name in STEP2B_MEMBER.items():
        if m in p['simple_reference']['members'][arm]:
            require(np.array_equal(scores[m], ms[name]['score']), f'{arm}: member score {m}')
            require(ms[name]['d'] is None or np.array_equal(arrays[f'{arm}.S.{m}.matched'], ms[name]['d']),
                    f'{arm}: member decisions {m}')


# --------------------------------------------------------------------------- evaluation
def _paurc(y, d, conf):
    return policy.partial_aurc(policy.risk_curve(y, d, conf, op.COST), FLOOR)


def _complete(values, decision=False):
    """A pooled array is usable only when every partition supplied it (no -1 decision, no non-finite value)."""
    return values if ((values >= 0).all() if decision else np.isfinite(values).all()) else None


def streams(arm, inp, fits_arm, arrays, ms):
    """Every evaluated stream: ranking score, matched decisions, native decisions, probability claim, confidence.
    Fitted and fit-free locked quantities come from the sealed predictions archive."""
    p, data, view = inp['p'], inp['data'][arm], inp['view']
    out = {}
    sealed = view.streams[data['reference']]
    out['R'] = dict(score=np.asarray(sealed['ranking'], float), d=np.asarray(sealed['decision']).astype('i1'),
                    confidence=np.asarray(sealed['confidence'], float), kind='sealed PR 45 reference, native calls',
                    calls='native', type=TYPES[data['reference'].split('.', 1)[1]])
    for comp in components(p, arm):          # registration failures: no outer model -> no score; no match -> no calls
        eta = _complete(arrays[f'{arm}.{comp}.outer.eta'])
        d = _complete(arrays[f'{arm}.{comp}.outer.matched'], True) if eta is not None else None
        out[comp] = dict(score=eta, d=d, native=_complete(arrays[f'{arm}.{comp}.outer.native'], True),
                         probability=None if eta is None else expit(eta), claim=True,
                         confidence=_complete(arrays[f'{arm}.{comp}.outer.confidence']) if d is not None else None,
                         kind='anchored fusion, matched-recall calls (p >= locked cut)',
                         type='log-odds eta (ranking score); expit(eta) is the probability claim')
    d = _complete(arrays[f'{arm}.B.decision'], True)
    out['B'] = dict(score=_complete(arrays[f'{arm}.B.score']), d=d,
                    confidence=_complete(arrays[f'{arm}.B.confidence']) if d is not None else None,
                    kind='B = S*_AP: fit-free, matched-recall calls, no probability claim',
                    type='the selected member\'s own score per partition (references.simple_reference.choices)',
                    mixed=fits_arm['references']['simple_reference']['mixed_selection'])
    out['S_L'] = dict(score=None, d=_complete(arrays[f'{arm}.S_L.decision'], True),
                      kind='S*_L matched-recall calls (loss comparator)', type='issued classification only')
    member_types = {'stage1.b': 'calibrated Stage 1 probability', 'stage3.b': 'raw Stage 3 model score '
                    '(ranking-only; probability column is the calibrated stream)', 'c_mean.b': 'mean of calibrated '
                    'probabilities (ranking-only)', 'c_logit.b': 'logit-mean of calibrated probabilities '
                    '(ranking-only)', 'c_gate.b': 'issued classification only'}
    for name in ('stage1.b', 'stage3.b', 'c_mean.b', 'c_logit.b', 'c_gate.b'):
        m = ms[name]
        out[name] = dict(score=m['score'], d=m['d'], probability=m['probability'] if name == 'stage1.b' else None,
                         claim=name == 'stage1.b', kind='fit-free control (Step 2B member), matched-recall calls',
                         type=member_types[name])
    out['stage3_proba'] = dict(score=data['p3'], d=_complete(arrays[f'{arm}.S.stage3_proba.matched'], True),
                               probability=data['p3'], claim=True,
                               kind='fit-free control: calibrated Stage 3 alone, matched-recall calls',
                               type='calibrated Stage 3 probability')
    for name in land.CANDIDATES[arm]:
        stream = f'{arm}.{name}'
        if stream != data['reference']:
            m = ms[stream]
            out[stream] = dict(score=m['score'], d=m['d'], kind='sealed PR 45 stream, native calls', calls='native',
                               type=TYPES[name])
    out['linear.matched'] = dict(score=None, d=_complete(arrays[f'{arm}.linear.matched'], True),
                                 kind='sealed Linear, matched-recall calls', type='issued classification only')
    for s in out.values():
        s['available'] = s.get('d') is not None or s.get('score') is not None
    return out


def reliability(y, p, bins=10):
    """Unweighted equal-width reliability bins: rows, mean predicted probability, observed positive rate."""
    edge = np.minimum((np.asarray(p) * bins).astype(int), bins - 1)
    return [dict(bin=b, rows=int(np.sum(edge == b)), predicted=_f(np.mean(p[edge == b])) if np.any(edge == b) else None,
                 observed=_f(np.mean(y[edge == b])) if np.any(edge == b) else None) for b in range(bins)]


def attribution(y, fold, st, arm):
    """Descriptive within-fold attribution diagnostics (registration endpoints.within_fold), outside the family."""
    alone = 'stage3.b' if A.ANCHORS[arm] == 'stage3_raw' else 'stage3_proba'
    pairs = [('C', 'F'), ('C', 'A0'), ('F', alone)]
    out = {}
    for a, b in pairs:
        if st.get(a, {}).get('score') is None or st.get(b, {}).get('score') is None:
            continue
        fd = [float(average_precision_score(y[fold == k], st[a]['score'][fold == k]) -
                    average_precision_score(y[fold == k], st[b]['score'][fold == k])) for k in range(5)]
        pooled = float(average_precision_score(y, st[a]['score']) - average_precision_score(y, st[b]['score']))
        out[f'{a} vs {b}'] = dict(within_fold=fd, within_fold_mean=float(np.mean(fd)), pooled=pooled,
                                  pooled_minus_within=pooled - float(np.mean(fd)))
    return out


def stream_metrics(y, fold, s):
    """The stream's calls are reported under 'matched' (matched effective recall) or 'native' (sealed PR 45 calls);
    C, A0 and F also report their native full-coverage cut."""
    every = np.ones(len(y), bool)
    entry = dict(kind=s['kind'], type=s.get('type'), available=bool(s['available']))
    if s.get('score') is not None:
        entry['ranking'] = dict(pooled=S._ranking(y, s['score'], every),
                                within_fold=[S._ranking(y[fold == k], s['score'][fold == k],
                                                        every[fold == k]) for k in range(5)])
    for key, name in (('d', s.get('calls', 'matched')), ('native', 'native')):
        if s.get(key) is not None:
            entry[name] = dict(
                issued=S._issued(y, s[key], every), whole=S._whole(y, s[key], every),
                by_fold=[S._whole(y[fold == k], s[key][fold == k], every[fold == k]) for k in range(5)])
    if s.get('claim') and s.get('probability') is not None:
        entry['probability'] = dict(S._probability(y, s['probability']), reliability=reliability(y, s['probability']))
    if s.get('confidence') is not None and s.get('d') is not None:
        entry['partial_aurc'] = dict(pooled=_paurc(y, s['d'], s['confidence']),
                                     fold=[_paurc(y[fold == k], s['d'][fold == k], s['confidence'][fold == k])
                                           for k in range(5)])
    return entry


def contrast_specs(arm, p):
    out = [('A.ap', 'C', 'R', 'ap', 'family'), ('A.loss', 'C', 'R', 'loss', 'family'),
           ('B.ap', 'B', 'R', 'ap', 'family'), ('B.loss', 'B', 'R', 'loss', 'family'),
           ('C vs F (ap)', 'C', 'F', 'ap', 'companion'), ('C vs F (loss)', 'C', 'F', 'loss', 'companion'),
           ('C vs S*_AP (ap)', 'C', 'B', 'ap', 'companion'), ('C vs S*_L (loss)', 'C', 'S_L', 'loss', 'companion')]
    if 'A0' in components(p, arm):
        out += [('C vs A0 (ap)', 'C', 'A0', 'ap', 'companion'), ('C vs A0 (loss)', 'C', 'A0', 'loss', 'companion'),
                ('A0 vs R (ap)', 'A0', 'R', 'ap', 'secondary'), ('A0 vs R (loss)', 'A0', 'R', 'loss', 'secondary')]
    anchor_alone = 'stage3.b' if A.ANCHORS[arm] == 'stage3_raw' else 'stage3_proba'
    out += [('F vs R (ap)', 'F', 'R', 'ap', 'secondary'), ('F vs R (loss)', 'F', 'R', 'loss', 'secondary'),
            ('F vs anchor alone (ap)', 'F', anchor_alone, 'ap', 'secondary'),
            ('F vs anchor alone (loss)', 'F', anchor_alone, 'loss', 'secondary')]
    for name in ('stage1.b', 'stage3.b', 'stage3_proba', 'c_mean.b', 'c_logit.b'):
        out += [(f'C vs {name} (ap)', 'C', name, 'ap', 'secondary'),
                (f'C vs {name} (loss)', 'C', name, 'loss', 'secondary')]
    out += [('C vs c_gate.b (loss)', 'C', 'c_gate.b', 'loss', 'secondary'),
            ('C vs linear.matched (loss)', 'C', 'linear.matched', 'loss', 'secondary')]
    for name in land.CANDIDATES[arm]:
        stream = f'{arm}.{name}'
        if name != land.REFERENCE[arm]:
            out += [(f'C vs {stream} (ap)', 'C', stream, 'ap', 'secondary'),
                    (f'C vs {stream} (loss)', 'C', stream, 'loss', 'secondary')]
    return out


def register_contrasts(arm, y, fold, st, specs, boot):
    """Point estimates and fold benefits now; replicate columns and AP functions registered on the shared draws."""
    every = np.ones(len(y), bool)
    out, registered = {}, set()
    for key, cand, comp, endpoint, role in specs:
        a, b = st.get(cand, {}), st.get(comp, {})
        c = dict(candidate=cand, comparator=comp, endpoint=endpoint, role=role)
        field = 'score' if endpoint == 'ap' else 'd'
        if a.get(field) is None or b.get(field) is None:
            out[key] = dict(c, available=False, reason='a stream is unavailable')
            continue
        if endpoint == 'ap':
            folds = [float(average_precision_score(y[fold == k], a['score'][fold == k]) -
                           average_precision_score(y[fold == k], b['score'][fold == k])) for k in range(5)]
            benefit = float(average_precision_score(y, a['score']) - average_precision_score(y, b['score']))
            for name in (cand, comp):
                if (arm, name) not in registered:
                    boot.function(slug(f'{arm}.ap.{name}'), S._ap_function(y, st[name]['score']))
                    registered.add((arm, name))
            gap, rep = 0., [slug(f'{arm}.ap.{cand}'), slug(f'{arm}.ap.{comp}')]
            flag = 'mixed_selection' if 'B' in (cand, comp) and st['B'].get('mixed') else None
        else:
            diff = S.row_loss(y, b['d'], every) - S.row_loss(y, a['d'], every)      # comparator minus candidate
            folds = [float(diff[fold == k].mean()) for k in range(5)]
            benefit = float(diff.mean())
            name = slug(f'{arm}.loss.{key}')
            boot.column(name, diff)
            gap = float(S._whole(y, a['d'], every)['effective_recall'] - S._whole(y, b['d'], every)['effective_recall'])
            rep, flag = [name], None
        out[key] = dict(c, available=True, benefit=benefit, fold=folds, sd=float(np.std(folds, ddof=1)), gap=gap,
                        replicates=rep, flag=flag)
    return out


def finish_contrasts(cs, reps):
    for c in cs.values():
        if not c['available']:                # registration family.inactive: it stays in the family, inconclusive
            c.update({level: dict(interval=None, verdict='inconclusive: unavailable') for level in LEVELS})
            continue
        names = c.pop('replicates')
        if reps is None:
            values = None
        elif c['endpoint'] == 'ap':
            values = reps[names[0]] - reps[names[1]]
        else:
            values = reps[names[0]] / reps['__rows__']
        for level, q in LEVELS.items():
            if values is None:
                c[level] = dict(interval=None, verdict='inconclusive: bootstrap stopped')
                continue
            lo, hi = (float(v) for v in np.quantile(values[np.isfinite(values)], q))
            v = verdict(lo, hi, c['benefit'], c['sd'], True, c['gap'])
            if c['flag'] == 'mixed_selection':
                v = 'inconclusive: mixed_selection'
            c[level] = dict(interval=[lo, hi], verdict=v)
    return cs


def meets(v, need):
    return v == 'improved' if need == 'improved' else v in ('improved', 'comparable', 'noninferior')


def chains(arm, p, cs):
    """Fixed sequence per endpoint at the family level; a failed, unavailable or inconclusive step stops the chain."""
    out = {}
    for endpoint in ('ap', 'loss'):
        slot = cs[f'A.{endpoint}']
        alive = meets(slot['family']['verdict'], 'improved')
        steps = [dict(test=f'{arm}.A.{endpoint}', tested=True, passed=alive, required='improved',
                      verdict=slot['family']['verdict'])]
        for step in p['family']['chains'][f'{arm}.A.{endpoint}']:
            need = 'noninferior' if (step == 'C vs A0' and endpoint == 'loss') else 'improved'
            c = cs[f'{step} ({endpoint})']
            if alive:
                alive = meets(c['family']['verdict'], need)
                steps.append(dict(test=step, tested=True, passed=alive, required=need, verdict=c['family']['verdict']))
            else:
                steps.append(dict(test=step, tested=False, passed=False, required=need,
                                  secondary=c['secondary']['verdict'],
                                  reason='a predecessor failed or was unavailable: secondary (95%) only, no label'))
        out[endpoint] = steps
    return out


def labels(arm, p, chain):
    def formal(step, endpoint):
        return any(s['test'] == step and s['tested'] and s['passed'] for s in chain[endpoint])
    voters = formal('C vs F', 'ap') and formal('C vs F', 'loss')
    out = dict(complementary_voter_value=voters,
               added_stage4_value=voters and formal('C vs S*_AP', 'ap') and formal('C vs S*_L', 'loss'))
    if arm in p['family']['labels']['new_evidence']['arms']:
        out['new_evidence'] = formal('C vs A0', 'ap') and formal('C vs A0', 'loss')
    return out


def support(y, fold, d):
    """The inherited PR 45 support floor (protocol 1.0 endpoints.safeguards and 1.0.1 inner_support_scope;
    ``arbiter_operating.floors``) on each outer fold's issued set. It counts issued rows by TRUE class:
    positive_kept = TP + FN and negative_kept = FP + TN, at least 20 each, with coverage and each class retention at
    least 0.50. The denominator is the fold's rows. It is not a count of issued positive or negative decisions. Every
    Step 3B stream issues every row (full coverage), so coverage and retention are 1, and the binding floor is the
    registered one: at least 20 issued rows of each true class in every fold."""
    rows = []
    for k in range(5):
        m = fold == k
        s = op.summary(y[m], d[m], np.ones(int(m.sum()), bool))
        rows.append(dict(fold=k, rows=s['rows'], issued=s['kept'], positive_kept=s['positive_kept'],
                         negative_kept=s['negative_kept'],
                         supported=bool(min(s['positive_kept'], s['negative_kept']) >= 20 and op.floors(s))))
    return dict(folds=rows, passed=all(r['supported'] for r in rows))


def safeguards(name, st, metrics, y, fold):
    m, r = metrics.get(name, {}), metrics['R']
    if 'matched' not in m:
        return dict(passed=False, reason='no decisions')
    out = dict(support=support(y, fold, st[name]['d']))
    drop = r['native']['whole']['effective_recall'] - m['matched']['whole']['effective_recall']
    out['effective_recall'] = dict(drop=drop, passed=drop <= .02)
    if 'partial_aurc' in m and 'partial_aurc' in r:
        inc = m['partial_aurc']['pooled'] - r['partial_aurc']['pooled']
        out['partial_aurc'] = dict(increase=inc, passed=inc <= .005, fold=[
            a - b for a, b in zip(m['partial_aurc']['fold'], r['partial_aurc']['fold'])])
    else:
        out['partial_aurc'] = dict(increase=None, passed=False, reason='confidence unavailable: not established')
    if st[name].get('claim'):
        if 'probability' in m:
            stage1 = metrics['stage1.b']['probability']['brier']
            out['probability'] = dict(ece=m['probability']['ece'], brier=m['probability']['brier'],
                                      stage1_brier=stage1, passed=m['probability']['ece'] <= .05 and
                                      m['probability']['brier'] <= stage1 + .005)
        else:
            out['probability'] = dict(passed=False, reason='probability unavailable')
    out['passed'] = all(v['passed'] for v in out.values())
    return out


def quantities(seal, arm, reference, info, ms_member_single):
    """Route B gain from the sealed configurations: fitted Stage 4 quantities and row trace, R against B."""
    name = reference.split('.', 1)[1]
    per = []
    for k in range(5):
        lock = seal['folds'][f'{arm}.{k}']['locks'][name]
        if 'configurations' in lock:
            n_fit = max(len([x for x in c if x != 'weights']) + len(c['weights']) for c in lock['configurations'])
            n_fit += 0 if lock['cut'] is None else 1
            per.append(dict(fitted=n_fit, exact=True, row_trace=5,
                            basis='voter cuts and vote weights of the sealed formula configuration; votes, margin, '
                                  'decision per row'))
        else:
            trees, depth = lock['params']['n_estimators'], lock['params']['max_depth']
            per.append(dict(fitted=trees + 1, fitted_upper=trees * (2 ** (depth + 1) - 1) + 1, exact=False,
                            row_trace=trees + 2, trees=trees, depth=depth, features=list(nested.STAGE4_FEATURES),
                            basis='lower bound: one leaf value per tree plus the class cut; the fitted trees are not '
                                  'sealed'))
    b = [dict(fitted=1, exact=True, row_trace=1 if ms_member_single[c['s_ap']] else 2) for c in info['choices']]
    gain = all(bb['fitted'] < rr['fitted'] and bb['row_trace'] < rr['row_trace'] for bb, rr in zip(b, per))
    return dict(reference=per, B=b, gain=gain)


def recoveries(y, route, d_ref, d):
    return {state: dict(rows=int(np.sum(route == state)),
                        recovered=int(np.sum((route == state) & (d_ref != y) & (d == y))),
                        regressed=int(np.sum((route == state) & (d_ref == y) & (d != y)))) for state in STATES}


def _model_row(part, comp):
    c = part['components'].get(comp, {})
    if not c.get('available'):
        return dict(partition=part['partition'], available=False)
    m, matched = c['model'], c['locks'].get('matched', {}).get('cut', 'unavailable')
    return dict(partition=part['partition'], lam=c['lam'], kind=c['kind'], anchor=c['anchor'],
                intercept=m['intercept'], alpha=m['alpha'], theta=m['theta'], theta_nonzero=[t > 0 for t in m['theta']],
                degenerate_anchor=m['alpha'] == 0, cuts=dict(matched=matched, native=c['locks']['native']['cut']),
                boundary=c['matching'].get('boundary'), ranking=c['ranking'], trace_exact=c['trace']['exact'])


def behaviour(fits_arm):
    """Per-partition model behaviour of C (selected lam) and of the fitted controls A0 and F."""
    rows = {comp: [_model_row(part, comp) for part in fits_arm['partitions']]
            for comp in ('C', 'A0', 'F') if any(comp in part['components'] for part in fits_arm['partitions'])}
    c = rows.get('C', [])
    for row, part in zip(c, fits_arm['partitions']):
        row['selected'] = part['selected']
    return dict(partitions=c, controls={k: v for k, v in rows.items() if k != 'C'},
                finite_lam=sum(r.get('selected') not in (None, 'inf') for r in c),
                anchor_only=sum(r.get('selected') == 'inf' for r in c),
                supplemental_nonzero=[sum(r['theta_nonzero']) if 'theta_nonzero' in r else None for r in c])


def f_integrity(y, fold, eta_f, fits_arm, anchor_score):
    """Within each partition F's outer ranking is the anchor's (registration endpoints.within_fold)."""
    out = []
    for part in fits_arm['partitions']:
        k, f = part['partition'], part['components'].get('F', {})
        if not f.get('available'):
            out.append(dict(partition=k, status='unavailable'))
            continue
        r = f['ranking']
        if r['degenerate_anchor']:
            out.append(dict(partition=k, status='not applicable: degenerate anchor'))
            continue
        at = fold == k
        diff = float(average_precision_score(y[at], eta_f[at]) - average_precision_score(y[at], anchor_score[at]))
        ok = r['reversals'] == 0 and (diff == 0 or r['clip_ties'] + r['rounding_ties'] > 0)
        out.append(dict(partition=k, reversals=r['reversals'], clip_ties=r['clip_ties'],
                        rounding_ties=r['rounding_ties'], within_fold_ap_difference=diff,
                        status='holds' if ok else 'integrity failure'))
    return out


def carry(arm, route_a, route_b, lab, chain):
    failed = [s['test'] for e in chain.values() for s in e if s['tested'] and not s['passed']]
    if route_a['qualifies'] and lab['added_stage4_value']:
        return dict(step=1, classifier='C', labels=[k for k, v in lab.items() if v])
    if route_b['qualifies']:
        return dict(step=2, classifier='B', labels=['simplification: noninferior to PR 45 with a traceability gain'])
    if route_a['qualifies']:
        return dict(step=3, classifier='C', labels=['improves on PR 45; added Stage 4 value not demonstrated'],
                    failed_companions=failed, note='a failed C vs F leaves recalibration and re-cutting of Stage 3 as '
                                                   'a possible source of the gain')
    return dict(step=4, classifier=None, labels=['no new classifier: the PR 45 reference and its native calls remain'])


def evaluate_phase(inp, fits, arrays, deadline=None, stopped=None):
    """Metrics, contrasts on the shared draws, chains, labels, safeguards, routes and carry, from the sealed fits.
    ``stopped`` replays a recorded bootstrap stop: the draws are then not run past it (verify)."""
    p, view = inp['p'], inp['view']
    any_arm = inp['data'][ARMS[0]]
    y, fold = any_arm['y'], any_arm['fold']
    boot = S.Replicates(y, fold)
    per, eval_arrays = {}, {}
    for arm in ARMS:
        data = inp['data'][arm]
        ms = S.members(data, view)
        check_members(arm, data, ms, arrays, p)
        st = streams(arm, inp, fits['arms'][arm], arrays, ms)
        metrics = {name: stream_metrics(y, fold, s) for name, s in st.items()}
        cs = register_contrasts(arm, y, fold, st, contrast_specs(arm, p), boot)
        per[arm] = dict(data=data, st=st, metrics=metrics, cs=cs, ref=fits['arms'][arm]['references'])
    reps, stops = None, list(stopped or [])
    if stopped is None:
        try:
            reps = boot.run(deadline)
        except S.Stopped as exc:
            stops = [f'bootstrap: {exc}']
    if reps is not None:
        for name, v in reps.items():
            eval_arrays[slug(f'replicate.{name}')] = np.asarray(v, float)
    out, handoff = {}, {}
    for arm in ARMS:
        a = per[arm]
        data, st, metrics, cs = a['data'], a['st'], a['metrics'], finish_contrasts(a['cs'], reps)
        chain = chains(arm, p, cs)
        lab = labels(arm, p, chain)
        guarded = ('C', 'B', 'F', 'A0') if 'A0' in st else ('C', 'B', 'F')
        guards = {name: safeguards(name, st, metrics, y, fold) for name in guarded}
        trace_ok = all(part['components'].get('C', {}).get('trace', {}).get('exact', False)
                       for part in fits['arms'][arm]['partitions']) and len(fits['arms'][arm]['partitions']) == 5
        route_a = dict(slots={e: cs[f'A.{e}']['family']['verdict'] for e in ('ap', 'loss')},
                       safeguards=guards['C']['passed'], traceability=trace_ok if arm == 'glass' else None)
        route_a['qualifies'] = bool(all(meets(v, 'improved') for v in route_a['slots'].values()) and
                                    route_a['safeguards'] and (trace_ok if arm == 'glass' else True))
        single = dict(stage3_proba=True, stage3_raw=True, stage1_proba=True, c_mean=False, c_logit=False)
        info = a['ref']['simple_reference']
        gain = quantities(inp['seal'], arm, data['reference'], info, single)
        route_b = dict(slots={e: cs[f'B.{e}']['family']['verdict'] for e in ('ap', 'loss')},
                       safeguards=guards['B']['passed'], traceability_gain=gain)
        route_b['qualifies'] = bool(all(meets(v, 'noninferior') for v in route_b['slots'].values()) and
                                    route_b['safeguards'] and gain['gain'])
        anchor_alone = data['r3'] if A.ANCHORS[arm] == 'stage3_raw' else data['p3']
        integrity = f_integrity(y, fold, arrays[f'{arm}.F.outer.eta'], fits['arms'][arm], anchor_alone)
        broken = [r['partition'] for r in integrity if r['status'] == 'integrity failure']
        caveats = [f'F ranking integrity failed in partitions {broken} (registration endpoints.within_fold: recorded '
                   'and reported). There F is not the anchor-only recalibration that attribution assumes, so C vs F '
                   'does not isolate the Stage 1 and router terms: complementary voter value, added Stage 4 value and '
                   'the F vs anchor-alone attribution carry this flag.'] if broken else []
        decision = carry(arm, route_a, route_b, lab, chain)
        if caveats and decision['step'] in (1, 3):
            decision['caveats'] = caveats
        attributed = attribution(y, fold, st, arm)
        for key, entry in attributed.items():
            if 'F' in key.split(' vs '):
                entry['f_integrity'] = f'failure in partitions {broken}' if broken else 'holds'
        capacity = dict(C=[part['components'].get('C', {}).get('complexity')
                           for part in fits['arms'][arm]['partitions']], R=gain['reference'], B=gain['B'])
        out[arm] = dict(reference=data['reference'], R_ref=data['R_ref'], targets=data['targets'],
                        simple_reference=info, metrics=metrics, contrasts=cs, chains=chain, labels=lab,
                        safeguards=guards, routes=dict(A=route_a, B=route_b), carry=decision,
                        behaviour=behaviour(fits['arms'][arm]), capacity=capacity,
                        f_integrity=dict(partitions=integrity, holds=not broken, failures=broken,
                                         not_applicable=[r['partition'] for r in integrity
                                                         if r['status'].startswith('not applicable')]),
                        label_caveats=caveats,
                        recoveries={name: recoveries(y, data['route'], st['R']['d'], st[name]['d'])
                                    for name in ('C', 'F', 'A0', 'B') if st.get(name, {}).get('d') is not None},
                        attribution=attributed)
        handoff[arm] = handoff_arm(arm, decision, info, fits['arms'][arm])
    body = dict(binding=binding(inp), family=dict(m=p['family']['m'], level=1 - FAMILY, slots=p['family']['slots']),
                draws=dict(seed=S.SEED, replicates=S.REPLICATES, chunk=S.CHUNK, complete=reps is not None),
                arms=out, stops=stops, complete=reps is not None and fits['complete'], tiers=p['reporting']['tiers'],
                limitations=p['limitations'], claim=CLAIM)
    return body, eval_arrays, dict(binding=binding(inp), arms=handoff, commit4=p['handoff']['commit4'], claim=CLAIM)


def handoff_arm(arm, decision, info, fits_arm):
    c = decision['classifier']
    if c is None:
        return dict(carried=None, baseline=f'{arm}: the PR 45 reference stream and its native calls')
    common = dict(carried=c, step=decision['step'], labels=decision['labels'], caveats=decision.get('caveats', []),
                  operating_point='matched effective recall (the per-partition locked cut, never re-chosen)',
                  not_reliability='descriptive margins (including -inf at saturated or all-negative cuts) are not '
                                  'decision-reliability scores')
    if c == 'C':
        raw = A.ANCHORS[arm] == 'stage3_raw'
        return dict(common, streams=[f'{arm}.C.outer.eta', f'{arm}.C.outer.matched'],
                    decision='p = expit(eta) >= locked cut of its partition', probability_claim=True,
                    raw_stage3_contract='required: GLASS stage3_raw new-row extension and reload check (Commit 4)'
                    if raw else 'not used',
                    locks=[part['components']['C'].get('locks') for part in fits_arm['partitions']])
    return dict(common, streams=[f'{arm}.B.score', f'{arm}.B.decision'],
                decision='member score >= its fitting-local matched cut of the partition', probability_claim=False,
                members=[x['s_ap'] for x in info['choices']], cuts=[x['cut'] for x in info['choices']],
                raw_stage3_contract='required: GLASS stage3_raw new-row extension (Commit 4)' if any(
                    x['s_ap'] == 'stage3_raw' for x in info['choices']) else 'not used')


# --------------------------------------------------------------------------- run, resume, verify, authenticate
def _write(run, name, body, root):
    records.write_run_record(run, name, body)
    saved = records.read_run_record(run.run_id, name, root=root)
    require(saved['content_sha256'] == records.content_digest(body), name + ' write mismatch')
    return saved['content_sha256']


def reopen(run_id, root):
    """The run handle of an authenticated run, rebuilt from its plan record, to add the missing records. Every record
    carries the run's code and environment identity, so this session's must be the recorded ones."""
    from upstream_regeneration.records import environment
    saved = records.read_run_record(run_id, RECORDS[0], root=root)
    r = saved['run']
    require(records.code_identity(code_files=CODE) == saved['code'], 'Code differs from the run being resumed')
    require(environment() == saved['environment'], 'Environment differs from the run being resumed')
    written = [n for n in (*RECORDS, FIT_RUNTIME, RUNTIME) if (Path(root) / run_id / f'{n}.json').exists()]
    return records.Run(run_id=run_id, commit=r['commit'], notebook=r['notebook'], seeds=saved['seeds'],
                       started_utc=r['started_utc'], code=saved['code'], environment=saved['environment'],
                       root=Path(root), written=written)


def resumable(inp, run_id, root):
    """The authenticated fit boundary of an interrupted run: plan, fits, predictions archive and fit runtime sealed,
    the plan equal to the current inputs and the fits replayed exactly. Nothing of the evaluation may exist."""
    run_obj = reopen(run_id, root)
    later = [f'{n}.json' for n in (*RECORDS[2:], RUNTIME)] + [EVALUATION]
    require(not any((run_obj.folder / name).exists() for name in later), 'Evaluation already written: no overwrite')
    saved = {n: records.read_run_record(run_id, n, root=root) for n in (*RECORDS[:2], FIT_RUNTIME)}
    require(saved[RECORDS[0]]['content_sha256'] == records.content_digest(plan(inp)) and
            saved[RECORDS[1]]['binding'] == binding(inp), 'Run bound to other inputs')
    fits = saved[RECORDS[1]]
    land._archive(run_obj.folder, PREDICTIONS, None, fits['archive']['arrays'], write=False)
    with np.load(run_obj.folder / PREDICTIONS, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    replay_fits(inp, fits, arrays)
    digests = {n: saved[n]['content_sha256'] for n in saved}
    return run_obj, fits, arrays, digests, saved[FIT_RUNTIME]['seconds']['elapsed']


def _warnings(caught):
    distinct = sorted({f'{w.category.__name__}: {w.message}' for w in caught})
    return dict(count=len(caught), distinct=distinct[:50])


def run(root=ROOT, logs=P.PR45, inp=None, resume=None):
    """Plan, fits and the fit runtime are sealed before the evaluation starts. A resumed run starts from that
    boundary; its evaluation time counts against the total left by the original session."""
    start = perf_counter()
    inp = inp or authenticated(root, logs)
    seconds = inp['p']['budget']['seconds']
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if resume:
            run_obj, fits, arrays, digests, prior = resumable(inp, resume, root)
        else:
            prior = 0.
            run_obj = records.start_run(commit=3, seeds=dict(bootstrap=S.SEED, inner_folds=nested.INNER_SEED),
                                        notebook=nested.NOTEBOOK, root=root, code_files=CODE)
            digests = {RECORDS[0]: _write(run_obj, RECORDS[0], plan(inp), root)}
            t0 = perf_counter()
            arms, arrays, ledger = fit_phase(inp, start)
            fit_seconds = perf_counter() - t0
            manifest = land._manifest(arrays)
            fits = fits_record(inp, arms, ledger, manifest)
            digests[RECORDS[1]] = _write(run_obj, RECORDS[1], fits, root)
            land._archive(run_obj.folder, PREDICTIONS, arrays, manifest, write=True)
            records.write_run_record(run_obj, FIT_RUNTIME, dict(
                seconds=dict(fits=fit_seconds, elapsed=perf_counter() - start),
                fit_events=[dict(arm=e['arm'], key=e['key'], status=e['status'], seconds=e.get('seconds'),
                                 warnings=e.get('warnings', [])) for e in ledger.events],
                fit_stops={arm: arms[arm]['stop'] for arm in ARMS}, warnings=_warnings(caught)))
            digests[FIT_RUNTIME] = records.read_run_record(run_obj.run_id, FIT_RUNTIME, root=root)['content_sha256']
        boundary = len(caught)
        t0 = perf_counter()
        deadline = S.Deadline(t0, min(seconds['evaluation'], seconds['total'] - prior - (t0 - start)))
        body, eval_arrays, handoff = evaluate_phase(inp, fits, arrays, deadline)
        eval_seconds = perf_counter() - t0
        e_manifest = land._manifest(eval_arrays)
        body['archives'] = dict(predictions=dict(file=PREDICTIONS, arrays=fits['archive']['arrays']),
                                evaluation=dict(file=EVALUATION, arrays=e_manifest))
        land._archive(run_obj.folder, EVALUATION, eval_arrays, e_manifest, write=True)
        digests[RECORDS[2]] = _write(run_obj, RECORDS[2], body, root)
        digests[RECORDS[3]] = _write(run_obj, RECORDS[3], handoff, root)
        later = caught[boundary:]
    records.write_run_record(run_obj, RUNTIME, dict(
        seconds=dict(evaluation=eval_seconds, session=perf_counter() - start, before_this_session=prior),
        resumed=bool(resume), inference=inference_cost(inp, fits), stops=body['stops'],
        fit_stops={arm: fits['arms'][arm]['stop'] for arm in ARMS}, warnings=_warnings(later), content=digests,
        complete=body['complete']))
    return run_obj.run_id, digests


def _columns(table):
    return dict(p1=table.stage1_proba.to_numpy(float), p3=table.stage3_proba.to_numpy(float),
                r3=table.stage3_raw.to_numpy(float))


def inference_cost(inp, fits, repeats=5):
    """Stage 4 scoring time per row of each partition's locked procedure, from the Stage 4 input columns (best of
    ``repeats`` on all training rows, one process; Stages 1-3 and I/O excluded):
    - C: anchored_fusion.score (validation, transforms, eta, probability) and the comparison with its locked cut;
    - B: the selected member's score from its input columns and the comparison with its matched cut.
    R's frozen production path is not loaded in Step 3B, so R is not measured."""
    out = {}
    for arm in ARMS:
        t = inp['data'][arm]['table'].drop(columns='y')
        c_us, b_us = [], []

        def per_row(fn):
            return min(_timed(fn) for _ in range(repeats)) / len(t) * 1e6
        for part in fits['arms'][arm]['partitions']:
            c = part['components'].get('C', {})
            if c.get('available'):
                model, cut = model_from(c['model']), c['locks'].get('matched', c['locks']['native'])['cut']
                threshold = inf if cut is None else cut
                c_us.append(dict(partition=part['partition'], microseconds_per_row=per_row(
                    lambda: A.score(model, t)['probability'] >= threshold)))
        for choice in fits['arms'][arm]['references']['simple_reference']['choices']:
            if choice['matched'] == 'attained':
                member, threshold = MEMBER[choice['s_ap']], inf if choice['cut'] is None else choice['cut']
                b_us.append(dict(partition=choice['partition'], member=choice['s_ap'], microseconds_per_row=per_row(
                    lambda: member(_columns(t)) >= threshold)))
        out[arm] = dict(rows=len(t), C=c_us, B=b_us,
                        R='not measured: the frozen PR 45 production path is not loaded in Step 3B')
    return out


def _timed(fn):
    t0 = perf_counter()
    fn()
    return perf_counter() - t0


POOLED = dict(eta=(np.nan, 'f8'), matched=(-1, 'i1'), native=(-1, 'i1'), confidence=(np.nan, 'f8'))   # sentinels


def registered_spec(arm, comp, selected):
    """The anchor and lam name the registration gives a component in a partition, from C's verified selection:
    C = the selected spec on the arm's anchor; A0 = C's selected lam on the calibrated anchor; F = lam inf on the
    arm's anchor. Without a selected spec, C and A0 have none."""
    if comp == 'F':
        return A.ANCHORS[arm], lam_name(inf)
    return anchor_of(arm, comp), selected


def _recorded_lam(m):
    return 'inf' if m['lam'] == 'inf' else lam_name(m['lam'])


def _archived(arrays, key):
    require(key in arrays, 'The archive lacks ' + key)
    return arrays[key]


def _slots(recorded, anchor, name, rows, y, inner, where):
    """One spec's three inner fits: every recorded model must carry the registered anchor and lam and the identity
    recomputed from the authenticated rows. Returns the models (None where the fit failed) and the three identities."""
    lam = lam_value(name)
    ids = [A.fit_identity(rows[inner != j], y[inner != j], anchor, lam) for j in range(3)]
    require(len(recorded) == 3, where + ': three inner fits')
    for j, m in enumerate(recorded):
        require(m is None or (m['anchor'] == anchor and _recorded_lam(m) == name and m['identity'] == ids[j]),
                f'{where}: inner model {j} is not the registered spec')
    return [None if m is None else model_from(m) for m in recorded], ids


def replay_partition(arm, part, data, p, arrays, rebuilt, keys):
    """One partition under the registered procedure, without refitting: the screen's membership, identities,
    predictions, APs and ranking diagnostics; the selection; each component's registered spec, inner predictions,
    availability, cuts and outer replay (written into ``rebuilt``). Returns the fitting operations the registration
    implies, in order, as (journal key, identity, recorded model or None)."""
    k, where = part['partition'], f'{arm}.{part["partition"]}'
    y, fold, t = data['y'], data['fold'], data['table']
    fit, at = fold != k, fold == k
    fit_rows, y_fit, inner = t[fit], y[fit], np.asarray(data['inner'][k])
    eval_rows = t[at].drop(columns='y')
    require(part['rows'] == dict(fitting=int(fit.sum()), outer=int(at.sum())) and
            part['target'] == data['targets'][k], where + ': rows or target')
    names = [lam_name(lam) for lam in A.LAMBDAS]
    require(sorted(part['screen']) == sorted(names), where + ': screen membership differs from the candidate space')
    ops, screened = [], {}
    for name in names:
        s, key = part['screen'][name], f'{arm}.{k}.C.inner.{name}.eta'
        keys.add(key)
        models, ids = _slots(s['models'], A.ANCHORS[arm], name, fit_rows, y_fit, inner, f'{where}.C.{name}')
        eta, ok = _inner_eta(models, fit_rows, inner), None not in models
        require(s['failed'] == [j for j, m in enumerate(models) if m is None] and s['available'] == ok and
                s['ap'] == (float(average_precision_score(y_fit, eta)) if ok else None) and
                np.array_equal(eta, _archived(arrays, key), equal_nan=True) and
                screen_rankings(models, fit_rows, inner) == s['rankings'], f'{where}: screen {name}')
        ops += [(f'C.{k}.{name}.inner{j}', ids[j], s['models'][j]) for j in range(3)]
        screened[name] = models, ids, eta
    selected = part['selected']
    require(selected == choose({n: dict(available=part['screen'][n]['available'], ap=part['screen'][n]['ap'])
                                for n in names}), where + ': selection')
    require(sorted(part['components']) == sorted(components(p, arm)),
            where + ': components differ from the registration')
    for comp in components(p, arm):
        e, (anchor, name) = part['components'][comp], registered_spec(arm, comp, selected)
        if name is None:                                  # no selected spec: C and A0 are not fitted
            require(not e['available'] and 'inner' not in e, f'{where}.{comp}: fitted without a selected spec')
            continue
        source = f'{arm}.{k}.A0.inner.eta' if comp == 'A0' else f'{arm}.{k}.C.inner.{name}.eta'
        require(e['anchor'] == anchor and e['lam'] == name and e['kind'] == A.kind_of(lam_value(name)) and
                e['inner_source'] == source, f'{where}.{comp}: not the registered spec')
        if comp == 'A0':                                  # its own three inner fits
            keys.add(source)
            models, ids = _slots(e['inner'], anchor, name, fit_rows, y_fit, inner, f'{where}.A0')
            eta = _inner_eta(models, fit_rows, inner)
            require(np.array_equal(eta, _archived(arrays, source), equal_nan=True), f'{where}.A0: inner predictions')
        else:                                             # C: the selected screen fits; F: the lam = inf screen fits
            require(e['inner'] == part['screen'][name]['models'],
                    f'{where}.{comp}: inner models are not the screened ones')
            models, ids, eta = screened[name]
        if comp != 'C':
            ops += [(f'{comp}.{k}.{name}.inner{j}', ids[j], e['inner'][j]) for j in range(3)]
        require(e['inner_ranking'] == [None if m is None else A.ranking(m, fit_rows[inner == j])
                                       for j, m in enumerate(models)], f'{where}.{comp}: inner ranking diagnostics')
        if None in models:                                # an inner fit failed: no cut, no refit
            require(not e['available'] and 'matching' not in e and 'model' not in e, f'{where}.{comp}: availability')
            continue
        matched, native = _cuts(eta, y_fit, data['targets'][k])
        require(e['matching'] == matched and e['native_cut'] == native, f'{where}.{comp}: cuts')
        identity = A.fit_identity(fit_rows, y_fit, anchor, lam_value(name))
        ops.append((f'{comp}.{k}.{name}.outer', identity, e.get('model')))
        if not e['available']:                            # the refit failed; the journal must show it
            require('model' not in e, f'{where}.{comp}: availability')
            continue
        m = e['model']
        require(m['anchor'] == anchor and _recorded_lam(m) == name and m['identity'] == identity,
                f'{where}.{comp}: the outer model is not the registered spec')
        entry, out = _outer(arm, comp, k, lam_value(name), model_from(m), fit_rows, eval_rows, matched, native)
        require(all(entry[f] == e[f] for f in ('locks', 'trace', 'ranking', 'complexity')),
                f'{where}.{comp}: locks, ranking, complexity or trace')
        for col, values in out.items():
            rebuilt[comp][col][at] = values
    return ops


def _parse_key(key):
    """'C.2.0.1.inner0' -> ('C', 2, '0.1', 0); 'F.2.inf.outer' -> ('F', 2, 'inf', None)."""
    comp, k, rest = key.split('.', 2)
    if rest.endswith('.outer'):
        return comp, int(k), rest[:-len('.outer')], None
    name, j = rest.rsplit('.inner', 1)
    return comp, int(k), name, int(j)


def reconcile_journal(arm, ops, journal, stop, data, p):
    """The arm's fit journal against the registered operations, without refitting:
    - the replayed partitions' operations, exactly and in order (keys and recomputed identities);
    - then, for a stopped arm only, a prefix of the stopped partition's registered sequence, each identity recomputed
      from its key's registered spec, and the stop's registered reason (a fit-cap stop at exactly the cap);
    - the first use of an identity is charged, and its outcome is the recorded model (completed, same iterations) or
      its absence (failed); every later use is a cache hit of that first use, and its recorded model is the same."""
    events = [e for e in journal if e['arm'] == arm]
    require([(e['key'], e['identity']) for e in events[:len(ops)]] == [(key, i) for key, i, _ in ops],
            f'{arm}: the fit journal is not the registered sequence of fits')
    first = {}

    def use(e, slot, recorded=True):
        if e['identity'] in first:
            source, source_slot = first[e['identity']]
            require(e['status'] == 'cache hit' and not e['charged'] and e['source'] == source and
                    (not recorded or slot == source_slot), f'{arm}: {e["key"]} is not an exact reuse of {source}')
        else:
            first[e['identity']] = e['key'], slot
            require(e['charged'] and e['status'] in ('completed', 'failed'), f'{arm}: {e["key"]} status')
            require(not recorded or (slot is None if e['status'] == 'failed' else
                                     slot is not None and e['iterations'] == slot['iterations']),
                    f'{arm}: {e["key"]} outcome differs from the record')
    for e, (_, _, slot) in zip(events, ops):
        use(e, slot)
    rest = events[len(ops):]
    if stop is None:
        require(not rest, f'{arm}: fits beyond the record')
        return
    k, budget = stop['partition'], p['budget']
    fold, t, y = data['fold'], data['table'], data['y']
    rows, y_fit, inner = t[fold != k], y[fold != k], np.asarray(data['inner'][k])
    screen = [f'C.{k}.{lam_name(lam)}.inner{j}' for lam in A.LAMBDAS for j in range(3)]
    keys = [e['key'] for e in rest]
    require(keys[:len(screen)] == screen[:len(keys)], f'{arm}.{k}: the stopped partition left the registered screen')
    order, last, chosen = {c: i for i, c in enumerate(components(p, arm))}, (-1, -1), None
    for e in rest:
        comp, kk, name, j = _parse_key(e['key'])
        require(kk == k and comp in order and name in {lam_name(lam) for lam in A.LAMBDAS},
                f'{arm}: {e["key"]} is not a registered fit of the stopped partition')
        if e['key'] not in screen:                        # component fits, in the registered order
            require((order[comp], 3 if j is None else j) > last and
                    (name == 'inf' if comp == 'F' else name == (chosen or name)), f'{arm}: {e["key"]} order or spec')
            last, chosen = (order[comp], 3 if j is None else j), (chosen if comp == 'F' else name)
        sub = (rows, y_fit) if j is None else (rows[inner != j], y_fit[inner != j])
        require(e['identity'] == A.fit_identity(*sub, anchor_of(arm, comp), lam_value(name)),
                f'{arm}: {e["key"]} identity')
        use(e, None, recorded=False)
    reason, seconds = stop['reason'], budget['seconds']
    if reason == f'{arm}: fit cap {budget["caps"][arm]}':
        require(sum(e['charged'] for e in events) == budget['caps'][arm], f'{arm}: a fit-cap stop below the cap')
    else:
        require(reason in (f'{arm}: fit time cap {seconds["fits_per_arm"]} s', f'total time cap {seconds["total"]} s'),
                f'{arm}: an unregistered stop')


def replay_fits(inp, fits, arrays):
    """No refitting. Under the registered procedure, every partition is replayed (``replay_partition``): screen,
    selection, registered component specs, availability, cuts, locks, traces and predictions. The archived pooled
    arrays must equal the replay, with the unavailable sentinels wherever no locked output exists (unavailable
    components, failed matches, stopped partitions). The fit-free references are recomputed. The archive holds exactly
    the arrays the procedure produces. The journal is reconciled with the registered operations and recorded outcomes
    (``reconcile_journal``), and the ledger with its journal, the caps and the tree."""
    p, keys = inp['p'], set()
    for arm in ARMS:
        data, record = inp['data'][arm], fits['arms'][arm]
        again = {}
        refs = references(arm, data, inp['view'], p, inp['linear'], again)
        require(json.loads(json.dumps(refs)) == record['references'] and
                all(v.dtype == _archived(arrays, k).dtype and
                    np.array_equal(v, arrays[k], equal_nan=v.dtype.kind == 'f') for k, v in again.items()),
                f'{arm}: fit-free references')
        keys |= set(again)
        parts, stop = record['partitions'], record['stop']
        require([part['partition'] for part in parts] == list(range(len(parts))) and
                (stop is None) == (len(parts) == 5) and (stop is None or stop['partition'] == len(parts)),
                f'{arm}: partitions and stop')
        N = len(data['y'])
        rebuilt = {c: {col: np.full(N, fill, dtype) for col, (fill, dtype) in POOLED.items()}
                   for c in components(p, arm)}
        ops = []
        for part in parts:
            ops += replay_partition(arm, part, data, p, arrays, rebuilt, keys)
        for comp, cols in rebuilt.items():
            for col, a in cols.items():
                key = f'{arm}.{comp}.outer.{col}'
                keys.add(key)
                require(_archived(arrays, key).dtype == a.dtype and
                        np.array_equal(arrays[key], a, equal_nan=a.dtype.kind == 'f'),
                        f'{arm}.{comp}: archived outer {col} differ from the replay and its unavailable sentinels')
        reconcile_journal(arm, ops, fits['ledger']['events'], stop, data, p)
    require(set(arrays) == keys, 'The archive holds arrays the registered procedure does not produce')
    ledger, budget = fits['ledger'], p['budget']
    require({e['arm'] for e in ledger['events']} <= set(ARMS) and
            {k: v for k, v in ledger.items() if k != 'events'} ==
            json.loads(json.dumps(ledger_counts(ledger['events'], budget['caps'], budget['tree']))), 'fit ledger')
    for arm in ARMS:
        require(ledger['charged'][arm] <= min(budget['caps'][arm], budget['tree'][arm]['total']), f'{arm}: fit ledger')
        for comp, c in ledger['components'][arm].items():
            planned = budget['tree'][arm][comp]
            require(c['inner'] <= planned['inner'] and c['outer'] <= planned['outer'], f'{arm}.{comp}: beyond the tree')
    require(fits['complete'] == all(fits['arms'][a]['stop'] is None for a in ARMS), 'fits completeness')
    return True


def run_records(run_id, root=ROOT):
    recs = {n: records.read_run_record(run_id, n, root=root) for n in (*RECORDS, FIT_RUNTIME, RUNTIME)}
    for n in RECORDS:
        require(recs[n]['binding'] == recs[RECORDS[0]]['binding'], 'Records of one run disagree on binding')
    for n in (*RECORDS, FIT_RUNTIME):
        require(recs[RUNTIME]['content'][n] == recs[n]['content_sha256'], 'Runtime digests ' + n)
    b = recs[RECORDS[0]]['binding']
    require(b['registration']['canonical_sha256'] == P.REGISTRATION_SHA256 and b['step3a'] == STEP3A and
            b['step2a'] == dict(S.STEP2A) and b['step2b'] == dict(P.STEP2B), 'Run bound to other parents')
    return recs


def authenticate(run_id, root=ROOT):
    """Records, sidecars, binding and both archives; no replay."""
    recs = run_records(run_id, root)
    folder = Path(root) / run_id
    land._archive(folder, PREDICTIONS, None, recs[RECORDS[1]]['archive']['arrays'], write=False)
    land._archive(folder, EVALUATION, None, recs[RECORDS[2]]['archives']['evaluation']['arrays'], write=False)
    require(recs[RECORDS[2]]['archives']['predictions']['arrays'] == recs[RECORDS[1]]['archive']['arrays'],
            'Prediction manifests disagree')
    return dict(run=run_id, records={n: recs[n]['content_sha256'] for n in recs},
                archives=dict(predictions=len(recs[RECORDS[1]]['archive']['arrays']),
                              evaluation=len(recs[RECORDS[2]]['archives']['evaluation']['arrays'])),
                execution_complete=recs[RUNTIME]['complete'], authenticated=True, replayed=False)


def verify(run_id, root=ROOT, logs=P.PR45, inp=None):
    """Scientific replay without refitting; every content and array digest must be reproduced. Only this sets
    ``replayed``; ``execution_complete`` stays what the run recorded (a partial run replays as partial)."""
    auth = authenticate(run_id, root)
    inp = inp or authenticated(root, logs)
    recs = run_records(run_id, root)
    require(recs[RECORDS[0]]['content_sha256'] == records.content_digest(plan(inp)), 'Plan differs from the inputs')
    folder = Path(root) / run_id
    with np.load(folder / PREDICTIONS, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    fits = recs[RECORDS[1]]
    require(fits['binding'] == binding(inp), 'Fits bound to other inputs')
    replay_fits(inp, fits, arrays)
    ev = recs[RECORDS[2]]
    body, eval_arrays, handoff = evaluate_phase(inp, fits, arrays, stopped=None if ev['draws']['complete']
                                                else ev['stops'])
    body['archives'] = dict(predictions=dict(file=PREDICTIONS, arrays=fits['archive']['arrays']),
                            evaluation=dict(file=EVALUATION, arrays=land._manifest(eval_arrays)))
    require(recs[RECORDS[2]]['content_sha256'] == records.content_digest(body), 'Evaluation replay mismatch')
    require(recs[RECORDS[3]]['content_sha256'] == records.content_digest(handoff), 'Handoff replay mismatch')
    return dict(auth, replayed=True)


def summary(run_id, root=ROOT):
    recs = run_records(run_id, root)
    ev, fits = recs[RECORDS[2]], recs[RECORDS[1]]
    ledger = fits['ledger']
    out = dict(run=run_id, execution_complete=recs[RUNTIME]['complete'], resumed=recs[RUNTIME]['resumed'],
               fits={a: f"{ledger['charged'][a]} charged of tree {ledger['tree'][a]} (cap {ledger['caps'][a]})"
                     for a in ARMS}, cache_hits=ledger['cache_hits'], failed=ledger['failed'],
               fit_stops={a: fits['arms'][a]['stop'] for a in ARMS}, bootstrap_stops=ev['stops'], arms={})
    for arm, a in ev['arms'].items():
        out['arms'][arm] = dict(
            slots={k: a['contrasts'][k]['family']['verdict'] for k in ('A.ap', 'A.loss', 'B.ap', 'B.loss')},
            chains={e: [(s['test'], 'pass' if s['passed'] else ('fail' if s['tested'] else 'not tested'))
                        for s in steps] for e, steps in a['chains'].items()},
            labels=a['labels'], routes={r: a['routes'][r]['qualifies'] for r in 'AB'}, carry=a['carry'],
            selected=[r.get('selected') for r in a['behaviour']['partitions']],
            finite_lam=a['behaviour']['finite_lam'], supplemental_nonzero=a['behaviour']['supplemental_nonzero'],
            s_star=[(c['s_ap'], c['s_l']) for c in a['simple_reference']['choices']],
            mixed_selection=a['simple_reference']['mixed_selection'],
            f_integrity=dict(holds=a['f_integrity']['holds'], failures=a['f_integrity']['failures'],
                             not_applicable=a['f_integrity']['not_applicable']))
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true', help='authenticate every input and print the plan')
    group.add_argument('--run', action='store_true', help='execute, evaluate and seal')
    group.add_argument('--resume', metavar='RUN_ID', help='evaluate a run whose fits are sealed (no refit)')
    group.add_argument('--verify', metavar='RUN_ID', help='replay without refitting and compare every digest')
    group.add_argument('--authenticate', metavar='RUN_ID', help='records, archives and binding only')
    group.add_argument('--summary', metavar='RUN_ID', help='print the results of a run')
    args = cli.parse_args(argv)
    if args.check:
        body = plan(authenticated(ROOT, P.PR45))
        print(json.dumps(dict(binding=body['binding'], population=body['population'],
                              linear_inner=body['linear_inner'], targets=body['targets'],
                              tree={a: body['tree'][a]['total'] for a in ARMS}, caps=body['caps'],
                              seconds=body['seconds'], draws=body['draws'], folds=body['folds']), sort_keys=True))
    elif args.run or args.resume:
        run_id, digests = run(ROOT, P.PR45, resume=args.resume)
        print(run_id, *(f'{k}={v}' for k, v in digests.items()))
        print(json.dumps(summary(run_id, ROOT), sort_keys=True, default=str))
    elif args.verify:
        print(json.dumps(verify(args.verify, ROOT, P.PR45), sort_keys=True))
    elif args.authenticate:
        print(json.dumps(authenticate(args.authenticate, ROOT), sort_keys=True))
    else:
        print(json.dumps(summary(args.summary, ROOT), sort_keys=True, default=str))


if __name__ == '__main__':
    main()
