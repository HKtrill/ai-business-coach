"""PR 46 Commit 4, Step 4B: execute and evaluate the registered reliability and review-policy procedure.

Registration ``research_logs/pr46/reliability_policy_v1_1.json`` (1.1.0), accepted in the Step 4A run
``c4_20261207_161037``. The mathematics is ``review_reliability``; this module adds only the executor. Nothing is chosen
from outer-fold outcomes, and no landscape point, capacity sensitivity or reviewer scenario becomes a preset.

One write-once ``c4_*`` run. Each phase is sealed before the next starts:

1. ``reliability_plan``, written before any fit. Authentication first: ``reliability_registration.verify`` recomputes
   the three Step 4A records, which must equal the accepted digests; the Step 2A boundary, the Step 3B records and
   archive, the PR 45 seal (Meta inner rankings, formula inner predictions) and the historical references are read
   through their accepted readers. The GLASS outer cuts are recomputed and must equal the Commit 3 handoff (fit-free).
2. ``reliability_reproduction``: the reproduction gates of both arms (every sealed inner subfit refitted on its own
   training rows, the sealed predictions required), with their journal. It is written before any matching target,
   training-side call or reliability fit. A failed gate stops that arm only; a failed raw Stage 3 contract blocks every
   GLASS fit, OPAQUE is unaffected.
3. ``reliability_fits``: per arm and partition the training-side calls and their receipts, the subfit and reliability
   fit journal, kappa selection, the three review selections with every grid pair, the locks and their digests, the
   landscape and historical-procedure locks, the outer estimates and review actions and the row traces of the primary
   and control policies. Every quantity reads fitting-row labels only (``split``). It is sealed, and every partition of
   both arms locked or recorded unavailable, before any evaluation-fold label is read (``label_release``).
4. ``reliability_evaluation``: the reliability endpoints and ladder, the operational contrasts on the Step 2B draws with
   chains, labels, safeguards and the promotion evidence; every locked review (the registered policies and the
   historical-procedure locks) pooled and per fold with its composition, compliance, counterfactuals and their
   issued-class parts in every reviewer and cost scenario; the complete landscapes with their references, paired
   same-g and evaluation-matched comparisons and the PR 45 references; the oracle headroom reconciled with the
   registered bounds and captured at each policy's own capacity; the reconstruction of every trace; the failures,
   fallbacks and stops; and the scientific verification of each arm.
5. ``reliability_handoff``: per arm the promotion evidence or the full-coverage fallback and the Commit 5 obligations.
   A failed scientific verification (a trace that does not reconstruct, an oracle that does not reconcile, a
   prediction-only contrast that does not reproduce) blocks that arm's handoff; an unavailable trace under a registered
   disposition does not.

``step4b_runtime`` holds seconds, warnings, stops and the measured inference cost, outside replay. The archive
``reliability_predictions.npz`` (Git-ignored) is written once, after the evaluation: the pre-label arrays are bound by
digest in ``reliability_fits`` before any evaluation-fold label is read, the replicates in ``reliability_evaluation``.

CLI modes:

- ``--check`` authenticates every input and prints the plan, writing nothing.
- ``--run`` executes. Exit code 3 (``SCIENTIFIC_FAILURE``): the run is sealed, but an arm failed its scientific
  verification and its handoff is blocked.
- ``--verify RUN_ID`` replays without fitting. Classifier subfit outputs come from the archive (the formula's are
  re-scored from their recorded cuts and weights; the pinned Meta procedure exposes no model, so its outputs are
  authenticated by digest and re-checked); reliability estimates come from their recorded coefficients and offsets.
  Every call, target, cut, kappa selection, review selection, lock, landscape lock, estimate, review action, trace and
  the evaluation are recomputed and must reproduce every content and array digest. Only the journal's observed seconds
  and warnings are carried from the record, after every other field of each entry matches. A replay that reproduces
  every digest still reports the replayed scientific verification, and exits 3 when it failed.
- ``--authenticate RUN_ID`` checks records, sidecars, binding and the archive without replay.
- ``--summary RUN_ID`` prints the results.
"""
import argparse
import json
import warnings
from fractions import Fraction
from math import ceil, inf
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from feature_research import arbiter_landscape as land, arbiter_predictors as pred, predictive_arbitration as PA
from feature_research import predictive_registration as P, reliability_registration as RG
from feature_research import review_reliability as RR, stage4_nested as nested, stage4_policy as policy
from feature_research import stage_value as S, stage_value_inputs as V
from feature_research.arbiter_refinement import matched_coverage, verdict
from feature_research.linear_arbiter import FitFailure

records, require, op = V.records, V.require, V.op
ROOT, PR45 = RG.ROOT, RG.PR45
STEP4A = dict(run='c4_20261207_161037',
              reliability_registration='8dfe1c8fa46ecec92a8816fbffdd349d6bf71a92468cf88670a5c6d9746db22b',
              reliability_boundary='0e77d810ae5fa30b527b5d7a156b1f37dca8139479a4d42c090a24f3937998cb',
              raw_stage3_contract='b455cf4b08c723e74ca4c8469651d03596d4f18562c7f15f2cc2575ca3bf122e')
RECORDS = ('reliability_plan', 'reliability_reproduction', 'reliability_fits', 'reliability_evaluation',
           'reliability_handoff')
RUNTIME, PREDICTIONS = 'step4b_runtime', 'reliability_predictions.npz'
SCIENTIFIC_FAILURE = 3                  # --run and --verify exit code: sealed or replayed, but verification failed
ARMS = RG.ARMS
STREAM = dict(glass='glass.B', blackbox='blackbox.meta')
ESTIMATES = dict(glass=('raw', 'frozen', 'pooled', 'control', 'primary'), blackbox=('raw', 'control'))
PRIMARY = dict(glass='primary', blackbox='control')                 # each arm's primary estimate
POLICIES = dict(glass=dict(primary=('primary', 'primary'), control=('control', 'primary'),
                           sensitivity=('primary', 'sensitivity')),
                blackbox=dict(primary=('control', 'primary'), sensitivity=('control', 'sensitivity')))
TRACED = dict(glass=('primary', 'control'), blackbox=('primary',))
COMPONENTS = dict(glass=dict(reproduction='formula_reproduction', calls='formula_targets'),
                  blackbox=dict(reproduction='meta_reproduction', calls='meta_inner_calls'))
PROCEDURE = dict(glass='formula', blackbox='meta')
STEP3B_KEYS = ('glass.B.score', 'glass.B.decision', 'glass.F.outer.eta',
               *(f'glass.{k}.C.inner.inf.eta' for k in range(5)))
FAMILY = .05 / 3
LEVELS = dict(family=(FAMILY / 2, 1 - FAMILY / 2), secondary=(.025, .975))
SLOTS = dict(glass=('glass.review', 'glass.reliability'), blackbox=('blackbox.review',))
SCENARIOS = tuple((c, r) for c in RR.REVIEW_COSTS for r in RR.REVIEWERS)
LANDSCAPE = (*S.GRID, *RR.FINE_GRID)                      # 91 historical then 31 supplementary prescriptions
CODE = tuple(dict.fromkeys((*RG.CODE, 'feature_research/reliability_execution.py')))
CLAIM = ('Fitting-local development evidence about the registered procedure, conditional on the frozen Stage 1-3 '
         'producers (inherited F39), the inherited configuration selection and examined rows (lineage.dependence). '
         'Not independent generalization; promotion evidence is recorded for Commit 5, which adjudicates.')


def scenario(cost, reviewer):
    return f'c{cost:g}.{reviewer}'


def kappa_name(kappa):
    return 'inf' if kappa == inf else repr(float(kappa))


def kappa_value(name):
    return inf if name == 'inf' else float(name)


def _distinct(caught):
    return sorted({f'{w.category.__name__}: {w.message}' for w in caught})[:20]


def _warnings(caught):
    return dict(count=len(caught), distinct=_distinct(caught))


def _int8(values):
    return np.asarray(values).astype(np.int8)


# --------------------------------------------------------------------------- authenticated inputs
def step4a(root=ROOT, logs=PR45):
    """``reliability_registration --verify`` of the accepted Step 4A run (registration handoff.step4b): the three
    records are recomputed from the registration, parents, archives and artifact and must equal the accepted digests."""
    saved = RG.verify(STEP4A['run'], root, root, logs)
    digests = {n: saved[n]['content_sha256'] for n in RG.NAMES}
    require(digests == {n: STEP4A[n] for n in RG.NAMES}, 'Step 4A records differ from the accepted run')
    return dict(records=digests, contract=saved['raw_stage3_contract']['status'],
                halves={k: part['half_folds']['sha256']
                        for k, part in enumerate(saved['reliability_boundary']['subfits']['partitions'])},
                batch_sensitivity=saved['raw_stage3_contract']['observations']['batch_sensitivity'])


def step3b(root=ROOT):
    """The Step 3B records and both archives through ``predictive_arbitration.authenticate``, and the arrays Step 4B
    reads, each against the sealed manifest."""
    auth = PA.authenticate(RG.STEP3B['run'], root=root)
    require(auth['records'] == {n: v for n, v in RG.STEP3B.items() if n != 'run'}, 'Step 3B records differ from pins')
    recs = PA.run_records(RG.STEP3B['run'], root=root)
    manifest = recs['arbitration_fits']['archive']['arrays']
    with np.load(Path(root) / RG.STEP3B['run'] / PA.PREDICTIONS, allow_pickle=False) as z:
        arrays = {key: z[key] for key in STEP3B_KEYS}
    require(all(nested._array_digest(v) == manifest[key]['sha256'] for key, v in arrays.items()), 'Step 3B arrays')
    return dict(records=auth['records'], arrays=arrays,
                prediction_only=recs['arbitration_evaluation']['arms']['glass']['contrasts']['B.loss'],
                cuts=recs['arbitration_handoff']['arms']['glass']['cuts'])


def references(view, logs=PR45):
    """Historical references, read and never recomputed (registration reporting.required): the PR 45 operating
    landscape through ``arbiter_landscape.read`` where Step 2A recorded it available, and the PR 45 registered primary
    two-cut policies from the authenticated baseline specification."""
    dep = {d['id']: d for d in view.boundary['dependencies']}['record.pr45.baseline_specification']
    spec = records.read_run_record(dep['source']['run'], dep['source']['record'], root=logs)
    require(spec['content_sha256'] == dep['identity']['content_sha256'], 'PR 45 baseline specification')
    two_cut = {arm: dict(source=f"{dep['source']['run']}/{dep['source']['record']} stage4.{arm}",
                         registered_primary=spec['stage4'][arm]['registered_primary'],
                         adopted=spec['stage4'][arm]['adopted_policy']['pooled_outer']) for arm in ARMS}
    out = dict(two_cut=two_cut, landscape=None, landscape_status='unavailable: restricted by the Step 2A record')
    recorded = not any(r.startswith('D5_deferral_references') for r in view.recorded_restrictions)
    if recorded:                                   # available when Step 2A ran: required now (fail closed)
        require(S.landscape_available(view), 'PR 45 landscape archive unavailable although Step 2A recorded it')
        bound = view.boundary['bound']['landscape']
        run, _ = bound['record'].split('/')
        record, arrays = land.read(run)
        require(record['content_sha256'] == bound['content_sha256'], 'PR 45 landscape differs from the bound record')
        out.update(landscape={arm: arrays[f'locked.{arm}.{land.REFERENCE[arm]}.registered.counts'] for arm in ARMS},
                   landscape_status=f"read: {bound['record']} locked.<arm>.<reference>.registered.counts")
    return out


def arm_inputs(view, data, arrays, formula, meta, configs, halves, cuts):
    """Per-arm inputs in sealed row order. Labels of every row are present; ``split`` hands a partition only its
    fitting rows' labels, and the evaluation reads the rest after ``label_release``."""
    out = {}
    for arm in ARMS:
        d, table = data[arm], data[arm]['table']
        common = dict(arm=arm, y=np.asarray(d['y']).astype(int), fold=d['fold'], rows=table.index.to_numpy(),
                      route=d['route'].astype(str), p1=d['p1'], inner={k: d['inner'][k] for k in range(5)},
                      sealed_inner={k: _int8(view.inner[k][arm]) for k in range(5)}, R_ref=d['R_ref'],
                      targets=d['targets'])
        if arm == 'glass':
            ref = view.streams['glass.formula']
            out[arm] = dict(common, score=d['r3'], p3=d['p3'], table=table[list(RG.FORMULA_INPUTS)],
                            decision=_int8(arrays['glass.B.decision']), cuts=[float(c) for c in cuts],
                            F=dict(outer=arrays['glass.F.outer.eta'],
                                   inner={k: arrays[f'glass.{k}.C.inner.inf.eta'] for k in range(5)}),
                            sealed={k: formula[k] for k in range(5)}, halves=dict(halves),
                            reference=dict(decision=_int8(ref['decision']),
                                           confidence=np.asarray(ref['confidence'], float)))
        else:
            ref = view.streams['blackbox.meta']
            score = np.asarray(ref['ranking'], float)
            out[arm] = dict(common, score=score, decision=_int8(ref['decision']), table=table[list(RG.META_INPUTS)],
                            cuts=[float(meta[k]['cut']) for k in range(5)],
                            sealed_ranking={k: meta[k]['ranking'] for k in range(5)},
                            configs={k: {key: configs[str(k)][key]
                                         for key in ('candidate', 'cut', 'inner_key', 'params')} for k in range(5)},
                            reference=dict(decision=_int8(ref['decision']), confidence=np.abs(score - .5)))
    return out


def binding(view, four_a, three_b):
    b = view.boundary
    return dict(registration=dict(id=RG.ID, version=RG.VERSION, canonical_sha256=RG.REGISTRATION_SHA256),
                step4a=dict(run=STEP4A['run'], records=four_a['records'], contract=four_a['contract']),
                step3b=dict(run=RG.STEP3B['run'], records=three_b['records']), step2a=dict(S.STEP2A),
                step2b=dict(P.STEP2B), pr45_seal={k: b['bound']['seal'][k] for k in ('record', 'content_sha256')},
                tables=b['producers']['tables_sha256'], comparison=V.B.COMPARISON_SHA256)


def authenticated(root=ROOT, logs=PR45):
    """Everything Step 4B reads, authenticated before any fit (registration handoff.step4b)."""
    p = RG.registration()
    four_a = step4a(root, logs)
    view = S.boundary(S.STEP2A, root=root)
    step2b = S.run_records(P.STEP2B['run'], root=root)
    require({n: r['content_sha256'] for n, r in step2b.items()} == {n: v for n, v in P.STEP2B.items() if n != 'run'},
            'Step 2B records differ from the accepted pins')
    data = PA.arm_inputs(view, step2b)
    three_b = step3b(root)
    require(three_b['cuts'] == p['commit3']['handoff']['glass']['cuts'], 'Commit 3 handoff cuts')
    require(np.array_equal(three_b['arrays']['glass.B.score'], data['glass']['r3']),
            "Step 3B B scores differ from the Step 2A stage3_raw")
    seal_run = view.boundary['bound']['seal']['record'].split('/')[0]
    seal = records.read_run_record(seal_run, 'predictive_seal', root=logs)
    require(seal['content_sha256'] == view.boundary['bound']['seal']['content_sha256'], 'PR 45 seal record')
    arms = arm_inputs(view, data, three_b['arrays'], RG.sealed_formula(view, logs), RG.sealed_meta(view, logs),
                      RG.lock_configurations(seal), four_a['halves'], three_b['cuts'])
    return dict(p=p, binding=binding(view, four_a, three_b), contract=four_a['contract'],
                batch_sensitivity=four_a['batch_sensitivity'], arms=arms, references=references(view, logs),
                prediction_only=three_b['prediction_only'],
                step2b_headroom=step2b['headroom']['arms']['blackbox']['d5']['reference']['headroom'])


# --------------------------------------------------------------------------- partitions (fitting-row labels only)
def split(A, k):
    """Partition k: its fitting rows F_k with their labels, and its evaluation rows E_k without labels. Every fit,
    cut, selection, lock and trace of the partition reads only these (registration lineage.targets)."""
    F, E = A['fold'] != k, A['fold'] == k
    y, inner = A['y'][F], A['inner'][k]
    fit = dict(y=y, rows=A['rows'][F], inner=inner, score=A['score'][F], route=A['route'][F], table=A['table'][F],
               sealed_inner=A['sealed_inner'][k], cut=A['cuts'][k])
    ev = dict(rows=A['rows'][E], score=A['score'][E], route=A['route'][E], decision=A['decision'][E])
    if A['arm'] == 'glass':
        halves = RR.half_folds(y, inner)
        require(nested._array_digest(halves) == A['halves'][k], f'glass.{k}: half-folds differ from Step 4A')
        fit.update(halves=halves, p3=A['p3'][F], F=A['F']['inner'][k], sealed=A['sealed'][k])
        ev.update(p3=A['p3'][E], F=A['F']['outer'][E])
    else:
        fit.update(halves=None, sealed_ranking=A['sealed_ranking'][k], config=A['configs'][k])
    return fit, ev


def outer_cuts(A):
    """Registration lineage.classifier_subfits.glass, fit-free: cut_k = matched_cut on F_k with T(F_k) from the
    formula's sealed inner decisions, required equal to the Commit 3 locked cut; B's sealed outer decisions are
    stage3_raw >= cut_k. Nothing is reselected."""
    out = []
    for k in range(5):
        F = A['fold'] != k
        m = RR.matched_on(A['score'][F], A['y'][F], A['sealed_inner'][k], np.ones(int(F.sum()), bool))
        require(m['status'] == 'attained' and m['cut'] == A['cuts'][k],
                f'glass.{k}: outer cut differs from the handoff')
        require(np.array_equal(A['decision'][~F], (A['score'][~F] >= A['cuts'][k]).astype(np.int8)),
                f'glass.{k}: B outer decisions')
        out.append(dict(partition=k, cut=m['cut'], target=m['target'], boundary=m['boundary'], equal=True))
    return out


def subfit_plan(A, k):
    F = A['fold'] != k
    halves = RR.half_folds(A['y'][F], A['inner'][k]) if A['arm'] == 'glass' else None
    return {key: dict(role=key.split('.')[0], train=int(t.sum()), scored=int(s.sum()))
            for key, (t, s) in RR.subfit_plan(A['arm'], A['inner'][k], halves).items()}


def plan(inp):
    p, arms = inp['p'], inp['arms']
    return dict(binding=inp['binding'], population=p['population'],
                folds={arm: dict(outer=nested._array_digest(np.asarray(A['fold'])),
                                 inner={str(k): nested._array_digest(np.asarray(A['inner'][k])) for k in range(5)})
                       for arm, A in arms.items()},
                half_folds={str(k): v for k, v in arms['glass']['halves'].items()},
                outer_cuts=outer_cuts(arms['glass']),
                subfits={arm: {str(k): subfit_plan(A, k) for k in range(5)} for arm, A in arms.items()},
                configurations=dict(formula=dict(nested.FORMULA),
                                    meta={str(k): RR.configuration_digest(c)
                                          for k, c in arms['blackbox']['configs'].items()}),
                contract=inp['contract'], tree=p['budget']['tree'], caps=p['budget']['caps'],
                seconds=p['budget']['seconds'], draws=dict(seed=S.SEED, replicates=S.REPLICATES, chunk=S.CHUNK),
                family=dict(m=p['family']['m'], slots=p['family']['slots'], chains=p['family']['chains'],
                            level=1 - FAMILY),
                estimates={a: list(ESTIMATES[a]) for a in ARMS},
                policies={a: {n: dict(estimate=e, capacity=str(RR.CAPS[c])) for n, (e, c) in POLICIES[a].items()}
                          for a in ARMS},
                grids=dict(policy=dict(positive=len(RR.GRID['positive']), negative=len(RR.GRID['negative'])),
                           landscape=dict(historical=len(S.GRID), supplementary=len(RR.FINE_GRID))),
                disclosures=p['lineage']['dependence'], claim=CLAIM)


# --------------------------------------------------------------------------- the fit journal
class Stopped(Exception):
    """A registered fit or time cap was reached: no further fit of the arm is launched; the scope is recorded."""


def _key(plan, train):
    keys = [key for key, (t, _) in plan.items() if np.array_equal(t, train)]
    require(len(keys) == 1, 'A classifier subfit outside the registered plan')
    return keys[0]


def rebuild(component, model):
    """A journaled reliability model back to its estimator object (JSON keeps every float exactly)."""
    if component == 'control':
        return RR.Control(**model)
    return RR.Regions(kappa=kappa_value(model['kappa']) if isinstance(model['kappa'], str) else model['kappa'],
                      anchor=model['anchor'], cells=model['cells'], identity=model['identity'])


class Ledger:
    """The registered fit accounting (registration budget). Every estimator optimization goes through ``run``: a
    reliability fit or a classifier subfit (``classifier``: fitting and scoring its registered rows), charged once per
    attempt, failed attempts included, per arm against its cap and the registered tree, with both time caps checked
    first. Equal identities within an arm are one fit (a cache hit). ``note`` journals the uncharged entries: kappa =
    inf (the control), the reused Commit 3 F fits and skipped fits with their reason. Seconds accumulate per arm;
    ``clock`` and ``start`` may be any counter origin."""
    replay = False

    def __init__(self, budget, start, clock=perf_counter):
        self.caps = {a: budget['caps'][a] for a in ARMS}
        self.tree = {a: budget['tree'][a] for a in ARMS}
        self.seconds, self.start, self.clock = budget['seconds'], start, clock
        self.spent, self.since = {a: 0. for a in ARMS}, {}
        self.events, self.cache, self.outputs = [], {}, {}

    def begin(self, arm):
        self.since[arm] = self.clock()

    def end(self, arm):
        self.spent[arm] += self.clock() - self.since.pop(arm)

    def elapsed(self, arm):
        return self.spent[arm] + (self.clock() - self.since[arm] if arm in self.since else 0.)

    def check(self, arm):
        if self.elapsed(arm) > self.seconds['fits_per_arm']:
            raise Stopped(f'{arm}: fit time cap {self.seconds["fits_per_arm"]} s')
        if self.clock() - self.start > self.seconds['total']:
            raise Stopped(f'total time cap {self.seconds["total"]} s')

    def charged(self, arm, component=None, level=None):
        return sum(1 for e in self.events if e['arm'] == arm and e['charged'] and
                   (component is None or (e['component'], e['level']) == (component, level)))

    def note(self, arm, partition, component, level, key, status, **fields):
        self.events.append(dict(arm=arm, partition=partition, component=component, level=level, key=key,
                                status=status, charged=False, **fields))
        return self.events[-1]

    def run(self, arm, partition, component, level, key, identity, rows, fit, model=None):
        if (arm, identity) in self.cache:
            source, value = self.cache[arm, identity]
            self.note(arm, partition, component, level, key, 'cache hit', identity=identity, rows=rows, source=source)
            return value
        try:
            self.check(arm)
            if self.charged(arm) >= self.caps[arm]:
                raise Stopped(f'{arm}: fit cap {self.caps[arm]}')
        except Stopped as exc:
            self.note(arm, partition, component, level, key, 'stopped', identity=identity, rows=rows, reason=str(exc))
            raise
        require(self.charged(arm, component, level) < self.tree[arm][component][level],
                f'{arm}.{component}.{level}: a fit beyond the registered tree')
        event = dict(arm=arm, partition=partition, component=component, level=level, key=key, status='started',
                     charged=True, identity=identity, rows=rows)
        self.events.append(event)
        t0 = self.clock()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            try:
                value = fit()
                event['status'] = 'fitted'
            except FitFailure as exc:
                value = None
                event.update(status='failed', stage='fit', reason=str(exc))
        event.update(seconds=self.clock() - t0, warnings=_distinct(caught))
        if value is not None:
            require(getattr(value, 'identity', identity) == identity, key + ': fit identity')
            if model is not None:
                event['model'] = model(value)
        self.cache[arm, identity] = (key, value)
        return value

    def classifier(self, arm, partition, component, configuration, rows, factory, plan):
        """``subfit(train)`` for review_reliability: one charged classifier subfit per call, journaled with its role.
        The returned predictor times and journals its scoring (a scoring failure is the subfit's registered failure) and
        keeps the output for the archive; the formula's fitted cuts and weights are journaled as its model."""
        procedure = PROCEDURE[arm]

        def subfit(train):
            key = _key(plan, train)
            identity = RR.subfit_identity(procedure, configuration, rows[train])
            n = len(self.events)
            predict = self.run(arm, partition, component, 'inner', key, identity, int(train.sum()),
                               lambda: factory(train))
            event = self.events[n]
            event.update(procedure=procedure, role=key.split('.')[0])
            if predict is None:
                raise FitFailure(event.get('reason', 'unavailable'))
            model = getattr(predict, 'configuration', None)
            if model is not None:
                event['model'] = model

            def scored(at):
                t0 = self.clock()
                try:
                    out = predict(at)
                except FitFailure as exc:
                    event.update(status='failed', stage='scoring', reason=str(exc))
                    raise
                finally:
                    event['seconds'] = event.get('seconds', 0.) + self.clock() - t0
                self.outputs[arm, partition, key] = out
                return out
            scored.configuration = model
            return scored
        return subfit

    def settle(self, arm, partition, journal):
        """review_reliability's subfit journal records the registered output checks, made after scoring."""
        for e in self.events:
            if e['arm'] == arm and e['partition'] == partition and e.get('role') in ('single', 'half'):
                j = journal.get(e['key'])
                if j is not None and j['status'] == 'failed' and e['status'] != 'failed':
                    e.update(status='failed', stage='output', reason=j['reason'])

    def collect(self, arm, partition, keys=None):
        """The archived outputs of one partition's subfits: the formula's decisions; Meta's rankings, decisions and
        scored row identifiers. Arrays are stored as returned, aligned with the subfit's scored rows."""
        out = {}
        for (a, k, key), value in self.outputs.items():
            if a != arm or k != partition or (keys is not None and key.split('.')[0] not in keys):
                continue
            columns = ('decision',) if arm == 'glass' else ('ranking', 'decision', 'rows')
            for c in columns:
                if c in value:
                    out[f'{arm}.{partition}.subfit.{key}.{c}'] = np.asarray(value[c])
        return out


class Replay(Ledger):
    """The recorded journal replayed in order without any fit: every request must be the recorded one (arm, partition,
    component, level, key, identity, rows). Reliability fits return their recorded models; classifier subfits serve
    their archived outputs, the formula's re-scored from its recorded cuts and weights and required equal; failures,
    cache hits and stops recur where they occurred. Seconds and warnings are carried."""
    replay = True

    def __init__(self, budget, recorded, arrays):
        super().__init__(budget, 0., clock=lambda: 0.)
        self.recorded, self.arrays, self.position = list(recorded), arrays, 0

    def check(self, arm):
        pass

    def _next(self, arm, partition, component, level, key, identity, rows):
        require(self.position < len(self.recorded), f'Replay: {key} was never journaled')
        r = self.recorded[self.position]
        self.position += 1
        got = (arm, partition, component, level, key, identity, rows)
        want = tuple(r.get(f) for f in ('arm', 'partition', 'component', 'level', 'key', 'identity', 'rows'))
        require(got == want, f'Replay: request {got[:5]} differs from the journal {want[:5]}')
        self.events.append(dict(r))
        if r['status'] == 'stopped':
            raise Stopped(r['reason'])
        return r

    def note(self, arm, partition, component, level, key, status, **fields):
        require(self.position < len(self.recorded), f'Replay: {key} was never journaled')
        r = self.recorded[self.position]
        self.position += 1
        here = dict(arm=arm, partition=partition, component=component, level=level, key=key, status=status,
                    charged=False, **fields)
        require(here == r, f'Replay: entry {key} differs from the journal')
        self.events.append(dict(r))
        return self.events[-1]

    def run(self, arm, partition, component, level, key, identity, rows, fit, model=None):
        r = self._next(arm, partition, component, level, key, identity, rows)
        if r['status'] == 'cache hit':
            return self.cache[arm, identity][1]
        value = None if r['status'] == 'failed' else rebuild(component, r['model'])
        self.cache[arm, identity] = (key, value)
        return value

    def classifier(self, arm, partition, component, configuration, rows, factory, plan):
        procedure = PROCEDURE[arm]

        def subfit(train):
            key = _key(plan, train)
            identity = RR.subfit_identity(procedure, configuration, rows[train])
            r = self._next(arm, partition, component, 'inner', key, identity, int(train.sum()))
            if r['status'] == 'failed' and r.get('stage') == 'fit':
                raise FitFailure(r['reason'])
            prefix, model = f'{arm}.{partition}.subfit.{key}', r.get('model')

            def predict(at):
                if r['status'] == 'failed' and r.get('stage') == 'scoring':
                    raise FitFailure(r['reason'])
                if procedure == 'formula':
                    out = pred.formula(model, rows[np.asarray(at)].drop(columns='y'), False)
                    if r.get('role') != 'reproduction':
                        require(np.array_equal(self.arrays[prefix + '.decision'], out['decision']),
                                f'Replay: {prefix} re-scored decisions differ from the archive')
                else:
                    out = {c: self.arrays[f'{prefix}.{c}'] for c in ('ranking', 'decision', 'rows')}
                self.outputs[arm, partition, key] = out
                return out
            predict.configuration = model
            return predict
        return subfit

    def settle(self, arm, partition, journal):
        for e in self.events:
            if e['arm'] == arm and e['partition'] == partition and e.get('role') in ('single', 'half'):
                j = journal.get(e['key'])
                if j is not None:
                    require((j['status'] == 'failed') == (e['status'] == 'failed'),
                            f'Replay: subfit {e["key"]} status differs from the journal')

    def finished(self):
        require(self.position == len(self.recorded), 'Replay: journaled entries were not replayed')


def counts(events, caps, tree):
    """Fit accounting derived from the journal, per arm and per component and level, beside the caps and the planned
    tree (a planned maximum: an outer regions fit is charged only where a finite kappa is selected)."""
    out = dict(caps=dict(caps), arms={})
    for arm in ARMS:
        mine = [e for e in events if e['arm'] == arm]
        comps = {}
        for name, planned in tree[arm].items():
            if not isinstance(planned, dict) or name == 'total':
                continue
            entry = comps[name] = dict(planned={lv: planned.get(lv, 0) for lv in ('inner', 'outer')}, charged={},
                                       fitted=0, failed=0, cache_hits=0, reused=0, skipped=0, stopped=0)
            for lv in ('inner', 'outer'):
                entry['charged'][lv] = sum(1 for e in mine if e['component'] == name and e['level'] == lv and
                                           e['charged'])
            for e in (e for e in mine if e['component'] == name):
                key = dict(fitted='fitted', failed='failed', reused='reused', skipped='skipped',
                           stopped='stopped').get(e['status'], 'cache_hits' if e['status'] == 'cache hit' else None)
                if key:
                    entry[key] += 1
        out['arms'][arm] = dict(charged=sum(e['charged'] for e in mine), cap=caps[arm], tree=tree[arm]['total'],
                                attempted=sum(e['charged'] for e in mine),
                                successful=sum(e['status'] == 'fitted' for e in mine),
                                failed=sum(e['status'] == 'failed' for e in mine),
                                cache_hits=sum(e['status'] == 'cache hit' for e in mine),
                                reused=sum(e['status'] == 'reused' for e in mine),
                                skipped=sum(e['status'] == 'skipped' for e in mine),
                                stopped=sum(e['status'] == 'stopped' for e in mine), components=comps,
                                upstream_fits=0)
    return out


# --------------------------------------------------------------------------- reproduction gates
def reproduction_phase(inp, ledger):
    """Registration lineage.subfits.reproduction, first: every sealed inner subfit refitted on its own training rows
    must reproduce its sealed predictions. A failed gate stops its arm only; a failed raw contract blocks GLASS."""
    out, arrays = {}, {}
    for arm in ARMS:
        A = inp['arms'][arm]
        if arm == 'glass' and inp['contract'] != 'passed':
            ledger.note(arm, None, COMPONENTS[arm]['reproduction'], 'inner', 'all', 'skipped',
                        reason='raw Stage 3 contract failed: every GLASS fit is blocked (failures.contract)')
            out[arm] = dict(status='blocked', reason='raw Stage 3 contract failed', partitions=[])
            continue
        ledger.begin(arm)
        parts = []
        try:
            for k in range(5):
                fit, _ = split(A, k)
                plan_k = RR.subfit_plan(arm, fit['inner'], fit['halves'])
                component = COMPONENTS[arm]['reproduction']
                if arm == 'glass':
                    refit = ledger.classifier(arm, k, component, dict(nested.FORMULA), fit['table'],
                                              RR.formula_subfit(fit['table']), plan_k)
                    receipt = RR.reproduce(refit, fit['sealed']['columns'], fit['inner'], arm,
                                           fit['sealed']['configurations'])
                else:
                    refit = ledger.classifier(arm, k, component, fit['config'], fit['table'],
                                              RR.meta_subfit(fit['table'], fit['config']), plan_k)
                    try:
                        receipt = RR.reproduce(refit, dict(decision=fit['sealed_inner'],
                                                           ranking=fit['sealed_ranking']), fit['inner'], arm)
                    finally:                                       # outputs that completed, also before a stop
                        arrays.update(ledger.collect(arm, k, ('reproduction',)))
                parts.append(dict(partition=k, receipt=receipt))
            status = 'passed' if all(p['receipt']['passed'] for p in parts) else 'failed'
            out[arm] = dict(status=status, partitions=parts)
        except Stopped as exc:
            out[arm] = dict(status='stopped', reason=str(exc), partitions=parts)
        finally:
            ledger.end(arm)
    return out, arrays


def gates(reproduction):
    return {arm: reproduction[arm]['status'] for arm in ARMS}


# --------------------------------------------------------------------------- estimates, policies and locks
def folded(prob, d):
    """A fit-free ablation's error probability at the calls d (1 - p for d = 1, p for d = 0) and its log-odds through
    the registered score clip (EPS), with the clipped rows counted."""
    x, clipped = RR.score_logit(prob)
    return dict(q=RR.error_probability(prob, d), eta=np.where(np.asarray(d) == 1, -x, x), clipped=int(clipped.sum()))


def pooled_F(eta_F, d):
    """Commit 3 F (pooled anchor-only calibration of stage3_raw) folded at the calls: logit q = -eta_F for an issued
    positive and eta_F for an issued negative."""
    eta = np.where(np.asarray(d) == 1, -np.asarray(eta_F, float), np.asarray(eta_F, float))
    return dict(q=expit(eta), eta=eta, clipped=0)


def confidence(q, d):
    """The registered landscape ordering: 2 minus the expected automatic cost (q issued positive, 2 q issued
    negative)."""
    return 2. - RR.expected(q, d)['auto']


def grid_table(y, d, q, inner, budget):
    """Every registered grid pair as ``review_reliability.select`` evaluates it: pooled loss, reviewed rows and
    feasibility in the pool and in every inner fold."""
    taus = RR.thresholds(q, d)
    folds = [inner == j for j in RR.FOLDS]
    loss, reviewed, feasible = [], [], []
    for t1 in taus['positive']:
        row = ([], [], [])
        for t0 in taus['negative']:
            review = RR.review_mask(q, d, (t1, t0))
            pool = RR.evaluate(y, d, review, budget)
            ok = pool['feasible'] and all(RR.evaluate(y[m], d[m], review[m], budget)['feasible'] for m in folds)
            row[0].append(pool['loss'])
            row[1].append(pool['reviewed'])
            row[2].append(bool(ok))
        loss.append(row[0])
        reviewed.append(row[1])
        feasible.append(row[2])
    return dict(positive=[str(f) for f in RR.GRID['positive']], negative=[str(f) for f in RR.GRID['negative']],
                tau=taus, loss=loss, reviewed=reviewed, feasible=feasible)


def _best(table):
    """The registered objective over a grid table: least pooled loss (ties within 1e-12 to fewer reviews, then the
    smaller positive fraction, then the smaller negative fraction)."""
    best = None
    for i, row in enumerate(table['loss']):
        for j, loss in enumerate(row):
            if not table['feasible'][i][j]:
                continue
            key = (loss, table['reviewed'][i][j], i, j)
            if best is None or loss < best[0] - RR.TIE or (abs(loss - best[0]) <= RR.TIE and key[1:] < best[1:]):
                best = key
    return None if best is None else (best[2], best[3])


def select(y, d, q, inner, capacity):
    """``review_reliability.select`` with its complete grid table; both must agree on the selected pair."""
    budget = RR.CAPS[capacity]
    sel = RR.select(y, d, q, inner, budget)
    table = grid_table(y, d, q, inner, budget)
    best = _best(table)
    chosen = None if sel['selected'] is None else (table['positive'].index(sel['selected']['positive']),
                                                   table['negative'].index(sel['selected']['negative']))
    require(best == chosen, 'Selection differs from its grid table')
    return dict(sel, capacity=capacity, table=table)


def historical(y, d, conf, inner):
    """Registration review.policies.historical_procedure (descriptive): the PR 45 reference procedure over the 91
    coverage prescriptions of one ordering on inner OOF rows. Eligible: g >= 0.5, the floors and own full-coverage
    effective recall - 0.02, pooled and in every inner fold; least pooled loss, then larger coverage, then smaller cut;
    full coverage unless the gain is at least 0.005; no policy when full coverage is ineligible."""
    groups = [np.ones(len(y), bool), *(inner == j for j in RR.FOLDS)]
    recalls = [op.summary(y[g], d[g], np.ones(int(g.sum()), bool))['effective_recall'] for g in groups]
    rows = []
    for i, (g, cut) in enumerate(zip(S.GRID, land.prescribe(conf, S.GRID))):
        keep = conf >= cut
        ev = [op.summary(y[m], d[m], keep[m]) for m in groups]
        ok = g >= Fraction(1, 2) and all(op.floors(v) and v['effective_recall'] >= r - .02 for v, r in zip(ev, recalls))
        rows.append(dict(index=i, prescription=str(g), cut=float(cut), eligible=bool(ok), loss=ev[0]['loss'],
                         coverage=ev[0]['coverage']))
    full = rows[-1]
    if not full['eligible']:
        return dict(status='infeasible', selected=None, eligible=sum(r['eligible'] for r in rows))
    best = min((r for r in rows if r['eligible']), key=lambda r: (r['loss'], -r['coverage'], r['cut']))
    fallback = best is full or full['loss'] - best['loss'] < .005 - 1e-12
    chosen = full if fallback else best
    return dict(status='fallback' if fallback else 'selected', eligible=sum(r['eligible'] for r in rows),
                selected={k: chosen[k] for k in ('index', 'prescription', 'cut', 'loss', 'coverage')})


def _control(ledger, arm, k, level, key, s, d, e, ids):
    identity = RR.fit_identity('control', ids, e, RR.score_logit(s)[0], d)
    return ledger.run(arm, k, 'control', level, key, identity, len(ids), lambda: RR.fit_control(s, d, e, ids),
                      model=lambda m: m.to_dict())


def _regions(ledger, arm, k, level, key, control, s, d, e, route, kappa, ids):
    identity = RR.fit_identity('regions', ids, e, RR.score_logit(s)[0], d, route, kappa, control.identity)
    return ledger.run(arm, k, 'regions', level, key, identity, len(ids),
                      lambda: RR.fit_regions(control, s, d, e, route, kappa, ids), model=lambda m: m.to_dict())


def estimates(arm, k, fit, ev, levels, ledger, arrays):
    """Inner fits, kappa selection and outer fits of one partition (registration reliability.estimators). ``levels``
    holds the registered (score, call) pair of every level (lineage.scores). A failed or unavailable control inner fit
    makes the partition's estimates unavailable; a kappa with a failed inner fit leaves the selection."""
    y, inner, ids = fit['y'], fit['inner'], fit['rows']
    s_ot, d_ot = levels['outer_training']
    kappas = RR.KAPPAS if arm == 'glass' else (inf,)
    eta = {kappa_name(kp): np.full(len(y), np.nan) for kp in kappas}
    out = dict(available=False, kappa=None, inner={}, reason=None)
    if d_ot is None:
        out['reason'] = 'outer-training calls unavailable (failures.calls)'
    for v in RR.FOLDS:
        tr, va = inner != v, inner == v
        pair = levels['inner'][v]
        if d_ot is None or pair is None:
            for key in (f'control.inner.{v}', *(f'regions.inner.{v}.{kappa_name(kp)}' for kp in kappas[1:])):
                ledger.note(arm, k, key.split('.')[0], 'inner', key, 'skipped',
                            reason='training-side calls unavailable (failures.calls)')
            out['inner'][str(v)] = 'unavailable: calls'
            continue
        s, d = pair[0][tr], _int8(pair[1][tr])
        e = (y[tr] != d).astype(np.int8)
        control = _control(ledger, arm, k, 'inner', f'control.inner.{v}', s, d, e, ids[tr])
        if control is None:
            out['inner'][str(v)] = 'control failed'
            for kp in kappas[1:]:
                ledger.note(arm, k, 'regions', 'inner', f'regions.inner.{v}.{kappa_name(kp)}', 'skipped',
                            reason='its control inner fit failed')
            continue
        out['inner'][str(v)] = 'fitted'
        eta['inf'][va] = RR.predict(control, s_ot[va], d_ot[va])['eta']
        if arm != 'glass':
            continue
        ledger.note(arm, k, 'regions', 'inner', f'regions.inner.{v}.inf', 'cache hit', source=f'control.inner.{v}',
                    reason='kappa = inf is the control')
        for kp in kappas[1:]:
            regions = _regions(ledger, arm, k, 'inner', f'regions.inner.{v}.{kappa_name(kp)}', control, s, d, e,
                               fit['route'][tr], kp, ids[tr])
            if regions is not None:
                eta[kappa_name(kp)][va] = RR.predict(control, s_ot[va], d_ot[va], fit['route'][va], regions)['eta']
    if d_ot is None or any(state != 'fitted' for state in out['inner'].values()):
        out['reason'] = out['reason'] or 'a control inner fit failed or was unavailable (failures.inner_fit)'
        for key in ('control.outer', *(['regions.outer'] if arm == 'glass' else [])):
            ledger.note(arm, k, key.split('.')[0], 'outer', key, 'skipped', reason=out['reason'])
        return out
    e_ot, kappa = (y != d_ot).astype(np.int8), inf
    for name, values in eta.items():
        arrays[f'{arm}.{k}.inner.{"control" if name == "inf" else "regions." + name}.eta'] = values
    if arm == 'glass':
        complete = {kappa_value(n): v for n, v in eta.items() if np.isfinite(v).all()}
        kappa, losses = RR.select_kappa(e_ot, complete)
        out['kappa'] = dict(selected=None if kappa is None else kappa_name(kappa),
                            losses={kappa_name(kp): v for kp, v in losses.items()},
                            excluded=[n for n in eta if kappa_value(n) not in complete])
    control = _control(ledger, arm, k, 'outer', 'control.outer', s_ot, d_ot, e_ot, ids)
    if control is None:
        out['reason'] = 'the control outer fit failed (failures.outer_fit)'
        if arm == 'glass':
            ledger.note(arm, k, 'regions', 'outer', 'regions.outer', 'skipped', reason=out['reason'])
        return out
    s_E, d_E = levels['outer_evaluation']
    out.update(available=True, control=control, regions=None, primary=kappa is not None,
               inner_eta=dict(control=eta['inf']), outer=dict(control=RR.predict(control, s_E, d_E)))
    arrays[f'{arm}.{k}.outer.control.eta'] = out['outer']['control']['eta']
    if arm != 'glass':
        return out
    if kappa is None:
        out.update(primary=False, reason='no kappa has three inner fits (failures.inner_fit)')
        return out
    name = kappa_name(kappa)
    out['inner_eta']['primary'] = eta[name]
    if kappa == inf:
        ledger.note(arm, k, 'regions', 'outer', 'regions.outer.inf', 'cache hit', source='control.outer',
                    reason='kappa = inf is the control')
        out['outer']['primary'] = out['outer']['control']
    else:
        regions = _regions(ledger, arm, k, 'outer', f'regions.outer.{name}', control, s_ot, d_ot, e_ot, fit['route'],
                           kappa, ids)
        if regions is None:
            out.update(primary=False, reason='the regions outer fit failed (failures.outer_fit)')
            return out
        out['regions'] = regions
        out['outer']['primary'] = RR.predict(control, s_E, d_E, ev['route'], regions)
    arrays[f'{arm}.{k}.outer.primary.eta'] = out['outer']['primary']['eta']
    return out


def ablations(arm, fit, ev, d_ot, d_E):
    """The fit-free ladder steps at the inner (outer-training calls) and outer (evaluation calls) levels."""
    if arm == 'glass':
        return dict(raw=(folded(fit['score'], d_ot), folded(ev['score'], d_E)),
                    frozen=(folded(fit['p3'], d_ot), folded(ev['p3'], d_E)),
                    pooled=(pooled_F(fit['F'], d_ot), pooled_F(ev['F'], d_E)))
    return dict(raw=(folded(fit['score'], d_ot), folded(ev['score'], d_E)))


def lineage(arm, calls, events):
    """The classifier subfits behind every training-side call of one partition (registration lineage.calls), by level
    and called fold, with their journal identities. OPAQUE's outer-training calls are the sealed inner pairs."""
    ids = {e['key']: e.get('identity') for e in events}
    out = []
    for j in RR.FOLDS:
        keys = calls['receipts']['outer'][str(j)]['subfits'] if arm == 'glass' else []
        out.append(dict(level='outer_training', fold=j, subfits=keys, identities=[ids.get(x) for x in keys],
                        source='matching target T*(F_k minus I_j)' if arm == 'glass' else
                        'sealed PR 45 inner subfit (the two other inner folds)'))
    for v in RR.FOLDS:
        for a in (f for f in RR.FOLDS if f != v):
            b = 3 - a - v
            keys = calls['receipts']['single'][str(b)]['subfits'] if arm == 'glass' else [f'single.{b}']
            out.append(dict(level='inner_training', validation=v, fold=a, subfits=keys,
                            identities=[ids.get(x) for x in keys]))
    return out


def lock_of(arm, fit, est, estimate, tau):
    return RR.Lock(stream=STREAM[arm], cut=float(fit['cut']), control=est['control'],
                   regions=est['regions'] if estimate == 'primary' else None, tau=tuple(float(t) for t in tau))


def partition(arm, k, fit, ev, ledger):
    """One partition of one arm: calls, estimates, review selections, locks, landscape locks and traces. Reads only
    ``split``'s fitting-row labels; everything returned is sealed before any evaluation-fold label is read."""
    arrays, y, inner = {}, fit['y'], fit['inner']
    RR.paired_scores(ev['score'], ev['decision'], fit['cut'])             # the accepted outer pair, before any fit
    plan_k = RR.subfit_plan(arm, inner, fit['halves'])
    component = COMPONENTS[arm]['calls']
    if arm == 'glass':
        sub = ledger.classifier(arm, k, component, dict(nested.FORMULA), fit['table'],
                                RR.formula_subfit(fit['table']), plan_k)
        calls = RR.glass_calls(fit['score'], y, inner, fit['halves'], sub)
        scores = dict(outer=fit['score'], inner={v: fit['score'] for v in RR.FOLDS})
        cuts = [r['cut'] for r in (calls['receipts']['outer'][str(j)] for j in RR.FOLDS)]
        native_inner = None if calls['outer'] is None or any(c is None for c in cuts) else np.abs(
            fit['score'] - np.asarray(cuts, float)[inner])
    else:
        sub = ledger.classifier(arm, k, component, fit['config'], fit['table'],
                                RR.meta_subfit(fit['table'], fit['config']), plan_k)
        calls = RR.blackbox_calls(fit['sealed_ranking'], fit['sealed_inner'], inner, sub, fit['cut'], fit['rows'])
        scores = calls['scores']
        native_inner = np.abs(scores['outer'] - fit['cut'])
    ledger.settle(arm, k, calls['subfits'])
    arrays.update(ledger.collect(arm, k, ('single', 'half')))
    d_ot = calls['outer']
    arrays[f'{arm}.{k}.calls.outer_training'] = d_ot if d_ot is not None else np.full(len(y), -1, np.int8)
    for v in RR.FOLDS:
        c = calls['inner'][v]
        arrays[f'{arm}.{k}.calls.inner.{v}'] = c if c is not None else np.full(len(y), -1, np.int8)
        if arm == 'blackbox':
            s = scores['inner'][v]
            arrays[f'{arm}.{k}.scores.inner.{v}'] = s if s is not None else np.full(len(y), np.nan)
    levels = dict(outer_training=(scores['outer'], d_ot), outer_evaluation=(ev['score'], ev['decision']),
                  inner={v: None if calls['inner'][v] is None else (scores['inner'][v], calls['inner'][v])
                         for v in RR.FOLDS})
    mine = [e for e in ledger.events if e['arm'] == arm and e['partition'] == k and e.get('role')]
    out = dict(partition=k, status='locked', cut=float(fit['cut']),
               calls=dict(receipts=calls.get('receipts'), subfits=calls['subfits'], lineage=lineage(arm, calls, mine),
                          available=dict(outer_training=d_ot is not None,
                                         inner={str(v): calls['inner'][v] is not None for v in RR.FOLDS})))
    if arm == 'glass':
        for v in RR.FOLDS:
            ledger.note(arm, k, 'pooled', 'inner', f'F.inner.{v}', 'reused',
                        reason='sealed Commit 3 F inner fit (glass.<k>.C.inner.inf.eta), never refitted')
        ledger.note(arm, k, 'pooled', 'outer', 'F.outer', 'reused',
                    reason='sealed Commit 3 F outer fit (glass.F.outer.eta), never refitted')
    est = estimates(arm, k, fit, ev, levels, ledger, arrays)
    out['estimates'] = dict(available=est['available'], primary=bool(est.get('primary')), reason=est['reason'],
                            inner=est['inner'], kappa=est.get('kappa'),
                            models=dict(control='control.outer' if est['available'] else None,
                                        regions=None if est.get('regions') is None else
                                        f'regions.outer.{est["kappa"]["selected"]}'),
                            outer={name: dict(clipped=int(v['clipped'].sum()), region_fallback=int(
                                v['region_fallback'].sum())) for name, v in est.get('outer', {}).items()})
    d_E = ev['decision']
    steps = {} if d_ot is None else ablations(arm, fit, ev, d_ot, d_E)
    if est['available']:
        steps['control'] = ({'q': expit(est['inner_eta']['control'])}, est['outer']['control'])
        if est['primary'] and arm == 'glass':
            steps['primary'] = ({'q': expit(est['inner_eta']['primary'])}, est['outer']['primary'])
    if arm == 'blackbox' and 'control' in steps:
        steps['primary'] = steps['control']
    out['policies'], out['traces'] = {}, {}
    for name, (estimate, capacity) in POLICIES[arm].items():
        if estimate not in steps or (estimate == 'primary' and not est.get('primary')):
            out['policies'][name] = dict(status='unavailable', reason=est['reason'] or 'estimate unavailable')
            continue
        q_inner, q_E = steps[estimate][0]['q'], steps[estimate][1]['q']
        sel = select(y, d_ot, q_inner, inner, capacity)
        lock = lock_of(arm, fit, est, estimate, sel['tau'])
        review = RR.review_mask(q_E, d_E, lock.tau)
        arrays[f'{arm}.{k}.review.{name}'] = review.astype(np.int8)
        out['policies'][name] = dict(sel, estimate=estimate, lock=lock.digest,
                                     outer=dict(rows=int(len(d_E)), reviewed=int(review.sum()),
                                                issued_positive=int(np.sum(review & (d_E == 1))),
                                                issued_negative=int(np.sum(review & (d_E == 0)))))
        if name in TRACED[arm]:
            t = RR.trace(lock, ev['score'], ev['route'] if arm == 'glass' else None)
            require(np.array_equal(t['fields']['decision'], d_E) and np.array_equal(t['fields']['review'], review),
                    f'{arm}.{k}.{name}: traced actions differ from the locked actions')
            for field, values in t['fields'].items():
                v = np.asarray(values)
                arrays[f'{arm}.{k}.trace.{name}.{field}'] = v.astype(str) if v.dtype == object else v
            out['traces'][name] = dict(lock=t['lock'], rows=int(len(d_E)))
    out['landscape'] = {}
    for name in (*ESTIMATES[arm], 'native'):
        if name == 'native':
            inner_conf = native_inner if d_ot is not None else None
        else:
            inner_conf = confidence(steps[name][0]['q'], d_ot) if name in steps else None
        if inner_conf is None:
            out['landscape'][name] = dict(available=False, reason='ordering unavailable in this partition')
            continue
        cuts = land.prescribe(inner_conf, LANDSCAPE)
        arrays[f'{arm}.{k}.landscape.{name}.cuts'] = cuts
        retained = len(inner_conf) - np.searchsorted(np.sort(inner_conf), cuts, side='left')
        out['landscape'][name] = dict(available=True, historical=historical(y, d_ot, inner_conf, inner),
                                      selection=dict(rows=int(len(inner_conf)), retained=retained.tolist()))
    out['ablations'] = {n: dict(inner=steps[n][0].get('clipped'), outer=steps[n][1].get('clipped'))
                        for n in steps if n not in ('control', 'primary')}
    return out, arrays


def fit_phase(inp, ledger, status):
    """Construction, reliability fits, selections and locks of every partition of each arm whose gate passed."""
    arms, arrays = {}, {}
    for arm in ARMS:
        A = inp['arms'][arm]
        if status[arm] != 'passed':
            reason = f'{arm}: {status[arm]} before construction; its accepted full-coverage calls stand'
            ledger.note(arm, None, COMPONENTS[arm]['calls'], 'inner', 'all', 'skipped', reason=reason)
            arms[arm] = dict(status=status[arm], stop=None,
                             partitions=[dict(partition=k, status='unavailable', reason=reason) for k in range(5)])
            continue
        ledger.begin(arm)
        parts, stop = [], None
        try:
            for k in range(5):
                fit, ev = split(A, k)
                try:
                    part, extra = partition(arm, k, fit, ev, ledger)
                except Stopped:                                   # the subfit outputs that completed before the stop
                    arrays.update(ledger.collect(arm, k, ('single', 'half')))
                    raise
                parts.append(part)
                arrays.update(extra)
        except Stopped as exc:
            stop = dict(reason=str(exc), partition=len(parts))
            parts += [dict(partition=j, status='unavailable', reason='stopped: ' + str(exc))
                      for j in range(len(parts), 5)]
        finally:
            ledger.end(arm)
        arms[arm] = dict(status='stopped' if stop else 'complete', stop=stop, partitions=parts)
    return arms, arrays


# --------------------------------------------------------------------------- label release
def label_release(fits):
    """Registration lineage.label_release: the sealed fits record (read back through its sidecar) holds every partition
    of both arms locked or with its registered unavailable disposition. Only then is an evaluation label read."""
    require(isinstance(fits.get('content_sha256'), str), 'Labels are released from the sealed fits record only')
    out = {}
    for arm in ARMS:
        parts = fits['arms'][arm]['partitions']
        require([p['partition'] for p in parts] == list(range(5)), f'{arm}: a partition lock is missing')
        for p in parts:
            require(p['status'] == 'locked' or (p['status'] == 'unavailable' and p.get('reason')),
                    f'{arm}.{p["partition"]}: neither locked nor recorded unavailable')
        out[arm] = dict(status=fits['arms'][arm]['status'], partitions=[p['status'] for p in parts])
    return dict(arms=out, fits=fits['content_sha256'],
                rule='all five partition locks of both arms, or their registered unavailable dispositions, sealed '
                     'before the first evaluation-fold label is read')


def _labels(A, release):
    require(release['fits'], 'Labels are released after label_release only')
    return A['y'].astype(int)


# --------------------------------------------------------------------------- the shared draws
class Draws:
    """Per-row vectors summed on the Step 2B shared index (``stage_value.Replicates``: 12,000 draws stratified by outer
    fold and class, seed 4506, chunks of 250). Vectors whose values are exact multiples of 1/4 enter as exact float32
    columns; all others as float64, never float32 (registration family.draws), from one product per chunk."""

    def __init__(self, y, fold):
        self.boot, self.vectors = S.Replicates(y, fold), {}

    def add(self, name, values):
        require(name not in self.vectors, 'Duplicate draw vector ' + name)
        v = np.asarray(values, float)
        exact = np.array_equal(v * 4, np.round(v * 4)) and np.abs(v).max(initial=0.) <= 8
        self.vectors[name] = v.astype(np.float32) if exact else v
        return name

    def run(self, deadline=None):
        real = {}
        for name, v in self.vectors.items():
            if v.dtype == np.float32:
                self.boot.column(name, v)
            else:
                real[name] = v
        if real:
            names, matrix, memo = list(real), np.column_stack(list(real.values())), {}

            def product(W):
                if memo.get('W') is not W:
                    memo.update(W=W, value=W @ matrix)
                return memo['value']
            for j, name in enumerate(names):
                self.boot.function(name, lambda W, j=j: product(W)[:, j])
        return self.boot.run(deadline)


def interval(values, level):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return [float(q) for q in np.quantile(v, LEVELS[level])] if len(v) else None


# --------------------------------------------------------------------------- evaluation
def _calibration(e, eta):
    """Calibration intercept and slope: logistic regression of the error event on the estimate's log-odds (Newton;
    descriptive, never a decision input). None without both outcomes or without convergence."""
    if len(e) == 0 or e.min() == e.max():
        return None
    X, theta = np.column_stack([np.ones(len(e)), eta]), np.zeros(2)
    for _ in range(100):
        m = expit(X @ theta)
        hess = (X * (m * (1 - m))[:, None]).T @ X
        try:
            step = np.linalg.solve(hess, X.T @ (e - m))
        except np.linalg.LinAlgError:
            return None
        theta = theta + step
        if np.max(np.abs(step)) <= 1e-10 * (1 + np.max(np.abs(theta))):
            return dict(intercept=float(theta[0]), slope=float(theta[1]))
    return None


ECE_EDGES = np.linspace(0., 1., 11)


def _bins(p):
    """``shared.metrics.calculate_ece`` bins: [0, 0.1], then (0.1 k, 0.1 (k + 1)]."""
    return np.clip(np.searchsorted(ECE_EDGES, p, side='left') - 1, 0, 9)


def estimate_metrics(name, arm, y, d, fold, est, draws):
    """Log loss, Brier and 10-bin ECE per issued class and pooled, reliability bins, error AUROC, calibration
    intercept and slope, fold values; the replicate vectors of the 95% intervals."""
    e = (y != d).astype(int)
    q, eta = est['q'], est['eta']
    p = RR.positive_probability(q, d)
    ll = np.logaddexp(0., eta) - e * eta
    out = dict(clipped=est.get('clipped', 0))
    for scope, m in (('pooled', np.ones(len(y), bool)), ('issued_positive', d == 1), ('issued_negative', d == 0)):
        tag = f'{arm}.estimate.{name}.{scope}'
        entry = dict(rows=int(m.sum()), log_loss=float(ll[m].mean()), brier=float(np.mean((q[m] - e[m]) ** 2)),
                     ece=float(S.n.calculate_ece(y[m], p[m])), errors=int(e[m].sum()), mean_q=float(q[m].mean()),
                     reliability=PA.reliability(y[m], p[m]),
                     error_auroc=float(roc_auc_score(e[m], q[m])) if 0 < e[m].sum() < m.sum() else None,
                     folds=[float(ll[m & (fold == k)].mean()) if np.any(m & (fold == k)) else None for k in range(5)])
        if scope != 'pooled':
            entry['calibration'] = _calibration(e[m], eta[m])
        draws.add(tag + '.n', m)
        draws.add(tag + '.log_loss', np.where(m, ll, 0.))
        draws.add(tag + '.brier', np.where(m, (q - e) ** 2, 0.))
        b = _bins(p)
        for j in range(10):
            draws.add(f'{tag}.ece.{j}', np.where(m & (b == j), y - p, 0.))
        out[scope] = entry
    return out


def finish_estimate(name, arm, metrics, reps):
    for scope in ('pooled', 'issued_positive', 'issued_negative'):
        tag = f'{arm}.estimate.{name}.{scope}'
        n = reps[tag + '.n']
        values = dict(log_loss=reps[tag + '.log_loss'] / n, brier=reps[tag + '.brier'] / n,
                      ece=sum(np.abs(reps[f'{tag}.ece.{j}']) for j in range(10)) / n)
        metrics[scope]['intervals'] = {k: interval(v, 'secondary') for k, v in values.items()}
        yield from ((f'{tag}.{k}', v) for k, v in values.items())


def _row_losses(y, d, review):
    return {scenario(c, r): RR.row_loss(y, d, review, c, RR.REVIEWERS[r]) for c, r in SCENARIOS}


PRIMARY_SCENARIO = scenario(RR.PRIMARY_COST, RR.PRIMARY_REVIEWER)
SENT = dict(fp=(1, 0), fn=(0, 1), tp=(1, 1), tn=(0, 0))               # (issued call, true class) of a reviewed row
CLASSES = (('issued_positive', 1), ('issued_negative', 0))
COUNTS = ('issued_tp', 'reviewed', 'reviewed_positive', 'reviewed_negative', 'reviewed_ip', 'reviewed_in', 'fp_sent',
          'fn_sent')
ARCHIVED = ('loss', 'gain', 'effective_recall', 'coverage', 'positive_retention', 'negative_retention',
            'errors_per_100_reviews', 'correct_lost', 'review_inclusive_recall')      # replicates kept in the archive
BAND_RULE = ('per fold, as many issued positives nearest the cut as the policy reviews (ties by row order); reviewed '
             'issued negatives kept; descriptive matching (review.decomposition.call_rate)')


def band(score, cut, d, review, fold):
    """The equal-volume score band (registration review.decomposition, descriptive matching): per fold, the same number
    of issued positives nearest the cut replace the policy's reviewed issued positives; its reviewed issued negatives
    are kept. Score ties are broken by row order."""
    out = review & (d == 0)
    for k in np.unique(fold):
        at = np.flatnonzero((fold == k) & (d == 1))
        m = int(np.sum(review[at]))
        if m:
            out[at[np.argsort(score[at] - cut[at], kind='stable')[:m]]] = True
    return out


def operational(y, d, review, banded):
    """Every operational quantity of one locked review on one row set, the pool or one outer fold (registration
    reporting.required, review.application, review.decomposition): the volume; the FP, FN, TP and TN sent to review
    with their issued- and true-class composition; compliance with both registered capacities; coverage, retentions
    and support; effective and review-inclusive recall; whole-system loss in every scenario; errors found per 100
    reviews and correct decisions lost, by issued class; the review-disabled, PR 45 auto-reject and equal-volume band
    counterfactuals with the issued-positive and issued-negative parts of every gain."""
    N, P = len(y), int(y.sum())
    Q, none = N - P, np.zeros(len(y), bool)
    rows = _row_losses(y, d, review)
    primary = rows[PRIMARY_SCENARIO]
    disabled = RR.row_loss(y, d, none)
    rejected_d = RR.auto_reject(d, review)
    rejected = RR.row_loss(y, rejected_d, none)
    band_rows = _row_losses(y, d, banded)
    s = op.summary(y, d, ~review)
    sent = {k: int(np.sum(review & (d == a) & (y == b))) for k, (a, b) in SENT.items()}
    issued = dict(issued_positive=sent['tp'] + sent['fp'], issued_negative=sent['fn'] + sent['tn'])
    true = dict(positive=sent['tp'] + sent['fn'], negative=sent['fp'] + sent['tn'])
    compliance = {}
    for budget in RR.CAPS.values():
        cap_p, cap_q = RR.caps(y, budget)
        compliance[str(budget)] = dict(caps=[int(cap_p), int(cap_q)],
                                       within=bool(true['positive'] <= cap_p and true['negative'] <= cap_q))

    def parts(gain):
        return dict(pooled=float(gain.mean()), issued_positive=float(np.sum(gain[d == 1]) / N),
                    issued_negative=float(np.sum(gain[d == 0]) / N))
    er, er_full = RR.effective_recall(y, d, review), RR.effective_recall(y, d, none)
    return dict(
        rows=N, reviewed=int(review.sum()), sent=sent, by_issued_class=issued, by_true_class=true,
        compliance=compliance,
        coverage=s['coverage'], positive_retention=s['positive_retention'], negative_retention=s['negative_retention'],
        supported=bool(op.floors(s)), effective_recall=er, effective_recall_full=er_full,
        effective_recall_loss=er_full - er,
        review_inclusive_recall={r: RR.review_inclusive_recall(y, d, review, RR.REVIEWERS[r][0]) for r in RR.REVIEWERS},
        errors_per_100_reviews={c: 100 * sent['fp' if v else 'fn'] / issued[c] if issued[c] else None
                                for c, v in CLASSES},
        correct_lost=dict(issued_positive=sent['tp'], issued_negative=sent['tn']),
        class_burden=dict(positive=true['positive'] / P, negative=true['negative'] / Q),
        retained_risk=(s['fp'] + 2 * s['fn']) / s['kept'] if s['kept'] else None,
        loss={k: float(v.mean()) for k, v in rows.items()},
        counterfactuals=dict(
            disabled=dict(loss=float(disabled.mean()), effective_recall=er_full,
                          gain={k: parts(disabled - v) for k, v in rows.items()}),
            auto_reject=dict(loss=float(rejected.mean()), effective_recall=RR.effective_recall(y, rejected_d, none),
                             gain=parts(rejected - primary)),
            band=dict(reviewed=int(banded.sum()), effective_recall=RR.effective_recall(y, d, banded),
                      loss={k: float(v.mean()) for k, v in band_rows.items()},
                      gain=parts(band_rows[PRIMARY_SCENARIO] - primary))))


def _sd(values):
    """SD (ddof 1) over the five outer folds of every numeric quantity reported per fold (comparison specification
    reporting); none where a fold leaves it undefined."""
    first = values[0]
    if isinstance(first, dict):
        out = {k: _sd([v[k] for v in values]) for k in first if k not in ('fold', 'rows')}
        return {k: v for k, v in out.items() if v is not None} or None
    if isinstance(first, (bool, np.bool_)) or not isinstance(first, (int, float, np.integer, np.floating)):
        return None
    if any(v is None for v in values):
        return None
    return float(np.std(np.asarray(values, float), ddof=1))


def policy_metrics(arm, name, y, d, fold, review, score, cut, draws):
    """One locked review's operational report, pooled and per outer fold with the fold SD (registration
    reporting.required, review.application), and the per-row vectors of its 95% intervals on the shared draws
    (endpoints.secondary)."""
    banded = band(score, cut, d, review, fold)
    folds = [dict(fold=k, **operational(y[fold == k], d[fold == k], review[fold == k], banded[fold == k]))
             for k in range(5)]
    out = dict(operational(y, d, review, banded), folds=folds, sd=_sd(folds))
    out['counterfactuals']['band']['rule'] = BAND_RULE
    tag, none = f'{arm}.policy.{name}', np.zeros(len(y), bool)
    rows = _row_losses(y, d, review)
    cf = dict(disabled=RR.row_loss(y, d, none), auto_reject=RR.row_loss(y, RR.auto_reject(d, review), none),
              band=RR.row_loss(y, d, banded))
    for k, v in rows.items():
        draws.add(f'{tag}.loss.{k}', v)
    for k, v in cf.items():
        draws.add(f'{tag}.counterfactual.{k}', v)
    gains = {f'disabled.{k}': cf['disabled'] - v for k, v in rows.items()}
    gains.update(auto_reject=cf['auto_reject'] - rows[PRIMARY_SCENARIO], band=cf['band'] - rows[PRIMARY_SCENARIO])
    for key, gain in gains.items():
        for cls, v in CLASSES:
            draws.add(f'{tag}.part.{key}.{cls}', np.where(d == v, gain, 0.))
    indicators = dict(issued_tp=(d == 1) & (y == 1) & ~review, reviewed=review, reviewed_positive=review & (y == 1),
                      reviewed_negative=review & (y == 0), reviewed_ip=review & (d == 1), reviewed_in=review & (d == 0),
                      fp_sent=review & (d == 1) & (y == 0), fn_sent=review & (d == 0) & (y == 1))
    for k in COUNTS:
        draws.add(f'{tag}.count.{k}', indicators[k])
    return out


def finish_policy(arm, name, metrics, reps):
    """95% intervals of every operational quantity of one locked review on the shared draws (registration
    endpoints.secondary): counts are replicate counts on the same number of rows per fold and class. Returns the
    replicate vectors the archive keeps (``ARCHIVED``); every other interval is recorded, and replayed, only."""
    tag, n = f'{arm}.policy.{name}', reps['__rows__']
    c = {k: reps[f'{tag}.count.{k}'] for k in COUNTS}
    pos, neg = reps[f'{arm}.count.positive'], reps[f'{arm}.count.negative']
    fn_all, fp_all = reps[f'{arm}.issued.fn'], reps[f'{arm}.issued.fp']
    tp_sent, tn_sent = c['reviewed_ip'] - c['fp_sent'], c['reviewed_in'] - c['fn_sent']
    primary = reps[f'{tag}.loss.{PRIMARY_SCENARIO}']
    with np.errstate(divide='ignore', invalid='ignore'):
        values = {f'loss.{k}': reps[f'{tag}.loss.{k}'] / n for k in metrics['loss']}
        values.update({f'gain.disabled.{k}': (reps[f'{tag}.counterfactual.disabled'] - reps[f'{tag}.loss.{k}']) / n
                       for k in metrics['loss']})
        values.update({f'gain.{k}': (reps[f'{tag}.counterfactual.{k}'] - primary) / n for k in ('auto_reject', 'band')})
        for key in (*(f'disabled.{k}' for k in metrics['loss']), 'auto_reject', 'band'):
            for cls, _ in CLASSES:
                values[f'part.{key}.{cls}'] = reps[f'{tag}.part.{key}.{cls}'] / n
        values.update({
            'reviewed': c['reviewed'], 'sent.fp': c['fp_sent'], 'sent.fn': c['fn_sent'], 'sent.tp': tp_sent,
            'sent.tn': tn_sent, 'by_issued_class.issued_positive': c['reviewed_ip'],
            'by_issued_class.issued_negative': c['reviewed_in'], 'by_true_class.positive': c['reviewed_positive'],
            'by_true_class.negative': c['reviewed_negative'], 'coverage': 1 - c['reviewed'] / n,
            'positive_retention': 1 - c['reviewed_positive'] / pos,
            'negative_retention': 1 - c['reviewed_negative'] / neg,
            'class_burden.positive': c['reviewed_positive'] / pos,
            'class_burden.negative': c['reviewed_negative'] / neg,
            'effective_recall': c['issued_tp'] / pos, 'effective_recall_loss': tp_sent / pos,
            'retained_risk': (fp_all - c['fp_sent'] + 2 * (fn_all - c['fn_sent'])) / (n - c['reviewed']),
            'errors_per_100_reviews.issued_positive': 100 * c['fp_sent'] / c['reviewed_ip'],
            'errors_per_100_reviews.issued_negative': 100 * c['fn_sent'] / c['reviewed_in'],
            'correct_lost.issued_positive': tp_sent, 'correct_lost.issued_negative': tn_sent})
        for r, (sens, _) in RR.REVIEWERS.items():
            values[f'review_inclusive_recall.{r}'] = (c['issued_tp'] + sens * c['reviewed_positive']) / pos
    metrics['intervals'] = {k: interval(v, 'secondary') for k, v in values.items()}
    return [(f'{tag}.{k}', v) for k, v in values.items() if k.split('.')[0] in ARCHIVED]


def contrast(name, role, benefit_rows, fold, gap, matched=True):
    """A paired benefit (positive favours the candidate) with its fold values and SD (registration endpoints.folds)."""
    folds = [float(benefit_rows[fold == k].mean()) for k in range(5)]
    return dict(name=name, role=role, available=True, benefit=float(benefit_rows.mean()), fold=folds,
                sd=float(np.std(folds, ddof=1)), gap=float(gap), matched=matched)


def finish_contrast(c, values):
    """Intervals and the registered verdicts: family slots and companions at the family (Bonferroni, 1 - 0.05/3) and
    secondary (95%) levels, secondary contrasts at 95% only."""
    levels = ('secondary',) if c['role'] == 'secondary' else tuple(LEVELS)
    if not c['available']:
        c.update({level: dict(interval=None, verdict='inconclusive: unavailable') for level in levels})
        return c
    for level in levels:
        if values is None:
            c[level] = dict(interval=None, verdict='inconclusive: bootstrap stopped')
            continue
        lo, hi = interval(values, level)
        c[level] = dict(interval=[lo, hi], verdict=verdict(lo, hi, c['benefit'], c['sd'], c['matched'], c['gap']))
    return c


def unavailable(name, role, reason):
    return dict(name=name, role=role, available=False, reason=reason)


def chain_steps(p, contrasts, arm):
    """Registration family.testing: each slot at 0.05/3; its companions in chain order only after it passed
    ('improved'); a predecessor that failed, was unavailable or inconclusive is never bypassed."""
    out = {}
    for slot in SLOTS[arm]:
        c = contrasts[slot]
        alive = c['family']['verdict'] == 'improved'
        steps = [dict(test=slot, tested=True, passed=alive, verdict=c['family']['verdict'])]
        for step in p['family']['chains'][slot]:
            s = contrasts[step]
            if alive:
                alive = s['family']['verdict'] == 'improved'
                steps.append(dict(test=step, tested=True, passed=alive, verdict=s['family']['verdict']))
            else:
                steps.append(dict(test=step, tested=False, passed=False, secondary=s['secondary']['verdict'],
                                  reason='its predecessor did not pass: secondary (95%) only, no label'))
        out[slot] = steps
    return out


def _passed(chain, test):
    return any(s['test'] == test and s['tested'] and s['passed'] for steps in chain.values() for s in steps)


def partial(y, d, conf, floor=.5):
    """Pooled partial AURC (``stage4_policy.risk_curve`` at c = 0.25) and its fold values, as Step 3B reports it."""
    return policy.partial_aurc(policy.risk_curve(y, d, conf, op.COST), floor)


def partial_aurcs(arm, A, y, d, estimate):
    """Registration safeguards.partial_aurc: the primary estimate's landscape ordering against the reference ordering,
    own native |score - cut| for the review slot and, for GLASS, the formula's sealed confidence and calls for the joint
    companion (pooled outer rows, c = 0.25, floor 0.5)."""
    own = partial(y, d, confidence(estimate['q'], d))
    refs = dict(review=(d, np.abs(A['score'] - np.asarray(A['cuts'], float)[A['fold']]), 'own native |score - cut|'))
    if arm == 'glass':
        refs['joint'] = (A['reference']['decision'], A['reference']['confidence'],
                         "the formula's sealed confidence and native calls")
    out = {}
    for name, (ref_d, ref_c, label) in refs.items():
        ref = partial(y, ref_d, ref_c)
        out[name] = dict(primary=own, reference=ref, increase=own - ref, reference_ordering=label)
    return out


def safeguards(arm, A, y, fold, d, review, estimate, paurc, loss, rejected):
    """Registration safeguards on pooled point estimates of the primary policy's locked outer evidence. A failed
    safeguard is reported and blocks promotion; it is not infeasible."""
    N, P, Q = len(y), int(y.sum()), int(len(y) - y.sum())
    cap_p, cap_q = RR.caps(y, RR.CAPS['primary'])
    folds = [op.summary(y[fold == k], d[fold == k], ~review[fold == k]) for k in range(5)]
    rp, rn = int(np.sum(review & (y == 1))), int(np.sum(review & (y == 0)))
    er, er_full = RR.effective_recall(y, d, review), RR.effective_recall(y, d, np.zeros(N, bool))
    p = RR.positive_probability(estimate['q'], d)
    stage1 = float(np.mean((A['p1'] - y) ** 2))
    out = dict(
        support=dict(passed=all(op.floors(f) for f in folds), folds=[bool(op.floors(f)) for f in folds]),
        class_retention=dict(passed=rp <= cap_p and rn <= cap_q, reviewed_positives=rp, reviewed_negatives=rn,
                             caps=[cap_p, cap_q], P=P, Q=Q,
                             folds=[dict(zip(('positives', 'negatives', 'caps'), (
                                 int(np.sum(review[fold == k] & (y[fold == k] == 1))),
                                 int(np.sum(review[fold == k] & (y[fold == k] == 0))),
                                 list(RR.caps(y[fold == k], RR.CAPS['primary']))))) for k in range(5)]),
        effective_recall=dict(passed=er_full - er <= .02 and er >= A['R_ref'] - .02, own_drop=er_full - er,
                              reference_drop=A['R_ref'] - er),
        partial_aurc={k: dict(v, passed=v['increase'] <= .005) for k, v in paurc.items()},
        probability=dict(passed=float(S.n.calculate_ece(y, p)) <= .05 and float(np.mean((p - y) ** 2)) <= stage1 + .005,
                         ece=float(S.n.calculate_ece(y, p)), brier=float(np.mean((p - y) ** 2)), stage1_brier=stage1),
        deferral_value=dict(passed=loss <= rejected, loss=loss, auto_reject=rejected))
    out['passed'] = all(v['passed'] for k, v in out.items() if k != 'partial_aurc') and all(
        v['passed'] for v in out['partial_aurc'].values())
    return out


def historical_procedure(arm, A, y, fits_arm, conf, cut, draws):
    """Registration review.policies.historical_procedure: each ordering's descriptive lock (the PR 45 reference
    procedure on inner OOF rows, sealed in the fits) applied unchanged to the outer rows, with the operational report
    of a locked review, deferred rows counting as reviewed: composition, the review-disabled, PR 45 auto-reject and
    equal-volume band counterfactuals with their issued-class parts (review.decomposition) and 95% intervals.
    Descriptive locks for comparability: outside the family, never promoted, never a preset."""
    fold, d = A['fold'], A['decision']
    out = {}
    for name, c in conf.items():
        hist = [part.get('landscape', {}).get(name, {}).get('historical') if part['status'] == 'locked' else None
                for part in fits_arm['partitions']]
        status = [None if h is None else h['status'] for h in hist]
        if c is None or any(h is None or h['selected'] is None for h in hist):
            out[name] = dict(available=False, status=status,
                             reason='no historical lock in a partition (ordering or partition unavailable, or the '
                                    'procedure infeasible)')
            continue
        keep = np.zeros(len(y), bool)
        for k, h in enumerate(hist):
            keep[fold == k] = c[fold == k] >= h['selected']['cut']
        out[name] = dict(available=True, status=status, partitions=[h['selected'] for h in hist],
                         evidence=land.point_evidence(y, fold, d, keep),
                         operational=policy_metrics(arm, f'historical.{name}', y, d, fold, ~keep, A['score'], cut,
                                                    draws),
                         tier='descriptive lock (review.policies.historical_procedure): never promoted')
    return out


def two_cut_comparisons(arm, references, policies, historical):
    """The PR 45 registered primary two-cut policy of the arm, read from its record and never recomputed, beside every
    locked review: whole-system loss benefit (two-cut minus candidate, c = 0.25, perfect reviewer), effective-recall
    and coverage gaps (candidate minus two-cut). Point estimates only: the record holds no rows to pair. Descriptive,
    outside the family."""
    record = references['two_cut'][arm]
    ref = (record.get('registered_primary') or {}).get('pooled_outer')
    if ref is None:
        return dict(available=False, record=record, reason='no pooled outer evidence in the record')
    candidates = {f'policy.{k}': m for k, m in policies.items() if m}
    candidates.update({f'historical.{k}': h['operational'] for k, h in historical.items() if h['available']})
    return dict(available=True, record=record, tier='descriptive: read, never recomputed; point estimates only',
                reference={k: ref[k] for k in ('loss', 'effective_recall', 'coverage')},
                candidates={k: dict(benefit=ref['loss'] - m['loss'][PRIMARY_SCENARIO],
                                    effective_recall_gap=m['effective_recall'] - ref['effective_recall'],
                                    coverage_gap=m['coverage'] - ref['coverage']) for k, m in candidates.items()})


CAPACITY = dict(primary='primary', sensitivity='scenario')        # review capacity -> its Step 2B D5 budget label


def oracle(arm, y, d, policies, deadline, recorded=None):
    """Registration reporting.required: the Step 2B D5 oracle (``stage_value.oracle_path`` and ``_headroom``) on the
    arm's actual outer calls, unrestricted and capacity-safeguarded at 2% and 5%, reconciled with the fit-free closed
    forms of the registered bounds (review.bounds). Captured headroom: each locked policy's review-disabled gain over
    the safeguarded oracle at that policy's own capacity (2%: the primary and control policies; 5%: the capacity
    sensitivity), with the negative-side bound at the same capacity. Its ratio to the unrestricted oracle compares a
    capacity-limited policy with an uncapped oracle: descriptive only. Returns the body and the oracle paths."""
    N = len(y)
    full = S._counts(y, d)
    deployable = N - ceil(Fraction(1, 2) * N)
    paths = dict(unrestricted=S.oracle_path(y, d, full, deployable, deadline=deadline))
    for label, budget in S.BUDGETS.items():
        cap_p, cap_q, _ = S._caps(full, budget)
        paths[label] = S.oracle_path(y, d, full, min(cap_p + cap_q, deployable), budget, deadline)
    out = dict(full=full, N=N, capacities={label: str(b) for label, b in S.BUDGETS.items()}, headroom={}, bounds={},
               captured={}, bound_rule='safeguarded: (2 min(FN, cap_p) + min(FP, cap_q) - c (min(FN, cap_p) + min(FP, '
                                       'cap_q))) / N, the oracle reviewing errors only (c < 1); negative side: '
                                       'min(FN, cap_p) (2 - c) / N, the most any review of issued negatives can gain '
                                       'within the capacity (review.bounds); each at its own capacity')
    for c in RR.REVIEW_COSTS:
        h = dict(H_unres=S._headroom(paths['unrestricted'], full, N, c),
                 **{f'H_safe_{label}': S._headroom(paths[label], full, N, c) for label in S.BUDGETS})
        out['headroom'][str(c)] = h
        for label, budget in S.BUDGETS.items():
            cap_p, cap_q, _ = S._caps(full, budget)
            fn, fp = min(full['fn'], cap_p), min(full['fp'], cap_q)
            closed = (2 * fn + fp - c * (fn + fp)) / N
            out['bounds'][f'{c}.{label}'] = dict(
                capacity=str(budget), caps=[int(cap_p), int(cap_q)], safeguarded=closed,
                recomputed=h[f'H_safe_{label}']['headroom'],
                reconciled=abs(closed - h[f'H_safe_{label}']['headroom']) <= 1e-12, negative_side=fn * (2 - c) / N)
    for name, m in policies.items():
        label = CAPACITY[POLICIES[arm][name][1]]
        cap_p = S._caps(full, S.BUDGETS[label])[0]
        respected = m['by_true_class']['positive'] <= cap_p
        rows = {}
        for c in RR.REVIEW_COSTS:
            gain = m['counterfactuals']['disabled']['gain'][scenario(c, 'perfect')]
            h, bound = out['headroom'][str(c)], out['bounds'][f'{c}.{label}']
            safe, unres = h[f'H_safe_{label}']['headroom'], h['H_unres']['headroom']
            within = gain['issued_negative'] <= bound['negative_side'] + 1e-12
            rows[str(c)] = dict(
                gain=gain['pooled'], capacity=bound['capacity'], denominator=f'H_safe_{label}', safeguarded=safe,
                captured=gain['pooled'] / safe if safe > 0 else None,
                unrestricted=dict(denominator='H_unres', headroom=unres,
                                  captured=gain['pooled'] / unres if unres > 0 else None,
                                  tier='descriptive: cross-capacity (a capacity-limited policy over the uncapped '
                                       'oracle)'),
                negative_side=dict(capacity=bound['capacity'], bound=bound['negative_side'],
                                   issued_negative=gain['issued_negative'], within=bool(within),
                                   capacity_respected=bool(respected), consistent=bool(within or not respected),
                                   rule='the bound holds whenever the outer reviewed positives respect the capacity'))
        out['captured'][name] = rows
    if recorded is not None:
        keys = ('H_unres', 'H_safe_primary', 'H_safe_scenario')
        out['step2b'] = {c: dict(recorded={k: recorded[c][k]['headroom'] for k in keys},
                                 equal=all(recorded[c][k]['headroom'] == out['headroom'][c][k]['headroom']
                                           for k in keys)) for c in out['headroom']}
    return out, paths


def oracle_at(y, d, full, paths):
    """The D5 oracle's retained counts at an exact deferral count, as ``stage_value.deferral`` reads it: from the
    scanned path, else (beyond the deployable counts, unrestricted only) a direct registered call; beyond a capacity's
    path it is infeasible (None)."""
    def at(label, m):
        path = paths[label]
        if m < len(path):
            row = path[m]
            return None if row[0] < 0 else dict(zip(('tp', 'fp', 'fn', 'tn'), map(int, row)))
        return S._oracle(y, d, m, full)['retained'] if label == 'unrestricted' else None
    return at


def finish_oracle(arm, o, reps):
    """95% intervals of each captured fraction on the shared draws. The replicate denominator is the registered closed
    form at the policy's capacity, which equals the D5 safeguarded headroom for any counts at c < 1 (reconciled on the
    sample in ``bounds``); the stratified draws fix the class totals and hence the caps."""
    n = reps['__rows__']
    fn, fp = reps[f'{arm}.issued.fn'], reps[f'{arm}.issued.fp']
    for name, rows in o['captured'].items():
        tag = f'{arm}.policy.{name}'
        for c, row in rows.items():
            cost = float(c)
            cap_p, cap_q = o['bounds'][f'{cost}.{row["denominator"][len("H_safe_"):]}']['caps']
            gain = (reps[f'{tag}.counterfactual.disabled'] - reps[f'{tag}.loss.{scenario(cost, "perfect")}']) / n
            safe = ((2 - cost) * np.minimum(fn, cap_p) + (1 - cost) * np.minimum(fp, cap_q)) / n
            with np.errstate(divide='ignore', invalid='ignore'):
                row['interval'] = interval(np.where(safe > 0, gain / safe, np.nan), 'secondary')


LANDSCAPE_RULES = dict(
    locks='fitting-local tie-preserving locks (arbiter_landscape.prescribe) on each partition\'s inner OOF rows, '
          'applied unchanged to its outer rows; requested and achieved coverage on both row sets with their deviation; '
          'g < 0.5 diagnostic only (comparison specification selective_metrics.invariants)',
    support='deployable points (g >= 0.5): arbiter_operating.floors in every outer fold; diagnostic points: at least '
            '20 retained rows of each class in every fold (comparison specification support)',
    failed='support, the 2% and 5% per-class capacities (pooled deferred positives and negatives) and effective recall '
           'more than 0.02 below full coverage; a failure never removes a point (comparison specification diagnostics)',
    references='full coverage, random deferral at the point\'s achieved deferred count (expected, analytic: '
               'stage_value._random) and the Step 2B D5 oracle at that count (unrestricted, 2% and 5%; infeasible '
               'beyond a capacity): comparison specification selective_metrics.references',
    same_g='locked condition, the same coverage prescription g: the ordering\'s lock against the native ordering\'s, '
           'both applied unchanged; benefit = native minus ordering whole-system loss (c = 0.25, perfect reviewer), '
           'effective-recall gap ordering minus native, each side\'s achieved coverage and the gap',
    evaluation_matched='descriptive matching, tier descriptive_frontier, labelled evaluation-matched (supplement 1.1.0 '
                       'rule, arbiter_refinement.matched_coverage): in each outer fold the ordering retains its rows '
                       'down to the evaluation-row tie-group boundary nearest the native lock\'s retained count (the '
                       'larger on a tie), from confidence alone; per-fold residual counts and the coverage gap are '
                       'reported; never a lock, never compliance or transfer evidence',
    uncertainty='paired benefits: pooled, per fold with SD and 95% intervals on the shared draws at deployable points '
                '(diagnostic points: point estimates and fold values); no verdict: outside the registered family',
    pr45='the PR 45 reference landscape, read as counts and never recomputed: point comparisons at the same g (no rows '
         'to pair, no interval)',
    curves='partial AURC (0.5-1), high-coverage partial AURC (0.97-1) and arbiter_landscape.quality, with fold values: '
           'threshold-free point estimates that select nothing (comparison specification uncertainty.point_only)')


def _keep(conf, fold, locks):
    """Every prescription's retained rows (prescriptions x rows): each fold's lock applied unchanged to its rows."""
    return conf[None, :] >= np.stack(locks)[fold].T


def _paired(name, y, d, fold, ref_keep, keep, deployable, draws):
    """Paired whole-system loss (c = 0.25, perfect reviewer) of an ordering's retained sets against the reference
    ordering's at every prescription: benefit (reference minus ordering) pooled, per fold and SD, the effective-recall
    gap and each side's achieved coverage with the gap; the per-row benefits of deployable points enter the draws."""
    benefit = S.row_loss(y, d, ref_keep) - S.row_loss(y, d, keep)
    folds = np.stack([benefit[:, fold == k].mean(1) for k in range(5)])
    tp, P = (d == 1) & (y == 1), int(y.sum())
    for i in np.flatnonzero(deployable):
        draws.add(f'{name}.{i}', benefit[i])
    cov, ref_cov = keep.mean(1), ref_keep.mean(1)
    return dict(benefit=benefit.mean(1).tolist(), folds=folds.T.tolist(), sd=np.std(folds, axis=0, ddof=1).tolist(),
                effective_recall_gap=(((keep & tp).sum(1) - (ref_keep & tp).sum(1)) / P).tolist(),
                coverage=dict(ordering=cov.tolist(), reference=ref_cov.tolist(), gap=(cov - ref_cov).tolist()),
                draws=name)


def landscape(arm, A, y, fits_arm, arrays, outer_conf, references, at, draws):
    """Registration review.grids and reporting.required: every ordering's 91 historical and 31 supplementary
    prescriptions, locked on inner OOF and applied unchanged to the outer rows (``arbiter_landscape.tie_curve``), with
    the comparison specification's metrics, requested and achieved coverage on both row sets, support and failed
    safeguards, references and curves; the paired same-g and evaluation-matched comparisons of every estimate ordering
    with the native ordering; the PR 45 reference landscape. Descriptive (``LANDSCAPE_RULES``)."""
    fold, d = A['fold'], A['decision']
    N, P = len(y), int(y.sum())
    Q = N - P
    g = np.array([float(x) for x in LANDSCAPE])
    deployable = g >= .5
    caps = {label: RR.caps(y, RR.CAPS[label]) for label in ('primary', 'sensitivity')}
    full, counts = op.summary(y, d, np.ones(N, bool)), S._counts(y, d)
    sizes = np.bincount(fold, minlength=5)
    pos = np.array([int(y[fold == k].sum()) for k in range(5)])
    parts = fits_arm['partitions']
    out = dict(grid=[str(x) for x in LANDSCAPE], grids=dict(historical=len(S.GRID), supplementary=len(RR.FINE_GRID)),
               diagnostic=(~deployable).tolist(), rules=LANDSCAPE_RULES, orderings={}, comparisons={})
    cache, keeps = {}, {}
    for name, conf in outer_conf.items():
        state = [dict(partition=k, available=False, reason=part.get('reason') or 'partition ' + part['status'])
                 if part['status'] != 'locked' else dict(partition=k, available=part['landscape'][name]['available'],
                                                         reason=part['landscape'][name].get('reason'))
                 for k, part in enumerate(parts)]
        locks = [arrays.get(f'{arm}.{k}.landscape.{name}.cuts') for k in range(5)]
        if conf is None or any(c is None for c in locks):
            out['orderings'][name] = dict(available=False, partitions=state,
                                          status='unavailable: a prescription without a fitting-local lock in a '
                                                 'partition (comparison specification diagnostics)')
            continue
        per = np.zeros((5, len(LANDSCAPE), 4), np.int64)
        for k in range(5):
            cuts, curve = land.tie_curve(y[fold == k], d[fold == k], conf[fold == k])
            per[k] = land.at_cuts(cuts, curve, locks[k])
        pooled = per.sum(0)
        tp, fp, fn, tn = pooled.T
        kept = pooled.sum(1)
        m = land.measures(pooled, P, Q, full['tp'] + full['tn'])
        with np.errstate(divide='ignore', invalid='ignore'):
            balanced = (np.where(tp + fn > 0, tp / (tp + fn), np.nan) +
                        np.where(fp + tn > 0, tn / (fp + tn), np.nan)) / 2
        deferred = dict(positives=P - (tp + fn), negatives=Q - (fp + tn), issued_positive=counts['tp'] + counts['fp'] -
                        (tp + fp), issued_negative=counts['fn'] + counts['tn'] - (fn + tn))
        sel = [parts[k]['landscape'][name]['selection'] for k in range(5)]
        sel_rows, sel_kept = sum(s['rows'] for s in sel), np.sum([s['retained'] for s in sel], 0)
        fold_cov = per.sum(2) / sizes[:, None]
        fm = [land.measures(per[k], pos[k], sizes[k] - pos[k]) for k in range(5)]
        support, failed = [], []
        for i in range(len(LANDSCAPE)):
            rows = [dict(coverage=fold_cov[k, i], positive_kept=int(per[k, i, 0] + per[k, i, 2]),
                         negative_kept=int(per[k, i, 1] + per[k, i, 3]),
                         positive_retention=(per[k, i, 0] + per[k, i, 2]) / pos[k],
                         negative_retention=(per[k, i, 1] + per[k, i, 3]) / (sizes[k] - pos[k])) for k in range(5)]
            ok = all(op.floors(r) for r in rows) if deployable[i] else all(
                min(r['positive_kept'], r['negative_kept']) >= 20 for r in rows)
            support.append(bool(ok))
            f = [] if ok else ['support']
            for label, (cp, cq) in caps.items():
                if deferred['positives'][i] > cp or deferred['negatives'][i] > cq:
                    f.append('capacity_' + label)
            if full['effective_recall'] - m['effective_recall'][i] > .02:
                f.append('effective_recall')
            failed.append(f)
        refs = dict(full={str(c): S._loss(counts, 0, N, c) for c in land.COSTS},
                    random={str(c): [S._loss(S._random(counts, int(n_), N), int(n_), N, c) for n_ in N - kept]
                            for c in land.COSTS}, oracle=dict(available=at is not None))
        if at is not None:
            for label in ('unrestricted', *S.BUDGETS):
                deferred_n = [int(v) for v in N - kept]
                for n_ in deferred_n:
                    if (label, n_) not in cache:
                        cache[label, n_] = at(label, n_)
                rets = [cache[label, n_] for n_ in deferred_n]
                refs['oracle'][label] = dict(
                    capacity='none' if label == 'unrestricted' else str(S.BUDGETS[label]),
                    loss={str(c): [None if r is None else S._loss(r, n_, N, c) for r, n_ in zip(rets, deferred_n)]
                          for c in land.COSTS})
        masks = [fold == k for k in range(5)]
        out['orderings'][name] = dict(
            available=True, counts=pooled.tolist(), fold_counts=per.tolist(),
            coverage=dict(requested=g.tolist(),
                          selection=dict(rows=sel_rows, pooled=(sel_kept / sel_rows).tolist(),
                                         partitions=[(np.asarray(s['retained']) / s['rows']).tolist() for s in sel],
                                         deviation=(sel_kept / sel_rows - g).tolist()),
                          evaluation=dict(pooled=(kept / N).tolist(), folds=fold_cov.tolist(),
                                          deviation=(kept / N - g).tolist())),
            **{k: m[k].tolist() for k in ('accuracy', 'precision', 'recall', 'effective_recall', 'f1', 'f2',
                                          'positive_retention', 'negative_retention', 'retained_prevalence', 'risk',
                                          'loss_0.1', 'loss_0.25', 'loss_0.5', 'correct_deferred', 'wrong_deferred')},
            balanced_accuracy=balanced.tolist(),
            review_inclusive_recall={r: ((tp + s * deferred['positives']) / P).tolist()
                                     for r, (s, _) in RR.REVIEWERS.items()},
            deferred={k: v.tolist() for k, v in deferred.items()},
            sd={k: np.std([f[k] for f in fm], axis=0, ddof=1).tolist()
                for k in ('coverage', 'effective_recall', 'positive_retention', 'negative_retention', 'loss_0.1',
                          'loss_0.25', 'loss_0.5')},
            support=support, failed=failed, references=refs,
            partial_aurc=dict(standard=partial(y, d, conf), high_coverage=partial(y, d, conf, .97),
                              folds=dict(standard=[partial(y[f], d[f], conf[f]) for f in masks],
                                         high_coverage=[partial(y[f], d[f], conf[f], .97) for f in masks])),
            quality=land.quality(y, d, conf, fold),
            tier='locked grid points (fitting-local locks applied unchanged); no preset')
        keeps[name] = _keep(conf, fold, locks)
    native = keeps.get('native')
    for name in (n for n in outer_conf if n != 'native'):
        if name not in keeps or native is None:
            out['comparisons'][name] = dict(available=False, reference='native',
                                            reason='an ordering is unavailable in a partition')
            continue
        matched = np.stack([matched_coverage(fold, outer_conf[name], native[i]) for i in range(len(LANDSCAPE))])
        em = _paired(f'{arm}.landscape.evaluation_matched.{name}', y, d, fold, native, matched, deployable, draws)
        retained = np.stack([matched[:, fold == k].sum(1) for k in range(5)], 1)
        reference = np.stack([native[:, fold == k].sum(1) for k in range(5)], 1)
        em.update(retained=dict(ordering=retained.tolist(), reference=reference.tolist()),
                  residual=(retained - reference).tolist(), tier='descriptive_frontier', label='evaluation-matched')
        o, r = out['orderings'][name]['partial_aurc'], out['orderings']['native']['partial_aurc']
        out['comparisons'][name] = dict(
            available=True, reference='native',
            same_g=dict(_paired(f'{arm}.landscape.same_g.{name}', y, d, fold, native, keeps[name], deployable, draws),
                        tier='locked grid points', label='same coverage prescription g'),
            evaluation_matched=em,
            partial_aurc={k: dict(benefit=r[k] - o[k], folds=(np.asarray(r['folds'][k]) - o['folds'][k]).tolist())
                          for k in ('standard', 'high_coverage')})
    ref = references.get('landscape')
    if ref is None:
        out['pr45'] = dict(available=False, status=references.get('landscape_status'))
        return out
    rc = np.asarray(ref[arm], np.int64)[[int(x * 100) - 1 for x in S.GRID]]
    rm = land.measures(rc, P, Q)
    h = len(S.GRID)
    comparisons = {}
    for name, e in out['orderings'].items():
        if e['available']:
            own = dict(loss=np.asarray(e['loss_0.25'][:h]), effective_recall=np.asarray(e['effective_recall'][:h]),
                       coverage=np.asarray(e['coverage']['evaluation']['pooled'][:h]))
            comparisons[name] = dict(benefit=(rm['loss_0.25'] - own['loss']).tolist(),
                                     effective_recall_gap=(own['effective_recall'] - rm['effective_recall']).tolist(),
                                     coverage_gap=(own['coverage'] - rm['coverage']).tolist())
    out['pr45'] = dict(available=True, stream=f'{arm}.{land.REFERENCE[arm]}', grid=[str(x) for x in S.GRID],
                       counts=rc.tolist(), source=references['landscape_status'],
                       **{k: rm[k].tolist() for k in ('coverage', 'effective_recall', 'loss_0.25')},
                       comparisons=comparisons, tier='descriptive: read, never recomputed; point estimates only')
    return out


def finish_landscape(L, reps):
    """95% intervals of the paired landscape benefits at deployable points on the shared draws (descriptive)."""
    n = reps['__rows__']
    for comp in L['comparisons'].values():
        if not comp['available']:
            continue
        for kind in ('same_g', 'evaluation_matched'):
            c = comp[kind]
            c['intervals'] = [None if diagnostic else interval(reps[f"{c['draws']}.{i}"] / n, 'secondary')
                              for i, diagnostic in enumerate(L['diagnostic'])]


def operating_points(arm, A, y):
    """Registration reporting.required: each stream at its registered operating point (B matched; formula and Meta
    native), full coverage."""
    every = np.ones(len(y), bool)
    out = {f'{STREAM[arm]} ({"matched" if arm == "glass" else "native"})': land.summarize(y, A['decision'], every)}
    if arm == 'glass':
        out['glass.formula (native)'] = land.summarize(y, A['reference']['decision'], every)
    return out


def pooled_outer(arm, A, fits_arm, arrays):
    """The pooled outer evidence of the locked actions: an estimate or a policy is available only when all five
    partitions supplied it."""
    fold, N, d = A['fold'], len(A['y']), A['decision']
    est = {}
    if arm == 'glass':
        est.update(raw=folded(A['score'], d), frozen=folded(A['p3'], d), pooled=pooled_F(A['F']['outer'], d))
    else:
        est['raw'] = folded(A['score'], d)
    for name in ('control', 'primary') if arm == 'glass' else ('control',):
        eta = np.full(N, np.nan)
        for k in range(5):
            key = f'{arm}.{k}.outer.{name}.eta'
            if key in arrays:
                eta[fold == k] = arrays[key]
        est[name] = dict(q=expit(eta), eta=eta, clipped=0) if np.isfinite(eta).all() else None
    if arm == 'blackbox':
        est['primary'] = est['control']
    pols = {}
    for name in POLICIES[arm]:
        review = np.zeros(N, bool)
        ok = True
        for k, part in enumerate(fits_arm['partitions']):
            pol = part.get('policies', {}).get(name, {})
            if part['status'] != 'locked' or pol.get('status') not in ('review', 'fallback'):
                ok = False
                continue
            review[fold == k] = arrays[f'{arm}.{k}.review.{name}'].astype(bool)
        pols[name] = review if ok else None
    return est, pols


TRACE_STATES = ('exact', 'unavailable', 'failed')


def _trace(arm, k, A, part, name, models, arrays):
    """One partition's trace of one selected policy, rebuilt from its lock: exact, or failed (missing, incomplete, not
    rebuildable or not reproduced exactly)."""
    t = part.get('traces', {}).get(name)
    keys = {f: f'{arm}.{k}.trace.{name}.{f}' for f in (*RR.TRACE, *RR.TEXT, *RR.FLAGS)}
    if t is None or any(key not in arrays for key in keys.values()):
        return dict(state='failed', reason='a selected policy without its complete trace')
    at = A['fold'] == k
    pol = part['policies'][name]
    try:
        control = rebuild('control', models[arm, k, 'control.outer']['model'])
        key = part['estimates']['models']['regions']
        regions = rebuild('regions', models[arm, k, key]['model']) if pol['estimate'] == 'primary' and key else None
        lock = RR.Lock(stream=STREAM[arm], cut=part['cut'], control=control, regions=regions,
                       tau=tuple(inf if t_ is None else float(t_) for t_ in pol['tau']))
        fields = {f: arrays[v].astype(object) if f in RR.TEXT else arrays[v] for f, v in keys.items()}
        r = RR.reconstruct(lock, dict(lock=t['lock'], fields=fields), A['score'][at],
                           A['route'][at] if arm == 'glass' else None)
    except (KeyError, TypeError, ValueError) as exc:             # a lock that cannot be rebuilt: a recorded failure
        return dict(state='failed', reason=f'{type(exc).__name__}: {exc}')
    return dict(state='exact' if r['exact'] else 'failed', mismatched=r['mismatched'],
                checks={c: bool(v) for c, v in r.get('checks', {}).items()}, rows=int(at.sum()))


def traces(arm, A, fits_arm, ledger_events, arrays):
    """Registration traceability: every outer row of every partition of the primary and control policies rebuilt from
    its lock (``review_reliability.reconstruct``: exact replay, additivity, link, mapping, decision and action). Each
    partition's trace is exact; unavailable under a registered disposition (no locked partition: failures.reproduction,
    contract or cap; an unavailable estimate: failures.calls, inner_fit or outer_fit); or failed: a selected policy
    (review, fallback or infeasible, each locked) whose trace is missing or not reconstructed exactly. A failure is
    never reported as an unavailable trace."""
    models = {(e['arm'], e['partition'], e['key']): e for e in ledger_events if e.get('model') is not None}
    out = {}
    for name in TRACED[arm]:
        rows = []
        for k, part in enumerate(fits_arm['partitions']):
            pol = part.get('policies', {}).get(name) if part['status'] == 'locked' else None
            if part['status'] != 'locked':
                rows.append(dict(partition=k, state='unavailable', disposition=f'partition {part["status"]}',
                                 reason=part.get('reason')))
            elif pol is not None and pol.get('status') == 'unavailable':
                rows.append(dict(partition=k, state='unavailable', disposition='policy unavailable',
                                 reason=pol.get('reason')))
            elif pol is None:
                rows.append(dict(partition=k, state='failed', reason='a locked partition without this policy'))
            else:
                rows.append(dict(partition=k, policy=pol['status'], **_trace(arm, k, A, part, name, models, arrays)))
        n = {s: sum(r['state'] == s for r in rows) for s in TRACE_STATES}
        out[name] = dict(partitions=rows, counts=n,
                         state='failed' if n['failed'] else 'exact' if n['exact'] == len(rows) else 'unavailable')
    return out


def residual_calibration(arm, A, y, fits_arm, ledger_events, arrays):
    """Registration endpoints.reliability.secondary: the control's residual calibration (observed / expected errors)
    by fitting-local score quintile within each issued class, in the fitting rows and pooled outer rows, beside the
    region offsets and cell support of every partition (descriptive; it cannot establish attribution)."""
    models = {(e['partition'], e['key']): e['model'] for e in ledger_events
              if e['arm'] == arm and e.get('model') is not None}
    out, outer = [], dict(observed=np.zeros((2, 5)), expected=np.zeros((2, 5)))
    for k, part in enumerate(fits_arm['partitions']):
        if part['status'] != 'locked' or not part['estimates']['available']:
            out.append(dict(partition=k, available=False))
            continue
        F, E = A['fold'] != k, A['fold'] == k
        control = rebuild('control', models[k, 'control.outer'])
        d_ot = arrays[f'{arm}.{k}.calls.outer_training']
        s_F = A['score'][F] if arm == 'glass' else A['sealed_ranking'][k]
        q_F = RR.predict(control, s_F, d_ot)['q']
        q_E = expit(arrays[f'{arm}.{k}.outer.control.eta'])
        rows = {}
        for c, label in ((1, 'issued_positive'), (0, 'issued_negative')):
            at = d_ot == c
            edges = np.quantile(s_F[at], [.2, .4, .6, .8])
            g_F = np.searchsorted(edges, s_F[at], side='right')
            e_F = (A['y'][F][at] != c).astype(float)
            atE = A['decision'][E] == c
            g_E = np.searchsorted(edges, A['score'][E][atE], side='right')
            e_E = (A['y'][E][atE] != c).astype(float)
            rows[label] = [dict(quintile=j, rows=int(np.sum(g_F == j)), observed=float(e_F[g_F == j].sum()),
                                expected=float(q_F[at][g_F == j].sum())) for j in range(5)]
            i = 1 - c
            for j in range(5):
                outer['observed'][i, j] += e_E[g_E == j].sum()
                outer['expected'][i, j] += q_E[atE][g_E == j].sum()
        key = part['estimates']['models']['regions']
        cells = models[k, key]['cells'] if key else None
        out.append(dict(partition=k, available=True, fitting=rows, kappa=part['estimates']['kappa'], cells=cells))
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = outer['observed'] / outer['expected']
    return dict(partitions=out, outer=dict(observed=outer['observed'].tolist(), expected=outer['expected'].tolist(),
                                           ratio=[[None if not np.isfinite(v) else float(v) for v in r] for r in ratio],
                                           classes=['issued_positive', 'issued_negative']))


def prediction_only(A, y, recorded):
    """Registration endpoints.operational.prediction_only: the Commit 3 contrast (B vs the formula at full coverage)
    re-reported from the sealed record; its point estimate is recomputed from the sealed arrays with Step 3B's
    arithmetic and must agree exactly (otherwise a failed reconstruction). Never re-tested or credited to review."""
    every = np.ones(len(y), bool)
    diff = S.row_loss(y, A['reference']['decision'], every) - S.row_loss(y, A['decision'], every)
    gap = float(S._whole(y, A['decision'], every)['effective_recall'] -
                S._whole(y, A['reference']['decision'], every)['effective_recall'])
    recomputed = dict(benefit=float(diff.mean()), gap=gap)
    ok = recorded.get('available', True) is not False and all(recomputed[k] == recorded.get(k) for k in recomputed)
    return dict(recorded=recorded, source=f"{RG.STEP3B['run']}/arbitration_evaluation arms.glass.contrasts.B.loss",
                recomputed=recomputed, reconciled=bool(ok),
                state='passed' if ok else 'failed',
                role='prediction-only (full coverage): re-reported, never re-tested or credited to review')


INTEGRITY = ('Scientific verification of the arm: the reconstruction of every trace (traceability), the oracle '
             'reconciled with the registered bounds and, for OPAQUE, the Step 2B record (review.bounds), and, for '
             'GLASS, the re-reported prediction-only contrast (endpoints.operational.prediction_only). Each check is '
             'passed, unavailable under a registered disposition, or failed. A failure fails the arm\'s scientific '
             'verification and blocks its handoff even when it replays exactly; it adds no endpoint, changes no family '
             'verdict or safeguard and leaves the other arm unaffected.')


def integrity(ev):
    """The scientific verification checks of one evaluated arm (``INTEGRITY``)."""
    checks = {}
    for name, t in ev['traces'].items():
        checks[f'trace.{name}'] = dict(state='passed' if t['state'] == 'exact' else t['state'], counts=t['counts'],
                                       failed=[r['partition'] for r in t['partitions'] if r['state'] == 'failed'])
    o = ev['oracle']
    if o.get('available') is False:
        checks['oracle'] = dict(state='unavailable', reason=o['reason'])
    else:
        found = dict(bounds=[k for k, b in o['bounds'].items() if not b['reconciled']],
                     negative_side=[f'{name}.{c}' for name, rows in o['captured'].items() for c, r in rows.items()
                                    if not r['negative_side']['consistent']])
        if 'step2b' in o:
            found['step2b'] = [c for c, r in o['step2b'].items() if not r['equal']]
        for key, bad in found.items():
            checks[f'oracle.{key}'] = dict(state='failed' if bad else 'passed', failed=bad)
    if 'prediction_only' in ev:
        checks['prediction_only'] = dict(state=ev['prediction_only']['state'])
    failures = [k for k, c in checks.items() if c['state'] == 'failed']
    return dict(status='failed' if failures else 'passed', failures=failures, checks=checks, rule=INTEGRITY)


WHY = dict(fallback='gain below the fallback threshold: no review locked',
           infeasible='no feasible pair: no review locked (failures.policy)')


def dispositions(arm, fits_arm, events, ev, stops):
    """Registration reporting.required: the failures, fallbacks, infeasible or unavailable points and stops of one arm
    with their registered dispositions (registration failures), gathered from the sealed fits and this evaluation."""
    out = dict(gate=fits_arm['status'], fit_stop=fits_arm['stop'],
               evaluation_stops=[s for s in stops if s.startswith((f'oracle.{arm}', 'bootstrap'))],
               fits=[dict(partition=e['partition'], key=e['key'], status=e['status'], reason=e.get('reason'))
                     for e in events if e['arm'] == arm and e['status'] in ('failed', 'stopped', 'skipped')],
               partitions=[], policies=[], landscape=[], scientific=ev['integrity']['failures'],
               contrasts={k: dict(available=c['available'], reason=c.get('reason'), family=c['family']['verdict'])
                          for k, c in ev['contrasts'].items()
                          if not c['available'] or c['family']['verdict'].startswith('inconclusive')})
    for k, part in enumerate(fits_arm['partitions']):
        if part['status'] != 'locked':
            out['partitions'].append(dict(partition=k, status=part['status'], reason=part.get('reason')))
            continue
        e = part['estimates']
        if not e['available'] or (arm == 'glass' and not e['primary']):
            out['partitions'].append(dict(partition=k, status='locked', estimates='unavailable' if not e['available']
                                          else 'primary unavailable', reason=e['reason'], inner=e['inner']))
        for name, pol in part['policies'].items():
            if pol['status'] != 'review':
                out['policies'].append(dict(partition=k, policy=name, status=pol['status'],
                                            reason=pol.get('reason') or WHY.get(pol['status'])))
        for name, lv in part['landscape'].items():
            if not lv['available']:
                out['landscape'].append(dict(partition=k, ordering=name, status='unavailable', reason=lv['reason']))
            elif lv['historical']['status'] != 'selected':
                out['landscape'].append(dict(partition=k, ordering=name, historical=lv['historical']['status']))
    return out


def evaluate_phase(inp, fits, arrays, deadline=None, stopped=None):
    """The registered evaluation of the sealed fits. ``stopped`` replays recorded evaluation stops (verify)."""
    p = inp['p']
    release = label_release(fits)
    events = [*fits['reproduction_journal'], *fits['ledger']['events']]
    A0 = inp['arms'][ARMS[0]]
    y, fold = _labels(A0, release), A0['fold']
    draws = Draws(y, fold)
    stops = list(stopped or [])
    per = {}
    for arm in ARMS:
        A = inp['arms'][arm]
        require(np.array_equal(_labels(A, release), y) and np.array_equal(A['fold'], fold), 'Arms differ in rows')
        f = fits['arms'][arm]
        d = A['decision']
        est, pols = pooled_outer(arm, A, f, arrays)
        metrics = {name: None if e is None else estimate_metrics(name, arm, y, d, fold, e, draws)
                   for name, e in est.items() if name in ESTIMATES[arm]}
        for label, values in (('issued.fn', (d == 0) & (y == 1)), ('issued.fp', (d == 1) & (y == 0)),
                              ('count.positive', y == 1), ('count.negative', y == 0)):
            draws.add(f'{arm}.{label}', values)
        cutv = np.asarray(A['cuts'], float)[fold]
        pm = {name: None if r is None else policy_metrics(arm, name, y, d, fold, r, A['score'], cutv, draws)
              for name, r in pols.items()}
        every = np.ones(len(y), bool)
        cs = {}
        e_ = (y != d).astype(int)

        def ll(name):
            return np.logaddexp(0., est[name]['eta']) - e_ * est[name]['eta']
        if pols['primary'] is not None:
            benefit = RR.row_loss(y, d, np.zeros(len(y), bool)) - RR.row_loss(y, d, pols['primary'])
            gap = RR.effective_recall(y, d, pols['primary']) - RR.effective_recall(y, d, np.zeros(len(y), bool))
            cs[f'{arm}.review'] = contrast(f'{arm}.review', 'slot', benefit, fold, gap)
            draws.add(f'{arm}.contrast.review', benefit)
        else:
            cs[f'{arm}.review'] = unavailable(f'{arm}.review', 'slot', 'primary policy unavailable in a partition')
        if arm == 'glass':
            if pols['primary'] is not None:
                ref = A['reference']
                benefit = S.row_loss(y, ref['decision'], every) - RR.row_loss(y, d, pols['primary'])
                gap = RR.effective_recall(y, d, pols['primary']) - RR.effective_recall(y, ref['decision'],
                                                                                       np.zeros(len(y), bool))
                cs['glass.joint'] = contrast('glass.joint', 'companion', benefit, fold, gap)
                draws.add('glass.contrast.joint', benefit)
            else:
                cs['glass.joint'] = unavailable('glass.joint', 'companion', 'primary policy unavailable')
            if est.get('primary') is not None and est.get('control') is not None:
                cs['glass.reliability'] = contrast('glass.reliability', 'slot', ll('control') - ll('primary'), fold, 0.)
                draws.add('glass.contrast.reliability', ll('control') - ll('primary'))
            else:
                cs['glass.reliability'] = unavailable('glass.reliability', 'slot', 'an estimate is unavailable')
            if pols['primary'] is not None and pols['control'] is not None:
                benefit = RR.row_loss(y, d, pols['control']) - RR.row_loss(y, d, pols['primary'])
                gap = RR.effective_recall(y, d, pols['primary']) - RR.effective_recall(y, d, pols['control'])
                cs['glass.reliability_operational'] = contrast('glass.reliability_operational', 'companion', benefit,
                                                               fold, gap)
                draws.add('glass.contrast.reliability_operational', benefit)
            else:
                cs['glass.reliability_operational'] = unavailable('glass.reliability_operational', 'companion',
                                                                  'a policy is unavailable')
        ladder = {}
        pairs = (('pooled vs raw', 'pooled', 'raw'), ('control vs pooled', 'control', 'pooled'),
                 ('control vs raw', 'control', 'raw')) if arm == 'glass' else (('control vs raw', 'control', 'raw'),)
        for label, cand, ref_ in pairs:
            if est.get(cand) is None or est.get(ref_) is None:
                ladder[label] = unavailable(label, 'secondary', 'an estimate is unavailable')
                continue
            ladder[label] = contrast(label, 'secondary', ll(ref_) - ll(cand), fold, 0.)
            draws.add(f'{arm}.ladder.{label}', ll(ref_) - ll(cand))
        conf = {name: None if est.get(name) is None else confidence(est[name]['q'], d) for name in ESTIMATES[arm]}
        conf['native'] = np.abs(A['score'] - cutv)
        per[arm] = dict(A=A, est=est, pols=pols, metrics=metrics, policies=pm, contrasts=cs, ladder=ladder, d=d,
                        conf=conf, historical=historical_procedure(arm, A, y, f, conf, cutv, draws))
    oracles, at = {}, dict.fromkeys(ARMS)
    for arm in ARMS:
        a = per[arm]
        if any(s.startswith(f'oracle.{arm}') for s in stops):
            oracles[arm] = dict(available=False, reason='stopped (time cap)')
            continue
        try:
            recorded = inp.get('step2b_headroom') if arm == 'blackbox' else None
            oracles[arm], paths = oracle(arm, y, a['d'], {n: m for n, m in a['policies'].items() if m}, deadline,
                                         recorded)
            at[arm] = oracle_at(y, a['d'], oracles[arm]['full'], paths)
        except S.Stopped:
            stops.append(f'oracle.{arm}: time cap')
            oracles[arm] = dict(available=False, reason='stopped (time cap)')
    for arm in ARMS:
        a = per[arm]
        a['landscape'] = landscape(arm, a['A'], y, fits['arms'][arm], arrays, a['conf'], inp['references'], at[arm],
                                   draws)
    reps = None
    if not any(s.startswith('bootstrap') for s in stops):
        try:
            reps = draws.run(deadline)
        except S.Stopped:
            stops.append('bootstrap: time cap')
    eval_arrays, out, handoff = {}, {}, {}
    for arm in ARMS:
        a = per[arm]
        A, d = a['A'], a['d']
        quantities = []                                   # archived: the registered quantities only
        if reps is not None:
            for name, m in a['metrics'].items():
                if m is not None:
                    quantities += list(finish_estimate(name, arm, m, reps))
            for name, m in a['policies'].items():
                if m is not None:
                    quantities += finish_policy(arm, name, m, reps)
            for name, h in a['historical'].items():
                if h['available']:
                    finish_policy(arm, f'historical.{name}', h['operational'], reps)
            if oracles[arm].get('available') is not False:
                finish_oracle(arm, oracles[arm], reps)
            finish_landscape(a['landscape'], reps)
        for key, c in a['contrasts'].items():
            values = None if reps is None or not c['available'] else \
                reps[f'{arm}.contrast.{key.split(".", 1)[1]}'] / reps['__rows__']
            finish_contrast(c, values)
            if values is not None:
                quantities.append((f'{arm}.contrast.{key.split(".", 1)[1]}', values))
        for label, c in a['ladder'].items():
            values = None if reps is None or not c['available'] else reps[f'{arm}.ladder.{label}'] / reps['__rows__']
            finish_contrast(c, values)
            if values is not None:
                quantities.append((f'{arm}.ladder.{label}', values))
        for name, values in quantities:
            eval_arrays[PA.slug('replicate.' + name)] = np.asarray(values, float)
        chain = chain_steps(p, a['contrasts'], arm)
        guard = None
        if a['pols']['primary'] is not None and a['est'].get(PRIMARY[arm]) is not None:
            m = a['policies']['primary']
            guard = safeguards(arm, A, y, fold, d, a['pols']['primary'], a['est'][PRIMARY[arm]],
                               partial_aurcs(arm, A, y, d, a['est'][PRIMARY[arm]]), m['loss'][PRIMARY_SCENARIO],
                               m['counterfactuals']['auto_reject']['loss'])
        labels = dict(review_value=_passed(chain, f'{arm}.review'))
        if arm == 'glass':
            labels.update(reliability_incremental_value=_passed(chain, 'glass.reliability'),
                          operational_reliability_value=_passed(chain, 'glass.reliability') and
                          _passed(chain, 'glass.reliability_operational'))
        needs = [f'{arm}.review', *(['glass.joint'] if arm == 'glass' else [])]
        promotion = dict(rule=p['promotion'][arm], slots={t: _passed(chain, t) for t in needs},
                         safeguards=None if guard is None else guard['passed'])
        promotion['qualifies'] = bool(all(promotion['slots'].values()) and guard is not None and guard['passed'])
        f = fits['arms'][arm]
        out[arm] = dict(
            status=f['status'], stop=f['stop'], R_ref=A['R_ref'], estimates=a['metrics'], ladder=a['ladder'],
            policies=a['policies'], contrasts=a['contrasts'], chains=chain, labels=labels, safeguards=guard,
            promotion=promotion, landscape=a['landscape'], historical_procedure=a['historical'],
            two_cut=two_cut_comparisons(arm, inp['references'], a['policies'], a['historical']),
            oracle=oracles[arm], traces=traces(arm, A, f, events, arrays), operating_points=operating_points(arm, A, y),
            residual_calibration=residual_calibration(arm, A, y, f, events, arrays) if arm == 'glass' else None)
        if arm == 'glass':
            out[arm]['prediction_only'] = prediction_only(A, y, inp['prediction_only'])
        out[arm]['integrity'] = integrity(out[arm])
        out[arm]['dispositions'] = dispositions(arm, f, events, out[arm], stops)
        handoff[arm] = handoff_arm(arm, p, out[arm], f)
    failures = [f'{arm}.{k}' for arm in ARMS for k in out[arm]['integrity']['failures']]
    verification = dict(status='failed' if failures else 'passed', failures=failures,
                        arms={arm: out[arm]['integrity']['status'] for arm in ARMS}, rule=INTEGRITY)
    body = dict(binding=inp['binding'], fits=fits['content_sha256'], label_release=release,
                family=dict(m=p['family']['m'], slots=p['family']['slots'], level=1 - FAMILY,
                            quantiles=list(LEVELS['family'])),
                draws=dict(seed=S.SEED, replicates=S.REPLICATES, chunk=S.CHUNK, complete=reps is not None),
                arms=out, stops=stops, complete=reps is not None and fits['complete'],
                scientific_verification=verification,
                tiers=p['reporting']['tiers'], presets=p['reporting']['presets'],
                disclosures=dict(dependence=p['lineage']['dependence'], limitations=p['limitations'],
                                 numerical_stability=dict(observation=inp['batch_sensitivity'],
                                                          deferred=p['deferred']['numerical_stability'],
                                                          status='accepted limitation; Phase 3 task; no KDE, rounding '
                                                                 'or bin change in Step 4B')),
                inference=inference_spec(fits), claim=CLAIM)
    hand = dict(binding=inp['binding'], evaluation_complete=body['complete'], scientific_verification=verification,
                arms=handoff, commit5=p['handoff']['commit5'],
                adjudication='none: Commit 5 adjudicates (promotion.commit5)',
                numerical_stability=body['disclosures']['numerical_stability'], claim=CLAIM)
    return body, eval_arrays, hand


def inference_spec(fits):
    """The locked issue-or-review procedure's size per partition (measured seconds are in the runtime record)."""
    out = {}
    for arm in ARMS:
        rows = []
        for part in fits['arms'][arm]['partitions']:
            if part['status'] != 'locked' or not part['estimates']['available']:
                rows.append(dict(partition=part['partition'], available=False))
                continue
            kappa = (part['estimates']['kappa'] or {}).get('selected')
            rows.append(dict(partition=part['partition'], cut=1, control=4,
                             offsets=0 if arm != 'glass' or kappa in (None, 'inf') else 6, thresholds=2))
        out[arm] = rows
    out['operations'] = ('per row: one comparison for the call, one affine log-odds (plus an offset lookup), one '
                         'logistic, one comparison for the action; measured seconds: step4b_runtime.inference')
    return out


def handoff_arm(arm, p, ev, fits_arm):
    """Per arm: the promotion decision or the full-coverage fallback. A failed scientific verification blocks the
    handoff whatever the promotion evidence: no candidate, the evidence recorded but not actionable, and the accepted
    full-coverage calls stand (promotion.otherwise; failures.no_rescue)."""
    keep = dict(glass='B at its matched cuts (full coverage)', blackbox='the Meta native calls (full coverage)')[arm]
    check = ev['integrity']
    blocked = check['status'] == 'failed'
    promoted = ev['promotion']['qualifies'] and not blocked
    decision = ('blocked: scientific verification failed (' + ', '.join(check['failures']) + ')' if blocked else
                'promoted to Commit 5 as the review candidate' if promoted else 'not promoted')
    return dict(promotion=dict(ev['promotion'], decision=decision, actionable=not blocked),
                scientific_verification=dict(status=check['status'], failures=check['failures']),
                candidate=dict(glass='B with its primary policy', blackbox='the Meta reference with its primary policy')
                [arm] if promoted else None,
                fallback=None if promoted else keep, labels=ev['labels'],
                locks=[None if part['status'] != 'locked' else part['policies'].get('primary', {}).get('lock')
                       for part in fits_arm['partitions']],
                status=fits_arm['status'], separation=p['promotion']['separation'],
                obligation='the failed verification is recorded; this arm\'s Step 4B evidence is not actionable for '
                           'Commit 5 until it is resolved (nothing is relaxed, re-searched or replaced here)'
                if blocked else None)


# --------------------------------------------------------------------------- records, run, verify
def fits_body(inp, reproduction_digest, arms, ledger, manifest, n_reproduction):
    events = ledger.events[n_reproduction:]
    return dict(binding=inp['binding'], reproduction=dict(record=RECORDS[1], content_sha256=reproduction_digest),
                gates={arm: arms[arm]['status'] for arm in ARMS}, arms=arms,
                ledger=dict(events=events, **counts(ledger.events, inp['p']['budget']['caps'],
                                                    inp['p']['budget']['tree'])),
                archive=dict(file=PREDICTIONS, arrays=manifest), complete=all(
                    arms[a]['status'] == 'complete' for a in ARMS), claim=CLAIM)


def reproduction_body(inp, plan_digest, reproduction, ledger, manifest):
    return dict(binding=inp['binding'], plan=plan_digest, arms=reproduction, journal=list(ledger.events),
                archive=dict(file=PREDICTIONS, arrays=manifest),
                rule=inp['p']['lineage']['subfits']['reproduction']['order'])


def _write(run, name, body, root):
    records.write_run_record(run, name, body)
    saved = records.read_run_record(run.run_id, name, root=root)
    require(saved['content_sha256'] == records.content_digest(body), name + ' write mismatch')
    return saved


def _timed(fn):
    t0 = perf_counter()
    fn()
    return perf_counter() - t0


def inference_cost(inp, fits, events, repeats=5):
    """Measured per-row time of each partition's locked primary issue-or-review computation (``trace``) on its outer
    rows: best of ``repeats``, one process, Stages 1-4 excluded."""
    models = {(e['arm'], e['partition'], e['key']): e['model'] for e in events if e.get('model') is not None}
    out = {}
    for arm in ARMS:
        A, rows = inp['arms'][arm], []
        for k, part in enumerate(fits['arms'][arm]['partitions']):
            pol = part.get('policies', {}).get('primary', {})
            if part['status'] != 'locked' or pol.get('status') not in ('review', 'fallback'):
                continue
            key = part['estimates']['models']['regions']
            control = rebuild('control', models[arm, k, 'control.outer'])
            lock = RR.Lock(stream=STREAM[arm], cut=part['cut'], control=control,
                           regions=rebuild('regions', models[arm, k, key]) if key else None,
                           tau=tuple(inf if t is None else float(t) for t in pol['tau']))
            at = A['fold'] == k
            route = A['route'][at] if arm == 'glass' else None
            seconds = min(_timed(lambda: RR.trace(lock, A['score'][at], route)) for _ in range(repeats))
            rows.append(dict(partition=k, microseconds_per_row=seconds / int(at.sum()) * 1e6))
        out[arm] = rows
    return out


def run(root=ROOT, logs=PR45, inp=None, clock=perf_counter):
    """Plan, reproduction and fits are sealed before any evaluation label is read; the archive follows the
    evaluation and is bound by digest in the records."""
    start = clock()
    inp = inp or authenticated(root, logs)
    seconds = inp['p']['budget']['seconds']
    auth_seconds = clock() - start
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        current = records.start_run(commit=4, seeds=dict(inner_folds=nested.INNER_SEED, half_folds=RR.HALF_SEED,
                                                         bootstrap=S.SEED),
                                    notebook=nested.NOTEBOOK, root=root, code_files=CODE)
        saved = {RECORDS[0]: _write(current, RECORDS[0], plan(inp), root)}
        ledger = Ledger(inp['p']['budget'], start, clock)
        t0 = clock()
        reproduction, repro_arrays = reproduction_phase(inp, ledger)
        n_reproduction = len(ledger.events)
        saved[RECORDS[1]] = _write(current, RECORDS[1], reproduction_body(
            inp, saved[RECORDS[0]]['content_sha256'], reproduction, ledger, land._manifest(repro_arrays)), root)
        t1 = clock()
        arms, fit_arrays = fit_phase(inp, ledger, gates(reproduction))
        arrays = {**repro_arrays, **fit_arrays}
        saved[RECORDS[2]] = _write(current, RECORDS[2], fits_body(
            inp, saved[RECORDS[1]]['content_sha256'], arms, ledger, land._manifest(fit_arrays), n_reproduction), root)
        t2 = clock()
        fits = dict(saved[RECORDS[2]], reproduction_journal=saved[RECORDS[1]]['journal'])
        deadline = S.Deadline(perf_counter(), max(0., min(seconds['evaluation'], seconds['total'] - (t2 - start))))
        body, eval_arrays, hand = evaluate_phase(inp, fits, arrays, deadline)
        e_manifest = land._manifest(eval_arrays)
        body['archive'] = dict(file=PREDICTIONS, reproduction=saved[RECORDS[1]]['archive']['arrays'],
                               fits=saved[RECORDS[2]]['archive']['arrays'], replicates=e_manifest)
        land._archive(current.folder, PREDICTIONS, {**arrays, **eval_arrays},
                      {**land._manifest(arrays), **e_manifest}, write=True)
        saved[RECORDS[3]] = _write(current, RECORDS[3], body, root)
        saved[RECORDS[4]] = _write(current, RECORDS[4], hand, root)
        t3 = clock()
    events = [*saved[RECORDS[1]]['journal'], *saved[RECORDS[2]]['ledger']['events']]
    records.write_run_record(current, RUNTIME, dict(
        seconds=dict(authentication=auth_seconds, reproduction=t1 - t0, fits=t2 - t1, evaluation=t3 - t2,
                     total=clock() - start, arms={a: ledger.spent[a] for a in ARMS}),
        fit_seconds=[dict(arm=e['arm'], partition=e['partition'], key=e['key'], status=e['status'],
                          seconds=e.get('seconds')) for e in events if e['charged']],
        inference=inference_cost(inp, fits, events), stops=dict(evaluation=body['stops'],
                                                                fits={a: arms[a]['stop'] for a in ARMS}),
        warnings=_warnings(caught), content={n: s['content_sha256'] for n, s in saved.items()},
        complete=body['complete']))
    return current.run_id, {n: s['content_sha256'] for n, s in saved.items()}


def run_records(run_id, root=ROOT):
    recs = {n: records.read_run_record(run_id, n, root=root) for n in (*RECORDS, RUNTIME)}
    for n in RECORDS:
        require(recs[n]['binding'] == recs[RECORDS[0]]['binding'], 'Records of one run disagree on binding')
        require(recs[RUNTIME]['content'][n] == recs[n]['content_sha256'], 'Runtime digests ' + n)
    require(recs[RECORDS[1]]['plan'] == recs[RECORDS[0]]['content_sha256'] and
            recs[RECORDS[2]]['reproduction']['content_sha256'] == recs[RECORDS[1]]['content_sha256'] and
            recs[RECORDS[3]]['fits'] == recs[RECORDS[2]]['content_sha256'], 'Record chain')
    b = recs[RECORDS[0]]['binding']
    require(b['registration']['canonical_sha256'] == RG.REGISTRATION_SHA256 and b['step4a']['run'] == STEP4A['run'] and
            b['step4a']['records'] == {n: STEP4A[n] for n in RG.NAMES}, 'Run bound to other parents')
    return recs


def authenticate(run_id, root=ROOT):
    """Records, sidecars, binding, the record chain and the archive against the three manifests; no replay."""
    recs = run_records(run_id, root)
    ev = recs[RECORDS[3]]['archive']
    require(ev['reproduction'] == recs[RECORDS[1]]['archive']['arrays'] and
            ev['fits'] == recs[RECORDS[2]]['archive']['arrays'], 'Archive manifests disagree')
    land._archive(Path(root) / run_id, PREDICTIONS, None, {**ev['reproduction'], **ev['fits'], **ev['replicates']},
                  write=False)
    return dict(run=run_id, records={n: recs[n]['content_sha256'] for n in recs},
                archive=len(ev['reproduction']) + len(ev['fits']) + len(ev['replicates']),
                execution_complete=recs[RUNTIME]['complete'], authenticated=True, replayed=False,
                scientific_recorded=recs[RECORDS[3]]['scientific_verification']['status'])


def _carried(rebuilt, saved):
    """The rebuilt journal with the observed seconds and warnings of each matching saved entry."""
    require(len(rebuilt) == len(saved), 'Journal length differs')
    out = []
    for r, s in zip(rebuilt, saved):
        require({k: v for k, v in r.items() if k not in ('seconds', 'warnings')} ==
                {k: v for k, v in s.items() if k not in ('seconds', 'warnings')}, 'Journal entry differs: ' + s['key'])
        out.append(dict(r, **{k: s[k] for k in ('seconds', 'warnings') if k in s}))
    return out


def verify(run_id, root=ROOT, logs=PR45, inp=None):
    """Scientific replay without any fit; every content and array digest must be reproduced. A replay that reproduces
    every digest still reports the replayed scientific verification: a failure that replays exactly stays failed."""
    auth = authenticate(run_id, root)
    inp = inp or authenticated(root, logs)
    recs = run_records(run_id, root)
    require(recs[RECORDS[0]]['content_sha256'] == records.content_digest(plan(inp)), 'Plan differs from the inputs')
    with np.load(Path(root) / run_id / PREDICTIONS, allow_pickle=False) as z:
        archived = {key: z[key] for key in z.files}
    saved_events = [*recs[RECORDS[1]]['journal'], *recs[RECORDS[2]]['ledger']['events']]
    ledger = Replay(inp['p']['budget'], saved_events, archived)
    reproduction, repro_arrays = reproduction_phase(inp, ledger)
    n_reproduction = len(ledger.events)
    ledger.events = _carried(ledger.events, saved_events[:n_reproduction])
    body = reproduction_body(inp, recs[RECORDS[0]]['content_sha256'], reproduction, ledger,
                             land._manifest(repro_arrays))
    require(records.content_digest(body) == recs[RECORDS[1]]['content_sha256'], 'Reproduction replay mismatch')
    arms, fit_arrays = fit_phase(inp, ledger, gates(reproduction))
    ledger.finished()
    ledger.events = _carried(ledger.events, saved_events)
    body = fits_body(inp, recs[RECORDS[1]]['content_sha256'], arms, ledger, land._manifest(fit_arrays),
                     n_reproduction)
    require(records.content_digest(body) == recs[RECORDS[2]]['content_sha256'], 'Fits replay mismatch')
    fits = dict(recs[RECORDS[2]], reproduction_journal=recs[RECORDS[1]]['journal'])
    ev = recs[RECORDS[3]]
    body, eval_arrays, hand = evaluate_phase(inp, fits, {**repro_arrays, **fit_arrays},
                                             stopped=ev['stops'] if ev['stops'] else None)
    body['archive'] = dict(file=PREDICTIONS, reproduction=recs[RECORDS[1]]['archive']['arrays'],
                           fits=recs[RECORDS[2]]['archive']['arrays'], replicates=land._manifest(eval_arrays))
    require(records.content_digest(body) == ev['content_sha256'], 'Evaluation replay mismatch')
    require(records.content_digest(hand) == recs[RECORDS[4]]['content_sha256'], 'Handoff replay mismatch')
    sv = hand['scientific_verification']
    return dict(auth, replayed=True, scientific={k: sv[k] for k in ('status', 'arms', 'failures')})


def summary(run_id, root=ROOT):
    recs = run_records(run_id, root)
    fits, ev, hand = recs[RECORDS[2]], recs[RECORDS[3]], recs[RECORDS[4]]
    sv = ev['scientific_verification']
    out = dict(run=run_id, complete=recs[RUNTIME]['complete'], gates=fits['gates'],
               scientific_verification={k: sv[k] for k in ('status', 'arms', 'failures')},
               fits={a: {k: fits['ledger']['arms'][a][k] for k in ('charged', 'tree', 'cap', 'failed', 'cache_hits',
                                                                   'reused', 'skipped', 'stopped')} for a in ARMS},
               stops=dict(evaluation=ev['stops'], fits={a: fits['arms'][a]['stop'] for a in ARMS}), arms={})
    for arm, a in ev['arms'].items():
        out['arms'][arm] = dict(
            slots={k: c['family']['verdict'] for k, c in a['contrasts'].items()},
            benefits={k: c.get('benefit') for k, c in a['contrasts'].items()},
            chains={k: [(s['test'], 'pass' if s['passed'] else ('fail' if s['tested'] else 'not tested')) for s in v]
                    for k, v in a['chains'].items()},
            labels=a['labels'], promotion=a['promotion']['qualifies'],
            handoff=hand['arms'][arm]['promotion']['decision'],
            safeguards=None if a['safeguards'] is None else {k: v['passed'] if isinstance(v, dict) and 'passed' in v
                                                             else v for k, v in a['safeguards'].items()},
            kappa=[(p.get('estimates') or {}).get('kappa') and p['estimates']['kappa']['selected']
                   for p in fits['arms'][arm]['partitions']],
            policies=[{n: v.get('status') for n, v in (p.get('policies') or {}).items()}
                      for p in fits['arms'][arm]['partitions']],
            integrity={k: c['state'] for k, c in a['integrity']['checks'].items()},
            traces={k: v['counts'] for k, v in a['traces'].items()})
    return out


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', action='store_true', help='authenticate every input and print the plan')
    group.add_argument('--run', action='store_true', help='execute, evaluate and seal one c4_* run')
    group.add_argument('--verify', metavar='RUN_ID', help='replay without fitting and compare every digest')
    group.add_argument('--authenticate', metavar='RUN_ID', help='records, sidecars, binding and archive only')
    group.add_argument('--summary', metavar='RUN_ID', help='print the results of a run')
    args = cli.parse_args(argv)
    if args.check:
        body = plan(authenticated(ROOT, PR45))
        print(json.dumps(records._canonical(dict(binding=body['binding'], contract=body['contract'],
                                                 outer_cuts=body['outer_cuts'], half_folds=body['half_folds'],
                                                 tree={a: body['tree'][a]['total'] for a in ARMS}, caps=body['caps'],
                                                 seconds=body['seconds'], draws=body['draws'])), sort_keys=True))
    elif args.run:
        run_id, digests = run(ROOT, PR45)
        print(run_id, json.dumps(digests, sort_keys=True))
        result = summary(run_id, ROOT)
        print(json.dumps(records._canonical(result), sort_keys=True))
        return 0 if result['scientific_verification']['status'] == 'passed' else SCIENTIFIC_FAILURE
    elif args.verify:
        result = verify(args.verify, ROOT, PR45)
        print(json.dumps(result, sort_keys=True))
        return 0 if result['scientific']['status'] == 'passed' else SCIENTIFIC_FAILURE
    elif args.authenticate:
        print(json.dumps(authenticate(args.authenticate, ROOT), sort_keys=True))
    else:
        print(json.dumps(records._canonical(summary(args.summary, ROOT)), sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
