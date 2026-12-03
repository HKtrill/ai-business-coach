"""PR45 Commit 5 Step 5A: bounded Stage 4 refinement under the registered supplement.

``--register`` authenticates ``research_logs/pr45/stage4_supplement_v1.json`` and its parents in a separate,
fit-free run. ``--registration RUN_ID`` then fits only the registered Linear routing variants on fitting rows
(hard ridge cap), selects variants and locks every two-cut profile policy on fitting-local predictions, writes
those locks before any outer label is read, and scores them once on outer rows. ``--verify RUN_ID`` replays
the fits from their recorded coefficients, never optimizing, and must reproduce every record and archive.
"""
import argparse
import json
import warnings
from math import ceil, floor
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from feature_research import arbiter_landscape as land, arbiter_operating as op, linear_arbiter as linear
from feature_research import stage4_policy as policy
from stage1_calibration.evidence import stratified_row_weights

n, records, reg, predictive, require = op.n, op.records, op.reg, op.predictive, op.require
SUPPLEMENT = reg.ROOT / 'stage4_supplement_v1_1.json'
SUPPLEMENT_SHA256 = '5c3777876b9271316adb2db7283943d82ecd19a09b32c41180ee9d255856ba6e'
SUPERSEDED = reg.ROOT / 'stage4_supplement_v1.json'           # 1.0.0: provisional executions only, kept unchanged
SUPERSEDED_SHA256 = '2c29396cde955e0ab8a8205028567bed667d9785c1fdf4a7cc87fc7be895860f'
OPERATING, STEP4B = 'c4_20261202_111406', 'c4_20261202_130211'
REGISTRATION, LOCKS, NAME = 'supplement_registration', 'refinement_locks', 'refinement_evaluation'
CANDIDATES = dict(glass=('formula', 'normalized', 'linear', 'meta'), blackbox=('formula', 'linear', 'meta'))
INPUTS = ('stage1_proba', 'stage3_proba', 'route', 'router_score', 'router_base_rate')
SPECS = dict(L1=('uncertain',), L2u=('pass1', 'pass2'), L2s=('pass1', 'pass2'))
BOUNDS = dict(L1=[(None, None)], L2u=[(None, None)]*2, L2s=[(None, 0.), (0., None)])
SELECTABLE, PENALTY, CAP, SEED, REPLICATES = ('L1', 'L2s'), .01, 120, 4505, 12000
PROFILES = dict(recall_oriented=.02, balanced=.10, precision_oriented=.20)
BUDGETS, COSTS = (0., .02, .05), (.1, .25, .5)
L0 = 'l0.01_w0_s0_r0'
CODE = (*predictive.runner.CODE, 'feature_research/arbiter_operating.py', 'feature_research/arbiter_landscape.py',
        'feature_research/arbiter_refinement.py', 'feature_research/operating_figures.py',
        'research_logs/pr45/stage4_supplement_v1.json', 'research_logs/pr45/stage4_supplement_v1_1.json')
CONVENTIONS = dict(
    benefit='Reference minus candidate row loss at review cost 0.25: positive favors the candidate.',
    secondary='Candidate minus reference, 95% percentile intervals on the same stratified draws as the primary family.',
    partial_aurc='Implied-threshold distance; candidate minus reference point estimates with fold values, no interval.',
    compliance='fitting_local: each lock met its own target, pooled-inner budget and floors by construction. outer: '
               'each fold against its own partition target and per-class budget, and pooled against the '
               'positive-weighted target; compliant only if every fold and the pooled rows meet both.',
    equal_budgets='Equal prescribed budgets are not matched coverage; see coverage_gap and the matched-coverage rows.')
EXPLANATIONS = (
    'Winning-vote confidence is bounded by the recall-targeted voter cuts on the negative side, so issued classes '
    'are on different scales; pooled ranking can invert while within-class ranking stays informative.',
    'The formula follows the router vote in Pass 2, where most of its false positives arise.',
    'Whole-system loss prices a deferred positive at the review cost while effective recall counts it as missed, '
    'so loss-optimal deferral removes positive calls that the recall safeguards then reject.',
    'Against a full-coverage reference, the 0.02 comparative retention tolerance limits deferral to about 2% per '
    'class: an implicit review budget.',
    'Weak within-route discrimination in Pass 1 and router-deferred rows limits every Stage 4 policy; this is a '
    'descriptive limitation of the frozen upstream evidence, not an established theoretical ceiling.')


# --------------------------------------------------------------------------- registration
def canonical(path):
    return records.content_digest(dict(supplement=json.loads(path.read_text(encoding='utf-8'))))


def supplement():
    """Supplement 1.1.0, which amends 1.0.0 openly: the superseded file must still be present and unchanged."""
    value = json.loads(SUPPLEMENT.read_text(encoding='utf-8'))
    require(records.content_digest(dict(supplement=value)) == SUPPLEMENT_SHA256,
            'Changed Step 5A supplement: register a new version')
    require(value['parent_protocol']['canonical_sha256'] == reg.DIGEST, 'Supplement parent protocol')
    require(value['amendment']['supersedes']['canonical_sha256'] == SUPERSEDED_SHA256 == canonical(SUPERSEDED),
            'Superseded supplement 1.0.0 must stay unchanged')
    return value


def parents(value):
    """Authenticate every registered parent record by content digest."""
    for rel, digest in value['parents'].items():
        folder, run_id, name = rel.split('/')
        saved = records.read_run_record(run_id, name, root=reg.ROOT.parent / folder)
        require(saved['content_sha256'] == digest, 'Changed supplement parent ' + rel)
    return dict(value['parents'])


def register():
    value = supplement()
    reg.protocol()
    body = dict(supplement=dict(path='research_logs/pr45/stage4_supplement_v1_1.json', id=value['id'],
                                version=value['version'], canonical_sha256=SUPPLEMENT_SHA256,
                                supersedes=value['amendment']['supersedes']),
                protocol=reg.DIGEST, parents=parents(value), provenance=value['provenance'],
                candidate_fits=0, outcomes='No new candidate, policy or outcome has been computed.')
    run = records.start_run(commit=5, seeds=dict(bootstrap=SEED), notebook=n.NOTEBOOK, root=reg.ROOT, code_files=CODE)
    records.write_run_record(run, REGISTRATION, body)
    print(run.run_id, records.read_run_record(run.run_id, REGISTRATION, root=reg.ROOT)['content_sha256'])
    return run.run_id


def registration(run_id):
    saved = records.read_run_record(run_id, REGISTRATION, root=reg.ROOT)
    value = supplement()
    require(saved['run']['commit'] == 5 and saved['supplement']['canonical_sha256'] == SUPPLEMENT_SHA256 and
            saved['protocol'] == reg.DIGEST and saved['parents'] == parents(value) and saved['candidate_fits'] == 0,
            'Supplement registration')
    return saved


# --------------------------------------------------------------------------- inputs and fits
def inputs(arm):
    """Upstream evidence for every row and the outer fold, without labels, checked against the sealed digests."""
    seal = records.read_run_record(op.RUN, predictive.runner.NAME, root=reg.ROOT)
    require(seal['content_sha256'] == op.SEAL, 'Sealed predictive parent')
    manifest, alias = seal['predictions'], seal['aliases']
    with np.load(reg.ROOT / op.RUN / manifest['file'], allow_pickle=False) as z:
        def read(key):
            location = alias.get(key, key)
            value = z[location]
            require(n._array_digest(value) == manifest['arrays'][location]['sha256'], 'Sealed input ' + key)
            return value
        frame = pd.DataFrame({c: read(f'{arm}.{c}') for c in INPUTS}, index=read('row_id'))
        frame['outer_fold'] = read('outer_fold')
    return frame


class CapReached(RuntimeError):
    """The registered aggregate ridge cap forbids launching another fit."""


def indicator_ridge(x, y, bounds, penalty=PENALTY):
    """The global linear_arbiter.ridge objective with routing-indicator columns appended to the evidence."""
    def objective(beta):
        z = beta[0] + x @ beta[1:]
        residual = (expit(z) - y) / len(y)
        loss = np.mean(np.logaddexp(0., z) - y*z) + penalty/2 * np.sum(beta[1:]**2)
        return loss, np.r_[residual.sum(), x.T @ residual + penalty*beta[1:]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method='L-BFGS-B',
                          bounds=[(None, None), *bounds], options=dict(maxiter=500, gtol=1e-6, ftol=1e-12))
    if not result.success or not np.isfinite(result.x).all():
        raise linear.FitFailure(f'Indicator optimization failed: {result.message}')
    return result.x, int(result.nit), sorted({f'{w.category.__name__}: {w.message}' for w in caught})


class Ridge:
    """Hard aggregate cap on launched fits. Replay returns the recorded coefficients and never optimizes."""

    def __init__(self, replay=None):
        self.replay, self.receipts, self.launched = replay, {}, 0

    def __call__(self, tag, x, y, bounds, reuse=None):
        require(tag not in self.receipts, 'Repeated fit ' + tag)
        if reuse:
            self.receipts[tag] = dict(reused=reuse, beta=self.receipts[reuse]['beta'])
        elif self.replay is not None:
            if tag not in self.replay:
                raise CapReached(tag)
            self.receipts[tag] = self.replay[tag]
            self.launched += 'failure' in self.receipts[tag] or 'beta' in self.receipts[tag]
        elif self.launched >= CAP:
            raise CapReached(tag)
        else:
            self.launched += 1
            start = perf_counter()
            try:
                beta, nit, caught = indicator_ridge(x, y, bounds)
            except linear.FitFailure as exc:
                self.receipts[tag] = dict(failure=str(exc), seconds=perf_counter() - start)
                raise
            self.receipts[tag] = dict(beta=beta.tolist(), iterations=nit, warnings=caught, rows=len(y),
                                      positives=int(y.sum()), seconds=perf_counter() - start)
        if 'failure' in self.receipts[tag]:
            raise linear.FitFailure(self.receipts[tag]['failure'])
        return np.asarray(self.receipts[tag]['beta'])

    def accounting(self):
        kinds = lambda test: sum(map(test, self.receipts.values()))
        return dict(cap=CAP, launched=self.launched, completed=kinds(lambda r: 'iterations' in r),
                    failed=kinds(lambda r: 'failure' in r), reused=kinds(lambda r: 'reused' in r),
                    seconds=sum(r.get('seconds', 0.) for r in self.receipts.values()),
                    warnings=kinds(lambda r: bool(r.get('warnings'))))


def design(x, state, spec):
    return np.column_stack([x, *(state == linear.STATES.index(s) for s in SPECS[spec])]).astype(float)


def variants(train, target, ids, fits, ridge, tag):
    """L1, L2u and L2s on the sealed L0 evidence thresholds: inner OOF and outer scores, coefficients."""
    out = {}
    for spec in SPECS:
        inner, outer, coefficients, complete = np.empty(len(train)), None, {}, True
        for key, fit, test in [(str(j), train[ids != j], train[ids == j]) for j in range(3)] + [('outer', train, target)]:
            thresholds = fits[f"('{key}', 0.01, False, False)"]['thresholds']
            x, state = linear.evidence(fit, thresholds)
            unrestricted = ridge.receipts.get(f'{tag}.L2u.{key}', {})
            reuse = f'{tag}.L2u.{key}' if (spec == 'L2s' and 'beta' in unrestricted and
                                           unrestricted['beta'][4] <= 0 <= unrestricted['beta'][5]) else None
            try:
                beta = ridge(f'{tag}.{spec}.{key}', design(x, state, spec), fit.y.to_numpy(),
                             [(0., None)]*3 + BOUNDS[spec], reuse)
            except (linear.FitFailure, CapReached):
                complete = False
                continue
            require(np.isfinite(beta).all() and min(beta[1:4]) >= 0, 'Invalid voter slopes ' + tag)
            coefficients[key] = beta.tolist()
            xt, st = linear.evidence(test, thresholds)
            p = expit(beta[0] + design(xt, st, spec) @ beta[1:])
            if key == 'outer':
                outer = p
            else:
                inner[ids == int(key)] = p
        out[spec] = dict(inner=inner if complete else None, outer=outer if complete else None,
                         coefficients=coefficients, complete=complete)
    return out


# --------------------------------------------------------------------------- fitting-local locks
def reconstruct(rebuilt, sealed, cut):
    """Sealed L0 scores rebuilt from their recorded coefficients: equal within platform rounding (1e-12) and
    with identical decisions at the sealed cut. The sealed values themselves are used everywhere downstream."""
    gap = float(np.max(np.abs(rebuilt - sealed)))
    require(gap <= 1e-12 and np.array_equal(rebuilt >= cut, sealed >= cut), 'Sealed L0 reconstruction')
    return gap


def locked_actions(score, lock):
    """A locked two-cut policy's retention, with class decisions at its implied threshold (also used to rank the
    partial AURC curve). Those decisions must equal the locked two-cut decisions on every retained row."""
    d, keep = land.apply_policy(score, lock)
    if lock['class_threshold'] is None:
        return d, keep, None
    decided, distance = land.joint(score, lock['class_threshold'], 'distance')
    require(np.array_equal(decided[keep], d[keep]), 'Locked two-cut decisions')
    return decided, keep, distance


def profile_lock(y, parts, engine, score, need, budget):
    """Least-loss two-cut policy meeting the recall target, the per-class review budget and the floors."""
    pick = land.choose(engine, engine.floors(relative=(1 - budget, 1 - budget)), [need, 0, 0, 0])
    if pick is None:
        return None
    pol = engine.policy(*pick)
    pol['class_threshold'] = land.implied_threshold(score, pol)
    d, keep, _ = locked_actions(score, pol)
    require(engine.counts(*pick).tolist() == [int(np.count_nonzero(keep & (d == a) & (y == b)))
                                              for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))], 'Two-cut translation')
    row = land.summarize(y, d, keep)
    return dict(pol, inner={m: row[m] for m in ('coverage', 'loss', 'effective_recall', 'precision', 'accuracy')},
                deferred=dict(positive=int(np.count_nonzero(~keep & (y == 1))),
                              negative=int(np.count_nonzero(~keep & (y == 0)))),
                inner_folds_supported=[op.floors(land.summarize(y[m], d[m], keep[m])) for m in parts[1:]])


def calibration(y, p, stage1, parts):
    rows = [dict(brier=float(brier_score_loss(y[m], p[m])), stage1_brier=float(brier_score_loss(y[m], stage1[m])),
                 ece=float(n.calculate_ece(y[m], p[m]))) for m in parts]
    return dict(groups=rows, passed=all(r['ece'] <= .05 and r['brier'] <= r['stage1_brier'] + .005 for r in rows))


def auc(target, score):
    return float(roc_auc_score(target, score)) if 0 < np.sum(target) < len(target) else None


def mechanisms(y, route, frames, p0, configurations):
    """Fit-free observations on one partition's fitting-local inner predictions."""
    out = {}
    for name in ('formula', 'normalized'):
        if name in frames:
            d, c = np.asarray(frames[name]['decision']), np.asarray(frames[name]['confidence'], float)
            ok = d == y
            out[name] = dict(correctness_auroc=auc(ok, c), pass2_issued_positive=float(d[route == 'pass2'].mean()),
                             false_positive_share={r: float(np.sum((d > y) & (route == r)) / max(np.sum(d > y), 1))
                                                   for r in linear.STATES},
                             **{f'issued_{label}': dict(rows=int(np.sum(d == v)), correct=float(ok[d == v].mean()),
                                                         mean_confidence=float(c[d == v].mean()),
                                                         correctness_auroc=auc(ok[d == v], c[d == v]))
                                for v, label in ((1, 'positive'), (0, 'negative'))})
    out['formula_voter_cuts'] = [dict(lr=c['lr'], ebm=c['ebm']) for c in configurations[:3]]
    d = (p0 >= 1/3).astype(int)
    routes = {}
    for r in linear.STATES:
        m = route == r
        routes[r] = dict(rows=int(m.sum()), prevalence=float(y[m].mean()), mean_probability=float(p0[m].mean()),
                         observed_minus_expected=float(y[m].sum() - p0[m].sum()),
                         score_z=float((y[m].sum() - p0[m].sum()) / np.sqrt(np.sum(p0[m]*(1 - p0[m])))),
                         ece=float(n.calculate_ece(y[m], p0[m])), auroc=auc(y[m], p0[m]))
    chow = (p0 >= .75) | (p0 <= .125)
    out['linear_L0'] = dict(routes=routes, false_positive_share={
        r: float(np.sum((d > y) & (route == r)) / max(np.sum(d > y), 1)) for r in linear.STATES},
        positives_below_0_125=float(np.mean(p0[y == 1] < .125)), positives_at_least_0_75=float(np.mean(p0[y == 1] >= .75)),
        chow_rule=dict(coverage=float(chow.mean()), effective_recall=float(np.mean(p0[y == 1] >= .75))))
    return out


def lock_partition(arm, k, table, ridge, c4locks):
    """Fit, select and lock one outer training partition from fitting rows only."""
    specs, local = predictive.fitting_local(op.RUN, arm, k, include_policy_inputs=True)
    y, ids, rows = local[f'inner_label.{k}'], local[f'inner_fold.{k}'], local[f'inner_row.{k}']
    require(np.array_equal(rows, table.index[table.outer_fold != k]), 'Fitting rows')
    train = table.loc[rows, list(INPUTS)].assign(y=y)
    target = table[table.outer_fold == k][list(INPUTS)]
    parts = [np.ones(len(y), bool), *(ids == j for j in range(3))]
    route = train.route.to_numpy().astype(str)
    frames = {}
    for name, lock in specs.items():
        if name in CANDIDATES[arm] and 'inner_key' in lock:
            prefix = f"{arm}.{k}.{lock['inner_key']}."
            frames[name] = {key[len(prefix):]: v for key, v in local.items() if key.startswith(prefix)}
    lin = specs['linear']
    require(lin.get('selected') == L0 and lin['probability'] is True, 'Registered L0 specification')
    fits = lin['fits']
    p0 = np.asarray(frames['linear']['ranking'], float)
    parity = []
    for key, fit, test in [(str(j), train[ids != j], train[ids == j]) for j in range(3)] + [('outer', train, None)]:
        stored = fits[f"('{key}', 0.01, False, False)"]
        require(linear.cuts(fit) == stored['thresholds'], 'Sealed L0 evidence thresholds')
        if test is not None:
            z = linear.logits(np.asarray(stored['beta']), linear.evidence(test, stored['thresholds']))
            parity.append(reconstruct(expit(z), p0[ids == int(key)], lin['cut']))
    fitted = variants(train, target, ids, fits, ridge, f'{arm}.{k}')
    stage1 = local['stage1_proba']
    reference = REFERENCE_DECISION[arm](frames[land.REFERENCE[arm]], specs[land.REFERENCE[arm]])
    P = int(y.sum())
    r_ref = float(np.count_nonzero((reference == 1) & (y == 1)) / P)
    needs = {p: max(0, ceil((r_ref - offset)*P - 1e-9)) for p, offset in PROFILES.items()}
    scores = {name: land.decision_score(name, frames[name]) if name in land.FORMULAS
              else dict(s=np.asarray(frames[name]['ranking'], float), strict=False)
              for name in CANDIDATES[arm] if name in frames}
    stats = {}
    for spec, p in [('L0', p0)] + [(s, v['inner']) for s, v in fitted.items()]:
        if p is None:
            stats[spec] = dict(unavailable='Incomplete fits')
            continue
        engine = land.TwoCut(y, p, parts)
        lock = profile_lock(y, parts, engine, dict(s=p, strict=False), needs['balanced'], .02)
        stats[spec] = dict(ap=float(average_precision_score(y, p)), calibration=calibration(y, p, stage1, parts),
                           balanced_loss=None if lock is None else lock['inner']['loss'])
    base = stats['L0']
    advance = {}
    for spec in SELECTABLE:
        s = stats[spec]
        advance[spec] = bool('ap' in s and fitted[spec]['complete'] and s['calibration']['passed'] and
                             s['balanced_loss'] is not None and base['balanced_loss'] is not None and
                             s['ap'] - base['ap'] >= .005 - 1e-12 and
                             base['balanced_loss'] - s['balanced_loss'] >= .005 - 1e-12)
    chosen = [s for s in SELECTABLE if advance[s]]
    order = lambda s: (stats[s]['balanced_loss'], -stats[s]['ap'], SELECTABLE.index(s))
    selected = min(chosen, key=order) if chosen else 'L0'
    scores['linear'] = dict(s=p0 if selected == 'L0' else fitted[selected]['inner'], strict=False)
    policies = {}
    for name, score in scores.items():
        engine = land.TwoCut(y, score['s'], parts)
        policies[name] = {profile: {f'{b:g}': profile_lock(y, parts, engine, score, needs[profile], b) for b in BUDGETS}
                          for profile in PROFILES}
    configurations = specs['formula'].get('configurations', [])
    body = dict(reference=dict(candidate=land.REFERENCE[arm], effective_recall=r_ref, positives=P, rows=len(y)),
                targets={p: dict(effective_recall=r_ref - o, issued_true_positives=needs[p]) for p, o in PROFILES.items()},
                variants={s: dict(stats[s], complete=s == 'L0' or fitted[s]['complete'],
                                  ap_gain=None if s == 'L0' or 'ap' not in stats[s] else stats[s]['ap'] - base['ap'],
                                  balanced_loss_gain=None if s == 'L0' or stats[s].get('balanced_loss') is None
                                  or base['balanced_loss'] is None else base['balanced_loss'] - stats[s]['balanced_loss'],
                                  coefficients=fitted[s]['coefficients'] if s != 'L0' else {
                                    key: fits[f"('{key}', 0.01, False, False)"]['beta'] for key in ('0', '1', '2', 'outer')},
                                  advances=advance.get(s, False) if s in SELECTABLE else None) for s in stats},
                selected=selected, policies=policies, l0_reconstruction_max_abs=max(parity),
                mechanisms=mechanisms(y, route, frames, p0, configurations))
    arrays = {f'{arm}.{k}.{s}.{scope}': v[scope] for s, v in fitted.items() if v['complete']
              for scope in ('inner', 'outer')}
    return body, arrays, dict(fitted=fitted, selected=selected, policies=policies, l0_fits=fits, target=target,
                              targets=body['targets'])


REFERENCE_DECISION = dict(glass=lambda frame, lock: np.asarray(frame['decision']).astype(int),
                          blackbox=lambda frame, lock: (np.asarray(frame['ranking']) >= lock['cut']).astype(int))


# --------------------------------------------------------------------------- outer evaluation
def outer_score(a, arm, name, k, memo):
    frame = {c: a[f'{arm}.{k}.{name}.outer.{c}'] for c in ('decision', 'ranking', 'confidence', 'terms')
             if f'{arm}.{k}.{name}.outer.{c}' in a}
    if name in land.FORMULAS:
        return land.decision_score(name, frame), frame
    s = frame['ranking'] if name != 'linear' or memo['selected'] == 'L0' else memo['fitted'][memo['selected']]['outer']
    return dict(s=np.asarray(s, float), strict=False), frame


def outer_compliance(y, fold, d, keep, requested, budget):
    """Each outer fold against its own partition's fitting-local target and per-class review budget; pooled
    against the positive-weighted target and the pooled per-class budget."""
    masks = [fold == k for k in range(5)]
    pos = np.array([int(y[m].sum()) for m in masks])
    rows = {'positive': pos, 'negative': np.array([int(m.sum()) for m in masks]) - pos}
    tp = np.array([int(np.sum(keep[m] & (d[m] == 1) & (y[m] == 1))) for m in masks])
    weighted = float(np.dot(requested, pos) / pos.sum())
    target = dict(requested=list(requested), achieved=(tp / pos).tolist(),
                  met=[bool(t >= r*p - 1e-9) for t, r, p in zip(tp, requested, pos)],
                  pooled_requested=weighted, pooled_achieved=float(tp.sum() / pos.sum()),
                  pooled_met=bool(tp.sum() >= weighted*pos.sum() - 1e-9))
    review = {}
    for c, size in rows.items():
        label = 1 if c == 'positive' else 0
        deferred = [int(np.sum(~keep[m] & (y[m] == label))) for m in masks]
        allowed = [floor(budget*s + 1e-9) for s in size]
        review[c] = dict(deferred=deferred, allowed=allowed, met=[a <= b for a, b in zip(deferred, allowed)],
                         pooled_deferred=sum(deferred), pooled_allowed=floor(budget*size.sum() + 1e-9))
        review[c]['pooled_met'] = review[c]['pooled_deferred'] <= review[c]['pooled_allowed']
    folds = all(target['met']) and all(all(r['met']) for r in review.values())
    pooled = target['pooled_met'] and all(r['pooled_met'] for r in review.values())
    return dict(target=target, review_budget=review, all_folds=folds, pooled=pooled, compliant=folds and pooled)


def policy_evidence(y, fold, a, arm, name, profile, budget, memos, reference, own):
    """One locked profile policy applied unchanged to every outer fold and pooled. Fitting-local feasibility
    (met by construction) is recorded apart from outer compliance with each partition's own obligations."""
    locks = [memos[k]['policies'][name][profile][f'{budget:g}'] for k in range(5)]
    if not all(locks):
        return dict(unavailable=f'Infeasible in partitions {[k for k, v in enumerate(locks) if not v]}'), None
    d, keep, conf = np.empty(len(y), 'i1'), np.empty(len(y), bool), np.empty(len(y))
    ranked = True
    for k, lock in enumerate(locks):
        at = fold == k
        score, _ = outer_score(a, arm, name, k, memos[k])
        d[at], keep[at], c = locked_actions(score, lock)
        if c is None:
            ranked = False
        else:
            conf[at] = c
    conf = conf if ranked else None
    out = land.point_evidence(y, fold, d, keep, conf, reference, own)
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    deferred = dict(positive=int(np.sum(~keep & (y == 1))), negative=int(np.sum(~keep & (y == 0))))
    requested = [memos[k]['targets'][profile]['effective_recall'] for k in range(5)]
    out.update(review_inclusive_recall=(out['pooled']['tp'] + deferred['positive']) / pos, deferred=deferred,
               review_volume=dict(positive=deferred['positive']/pos, negative=deferred['negative']/neg),
               fitting_local=dict(feasible=True, requested_effective_recall=requested,
                                  achieved_effective_recall=[lock['inner']['effective_recall'] for lock in locks],
                                  deferred=[lock['deferred'] for lock in locks]),
               outer=outer_compliance(y, fold, d, keep, requested, budget),
               cuts=[{f: lock[f] for f in ('upper', 'lower', 'full', 'class_threshold')} for lock in locks])
    if conf is not None:
        out['fold_partial_aurc'] = [policy.partial_aurc(policy.risk_curve(y[fold == k], d[fold == k], conf[fold == k],
                                                                          op.COST), .5) for k in range(5)]
    return out, (d, keep, conf)


def matched_coverage(fold, conf, reference_keep):
    """Label-free: in each outer fold, retain the candidate's rows farthest from its implied class threshold,
    stopping at the distance tie-group boundary nearest to the number of rows the reference retained there
    (the larger on an exact tie), so ties are never split."""
    keep = np.zeros(len(fold), bool)
    for k in range(5):
        at = np.flatnonzero(fold == k)
        c = np.sort(conf[at])[::-1]
        bounds = np.r_[0, np.flatnonzero(c[1:] != c[:-1]) + 1, len(c)]
        chosen = bounds[np.lexsort((-bounds, np.abs(bounds - int(reference_keep[at].sum()))))[0]]
        keep[at] = conf[at] >= c[chosen - 1] if chosen else False
    return keep


def row_loss(y, d, keep):
    return np.where(keep, np.where(d > y, 1., np.where(d < y, 2., 0.)), .25)


def resample(y, fold, columns, batch=500):
    """Weighted column sums for every registered stratified replicate: identical draws for every quantity."""
    out, rows = [], []
    for w in stratified_row_weights(y, fold, REPLICATES, SEED):
        rows.append(w.copy())                       # the generator reuses its vector
        if len(rows) == batch:
            out.append(np.asarray(rows, float) @ columns)
            rows = []
    if rows:
        out.append(np.asarray(rows, float) @ columns)
    return np.vstack(out)


def verdict(lo, hi, benefit, sd, matched, gap):
    """Registered decision rule for one paired loss contrast."""
    if not matched:
        return 'descriptive'
    if abs(gap) > .01:
        return 'not recall-matched'
    if lo > .005 and benefit > sd:
        return 'improved'
    if lo >= -.005 and hi <= .005:
        return 'comparable'
    if hi < -.005:
        return 'worse'
    return 'noninferior' if lo >= -.005 else 'inconclusive'


SECONDARY = ('coverage', 'effective_recall', 'review_inclusive_recall', 'precision', 'accuracy', 'f1', 'f2',
             'positive_retention', 'negative_retention', 'loss_0.1', 'loss_0.5')


def contrasts(y, fold, pairs, probabilities=None):
    """Paired stratified bootstrap with identical draws for every contrast: reference-minus-candidate row loss at
    review cost 0.25 (the registered endpoint) and candidate-minus-reference secondary metrics; plus outer
    calibration of probability streams. Partial AURC is a point estimate with fold values."""
    labels, probabilities = list(pairs), probabilities or {}
    groups = [np.column_stack([keep & (d == a) & (y == b) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))])
              for label in labels for d, keep in (pairs[label]['reference'][:2], pairs[label]['candidate'][:2])]
    edges = np.linspace(0., 1., 11)
    bins = {label: np.clip(np.searchsorted(edges, p, side='left') - 1, 0, 9) for label, p in probabilities.items()}
    calibration_columns = [np.column_stack([np.where(bins[label] == b, p - y, 0.) for b in range(10)] + [(p - y)**2])
                           for label, p in probabilities.items()]
    samples = resample(y, fold, np.column_stack(groups + calibration_columns).astype(float))
    pos, neg, rows = int(y.sum()), int(len(y) - y.sum()), len(y)

    def metrics(counts):
        out = land.measures(counts, pos, neg)
        out['review_inclusive_recall'] = 1 - counts[..., 2]/pos
        return out
    out = {}
    for i, label in enumerate(labels):
        spec = pairs[label]
        (dr, kr, cr), (dc, kc, cc) = spec['reference'], spec['candidate']
        delta = row_loss(y, dr, kr) - row_loss(y, dc, kc)
        ref, cand = (metrics(samples[:, 4*j:4*j + 4]) for j in (2*i, 2*i + 1))
        lo, hi = np.quantile(ref['loss_0.25'] - cand['loss_0.25'], [spec['alpha']/2, 1 - spec['alpha']/2])
        folds = [float(delta[fold == k].mean()) for k in range(5)]
        benefit, sd = float(delta.mean()), float(np.std(folds, ddof=1))
        point = [land.summarize(y, dr, kr), land.summarize(y, dc, kc)]
        for row in point:
            row.update({'review_inclusive_recall': 1 - row['fn']/pos, 'loss_0.1': row['sensitivity']['0.1'],
                        'loss_0.5': row['sensitivity']['0.5']})
        secondary = {}
        for m in SECONDARY:
            draws = cand[m] - ref[m]
            defined = None not in (point[0][m], point[1][m]) and np.isfinite(draws).all()
            secondary[m] = dict(reference=point[0][m], candidate=point[1][m],
                                difference=point[1][m] - point[0][m] if defined else None,
                                interval=np.quantile(draws, [.025, .975]).tolist() if defined else None)
        area = None
        if cr is not None and cc is not None:
            fr, fc = ([policy.partial_aurc(policy.risk_curve(y[fold == k], d[fold == k], c[fold == k], op.COST), .5)
                       for k in range(5)] for d, c in ((dr, cr), (dc, cc)))
            weights = np.bincount(fold)
            diff = [b - a for a, b in zip(fr, fc)]
            area = dict(reference=float(np.average(fr, weights=weights)), candidate=float(np.average(fc, weights=weights)),
                        difference=float(np.average(diff, weights=weights)), folds=diff, sd=float(np.std(diff, ddof=1)))
        out[label] = dict(benefit=benefit, interval=[float(lo), float(hi)], level=1 - spec['alpha'], folds=folds, sd=sd,
                          effective_recall_gap=secondary['effective_recall']['difference'],
                          coverage_gap=secondary['coverage']['difference'], role=spec['role'],
                          verdict=verdict(lo, hi, benefit, sd, spec['matched'], secondary['effective_recall']['difference']),
                          secondary=secondary, partial_aurc=area, **{k: spec[k] for k in ('retained',) if k in spec})
    calibration, base = {}, len(groups)*4
    for j, (label, p) in enumerate(probabilities.items()):
        block = samples[:, base + 11*j: base + 11*j + 11]
        ece, brier = np.abs(block[:, :10]).sum(1)/rows, block[:, 10]/rows
        calibration[label] = dict(ece=float(n.calculate_ece(y, p)), brier=float(brier_score_loss(y, p)),
                                  ece_interval=np.quantile(ece, [.025, .975]).tolist(),
                                  brier_interval=np.quantile(brier, [.025, .975]).tolist())
    return out, calibration


def commit4_actions(a, arm, name, fold, c4locks):
    """A sealed candidate's Commit 4 selected outer actions and confidence."""
    d, keep, conf = np.empty(len(fold), 'i1'), np.empty(len(fold), bool), np.empty(len(fold))
    for k in range(5):
        at = fold == k
        frame = {c: a[f'{arm}.{k}.{name}.outer.{c}'] for c in ('decision', 'ranking', 'confidence', 'terms')
                 if f'{arm}.{k}.{name}.outer.{c}' in a}
        d[at], conf[at], keep[at] = op.actions(frame, c4locks['partitions'][f'{arm}.{k}'][name]['selected'])
    return d, keep, conf


def coefficient_summary(memos):
    """Direction, magnitude and stability of every variant coefficient over the 15 inner and 5 outer fits."""
    names = ['intercept', 'stage1', 'stage3', 'router']
    out = {}
    for spec, extra in SPECS.items():
        fits = [v for m in memos for v in m['fitted'][spec]['coefficients'].values()]
        if fits:
            beta = np.array(fits)
            out[spec] = {name: dict(mean=float(c.mean()), sd=float(c.std(ddof=1)), min=float(c.min()), max=float(c.max()),
                                    positive=int(np.sum(c > 0)), negative=int(np.sum(c < 0)), fits=len(c))
                         for name, c in zip(names + [f'indicator_{e}' for e in extra], beta.T)}
    return out


def evaluate(a, memos, c4locks):
    y, fold = a['y'], a['outer_fold']
    streams, pairs, arrays, actions, missing, probabilities = {}, {}, {}, {}, {}, {}
    for arm in n.UPSTREAMS:
        ref_ev = land.point_evidence(y, fold, *commit4_actions(a, arm, land.REFERENCE[arm], fold, c4locks))
        reference = dict(ref_ev['pooled'], partial_aurc=ref_ev['partial_aurc'])
        actions[(arm, 'commit4')] = commit4_actions(a, arm, 'formula', fold, c4locks)
        for k in range(5):
            stored = a[f'{arm}.{k}.linear.outer.ranking']
            fits = memos[(arm, k)]['l0_fits']
            target = memos[(arm, k)]['target']
            z = linear.logits(np.asarray(fits["('outer', 0.01, False, False)"]['beta']),
                              linear.evidence(target, fits["('outer', 0.01, False, False)"]['thresholds']))
            reconstruct(expit(z), stored, 1/3)
        variant_outer = {}
        for spec in ('L0', *SPECS):
            if spec != 'L0' and not all(memos[(arm, k)]['fitted'][spec]['complete'] for k in range(5)):
                continue
            p = np.empty(len(y))
            for k in range(5):
                p[fold == k] = (a[f'{arm}.{k}.linear.outer.ranking'] if spec == 'L0'
                                else memos[(arm, k)]['fitted'][spec]['outer'])
            variant_outer[spec] = dict(ap=float(average_precision_score(y, p)), brier=float(brier_score_loss(y, p)),
                                       ece=float(n.calculate_ece(y, p)))
            probabilities[f'{arm}.{spec}'] = p
        for name in CANDIDATES[arm]:
            key = f'{arm}.{name}'
            own_d = np.empty(len(y), 'i1')
            for k in range(5):
                score, frame = outer_score(a, arm, name, k, memos[(arm, k)])
                own_d[fold == k] = (np.asarray(frame['decision']) if name in land.FORMULAS
                                    else score['s'] >= (1/3 if name == 'linear' else .5))
            own = float(np.sum((own_d == 1) & (y == 1)) / y.sum())
            result = {}
            for profile in PROFILES:
                for b in BUDGETS:
                    ev, locked = policy_evidence(y, fold, a, arm, name, profile, b,
                                                 [memos[(arm, k)] for k in range(5)],
                                                 None if name == land.REFERENCE[arm] else reference, own)
                    result.setdefault(profile, {})[f'{b:g}'] = ev
                    if locked:
                        arrays[f'{key}.{profile}.{b:g}.decision'], arrays[f'{key}.{profile}.{b:g}.retain'] = locked[:2]
                        actions[(arm, name, profile, b)] = locked
            chosen = [memos[(arm, k)]['selected'] for k in range(5)] if name == 'linear' else None
            streams[key] = dict(policies=result, own_full_effective_recall=own, selected_linear=chosen)
        streams[f'{arm}.linear']['variants_outer'] = variant_outer
        streams[f'{arm}.linear']['coefficients'] = coefficient_summary([memos[(arm, k)] for k in range(5)])
        streams[f'{arm}.commit4_reference'] = dict(candidate=land.REFERENCE[arm], **reference)
    primary = [('glass', 'linear', 'formula'), ('glass', 'normalized', 'formula'), ('blackbox', 'linear', 'meta')]
    for arm, cand, ref in primary:
        for profile in ('recall_oriented', 'balanced'):
            for b, role, alpha in ((.02, 'primary', .05/6), (0., 'descriptive full coverage', .05),
                                   (.05, 'descriptive budget 0.05', .05)):
                left, right = actions.get((arm, ref, profile, b)), actions.get((arm, cand, profile, b))
                label = f'{arm}.{cand} / {arm}.{ref} | {profile} | budget {b:g}'
                if left is None or right is None:
                    missing[label] = dict(role=role, verdict='unavailable: infeasible policy')
                    continue
                pairs[label] = dict(reference=left, candidate=right, alpha=alpha, role=role, matched=role == 'primary')
                if b == 0:
                    continue
                label, role = label + ' | matched coverage', 'descriptive matched coverage'
                if right[2] is None:
                    missing[label] = dict(role=role, verdict='unavailable: no implied class threshold')
                    continue
                keep = matched_coverage(fold, right[2], left[1])
                retained = dict(reference=[int(left[1][fold == k].sum()) for k in range(5)],
                                candidate=[int(keep[fold == k].sum()) for k in range(5)])
                pairs[label] = dict(reference=left, candidate=(right[0], keep, right[2]), alpha=.05, role=role,
                                    matched=False, retained=retained)
    for arm in n.UPSTREAMS:
        mine = actions.get((arm, 'formula', 'recall_oriented', .02))
        if mine is not None:
            pairs[f'{arm}.formula recall_oriented budget 0.02 / Commit 4 selected'] = dict(
                reference=actions[(arm, 'commit4')], candidate=mine, alpha=.05, role='descriptive policy effect',
                matched=False)
    comparisons, calibration = contrasts(y, fold, pairs, probabilities)
    for label, value in calibration.items():
        arm, spec = label.split('.')
        streams[f'{arm}.linear']['variants_outer'][spec].update(ece_interval=value['ece_interval'],
                                                               brier_interval=value['brier_interval'])
    return streams, dict(comparisons, **missing), arrays


# --------------------------------------------------------------------------- run, record, replay
def run(registration_id, verify=None):
    value = supplement()
    registered = registration(registration_id)
    op.parents()
    c4locks, _, _ = land.commit4(OPERATING)
    start = perf_counter()
    if verify:
        run_id = verify
        replay = records.read_run_record(verify, LOCKS, root=reg.ROOT)['fits']['receipts']
    else:
        current = records.start_run(commit=5, seeds=dict(bootstrap=SEED), notebook=n.NOTEBOOK, root=reg.ROOT,
                                    code_files=CODE)
        require(current.started_utc >= registered['run']['finished_utc'], 'Evaluation must follow registration')
        run_id, replay = current.run_id, None
    folder = reg.ROOT / run_id

    def checkpoint(name, body):
        if not verify:
            records.write_run_record(current, name, body)
        saved = records.read_run_record(run_id, name, root=reg.ROOT)
        require(saved['content_sha256'] == records.content_digest(body), name + ' replay mismatch')
        return saved['content_sha256']

    ridge = Ridge(replay)
    partitions, lock_arrays, memos = {}, {}, {}
    for arm in n.UPSTREAMS:
        table = inputs(arm)
        for k in range(5):
            body, arrays, memo = lock_partition(arm, k, table, ridge, c4locks)
            partitions[f'{arm}.{k}'], memos[(arm, k)] = body, memo
            lock_arrays.update(arrays)
    if replay is not None:
        require(set(ridge.receipts) == set(replay), 'Replayed fit inventory')
    manifest = land._manifest(lock_arrays)
    locks_body = dict(registration=dict(run=registration_id, content_sha256=registered['content_sha256']),
                      supplement=SUPPLEMENT_SHA256, protocol=reg.DIGEST, parent=op.SEAL,
                      fits=dict(receipts=ridge.receipts, accounting=ridge.accounting()), partitions=partitions,
                      arrays=manifest, upstream_fits=0,
                      scope='Fitting-local only: written and authenticated before any outer label is read.')
    require(ridge.accounting()['launched'] <= CAP, 'Ridge cap')
    lock_digest = checkpoint(LOCKS, locks_body)
    land._archive(folder, LOCKS + '.npz', lock_arrays, manifest, not verify)
    # First outer join of this run follows the authenticated fitting-local locks.
    _, a = predictive.load(op.RUN)
    streams, comparisons, arrays = evaluate(a, memos, c4locks)
    manifest = land._manifest(arrays)
    land._archive(folder, NAME + '.npz', arrays, manifest, not verify)
    mechanisms = {f'{arm}.{k}': partitions[f'{arm}.{k}']['mechanisms'] for arm in n.UPSTREAMS for k in range(5)}
    implied = {f'{arm}': dict(reference=streams[f'{arm}.commit4_reference']['candidate'], deferral_cap_per_class={
        c: max(0., 1 - (streams[f'{arm}.commit4_reference'][f'{c}_retention'] - .02)) for c in ('positive', 'negative')})
        for arm in n.UPSTREAMS}
    body = dict(registration=locks_body['registration'], supplement=SUPPLEMENT_SHA256, protocol=reg.DIGEST,
                parent=op.SEAL, refinement_locks=lock_digest, streams=streams, comparisons=comparisons,
                mechanisms=dict(observed_fitting_local=mechanisms, implicit_review_budget=implied,
                                proposed_explanations=EXPLANATIONS, step4b=dict(run=STEP4B,
                                content_sha256=value['parents'][f'pr45/{STEP4B}/operating_landscape'])),
                arrays=manifest, fits=locks_body['fits']['accounting'], upstream_fits=0, conventions=CONVENTIONS,
                claim='Nested, post hoc refinement on previously examined training rows; conditional on the upstream '
                      'OOF producers. Protocol 1.0.1 outcomes unchanged.')
    digest = checkpoint(NAME, body)
    print(run_id, digest, f'{perf_counter() - start:.1f}s')
    return run_id


def read(run_id):
    """The authenticated Step 5A locks and evaluation records with their archives, checked array by array."""
    out = []
    for name in (LOCKS, NAME):
        record = records.read_run_record(run_id, name, root=reg.ROOT)
        with np.load(reg.ROOT / run_id / (name + '.npz'), allow_pickle=False) as z:
            arrays = {key: z[key] for key in z.files}
        require({k: n._array_digest(v) for k, v in arrays.items()} ==
                {k: v['sha256'] for k, v in record['arrays'].items()}, name + ' archive')
        out.append((record, arrays))
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--register', action='store_true')
    cli.add_argument('--registration', metavar='RUN_ID')
    cli.add_argument('--verify', metavar='RUN_ID')
    args = cli.parse_args()
    if args.register:
        register()
    else:
        require(args.registration, 'Supply --registration RUN_ID')
        run(args.registration, args.verify)
