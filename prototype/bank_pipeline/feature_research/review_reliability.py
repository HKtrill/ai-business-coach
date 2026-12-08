"""PR 46 Commit 4: decision-reliability estimators, classifier-call lineage and review-policy mathematics (Step 4A).

Registration: ``research_logs/pr46/reliability_policy_v1_1.json``. Step 4B executes it; nothing here reads a file,
an archive or a label other than the ``y`` and error targets passed in.

Target. For a fixed classifier call ``d`` the reliability target is ``e = 1[y != d]`` and its estimate is
``q = Pr(e = 1 | d, evidence)``. The call is a function of the classifier score, so conditioning on (d, score) is
conditioning on the score. The positive-class probability on the same information is ``p = q`` for ``d = 0`` and
``p = 1 - q`` for ``d = 1``; no separate probability estimator is needed. Proper scores of ``q`` for ``e`` equal those
of ``p`` for ``y`` row by row.

Estimators (``x = logit(clip(score, EPS, 1 - EPS))``):

- **control** (score-only, issued-class): ``logit q = alpha_d + beta_d * x``, fitted separately per issued class by
  unpenalized maximum likelihood (Newton). The registered slope sign makes ``q`` fall with distance from the cut on
  both sides: ``beta_1 < 0`` and ``beta_0 > 0``; a violation, non-convergence or a missing class is a ``FitFailure``.
  Within an issued class the control therefore orders rows exactly as the classifier score does.
- **regions** (GLASS rich): ``logit q = alpha_d + beta_d * x + delta_(d, route)``. The control is the fixed anchor.
  Each cell (issued class x router state) gets one log-odds offset, the maximizer of its log-likelihood minus
  ``kappa / 2 * delta^2`` (a Gaussian prior centred on the control). ``kappa = inf`` is the control itself. A cell
  that fails the Step 2B support rule (``stage_value.supported_cell``: 30 rows, 5 errors, 5 correct calls) keeps
  ``delta = 0``, as does a cell never seen in fitting; both are flagged. Offsets add on the log-odds scale only.

Lineage (registration 1.1.0). GLASS's carried classifier calls ``score >= cut(S)`` with ``cut(S)`` from
``stage_value_inputs.matched_cut`` on rows ``S``. The accepted outer cut keeps the sealed PR 45 target (``matched_on``).
Training-side cuts use targets ``T*(S)`` cross-fitted inside ``S`` by the registered formula subfits
(``formula_subfit``): ``glass_calls`` builds every level so that no label of a call's own inner fold or of the inner
validation fold reaches the call, its cut, its target or the subfits behind them. OPAQUE's outer-training and
inner-validation calls and scores are the sealed Meta inner decisions and rankings, paired (``paired_scores``); its
inner-training calls and scores come from one cached output of fixed-configuration single-fold subfits
(``meta_subfit``, ``blackbox_calls``). GLASS's score is ``stage3_raw`` at every level. ``reproduce`` is the gate that
refits every sealed inner subfit and requires its sealed predictions before any of this runs; ``subfit_identity`` and
``subfit_plan`` give the fit ledger. Configuration selection and F39 are inherited and disclosed, not removed.

Review policy. A policy reviews issued class ``c`` where ``q >= tau_c``. ``thresholds`` turns registered review
fractions into tie-preserving fitting-local thresholds; ``select`` evaluates the registered grid on pooled inner OOF
rows under the per-true-class capacity and the recall floor (pooled and in every inner fold), with the registered
objective, tie order and full-coverage fallback. ``row_loss``, ``expected``, the recall functions and
``auto_reject`` are the registered loss, reviewer-scenario and counterfactual definitions.

``trace`` records every step of a row's issue-or-review action; ``reconstruct`` replays it from the lock with exact
numerical equality.
"""
import hashlib
import json
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from math import inf, isfinite

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from feature_research import arbiter_operating as op
from feature_research import arbiter_predictors as pred
from feature_research import stage_value as S
from feature_research import stage_value_inputs as V
from feature_research.linear_arbiter import FitFailure
from shared.stage3.data import FoldPlan

EPS = 1e-6
ISSUED = (1, 0)
STATES = S.STATES                                   # ('pass1', 'pass2', 'uncertain')
COST = dict(fp=1., fn=2.)
REVIEW_COSTS = (.10, .25, .50)
PRIMARY_COST = .25
REVIEWERS = dict(perfect=(1., 1.), equal_90=(.90, .90), specific_95=(.80, .95))   # (sensitivity, specificity)
PRIMARY_REVIEWER = 'perfect'
CAPS = dict(primary=Fraction(2, 100), sensitivity=Fraction(5, 100))
RECALL_TOLERANCE = .01
FALLBACK_GAIN = .005
GRID = dict(positive=tuple(Fraction(k, 200) for k in range(17)),        # 0 to 8% of issued positives, 0.5% steps
            negative=tuple(Fraction(k, 400) for k in range(13)))        # 0 to 3% of issued negatives, 0.25% steps
FINE_GRID = tuple(Fraction(k, 1000) for k in range(970, 1001))      # supplementary coverage grid (descriptive)
KAPPAS = (inf, 100., 10.)                           # simplest first, the tie order: inf is the control
SIGNS = {1: -1., 0: 1.}                             # registered sign of beta_d
SOLVER = dict(max_iter=100, step_tol=1e-10, max_halvings=40)
TIE = 1e-12
TRACE = ('score', 'cut', 'decision', 'x', 'alpha', 'beta', 'c_control', 'delta', 'eta', 'q', 'p', 'auto_cost',
         'review_cost', 'benefit', 'threshold', 'review')
TEXT = ('route', 'region')
FLAGS = ('clipped', 'region_fallback')
KINDS = ('control', 'regions')

__all__ = ['EPS', 'ISSUED', 'STATES', 'COST', 'REVIEW_COSTS', 'PRIMARY_COST', 'REVIEWERS', 'PRIMARY_REVIEWER', 'CAPS',
           'RECALL_TOLERANCE', 'FALLBACK_GAIN', 'GRID', 'FINE_GRID', 'KAPPAS', 'SIGNS', 'SOLVER', 'TRACE', 'TEXT',
           'FLAGS', 'KINDS', 'FitFailure', 'InvalidInput', 'raw_scores', 'score_logit', 'error_probability',
           'positive_probability', 'Control', 'Regions', 'fit_control', 'fit_regions', 'predict', 'log_loss',
           'fit_identity', 'select_kappa', 'recall_target', 'matched_on', 'glass_calls', 'meta_calls', 'caps',
           'thresholds', 'review_mask', 'evaluate', 'select', 'row_loss', 'expected', 'effective_recall',
           'review_inclusive_recall', 'auto_reject', 'Lock', 'trace', 'reconstruct']


class InvalidInput(ValueError):
    """Refused input: misaligned, non-finite, outside [0, 1], a non-binary call or label, or an unknown route."""


# --------------------------------------------------------------------------- inputs and semantics
def _vector(values, name, n=None):
    v = np.asarray(values, float)
    if v.ndim != 1 or (n is not None and len(v) != n) or not np.all(np.isfinite(v)):
        raise InvalidInput(f'{name}: a finite vector aligned with the rows is required')
    return v


def _binary(values, name, n=None):
    v = np.asarray(values)
    if v.ndim != 1 or (n is not None and len(v) != n) or not np.isin(v, (0, 1)).all():
        raise InvalidInput(f'{name}: 0/1 values aligned with the rows are required')
    return v.astype(np.int8)


def _routes(values, n):
    r = np.asarray(values, dtype=object)
    if r.ndim != 1 or len(r) != n or not np.isin(r, STATES).all():
        raise InvalidInput(f'route: one of {STATES} per row is required')
    return r.astype(str)


def raw_scores(serving, rows, columns):
    """The registered Stage 4 extension for GLASS new rows: stage3_raw through the pinned serving model's raw path.

    Refuses a non-DataFrame, an empty frame, a duplicated index, a missing registered raw column and any output that
    is misaligned, non-finite or outside [0, 1]. The production pipeline's own treatment of a missing feature value
    is left unchanged. Returns the scores indexed like the rows."""
    if not isinstance(rows, pd.DataFrame):
        raise InvalidInput('rows: a DataFrame of raw rows is required')
    if rows.empty:
        raise InvalidInput('rows: no rows to score')
    if rows.index.has_duplicates:
        raise InvalidInput('rows: duplicated row index')
    missing = [c for c in columns if c not in rows.columns]
    if missing:
        raise InvalidInput(f'rows: missing raw columns {missing}')
    s = np.asarray(serving.predict_proba_raw(rows[list(columns)]), dtype=float)
    if s.shape != (len(rows),) or not np.all(np.isfinite(s)) or np.any((s < 0) | (s > 1)):
        raise InvalidInput('stage3_raw: the serving path returned misaligned, non-finite or out-of-range scores')
    return pd.Series(s, index=rows.index, name='stage3_raw')


def score_logit(score):
    """``x = logit(clip(score, EPS, 1 - EPS))`` and the clip flags. Scores must be finite and in [0, 1]."""
    s = _vector(score, 'score')
    if np.any((s < 0) | (s > 1)):
        raise InvalidInput('score: every value must be in [0, 1]')
    clipped = (s < EPS) | (s > 1 - EPS)
    return logit(np.clip(s, EPS, 1 - EPS)), clipped


def error_probability(p, d):
    """``q`` from a positive-class probability: ``1 - p`` for an issued positive, ``p`` for an issued negative."""
    p, d = _vector(p, 'p'), _binary(d, 'decision', len(p))
    return np.where(d == 1, 1. - p, p)


def positive_probability(q, d):
    """``p`` from the error probability of the same call: ``q`` for ``d = 0`` and ``1 - q`` for ``d = 1``."""
    q, d = _vector(q, 'q'), _binary(d, 'decision', len(q))
    return np.where(d == 1, 1. - q, q)


# --------------------------------------------------------------------------- estimators
def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def fit_identity(kind, row_ids, e, x, d, route=None, kappa=None, anchor=None):
    """Everything a fit consumes: equal identities are the same fit (the Step 4B ledger charges it once)."""
    if kind not in KINDS:
        raise ValueError(f'Unknown estimator kind {kind!r}')
    arrays = dict(rows=np.asarray(row_ids), e=_binary(e, 'e'), x=np.asarray(x, float), d=_binary(d, 'decision'))
    if route is not None:
        arrays['route'] = np.asarray(route, dtype='U9')
    body = {k: V.n._array_digest(np.ascontiguousarray(v)) for k, v in arrays.items()}
    body.update(kind=kind, kappa=None if kappa is None else str(kappa), anchor=anchor, EPS=EPS, solver=SOLVER,
                signs={str(k): v for k, v in SIGNS.items()})
    return _digest(body)


@dataclass(frozen=True)
class Control:
    """Issued-class logistic calibration of the error event on the score logit."""
    coef: dict                       # {'1': [alpha, beta], '0': [alpha, beta]}
    rows: dict
    errors: dict
    iterations: dict
    identity: str = ''

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class Regions:
    """Router-state offsets on a fixed control anchor; ``kappa = inf`` has no offsets (it is the control)."""
    kappa: float
    anchor: str                      # the control's identity
    cells: dict = field(default_factory=dict)    # 'd|route' -> rows, errors, expected, information, delta, supported
    identity: str = ''

    def to_dict(self):
        out = asdict(self)
        out['kappa'] = 'inf' if self.kappa == inf else self.kappa
        return out


def _newton_logistic(x, t, sign):
    """Unpenalized two-parameter logistic MLE by Newton with step halving. Deterministic; no random state."""
    n = len(t)
    if n == 0 or t.min() == t.max():
        raise FitFailure('an issued class has no rows, or only errors or only correct calls')
    mean = t.mean()
    theta = np.array([np.log(mean / (1 - mean)), 0.])
    X = np.column_stack([np.ones(n), x])

    def objective(th):
        z = X @ th
        return float(np.sum(t * z - np.logaddexp(0., z)))
    value = objective(theta)
    for it in range(1, SOLVER['max_iter'] + 1):
        z = X @ theta
        m = expit(z)
        grad = X.T @ (t - m)
        hess = (X * (m * (1 - m))[:, None]).T @ X
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError as exc:
            raise FitFailure(f'singular information matrix: {exc}') from exc
        for _ in range(SOLVER['max_halvings']):
            trial = theta + step
            new = objective(trial)
            if new >= value - 1e-12 * max(1., abs(value)):
                break
            step = step / 2
        else:
            raise FitFailure('no ascent step')
        theta, value = trial, new
        if np.max(np.abs(step)) <= SOLVER['step_tol'] * (1 + np.max(np.abs(theta))):
            if not np.all(np.isfinite(theta)):
                raise FitFailure('non-finite coefficients')
            if sign * theta[1] <= 0:
                raise FitFailure(f'slope {theta[1]:.6g} has the wrong sign (registered {sign:+.0f})')
            return [float(theta[0]), float(theta[1])], it
    raise FitFailure(f'no convergence in {SOLVER["max_iter"]} iterations')


def fit_control(score, d, e, row_ids=None):
    """The score-only issued-class control on one fitting population (training-side calls ``d``, their errors ``e``)."""
    x, _ = score_logit(score)
    d, e = _binary(d, 'decision', len(x)), _binary(e, 'e', len(x))
    coef, rows, errors, iterations = {}, {}, {}, {}
    for c in ISSUED:
        at = d == c
        coef[str(c)], iterations[str(c)] = _newton_logistic(x[at], e[at].astype(float), SIGNS[c])
        rows[str(c)], errors[str(c)] = int(at.sum()), int(e[at].sum())
    ids = np.arange(len(x)) if row_ids is None else row_ids
    return Control(coef=coef, rows=rows, errors=errors, iterations=iterations,
                   identity=fit_identity('control', ids, e, x, d))


def _control_logit(control, x, d):
    a = np.where(d == 1, control.coef['1'][0], control.coef['0'][0])
    b = np.where(d == 1, control.coef['1'][1], control.coef['0'][1])
    return a, b, a + b * x


def _cell(d, route):
    return np.char.add(np.char.add(np.asarray(d).astype(str), '|'), np.asarray(route).astype(str))


def _offset(eta0, t, kappa):
    """argmax sum[t (eta0 + delta) - log(1 + exp(eta0 + delta))] - kappa / 2 delta^2 (strictly concave)."""
    delta = 0.
    for it in range(1, SOLVER['max_iter'] + 1):
        m = expit(eta0 + delta)
        grad = float(np.sum(t - m) - kappa * delta)
        curv = float(np.sum(m * (1 - m)) + kappa)
        step = grad / curv
        delta += step
        if abs(step) <= SOLVER['step_tol'] * (1 + abs(delta)):
            if not isfinite(delta):
                raise FitFailure('non-finite offset')
            return delta, it
    raise FitFailure(f'offset: no convergence in {SOLVER["max_iter"]} iterations')


def fit_regions(control, score, d, e, route, kappa, row_ids=None):
    """Router-state offsets on the fixed control anchor, fitted on the control's own fitting population."""
    x, _ = score_logit(score)
    d, e = _binary(d, 'decision', len(x)), _binary(e, 'e', len(x))
    route = _routes(route, len(x))
    if not (kappa == inf or (isinstance(kappa, float) and isfinite(kappa) and kappa > 0)):
        raise ValueError('kappa must be positive (inf: the control)')
    ids = np.arange(len(x)) if row_ids is None else row_ids
    identity = fit_identity('regions', ids, e, x, d, route, kappa, control.identity)
    if kappa == inf:
        return Regions(kappa=inf, anchor=control.identity, cells={}, identity=identity)
    _, _, eta0 = _control_logit(control, x, d)
    cells, label = {}, _cell(d, route)
    for c in ISSUED:
        for r in STATES:
            at = label == f'{c}|{r}'
            n, k = int(at.sum()), int(e[at].sum())
            m = expit(eta0[at])
            entry = dict(rows=n, errors=k, expected=float(m.sum()), information=float(np.sum(m * (1 - m))),
                         supported=bool(S.supported_cell(n, k)), delta=0., iterations=0)
            if entry['supported']:
                entry['delta'], entry['iterations'] = _offset(eta0[at], e[at].astype(float), kappa)
            cells[f'{c}|{r}'] = entry
    return Regions(kappa=kappa, anchor=control.identity, cells=cells, identity=identity)


def predict(control, score, d, route=None, regions=None):
    """Every quantity of the estimate for calls ``d``: x, clip flags, coefficients, offsets, eta, q and p."""
    x, clipped = score_logit(score)
    d = _binary(d, 'decision', len(x))
    a, b, c_control = _control_logit(control, x, d)
    delta, fallback = np.zeros(len(x)), np.zeros(len(x), bool)
    region = np.full(len(x), '', dtype=object)
    if regions is not None and regions.kappa != inf:
        if regions.anchor != control.identity:
            raise InvalidInput('Regions were fitted on another control')
        route = _routes(route, len(x))
        region = _cell(d, route).astype(object)
        for key, entry in regions.cells.items():
            delta[region == key] = entry['delta']
        unsupported = [k for k, v in regions.cells.items() if not v['supported']]
        fallback = np.isin(region, unsupported) | ~np.isin(region, list(regions.cells))
    eta = c_control + delta
    q = expit(eta)
    return dict(x=x, clipped=clipped, alpha=a, beta=b, c_control=c_control, delta=delta, eta=eta, q=q,
                p=positive_probability(q, d), region=region, region_fallback=fallback)


def log_loss(e, eta):
    """Mean log loss (nats) of the error forecast ``expit(eta)``, computed stably from the log-odds."""
    e, eta = np.asarray(e, float), np.asarray(eta, float)
    return float(np.mean(np.logaddexp(0., eta) - e * eta))


def select_kappa(e, etas):
    """The registered inner selection: least pooled inner OOF log loss; ties within TIE go to the larger kappa.
    ``etas`` maps each available kappa to its pooled inner OOF log-odds (a kappa with a failed inner fit is absent)."""
    losses = {k: log_loss(e, v) for k, v in etas.items()}
    if not losses:
        return None, losses
    best = min(losses.values())
    return next(k for k in KAPPAS if k in losses and losses[k] <= best + TIE), losses


# --------------------------------------------------------------------------- classifier-call lineage (1.1.0)
FOLDS = (0, 1, 2)
HALF_SEED = 43                                      # halves of each inner fold (the repository's subfold seed)
SUBFITS = dict(glass=dict(single=3, half=6, reproduction=3),      # classifier subfits per partition
               blackbox=dict(single=3, reproduction=3))
REPRODUCTION = dict(glass=dict(exact=('decision',), tolerance=1e-12),
                    blackbox=dict(exact=('decision', 'ranking'), tolerance=0.))
LEVELS = ('outer_evaluation', 'outer_training', 'inner_training', 'inner_validation')   # reliability fit / score levels
SCORE_CHECKS = ('alignment', 'row_identity', 'finite', 'unit_interval', 'reconstruction')   # paired_scores, blackbox


def recall_target(ref_d, y, rows):
    """T(S): effective recall of reference decisions on rows S (None without positives)."""
    pos = (np.asarray(y) == 1) & rows
    return None if not pos.any() else float(np.sum(pos & (np.asarray(ref_d) == 1)) / pos.sum())


def matched_on(score, y, ref_d, rows):
    """cut(S): stage_value_inputs.matched_cut on rows S with target T(S), as a receipt."""
    target = recall_target(ref_d, y, rows)
    if target is None:
        return dict(status='infeasible', reason='no positives: T(S) undefined', cut=None, boundary=None,
                    target=None, rows=int(rows.sum()))
    return dict(V.matched_cut(np.asarray(score, float)[rows], np.asarray(y)[rows], target), rows=int(rows.sum()))


def _calls(score, receipt):
    return None if receipt['status'] != 'attained' else V.apply_cut(score, receipt)


def _folds(inner):
    inner = np.asarray(inner)
    if sorted(np.unique(inner).tolist()) != list(FOLDS):
        raise InvalidInput('three inner folds 0, 1, 2 are required')
    return inner


def half_folds(y, inner, seed=HALF_SEED):
    """Two stratified halves of every inner fold (shared.stage3.data.FoldPlan, seed 43), rows in partition order."""
    y, inner = np.asarray(y), _folds(inner)
    halves = np.full(len(inner), -1, np.int8)
    for b in FOLDS:
        at = np.flatnonzero(inner == b)
        halves[at] = FoldPlan.build(y[at], 2, seed, purpose=f'Step 4 matching-target halves of inner fold {b}').fold_id
    return halves


def subfit_plan(arm, inner, halves=None):
    """The registered classifier subfits of one partition: key -> (training rows, rows it scores).

    ``single.x`` is fitted on inner fold x only and scores the two other folds (both arms); ``half.b.h`` (GLASS) on
    half h of fold b, scoring the other half; ``reproduction.j`` on the sealed inner training set, scoring fold j. A
    subfit is fitted once and shared by every target or call it serves."""
    inner = _folds(inner)
    plan = {f'single.{x}': (inner == x, inner != x) for x in FOLDS}
    if arm == 'glass':
        halves = np.asarray(halves)
        if len(halves) != len(inner) or not np.isin(halves, (0, 1)).all():
            raise InvalidInput('every row needs a half 0 or 1 within its inner fold')
        for b in FOLDS:
            for h in (0, 1):
                plan[f'half.{b}.{h}'] = ((inner == b) & (halves == h), (inner == b) & (halves == 1 - h))
    elif arm != 'blackbox':
        raise ValueError(f'Unknown arm {arm!r}')
    plan.update({f'reproduction.{j}': (inner != j, inner == j) for j in FOLDS})
    return plan


class _Subfits:
    """Lazily fitted, shared classifier subfits of one partition. Each subfit is fitted and scores its whole registered
    scoring set once, before any use, so a registered failure (fit or scoring) is journaled, not raised, and makes
    every use of that subfit unavailable. ``check(output, scored)``, when given, validates an output inside the same
    step (an invalid output is a registered failure) and returns the columns kept: every column a use reads comes
    from that one cached fit and scoring."""

    def __init__(self, subfit, plan, check=None):
        self.subfit, self.plan, self.check, self.outputs, self.journal = subfit, plan, check, {}, {}

    def _fit(self, key):
        train, scored = self.plan[key]
        try:
            out = self.subfit(train)(scored)
            out = self.check(out, scored) if self.check else dict(decision=_binary(out['decision'], 'decision'))
            self.journal[key] = dict(status='fitted', rows=int(train.sum()))
        except FitFailure as exc:
            self.journal[key] = dict(status='failed', rows=int(train.sum()), reason=str(exc))
            return None
        if len(out['decision']) != int(scored.sum()):
            raise InvalidInput(f'{key}: decisions misaligned')
        full = {}
        for column, values in out.items():
            full[column] = np.full(len(scored), -1, np.int8) if column == 'decision' else np.full(len(scored), np.nan)
            full[column][scored] = values
        return full

    def output(self, key, rows):
        if key not in self.outputs:
            self.outputs[key] = self._fit(key)
        if np.any(rows & ~self.plan[key][1]):
            raise InvalidInput(f'{key} would call rows outside its scoring set (its own training rows included)')
        out = self.outputs[key]
        return None if out is None else {column: values[rows].copy() for column, values in out.items()}

    def decide(self, key, rows):
        out = self.output(key, rows)
        return None if out is None else out['decision']


def _target(score, y, fits, parts):
    """cut*(S) for S the union of ``parts``: rows decided part by part by the subfit named for each part."""
    ref, keys = np.full(len(score), -1, np.int8), [k for k, _ in parts]
    for key, rows in parts:
        d = fits.decide(key, rows)
        if d is None:
            return dict(status='infeasible', reason=f'subfit {key} failed', cut=None, boundary=None, target=None,
                        rows=int(sum(int(r.sum()) for _, r in parts)), subfits=keys)
        ref[rows] = d
    return dict(matched_on(score, y, ref, ref >= 0), subfits=keys)


def glass_calls(score, y, inner, halves, subfit):
    """Training-side calls of the carried GLASS classifier on one partition's fitting rows (fit-free given subfits).

    ``subfit(train)`` fits the reference formula on the rows ``train`` only and returns ``predict(rows)``, a mapping
    with at least ``decision`` (``formula_subfit`` is the registered procedure). Each matching target T*(S) is the
    effective recall on S of decisions cross-fitted inside S, so a call's whole new-layer lineage stays in its set:

    ``outer``: rows of inner fold j are called at cut*(F \\ I_j), T* from the single-fold subfits of the two other
    folds (each fitted on one, deciding the other); these are also the inner-validation calls. ``inner[v]``: the
    training rows of the inner fit validated on fold v; rows of fold a are called at cut*(I_b), b the third fold, T*
    from the two half-fold subfits of I_b. No label of the called fold or of the validation fold reaches a call, its
    cut, its target or the subfits behind them. -1 marks rows a level does not call. A failed subfit or an infeasible
    cut makes the affected level unavailable (None). The accepted outer cut keeps the sealed target (``matched_on``)."""
    s, y, inner = np.asarray(score, float), np.asarray(y), _folds(inner)
    fits = _Subfits(subfit, subfit_plan('glass', inner, halves))
    halves = np.asarray(halves)
    receipts, outer = dict(outer={}, single={}), np.full(len(s), -1, np.int8)
    for j in FOLDS:
        a, b = (f for f in FOLDS if f != j)
        parts = [(f'single.{b}', inner == a), (f'single.{a}', inner == b)]   # each fold decided by the other's fit
        rec = receipts['outer'][str(j)] = _target(s, y, fits, parts)
        called = _calls(s[inner == j], rec)
        if called is None:
            outer = None
        elif outer is not None:
            outer[inner == j] = called
    single = {b: _target(s, y, fits, [(f'half.{b}.{1 - h}', (inner == b) & (halves == h)) for h in (0, 1)])
              for b in FOLDS}
    receipts['single'] = {str(b): r for b, r in single.items()}
    levels = {}
    for v in FOLDS:
        calls = np.full(len(s), -1, np.int8)
        for a in FOLDS:
            if a == v:
                continue
            called = _calls(s[inner == a], single[3 - a - v])
            if called is None:
                calls = None
                break
            calls[inner == a] = called
        levels[v] = calls
    return dict(outer=outer, inner=levels, receipts=receipts, subfits=fits.journal)


def paired_scores(ranking, decision, cut, n=None):
    """A score and a call from the same classifier construction (``SCORE_CHECKS``): aligned one-dimensional vectors
    (``n`` rows when given), a finite score in [0, 1], a 0/1 call, and the call reconstructed exactly as score >= cut.
    Returns (score, call); anything else is refused."""
    r, d = _vector(ranking, 'ranking', n), _binary(decision, 'decision', n)
    if len(r) != len(d):
        raise InvalidInput('ranking and decision misaligned')
    if np.any((r < 0) | (r > 1)):
        raise InvalidInput('ranking: values in [0, 1] are required')
    if not np.array_equal(d, (r >= cut).astype(np.int8)):
        raise InvalidInput('decisions differ from ranking >= cut')
    return r, d


def _paired_output(cut, index):
    """The check of an isolated Meta subfit output: the paired score and call of the rows it was asked to score, with
    their row identity. An invalid output is a registered subfit failure."""
    def check(out, scored):
        try:
            r, d = paired_scores(out.get('ranking'), out.get('decision'), cut, int(scored.sum()))
            if not np.array_equal(np.asarray(out.get('rows')), index[scored]):
                raise InvalidInput('row identity: the scored rows differ from the partition rows')
        except InvalidInput as exc:
            raise FitFailure(f'invalid output: {exc}') from exc
        return dict(decision=d, ranking=r)
    return check


def blackbox_calls(ranking, decision, inner, subfit, cut, index):
    """OPAQUE's training-side calls and their scores on one partition's fitting rows (sealed order).

    ``outer`` (outer-training and inner-validation calls) and ``scores['outer']``: the sealed inner decisions and
    rankings, a pair from the sealed subfit trained on the two other inner folds, refused unless ``paired_scores``
    holds at the locked ``cut``. ``inner[v]`` and ``scores['inner'][v]``: rows of fold a are called and scored by the
    fixed-configuration subfit fitted on fold b only, b the third fold (``meta_subfit`` at the sealed lock); call and
    score are the same cached output, checked for alignment, finiteness, [0, 1], exact reconstruction at ``cut`` and
    row identity against ``index`` (the partition's row identifiers). So no training call or score comes from a subfit
    that saw its own fold or the validation fold, and no score is paired with another construction's call. -1 and NaN
    mark rows a level does not use. A failed subfit or an invalid output makes the level unavailable (None)."""
    inner = _folds(inner)
    index = np.asarray(index)
    if index.ndim != 1 or len(index) != len(inner) or len(np.unique(index)) != len(index):
        raise InvalidInput('row identity: one unique identifier per row is required')
    r, d = paired_scores(ranking, decision, cut, len(inner))
    fits = _Subfits(subfit, subfit_plan('blackbox', inner), _paired_output(cut, index))
    levels, scores = {}, {}
    for v in FOLDS:
        calls, score = np.full(len(d), -1, np.int8), np.full(len(d), np.nan)
        for a in FOLDS:
            if a == v:
                continue
            out = fits.output(f'single.{3 - a - v}', inner == a)
            if out is None:
                calls = score = None
                break
            calls[inner == a], score[inner == a] = out['decision'], out['ranking']
        levels[v], scores[v] = calls, score
    return dict(outer=d.copy(), inner=levels, scores=dict(outer=r.copy(), inner=scores), subfits=fits.journal)


def meta_calls(ranking, decision, cut):
    """OPAQUE's sealed calls, required to pair with their sealed ranking at the fixed cut (``paired_scores``)."""
    return paired_scores(ranking, decision, cut)[1]


def _configuration_values(cfg):
    return [float(cfg['lr']), float(cfg['ebm']), *(float(cfg['weights'][k]) for k in sorted(cfg['weights']))]


def reproduce(refit, sealed, inner, arm, configurations=None):
    """Reproduction gate: each sealed inner subfit, refitted on its own training rows (the two other inner folds), must
    reproduce its sealed inner predictions on fold j: columns in ``REPRODUCTION[arm]['exact']`` identical, the others
    (and, for the formula, the fitted cuts and weights against ``configurations[j]``) within the arm's tolerance. The
    refits verify the procedure only; they never enter a call, target, estimate or policy."""
    spec, inner = REPRODUCTION[arm], _folds(inner)
    folds, passed = {}, True
    for j in FOLDS:
        train, at = inner != j, inner == j
        try:
            predict = refit(train)
            got = predict(at)
        except FitFailure as exc:
            folds[str(j)], passed = dict(status='failed', reason=str(exc)), False
            continue
        columns = {}
        for c, want in sealed.items():
            w, g = np.asarray(want)[at], np.asarray(got.get(c))
            same = g.shape == w.shape
            diff = (float(np.max(np.abs(g.astype(float) - w.astype(float)))) if w.size else 0.) if same else None
            ok = same and (bool(np.array_equal(g, w)) if c in spec['exact'] else diff <= spec['tolerance'])
            columns[c] = dict(max_abs_difference=diff, passed=bool(ok))
            passed = passed and bool(ok)
        out = dict(status='compared', rows=int(at.sum()), columns=columns)
        if configurations is not None:
            try:                                     # a malformed configuration fails the gate; it never raises
                g, w = _configuration_values(predict.configuration), _configuration_values(configurations[j])
                diff = float(np.max(np.abs(np.subtract(g, w)))) if len(g) == len(w) else None
            except (KeyError, TypeError, ValueError):
                diff = None
            ok = diff is not None and diff <= spec['tolerance']
            out['configuration'] = dict(max_abs_difference=diff, passed=bool(ok))
            passed = passed and ok
        folds[str(j)] = out
    return dict(arm=arm, passed=bool(passed), exact=list(spec['exact']), tolerance=spec['tolerance'], folds=folds)


def formula_subfit(rows, configuration=None):
    """The registered GLASS reference subfit on one partition's fitting rows (y and the formula inputs, sealed order):
    ``stage4_comparators.FORMULA.fit(stage4_nested.FORMULA, rows[train])`` scored by
    ``arbiter_predictors.formula(model, rows, normalized=False)``, the path of the sealed PR 45 formula subfits. Any
    exception of the procedure, in fitting or in scoring, is a registered subfit failure (``FitFailure``)."""
    cfg = dict(configuration or pred.n.FORMULA)

    def subfit(train):
        try:
            model = pred.comp.FORMULA.fit(cfg, rows[np.asarray(train)])
        except Exception as exc:                     # the registered failure, recorded with type and message
            raise FitFailure(f'formula: {type(exc).__name__}: {exc}') from exc

        def predict(at):
            try:
                return pred.formula(model, rows[np.asarray(at)].drop(columns='y'), False)
            except Exception as exc:                 # scoring is part of the registered procedure
                raise FitFailure(f'formula scoring: {type(exc).__name__}: {exc}') from exc
        predict.configuration = model
        return predict
    return subfit


def meta_subfit(rows, configuration):
    """OPAQUE's registered subfit: ``stage4_nested.MetaXGB`` at one partition's sealed lock configuration (params,
    cut), with ``MetaXGBEstimator(random_state=42, n_jobs=1)`` and balanced weights of the fitted rows, the path of the
    sealed PR 43/45 Meta subfits. ``predict`` returns the ranking, the decision at the cut and the identifiers of the
    rows scored. Any exception of the procedure, in fitting or in scoring, is a registered subfit failure
    (``FitFailure``)."""
    params, cut, meta = dict(configuration['params']), float(configuration['cut']), pred.n.MetaXGB([])

    def subfit(train):
        try:
            model = meta.fit(params, rows[np.asarray(train)])
        except Exception as exc:
            raise FitFailure(f'meta: {type(exc).__name__}: {exc}') from exc

        def predict(at):
            try:
                scored = meta.score(model, rows[np.asarray(at)]).ranking
                ranking = scored.to_numpy(dtype=float)
            except Exception as exc:
                raise FitFailure(f'meta scoring: {type(exc).__name__}: {exc}') from exc
            return dict(ranking=ranking, decision=(ranking >= cut).astype(np.int8), rows=scored.index.to_numpy())
        return predict
    return subfit


def configuration_digest(configuration):
    """Digest of a sealed classifier configuration (candidate, cut, inner key and parameters)."""
    return _digest(configuration)


def _frame_digest(frame):
    body = dict(index=V.n._array_digest(np.ascontiguousarray(frame.index.to_numpy())))
    for c in sorted(frame.columns):
        v = frame[c].to_numpy()
        body[c] = V.n._array_digest(np.asarray(v, dtype='U16') if v.dtype == object else np.ascontiguousarray(v))
    return _digest(body)


def subfit_identity(procedure, configuration, rows):
    """Everything a classifier subfit consumes: procedure, configuration and its training rows (index, labels and
    inputs). Equal identities are one fit, charged once; the role of a subfit is not part of its identity."""
    return _digest(dict(procedure=procedure, configuration=configuration, rows=_frame_digest(rows)))


# --------------------------------------------------------------------------- review policy
def caps(y, budget):
    """Integer per-true-class review capacity (most positives, most negatives), the Step 2B S2 arithmetic."""
    y = np.asarray(y)
    P, Q = int(np.sum(y == 1)), int(np.sum(y == 0))
    return (P * budget.numerator) // budget.denominator, (Q * budget.numerator) // budget.denominator


def _threshold(values, m):
    """Smallest observed value v with #{values >= v} <= m, whole tie groups; inf when no group fits."""
    if m <= 0 or not len(values):
        return inf
    u = np.unique(values)[::-1]
    counts = np.searchsorted(-np.sort(values)[::-1], -u, side='right')     # #{values >= u_j}
    ok = np.flatnonzero(counts <= m)
    return inf if not len(ok) else float(u[ok[-1]])


def thresholds(q, d, grid=GRID):
    """Fitting-local thresholds of every registered review fraction, per issued class (inf: never reviewed)."""
    q = _vector(q, 'q')
    d = _binary(d, 'decision', len(q))
    out = {}
    for c, name in ((1, 'positive'), (0, 'negative')):
        values = q[d == c]
        n = len(values)
        out[name] = [_threshold(values, (f.numerator * n) // f.denominator) for f in grid[name]]
    return out


def review_mask(q, d, tau):
    """Review an issued positive at q >= tau[0] and an issued negative at q >= tau[1]."""
    q, d = np.asarray(q, float), np.asarray(d)
    return np.where(d == 1, q >= tau[0], q >= tau[1])


def evaluate(y, d, review, budget, cost=PRIMARY_COST):
    """Counts, loss and the registered constraints of one review set on one row set."""
    y, d, review = np.asarray(y), np.asarray(d), np.asarray(review, bool)
    keep = ~review
    row = op.summary(y, d, keep)
    P = int(np.sum(y == 1))
    cap_p, cap_q = caps(y, budget)
    full_tp = int(np.sum((d == 1) & (y == 1)))
    reviewed_pos, reviewed_neg = int(np.sum(review & (y == 1))), int(np.sum(review & (y == 0)))
    recall_drop = (full_tp - row['tp']) / P if P else None
    ok = (reviewed_pos <= cap_p and reviewed_neg <= cap_q and recall_drop is not None and
          recall_drop <= RECALL_TOLERANCE + TIE and op.floors(row))
    loss = float(np.mean(row_loss(y, d, review, cost)))
    return dict(loss=loss, reviewed=int(review.sum()), reviewed_positives=reviewed_pos,
                reviewed_negatives=reviewed_neg, cap_positives=cap_p, cap_negatives=cap_q, recall_drop=recall_drop,
                floors=bool(op.floors(row)), feasible=bool(ok))


def select(y, d, q, inner, budget=CAPS['primary'], grid=GRID):
    """The registered review-policy selection on one partition's pooled inner OOF rows.

    Every grid pair is evaluated on the pool and on each inner fold. Feasible: within the per-true-class capacity,
    effective-recall drop against the same rows' own full-coverage calls at most RECALL_TOLERANCE, and the support
    floors, at both levels. Objective: least pooled whole-system loss at PRIMARY_COST with the perfect reviewer; ties
    within TIE go to fewer reviews, then the smaller positive fraction, then the smaller negative fraction. A gain
    over no review below FALLBACK_GAIN selects no review (the full-coverage fallback). If not even the no-review pair
    meets the floors, the status is infeasible and no review is locked. A never-reviewed class has threshold inf
    (recorded as null)."""
    y, d, q, inner = np.asarray(y), _binary(d, 'decision'), _vector(q, 'q'), np.asarray(inner)
    if not (len(y) == len(d) == len(q) == len(inner)):
        raise InvalidInput('selection rows are misaligned')
    taus = thresholds(q, d, grid)
    folds = [inner == j for j in sorted(np.unique(inner))]
    none = evaluate(y, d, np.zeros(len(y), bool), budget)
    best, table = None, []
    for i, t1 in enumerate(taus['positive']):
        for j, t0 in enumerate(taus['negative']):
            review = review_mask(q, d, (t1, t0))
            pool = evaluate(y, d, review, budget)
            levels = [evaluate(y[m], d[m], review[m], budget) for m in folds]
            feasible = pool['feasible'] and all(lv['feasible'] for lv in levels)
            entry = dict(positive=str(grid['positive'][i]), negative=str(grid['negative'][j]), tau=[t1, t0],
                         loss=pool['loss'], reviewed=pool['reviewed'], feasible=feasible)
            table.append(entry)
            if not feasible:
                continue
            key = (pool['loss'], pool['reviewed'], i, j)
            if best is None or key[0] < best[0][0] - TIE or (abs(key[0] - best[0][0]) <= TIE and key[1:] < best[0][1:]):
                best = (key, entry, pool, levels)
    common = dict(no_review=none, budget=str(budget), evaluated=len(table),
                  feasible=sum(e['feasible'] for e in table),
                  grid=dict(positive=len(grid['positive']), negative=len(grid['negative'])))
    if best is None:
        return dict(common, status='infeasible', tau=[inf, inf], fallback=True, gain=None, selected=None,
                    pool=None, inner=None)
    gain = none['loss'] - best[2]['loss']
    fallback = gain < FALLBACK_GAIN - TIE
    tau = [inf, inf] if fallback else best[1]['tau']
    return dict(common, status='fallback' if fallback else 'review', tau=tau, fallback=bool(fallback),
                gain=float(gain), selected=best[1], pool=best[2], inner=best[3])


# --------------------------------------------------------------------------- losses, recalls, counterfactuals
def row_loss(y, d, review, cost=PRIMARY_COST, reviewer=REVIEWERS[PRIMARY_REVIEWER]):
    """Realized whole-system row loss: issued FP 1 and FN 2; a reviewed row costs ``cost`` plus the scenario's
    expected reviewer errors on its realized class, 2 (1 - sensitivity) for a positive, (1 - specificity) for a
    negative. The perfect reviewer gives the PR 45 loss."""
    s, t = reviewer
    y, d = np.asarray(y, float), np.asarray(d, float)
    auto = np.where(d > y, COST['fp'], np.where(d < y, COST['fn'], 0.))
    return np.where(np.asarray(review, bool), cost + COST['fn'] * y * (1 - s) + COST['fp'] * (1 - y) * (1 - t), auto)


def expected(q, d, cost=PRIMARY_COST, reviewer=REVIEWERS[PRIMARY_REVIEWER]):
    """Decision-time expectations from the estimate: automatic cost q (issued positive) or 2q (issued negative),
    review cost c + 2p(1 - s) + (1 - p)(1 - t) and their difference, the expected benefit of review."""
    s, t = reviewer
    q, d = np.asarray(q, float), np.asarray(d)
    p = np.where(d == 1, 1. - q, q)
    auto = np.where(d == 1, COST['fp'] * q, COST['fn'] * q)
    review = cost + COST['fn'] * p * (1 - s) + COST['fp'] * (1 - p) * (1 - t)
    return dict(p=p, auto=auto, review=review, benefit=auto - review)


def effective_recall(y, d, review):
    """Issued true positives / all positives: a reviewed true positive is not an issued one."""
    y, d, review = np.asarray(y), np.asarray(d), np.asarray(review, bool)
    return float(np.sum((d == 1) & (y == 1) & ~review) / np.sum(y == 1))


def review_inclusive_recall(y, d, review, sensitivity):
    """(issued TP + sensitivity x reviewed positives) / all positives: a scenario quantity, never the constraint."""
    y, d, review = np.asarray(y), np.asarray(d), np.asarray(review, bool)
    found = np.sum((d == 1) & (y == 1) & ~review) + sensitivity * np.sum(review & (y == 1))
    return float(found / np.sum(y == 1))


def auto_reject(d, review):
    """The PR 45 auto-reject counterfactual: the same rows issued negative instead of reviewed (full coverage)."""
    return np.where(np.asarray(review, bool), 0, np.asarray(d)).astype(np.int8)


# --------------------------------------------------------------------------- locks, trace, reconstruction
@dataclass(frozen=True)
class Lock:
    """One partition's locked issue-or-review rule: classifier cut, estimator and review thresholds."""
    stream: str
    cut: float
    control: Control
    regions: Regions = None
    tau: tuple = (inf, inf)
    cost: float = PRIMARY_COST
    reviewer: str = PRIMARY_REVIEWER

    @property
    def digest(self):
        body = dict(stream=self.stream, cut=self.cut, control=self.control.to_dict(),
                    regions=None if self.regions is None else self.regions.to_dict(),
                    tau=['inf' if t == inf else t for t in self.tau], cost=self.cost, reviewer=self.reviewer)
        return _digest(body)


def trace(lock, score, route=None):
    """Every registered field of every row: call, estimate, mapping, expectations, threshold and action."""
    s = _vector(score, 'score')
    d = (s >= lock.cut).astype(np.int8)
    est = predict(lock.control, s, d, route, lock.regions)
    exp = expected(est['q'], d, lock.cost, REVIEWERS[lock.reviewer])
    threshold = np.where(d == 1, lock.tau[0], lock.tau[1])
    out = dict(score=s, cut=np.full(len(s), lock.cut), decision=d, x=est['x'], alpha=est['alpha'], beta=est['beta'],
               c_control=est['c_control'], delta=est['delta'], eta=est['eta'], q=est['q'], p=est['p'],
               auto_cost=exp['auto'], review_cost=exp['review'], benefit=exp['benefit'], threshold=threshold,
               review=(est['q'] >= threshold).astype(np.int8),
               route=np.asarray(route, dtype=object) if route is not None else np.full(len(s), '', dtype=object),
               region=est['region'], clipped=est['clipped'], region_fallback=est['region_fallback'])
    return dict(lock=lock.digest, fields={k: out[k] for k in (*TRACE, *TEXT, *FLAGS)})


def reconstruct(lock, recorded, score, route=None):
    """Authenticate a trace: bound to this lock and these rows, every field replayed exactly, and its own
    additivity (log-odds), link, mapping, expectations and action rule hold."""
    if recorded.get('lock') != lock.digest:
        return dict(exact=False, mismatched=['lock'])
    fields = recorded['fields']
    if set(fields) != set((*TRACE, *TEXT, *FLAGS)):
        return dict(exact=False, mismatched=['fields'])
    replay = trace(lock, score, route)['fields']
    mismatched = [k for k in replay if not np.array_equal(np.asarray(fields[k]), np.asarray(replay[k]))]
    f = {k: np.asarray(v) for k, v in fields.items()}
    checks = dict(additive=np.array_equal(f['c_control'] + f['delta'], f['eta']),
                  link=np.array_equal(expit(f['eta']), f['q']),
                  mapping=np.array_equal(np.where(f['decision'] == 1, 1. - f['q'], f['q']), f['p']),
                  decision=np.array_equal(f['decision'], (f['score'] >= lock.cut).astype(np.int8)),
                  action=np.array_equal(f['review'], (f['q'] >= f['threshold']).astype(np.int8)))
    return dict(exact=not mismatched and all(checks.values()), mismatched=mismatched, checks=checks)
