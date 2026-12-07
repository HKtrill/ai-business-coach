"""PR 46 Commit 3: the anchored additive fusion registered in Step 3A.

Registration: ``research_logs/pr46/predictive_arbitration_v1.json``.

One estimator, two model kinds:

- **fusion** (finite ``lam``): ``eta = b0 + alpha * a + theta_1 * u_1 + theta_2 * u_2``;
- **anchor-only** (``lam = inf``): ``eta = b0 + alpha * a``. It reads, validates and fits the anchor column only and
  has no transform, so missing, invalid or degenerate Stage 1 or router evidence cannot change or stop it.

In both kinds ``p = expit(eta)``. Terms:

- ``a = logit(clip(anchor, EPS, 1 - EPS))`` is the arm's Stage 3 score: GLASS uses the raw EBM probability, whose
  logit is the EBM's additive log-odds; OPAQUE uses the calibrated XGB probability. The anchor is not winsorized.
- ``u_1 = (clip(z_1, lo_1, hi_1) - c_1) / s_1`` with ``z_1 = logit(clip(stage1_proba))``.
- ``u_2 = clip(x_r, lo_2, hi_2) / s_2`` on routed rows and exactly 0 on uncertain rows. ``x_r = logit(r) - logit(b)``
  is the PR 45 Linear router evidence (``r`` recovered from ``router_score``, ``b`` the router base rate).
- The bounds (``numpy.quantile``, method ``linear``, at ``QUANTILES``; router bounds from routed rows only), ``c_1``
  (mean), ``s_1`` (SD, ddof 0) and ``s_2`` (root mean square over all rows) come from the fitting rows only.

The objective is the mean unweighted log-loss, plus ``lam / 2 * ||theta||^2`` for the fusion kind. The intercept is
free, ``alpha >= 0`` is unpenalized and ``theta >= 0``. The solver is L-BFGS-B with the PR 45 Linear settings.

Ranking. Within one fitted anchor-only model with ``alpha > 0``, eta is an increasing function of the anchor. In
floating point it never reverses two rows; it can only tie them through the EPS clip or rounding. ``alpha = 0`` makes
the model a constant. Different fitted models (inner folds, outer partitions) have different ``(b0, alpha)``, so a
pooled stream of their predictions does not rank rows as the anchor does. ``ranking`` reports these quantities for
every fitted model.

A ``Lock`` is a fitted model with its class cut (``None`` is matched_cut's all-negative boundary, a cut of ``+inf``).
A selected cut is kept exactly, never clipped, including 0.0 or 1.0 where float64 ``expit`` saturates. Decisions are
``p >= cut``, as ``stage_value_inputs.apply_cut`` makes them. The descriptive margin is ``eta - logit(cut)``. It is
+inf at a cut of 0.0, and -inf at a cut of 1.0 or at the all-negative boundary. Its sign agrees with the decision except
where float64 ``expit`` rounds a row across the cut. At a cut of exactly 1.0, rows with ``p == 1.0`` are called while
every margin is -inf. Contributions add exactly on the log-odds scale, never on the probability scale. ``trace``
records every step of a row. ``reconstruct`` authenticates a trace against its lock and its source rows, replays every
field with exact numerical equality (``numpy.array_equal``) and checks the trace's own additivity, link, decision rule
and margin.

Every input is validated, and invalid input is refused rather than imputed. Nothing here reads files, archives or
labels other than the ``y`` passed to ``fit``.
"""
import hashlib
import json
from dataclasses import asdict, dataclass
from math import inf, isfinite

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from feature_research.linear_arbiter import STATES, FitFailure
from glass_pipeline.glass_arbiter.router_evidence import rule_positive_rate

EPS = 1e-6
QUANTILES = (0.005, 0.995)
LAMBDAS = (inf, 1.0, 0.1, 0.01)            # inner candidate space, simplest first (the tie order)
SOLVER = dict(maxiter=500, gtol=1e-6, ftol=1e-12)
ANCHORS = dict(glass='stage3_raw', blackbox='stage3_proba')       # C and F
ABLATION_ANCHOR = dict(glass='stage3_proba')                      # A0: the same procedure without stage3_raw
SUPPLEMENTAL = ('stage1_proba', 'route', 'router_score', 'router_base_rate')
KINDS = ('anchor_only', 'fusion')
TRACE = dict(
    anchor_only=('anchor_score', 'a', 'c_intercept', 'c_anchor', 'eta', 'probability', 'cut', 'decision', 'margin'),
    fusion=('anchor_score', 'stage1_proba', 'router_score', 'router_base_rate', 'a', 'u_stage1', 'u_router',
            'c_intercept', 'c_anchor', 'c_stage1', 'c_router', 'eta', 'probability', 'cut', 'decision', 'margin'))
TEXT = dict(anchor_only=(), fusion=('route',))
FLAGS = dict(anchor_only=('anchor_clipped',), fusion=('anchor_clipped', 'stage1_winsorized', 'router_winsorized'))
FIELDS = dict(anchor_only=TRACE['anchor_only'] + FLAGS['anchor_only'],
              fusion=TRACE['fusion'][:4] + TEXT['fusion'] + TRACE['fusion'][4:] + FLAGS['fusion'])
INPUT_FIELDS = dict(anchor_only=('anchor_score',),
                    fusion=('anchor_score', 'stage1_proba', 'router_score', 'router_base_rate', 'route'))
COUNTS = dict(anchor_only=dict(terms=1, fitted_coefficients=2, fitting_local_statistics=0, inputs=1),
              fusion=dict(terms=3, fitted_coefficients=4, fitting_local_statistics=7, inputs=5))

__all__ = ['EPS', 'QUANTILES', 'LAMBDAS', 'SOLVER', 'ANCHORS', 'ABLATION_ANCHOR', 'SUPPLEMENTAL', 'KINDS', 'TRACE',
           'FIELDS', 'COUNTS', 'FitFailure', 'InvalidInput', 'Transform', 'Fusion', 'Lock', 'kind_of', 'inputs',
           'router_term', 'fit_transform', 'design', 'fit', 'fit_identity', 'score', 'trace', 'reconstruct',
           'ranking', 'complexity']


class InvalidInput(ValueError):
    """Refused input: missing, misaligned, non-finite, outside [0, 1] or an unknown route."""


def kind_of(lam):
    """``anchor_only`` for ``lam = inf``, ``fusion`` for a positive finite ``lam``; anything else is refused."""
    if lam == inf:
        return 'anchor_only'
    if isinstance(lam, (int, float)) and isfinite(lam) and lam > 0:
        return 'fusion'
    raise ValueError('lam must be positive (inf: anchor only)')


def finite_logit(p):
    """The PR 45 Linear convention: logit after clipping to [EPS, 1 - EPS]."""
    return logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))


def _probability(values, name):
    v = np.asarray(values, float)
    if v.ndim != 1 or not np.all(np.isfinite(v)) or np.any((v < 0) | (v > 1)):
        raise InvalidInput(f'{name}: every value must be finite and in [0, 1]')
    return v


def _labels(y, n):
    y = np.asarray(y, float)
    if y.ndim != 1 or len(y) != n or not np.isin(y, (0, 1)).all():
        raise InvalidInput('Labels must be 0/1 and aligned with the rows')
    return y


def inputs(rows, anchor, kind='fusion'):
    """Validated arrays of one block of rows. The anchor-only kind requires and reads the anchor column alone."""
    if anchor not in ('stage3_raw', 'stage3_proba'):
        raise InvalidInput(f'Unknown anchor {anchor!r}')
    if kind not in KINDS:
        raise ValueError(f'Unknown model kind {kind!r}')
    need = (anchor,) if kind == 'anchor_only' else (anchor, *SUPPLEMENTAL)
    missing = [c for c in need if c not in rows]
    if missing:
        raise InvalidInput(f'Missing columns {missing}')
    if len(rows) == 0:
        raise InvalidInput('No rows')
    out = dict(anchor=_probability(rows[anchor], anchor))
    if kind == 'anchor_only':
        return out
    route = np.asarray(rows['route']).astype(str)
    if not np.isin(route, STATES).all():
        raise InvalidInput(f'Unknown routing state (allowed: {STATES})')
    base = _probability(rows['router_base_rate'], 'router_base_rate')
    if np.any((base <= 0) | (base >= 1)):
        raise InvalidInput('router_base_rate must lie strictly inside (0, 1)')
    out.update(stage1=_probability(rows['stage1_proba'], 'stage1_proba'),
               router_score=_probability(rows['router_score'], 'router_score'), route=route, base=base)
    return out


def router_term(router_score, route, base):
    """PR 45 Linear router evidence: logit(r) - logit(b) on routed rows, exactly 0 on uncertain rows."""
    code = pd.Categorical(route, categories=STATES).codes
    try:
        r = rule_positive_rate(router_score, code == 0, code == 1, base)
    except ValueError as exc:
        raise InvalidInput(str(exc)) from exc
    x = np.zeros(len(code))
    routed = code != 2
    x[routed] = finite_logit(r[routed]) - finite_logit(base[routed])
    return x, routed


@dataclass(frozen=True)
class Transform:
    """Fitting-local winsorization bounds, centre and scales of the two fusion terms."""
    stage1_lo: float
    stage1_hi: float
    stage1_center: float
    stage1_scale: float
    router_lo: float
    router_hi: float
    router_scale: float


def fit_transform(raw):
    """``Transform`` statistics of the fusion kind, from fitting rows only (``raw`` from ``inputs``)."""
    z1 = finite_logit(raw['stage1'])
    x, routed = router_term(raw['router_score'], raw['route'], raw['base'])
    if not routed.any():
        raise FitFailure('No routed fitting rows: the router term is undefined')
    lo1, hi1 = (float(v) for v in np.quantile(z1, QUANTILES, method='linear'))
    w1 = np.clip(z1, lo1, hi1)
    lo2, hi2 = (float(v) for v in np.quantile(x[routed], QUANTILES, method='linear'))
    w2 = np.where(routed, np.clip(x, lo2, hi2), 0.)
    scale1, scale2 = float(w1.std()), float(np.sqrt(np.mean(w2 ** 2)))
    if not (scale1 > 0 and scale2 > 0 and all(map(isfinite, (lo1, hi1, lo2, hi2, scale1, scale2)))):
        raise FitFailure('Degenerate fitting-local scale')
    return Transform(lo1, hi1, float(w1.mean()), scale1, lo2, hi2, scale2)


def design(raw, transform):
    """``(a, u_1, u_2, flags)``. For the anchor-only kind (``transform is None``) ``u_1 = u_2 = None``."""
    anchor = raw['anchor']
    a = finite_logit(anchor)
    flags = dict(anchor_clipped=(anchor < EPS) | (anchor > 1 - EPS))
    if transform is None:
        return a, None, None, flags
    t = transform
    z1 = finite_logit(raw['stage1'])
    x, routed = router_term(raw['router_score'], raw['route'], raw['base'])
    u1 = (np.clip(z1, t.stage1_lo, t.stage1_hi) - t.stage1_center) / t.stage1_scale
    u2 = np.where(routed, np.clip(x, t.router_lo, t.router_hi), 0.) / t.router_scale
    flags.update(stage1_winsorized=(z1 < t.stage1_lo) | (z1 > t.stage1_hi),
                 router_winsorized=routed & ((x < t.router_lo) | (x > t.router_hi)))
    return a, u1, u2, flags


@dataclass(frozen=True)
class Fusion:
    """A fitted model: everything ``score``, ``trace`` and ``reconstruct`` need, and its fit identity."""
    anchor: str
    lam: float
    intercept: float
    alpha: float
    theta: tuple                 # () for the anchor-only kind
    transform: object            # Transform, or None for the anchor-only kind
    rows: int
    positives: int
    iterations: int
    calibration_in_the_large: float       # mean fitted probability minus the fitting positive rate (0 at the optimum)
    identity: str                # fit_identity of the fitting rows (the cache key)

    @property
    def kind(self):
        return kind_of(self.lam)

    @property
    def degenerate_anchor(self):
        """alpha at its bound 0: an anchor-only model is then a constant; a fusion model ignores its anchor."""
        return self.alpha == 0.

    def to_dict(self):
        out = asdict(self)
        out['lam'] = 'inf' if self.lam == inf else self.lam
        out['theta'] = list(self.theta)
        out['kind'] = self.kind
        return out


def _identity(kind, anchor, lam, index, y, raw):
    h = hashlib.sha256()
    meta = dict(kind=kind, anchor=anchor, lam='inf' if lam == inf else repr(float(lam)), EPS=EPS, solver=SOLVER,
                quantiles=list(QUANTILES) if kind == 'fusion' else None, rows=len(y))
    h.update(json.dumps(meta, sort_keys=True).encode())

    def add(name, values):
        v = np.ascontiguousarray(values)
        h.update(f'|{name}|{v.dtype.str}|{v.shape}|'.encode())
        h.update(v.tobytes())
    try:
        add('row', np.asarray(index, dtype='i8'))
    except (TypeError, ValueError) as exc:
        raise InvalidInput('Row identities (the index) must be integers') from exc
    add('y', y.astype('i1'))
    add('anchor', raw['anchor'])
    if kind == 'fusion':
        add('stage1', raw['stage1'])
        add('route', pd.Categorical(raw['route'], categories=STATES).codes.astype('i1'))
        add('router_score', raw['router_score'])
        add('router_base_rate', raw['base'])
    return h.hexdigest()


def fit_identity(rows, y, anchor, lam):
    """Cache identity of a fit: SHA-256 over exactly what it consumes.

    Anchor-only: the row ids, labels and anchor values, with the anchor name, lam, EPS and the solver. The fusion kind
    adds the Stage 1 and router arrays and the quantiles. Equal identities are the same optimization (exact reuse)."""
    kind = kind_of(lam)
    return _identity(kind, anchor, lam, rows.index, _labels(y, len(rows)), inputs(rows, anchor, kind))


def _contributions(model, a, u1, u2):
    """Per-row contributions in the registered order; eta is their left-to-right sum."""
    c0 = np.full(len(a), model.intercept)
    c1 = model.alpha * a
    if model.kind == 'anchor_only':
        return c0, c1, c0 + c1
    c2, c3 = model.theta[0] * u1, model.theta[1] * u2
    return c0, c1, c2, c3, ((c0 + c1) + c2) + c3


def fit(rows, y, anchor, lam):
    """Fit on one block of fitting rows. Raises ``FitFailure`` (recorded, charged and never retried) on failure."""
    kind = kind_of(lam)
    y = _labels(y, len(rows))
    if y.min() == y.max():
        raise FitFailure('Both classes are needed on the fitting rows')
    raw = inputs(rows, anchor, kind)
    transform = None if kind == 'anchor_only' else fit_transform(raw)
    a, u1, u2, _ = design(raw, transform)
    X = a[:, None] if kind == 'anchor_only' else np.column_stack([a, u1, u2])
    n = len(y)

    def objective(beta):
        z = beta[0] + X @ beta[1:]
        residual = (expit(z) - y) / n
        loss = np.mean(np.logaddexp(0., z) - y * z)
        grad = np.r_[residual.sum(), X.T @ residual]
        if kind == 'fusion':
            theta = beta[2:]
            loss += lam / 2 * float(theta @ theta)
            grad[2:] += lam * theta
        return loss, grad

    result = minimize(objective, np.zeros(X.shape[1] + 1), jac=True, method='L-BFGS-B',
                      bounds=[(None, None)] + [(0, None)] * X.shape[1], options=dict(SOLVER))
    beta = np.asarray(result.x, float)
    if not result.success or not np.isfinite(beta).all():
        raise FitFailure(f'Anchored fusion optimization failed: {result.message}')
    fitted = expit(beta[0] + X @ beta[1:])
    return Fusion(anchor=anchor, lam=lam, intercept=float(beta[0]), alpha=float(beta[1]),
                  theta=() if kind == 'anchor_only' else (float(beta[2]), float(beta[3])), transform=transform,
                  rows=n, positives=int(y.sum()), iterations=int(result.nit),
                  calibration_in_the_large=float(fitted.mean() - y.mean()),
                  identity=_identity(kind, anchor, lam, rows.index, y, raw))


def score(model, rows):
    """Log-odds (the ranking score), probability and clip flags of any rows; no label is read."""
    a, u1, u2, flags = design(inputs(rows, model.anchor, model.kind), model.transform)
    eta = _contributions(model, a, u1, u2)[-1]
    return dict(logit=eta, probability=expit(eta), flags=flags)


@dataclass(frozen=True)
class Lock:
    """A locked configuration: one fitted model and its class cut, kept exactly as selected (never clipped).

    ``cut=None`` is matched_cut's all-negative boundary: a cut of +inf, every decision 0, every margin -inf. A cut of
    0.0 or 1.0 (float64 ``expit`` saturation) is accepted unchanged and follows ``p >= cut``. ``digest`` identifies
    the lock in the records."""
    model: Fusion
    cut: object = None

    def __post_init__(self):
        if self.cut is not None:
            cut = float(self.cut)
            if not (isfinite(cut) and 0 <= cut <= 1):
                raise ValueError('A cut is a probability in [0, 1], or None (the all-negative boundary)')
            object.__setattr__(self, 'cut', cut)

    @classmethod
    def matched(cls, model, matched):
        """The lock of a ``stage_value_inputs.matched_cut`` result. An infeasible match has no lock."""
        if matched.get('status') != 'attained':
            raise ValueError('An infeasible match has no lock')
        return cls(model, matched['cut'])

    @property
    def threshold(self):
        return inf if self.cut is None else self.cut

    def to_dict(self):
        return dict(model=self.model.to_dict(), cut=self.cut)

    @property
    def digest(self):
        text = json.dumps(self.to_dict(), sort_keys=True, separators=(',', ':'), allow_nan=False)
        return hashlib.sha256(text.encode()).hexdigest()


def _steps(lock, raw):
    """Every trace field computed from a lock and validated inputs, in registered order."""
    model, kind = lock.model, lock.model.kind
    a, u1, u2, flags = design(raw, model.transform)
    parts = _contributions(model, a, u1, u2)
    eta = parts[-1]
    p = expit(eta)
    t = lock.threshold
    out = dict(anchor_score=raw['anchor'])
    if kind == 'fusion':
        out.update(stage1_proba=raw['stage1'], router_score=raw['router_score'], router_base_rate=raw['base'],
                   route=raw['route'], a=a, u_stage1=u1, u_router=u2, c_intercept=parts[0], c_anchor=parts[1],
                   c_stage1=parts[2], c_router=parts[3])
    else:
        out.update(a=a, c_intercept=parts[0], c_anchor=parts[1])
    out.update(eta=eta, probability=p, cut=np.full(len(eta), t), decision=(p >= t).astype('i1'),
               margin=eta - (inf if t == inf else logit(t)))
    out.update(flags)
    return {name: out[name] for name in FIELDS[kind]}


def trace(lock, rows):
    """Row-level trace of a locked configuration: inputs, transforms, contributions, eta, probability, cut, decision,
    log-odds margin and clip flags (``FIELDS``). The anchor-only kind records the anchor's fields only."""
    raw = inputs(rows, lock.model.anchor, lock.model.kind)
    return pd.DataFrame(_steps(lock, raw), index=rows.index)


def _same(recorded, replayed):
    recorded, replayed = np.asarray(recorded), np.asarray(replayed)
    if recorded.dtype.kind in 'OUS' or replayed.dtype.kind in 'OUS':
        return bool(recorded.shape == replayed.shape and np.array_equal(recorded.astype(str), replayed.astype(str)))
    return bool(recorded.shape == replayed.shape and np.array_equal(recorded, replayed))


def _deviation(recorded, replayed):
    """Largest absolute difference; inf where infinities or NaN disagree. Equal infinities count as 0."""
    r, q = np.asarray(recorded, float), np.asarray(replayed, float)
    if r.shape != q.shape:
        return inf
    finite = np.isfinite(r) & np.isfinite(q)
    if np.any(~finite & ~(r == q)):
        return inf
    return float(np.max(np.abs(r[finite] - q[finite]), initial=0.))


def reconstruct(lock, frame, rows):
    """Authenticate a trace against its locked configuration and its source rows, and replay every field.

    - The field set and order must be the registered ``FIELDS`` of the lock's kind, on the same rows (index).
    - The recorded inputs must equal the authenticated ``rows``. The recorded cut must equal the lock's cut.
    - Every field (inputs, transforms, contributions, eta, probability, cut, decision, margin, flags) must equal the
      replay from the lock with exact numerical equality (``numpy.array_equal``; equal infinities compare equal).
      This includes the all-negative boundary (cut +inf, decisions 0, margins -inf) and saturated cuts of 0.0 or 1.0.
    - The recorded trace must be internally consistent: its contributions sum to its eta in the registered order,
      ``expit(eta)`` is its probability, its decision is ``probability >= cut`` and its margin is ``eta - logit(cut)``.
    """
    kind = lock.model.kind
    if tuple(frame.columns) != FIELDS[kind]:
        raise InvalidInput(f'Trace fields differ from the registered {kind} trace')
    if len(frame) != len(rows) or not frame.index.equals(rows.index):
        raise InvalidInput('Trace rows differ from the authenticated rows')
    raw = inputs(rows, lock.model.anchor, kind)
    replay = _steps(lock, raw)
    fields = {name: _same(frame[name].to_numpy(), replay[name]) for name in FIELDS[kind]}
    deviation = {name: _deviation(frame[name].to_numpy(float), replay[name]) for name in FIELDS[kind]
                 if name not in TEXT[kind] and name not in FLAGS[kind]}
    recorded = {name: frame[name].to_numpy() for name in FIELDS[kind]}
    parts = [recorded[c].astype(float) for c in ('c_intercept', 'c_anchor', 'c_stage1', 'c_router') if c in recorded]
    total = parts[0] + parts[1]
    for part in parts[2:]:
        total = total + part
    t = lock.threshold
    eta, p = recorded['eta'].astype(float), recorded['probability'].astype(float)
    consistency = dict(additive=_same(total, eta), link=_same(expit(eta), p),
                       decision_rule=_same((p >= t).astype('i1'), recorded['decision'].astype('i1')),
                       margin_rule=_same(eta - (inf if t == inf else logit(t)), recorded['margin'].astype(float)))
    inputs_authenticated = all(fields[name] for name in INPUT_FIELDS[kind])
    cut_authenticated = fields['cut']
    exact = all(fields.values()) and all(consistency.values())
    return dict(lock=lock.digest, kind=kind, exact=exact, inputs_authenticated=inputs_authenticated,
                cut_authenticated=cut_authenticated, consistency=consistency,
                mismatched=sorted(name for name, ok in fields.items() if not ok), deviation=deviation)


def ranking(model, rows):
    """Within-model ranking diagnostics on the rows one fitted model scores (registration ``endpoints.ranking``).

    Reports alpha, the degenerate-anchor flag, clipped and saturated rows and distinct scores. For the anchor-only
    kind it also reports reversals of the anchor order (0 by construction), and ties created by the EPS clip and by
    rounding. The anchor order is preserved when alpha > 0 and there are no reversals."""
    raw = inputs(rows, model.anchor, model.kind)
    a, u1, u2, flags = design(raw, model.transform)
    eta = _contributions(model, a, u1, u2)[-1]
    p = expit(eta)
    out = dict(kind=model.kind, alpha=model.alpha, degenerate_anchor=model.degenerate_anchor, rows=int(len(eta)),
               clipped=int(flags['anchor_clipped'].sum()), saturated=int(np.sum((p == 0) | (p == 1))),
               distinct_eta=int(len(np.unique(eta))))
    if model.kind == 'anchor_only':
        order = np.argsort(raw['anchor'], kind='stable')
        step_anchor, step_a = np.diff(raw['anchor'][order]) > 0, np.diff(a[order])
        step_eta = np.diff(eta[order])
        reversals = int(np.sum(step_eta < 0))
        out.update(reversals=reversals, clip_ties=int(np.sum(step_anchor & (step_a == 0))),
                   rounding_ties=int(np.sum((step_a > 0) & (step_eta == 0))),
                   preserves_anchor_order=bool(model.alpha > 0 and reversals == 0))
    return out


def complexity(lock):
    """Registered capacity counts of a locked configuration: terms, fitted and selected quantities, trace size."""
    model, kind = lock.model, lock.model.kind
    active = int(model.alpha > 0) + sum(int(t > 0) for t in model.theta)
    return dict(COUNTS[kind], kind=kind, active_terms=active, interactions=0, selected=dict(cut=1),
                constants=dict(EPS=EPS),
                row_trace=dict(numeric=len(TRACE[kind]), text=len(TEXT[kind]), flags=len(FLAGS[kind])))
