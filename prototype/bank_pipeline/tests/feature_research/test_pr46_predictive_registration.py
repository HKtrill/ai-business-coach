"""PR 46 Commit 3, Step 3A: the registered anchored fusion, its registration, eligibility, fit tree and raw contract.

Synthetic and fixture tests only. The registration tests read the accepted, tracked Step 2A and Step 2B records. They
open no model artifact, prediction archive or test row.
"""
import copy
import json
from math import inf

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

from feature_research import anchored_fusion as A
from feature_research import predictive_registration as P
from feature_research import stage_value as S
from feature_research import stage_value_inputs as V


# --------------------------------------------------------------------------- synthetic rows
def _rows(n=6000, seed=0):
    """Rows obeying the Stage 4 input contract: routed router scores are rule blends of the base rate."""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=n)
    y = (rng.random(n) < expit(-2.1 + 1.3 * s)).astype(int)
    route = rng.choice(np.array(['pass1', 'pass2', 'uncertain']), size=n, p=[.5, .1, .4])
    base = np.full(n, .11)
    rate = np.where(route == 'pass1', expit(-1.5 + .5 * s), expit(.5 + .5 * s))
    score = np.where(route == 'pass1', rate * base, np.where(route == 'pass2', base + rate * (1 - base), base))
    rows = pd.DataFrame(dict(stage1_proba=expit(-2.2 + .7 * s + .9 * rng.normal(size=n)),
                             stage3_proba=np.round(expit(-2.2 + 1.1 * s), 2),
                             stage3_raw=expit(.4 + 1.2 * s + .3 * rng.normal(size=n)),
                             route=route, router_score=score, router_base_rate=base),
                        index=pd.RangeIndex(1000, 1000 + n))
    return rows, y


def _anchor_only(alpha, intercept, anchor='stage3_raw'):
    """A hand-set anchor-only model (no fit): for ranking arithmetic only."""
    return A.Fusion(anchor=anchor, lam=inf, intercept=intercept, alpha=alpha, theta=(), transform=None, rows=0,
                    positives=0, iterations=0, calibration_in_the_large=0., identity='hand-set')


@pytest.fixture(scope='module')
def body():
    return P.check()


# --------------------------------------------------------------------------- estimation
def _gradient(model, rows, y):
    a, u1, u2, _ = A.design(A.inputs(rows, model.anchor, model.kind), model.transform)
    r = (A.score(model, rows)['probability'] - y) / len(y)
    return r.sum(), r @ a, (np.array([r @ u1, r @ u2]) if u1 is not None else np.array([]))


@pytest.mark.parametrize('lam', A.LAMBDAS)
def test_fit_satisfies_the_constraints_and_first_order_conditions(lam):
    rows, y = _rows()
    m = A.fit(rows, y, 'stage3_raw', lam)
    assert m.alpha >= 0 and min(m.theta, default=0) >= 0
    g0, ga, gt = _gradient(m, rows, y)
    assert abs(g0) < 1e-5 and abs(m.calibration_in_the_large) < 1e-5        # free intercept: calibration in the large
    assert abs(ga) < 1e-5 if m.alpha > 0 else ga >= -1e-6
    if lam == inf:
        assert m.kind == 'anchor_only' and m.theta == () and m.transform is None and len(gt) == 0
    else:
        assert m.kind == 'fusion'
        for j in range(2):
            stationarity = gt[j] + lam * m.theta[j]
            assert abs(stationarity) < 1e-5 if m.theta[j] > 0 else stationarity >= -1e-6


def test_shrinkage_is_monotone_in_the_penalty():
    rows, y = _rows()
    norms = [float(np.linalg.norm(A.fit(rows, y, 'stage3_raw', lam).theta)) for lam in (.01, .1, 1., inf)]
    assert all(a >= b - 1e-9 for a, b in zip(norms, norms[1:])) and norms[-1] == 0 and norms[0] > 0


def test_transforms_are_fitting_local_and_uncertain_rows_carry_no_router_evidence():
    rows, y = _rows()
    fit_rows, other = rows.iloc[:4000], rows.iloc[4000:].copy()
    m = A.fit(fit_rows, y[:4000], 'stage3_raw', .1)
    assert m.transform == A.fit_transform(A.inputs(fit_rows, 'stage3_raw'))
    before = A.score(m, other.iloc[:10])['logit']
    other.iloc[10:, other.columns.get_loc('stage1_proba')] = .999            # other target rows change nothing
    assert np.array_equal(A.score(m, other.iloc[:10])['logit'], before)
    t = A.trace(A.Lock(m, .2), rows)
    uncertain = t.route.eq('uncertain').to_numpy()
    assert (t.u_router[uncertain] == 0).all() and (t.c_router[uncertain] == 0).all()
    assert (t.u_router[~uncertain] != 0).any()


# --------------------------------------------------------------------------- the anchor-only kind (concern 2)
def test_the_anchor_only_kind_ignores_supplemental_evidence():
    rows, y = _rows()
    full = A.fit(rows, y, 'stage3_raw', inf)
    bare = rows[['stage3_raw']]
    broken = bare.assign(stage1_proba=np.nan, route='pass9', router_score=7., router_base_rate=0.)
    for block in (bare, broken):
        m = A.fit(block, y, 'stage3_raw', inf)
        assert (m.intercept, m.alpha, m.identity, m.transform) == (full.intercept, full.alpha, full.identity, None)
        assert np.array_equal(A.score(m, block)['logit'], A.score(full, rows)['logit'])
        assert tuple(A.trace(A.Lock(m, .2), block).columns) == A.FIELDS['anchor_only']
    assert A.fit_identity(broken, y, 'stage3_raw', inf) == full.identity
    no_routes = rows.assign(route='uncertain', router_score=rows.router_base_rate)  # degenerate router evidence
    with pytest.raises(A.FitFailure, match='No routed fitting rows'):
        A.fit(no_routes, y, 'stage3_raw', .1)
    assert A.fit(no_routes, y, 'stage3_raw', inf).identity == full.identity
    with pytest.raises(A.InvalidInput):
        A.fit(broken, y, 'stage3_raw', .1)                                  # the fusion kind still refuses them
    lock = A.Lock(full, .2)
    assert A.complexity(lock) == dict(terms=1, fitted_coefficients=2, fitting_local_statistics=0, inputs=1,
                                      kind='anchor_only', active_terms=1, interactions=0, selected=dict(cut=1),
                                      constants=dict(EPS=A.EPS), row_trace=dict(numeric=9, text=0, flags=1))
    fusion = A.complexity(A.Lock(A.fit(rows, y, 'stage3_raw', .1), .2))
    assert (fusion['fitted_coefficients'], fusion['fitting_local_statistics'], fusion['row_trace']) == \
        (4, 7, dict(numeric=16, text=1, flags=3))


def test_fit_identity_is_exactly_what_a_fit_consumes():
    rows, y = _rows(2000)
    anchor_only = A.fit_identity(rows, y, 'stage3_raw', inf)
    assert anchor_only == A.fit(rows, y, 'stage3_raw', inf).identity            # F reuses C's lam = inf fits
    assert anchor_only == A.fit_identity(rows.assign(stage1_proba=.5), y, 'stage3_raw', inf)
    for changed in (A.fit_identity(rows, 1 - y, 'stage3_raw', inf),
                    A.fit_identity(rows.assign(stage3_raw=rows.stage3_raw * .99), y, 'stage3_raw', inf),
                    A.fit_identity(rows.set_axis(rows.index + 1), y, 'stage3_raw', inf),
                    A.fit_identity(rows, y, 'stage3_proba', inf),
                    A.fit_identity(rows, y, 'stage3_raw', .1)):
        assert changed != anchor_only
    fusion = A.fit_identity(rows, y, 'stage3_raw', .1)
    assert fusion == A.fit(rows, y, 'stage3_raw', .1).identity
    assert fusion != A.fit_identity(rows.assign(stage1_proba=rows.stage1_proba * .99), y, 'stage3_raw', .1)
    assert fusion != A.fit_identity(rows, y, 'stage3_raw', 1.)


# --------------------------------------------------------------------------- ranking (concern 3)
def test_an_anchor_only_model_keeps_the_anchor_order_of_the_rows_it_scores():
    rows, y = _rows()
    m = A.fit(rows, y, 'stage3_raw', inf)
    r = A.ranking(m, rows)
    assert r['preserves_anchor_order'] and r['reversals'] == 0 and r['degenerate_anchor'] is False
    order = np.argsort(rows.stage3_raw.to_numpy(), kind='stable')
    assert np.all(np.diff(A.score(m, rows)['logit'][order]) > 0)
    assert average_precision_score(y, A.score(m, rows)['logit']) == average_precision_score(y, rows.stage3_raw)


def test_clip_ties_and_saturation_are_counted_not_hidden():
    rows, y = _rows(400)
    edge = rows.assign(stage3_raw=np.r_[1e-9, 2e-9, 1 - 1e-9, rows.stage3_raw.to_numpy()[3:]])
    r = A.ranking(A.fit(edge, y, 'stage3_raw', inf), edge)
    assert r['clipped'] == 3 and r['clip_ties'] == 1 and r['reversals'] == 0
    top = edge.assign(stage3_raw=np.r_[1 - 5e-5, 1 - 3e-5, edge.stage3_raw.to_numpy()[2:]])
    steep = _anchor_only(alpha=4., intercept=-2.)          # eta > 37 on the top rows: float64 p saturates to 1.0
    s = A.ranking(steep, top)
    out = A.score(steep, top)
    assert s['saturated'] >= 2 and s['reversals'] == 0 and out['logit'][0] < out['logit'][1]
    assert out['probability'][0] == out['probability'][1] == 1.          # a tie in p that eta does not have


def test_pooled_anchor_only_models_need_not_rank_rows_as_the_anchor():
    rows, y = _rows(2000)
    first, second = rows.iloc[:1000], rows.iloc[1000:]
    steep, flat = _anchor_only(2.0, -1.0), _anchor_only(0.5, -2.5)          # two partitions' outer refits
    pooled = np.r_[A.score(steep, first)['logit'], A.score(flat, second)['logit']]
    anchor = np.r_[first.stage3_raw, second.stage3_raw]
    within = [A.ranking(m, block)['reversals'] for m, block in ((steep, first), (flat, second))]
    order = np.argsort(anchor, kind='stable')
    assert within == [0, 0] and np.sum(np.diff(pooled[order]) < 0) > 0       # cross-fold reversals only
    for m, block, ys in ((steep, first, y[:1000]), (flat, second, y[1000:])):
        assert average_precision_score(ys, A.score(m, block)['logit']) == average_precision_score(ys, block.stage3_raw)
    assert average_precision_score(y, pooled) != average_precision_score(y, anchor)


def test_a_degenerate_anchor_is_flagged_kept_and_collapses_the_ranking():
    rows, y = _rows()
    inverse = rows.assign(stage3_raw=1 - rows.stage3_raw)                    # anchor opposed to the outcome
    m = A.fit(inverse, y, 'stage3_raw', inf)
    r = A.ranking(m, inverse)
    assert m.alpha == 0 and m.degenerate_anchor and r['distinct_eta'] == 1 and not r['preserves_anchor_order']
    assert abs(expit(m.intercept) - y.mean()) < 1e-6
    matched = V.matched_cut(A.score(m, inverse)['probability'], y, .65)   # a constant population submitted
    assert matched['boundary'] == 'all_positive' and V.apply_cut(A.score(m, inverse)['probability'], matched).all()
    # Degenerate inner models do not make the pooled inner OOF constant: one constant per inner model.
    inner = [_anchor_only(0., b0) for b0 in (-1.9, -2.0, -2.1)]
    folds = np.repeat(np.arange(3), 300)
    labels = np.tile(np.r_[np.ones(30), np.zeros(270)], 3).astype(int)
    block = rows.iloc[:900]
    pooled = np.concatenate([A.score(inner[k], block[folds == k])['probability'] for k in range(3)])
    chosen = V.matched_cut(pooled, labels, .6)
    assert np.unique(pooled).size == 3 and chosen['boundary'] == 'interior' and chosen['cut'] == expit(-2.0)
    for b0, called in ((-1.95, 1), (-2.05, 0)):          # a degenerate outer refit keeps the locked inner cut
        lock = A.Lock.matched(_anchor_only(0., b0), chosen)
        frame = A.trace(lock, rows.iloc[900:1200])
        replay = A.reconstruct(lock, frame, rows.iloc[900:1200])
        assert lock.cut == chosen['cut'] and frame.decision.eq(called).all() and replay['exact']


# --------------------------------------------------------------------------- locks and traces (concern 1)
def _tamper(frame, name, i=3):
    out = frame.copy()
    col = out.columns.get_loc(name)
    value = out.iat[i, col]
    if name == 'route':
        out.iat[i, col] = 'pass2' if value != 'pass2' else 'pass1'
    elif name in A.FLAGS['fusion']:
        out.iat[i, col] = not value
    elif name == 'decision':
        out.iat[i, col] = 1 - value
    elif np.isfinite(value):
        out.iat[i, col] = np.nextafter(value, np.inf)
    else:
        out.iat[i, col] = 0.
    return out


@pytest.mark.parametrize('lam, cut', [(.1, .2), (inf, .2), (.1, None), (inf, None), (.1, 0.), (inf, 1.)])
def test_every_trace_field_is_replayed_and_every_tampering_is_detected(lam, cut):
    rows, y = _rows(1200)
    lock = A.Lock(A.fit(rows, y, 'stage3_raw', lam), cut)
    frame = A.trace(lock, rows)
    assert tuple(frame.columns) == A.FIELDS[lock.model.kind]
    check = A.reconstruct(lock, frame, rows)
    assert check['exact'] and check['inputs_authenticated'] and check['cut_authenticated']
    assert check['lock'] == lock.digest and set(check['deviation'].values()) == {0.}
    assert all(check['consistency'].values()) and check['mismatched'] == []
    if cut is None:                                       # the registered all-negative boundary
        assert frame.decision.eq(0).all() and frame.cut.eq(inf).all() and np.isneginf(frame.margin).all()
    for name in A.FIELDS[lock.model.kind]:
        tampered = A.reconstruct(lock, _tamper(frame, name), rows)
        assert not tampered['exact'] and name in tampered['mismatched'], name


def test_the_cut_and_the_inputs_are_authenticated_against_the_lock_and_the_rows():
    rows, y = _rows(1200)
    model = A.fit(rows, y, 'stage3_raw', .1)
    lock, other = A.Lock(model, .2), A.Lock(model, .25)
    foreign = A.reconstruct(lock, A.trace(other, rows), rows)                # a trace made with another cut
    assert not foreign['exact'] and not foreign['cut_authenticated'] and 'cut' in foreign['mismatched']
    negative = A.reconstruct(lock, A.trace(A.Lock(model, None), rows), rows)
    assert not negative['cut_authenticated'] and {'cut', 'decision', 'margin'} <= set(negative['mismatched'])
    shifted = rows.assign(stage1_proba=rows.stage1_proba * .99)
    moved = A.reconstruct(lock, A.trace(lock, shifted), rows)                # a trace of different inputs
    assert not moved['exact'] and not moved['inputs_authenticated']
    frame = A.trace(lock, rows)
    for bad in (frame.drop(columns='margin'), frame.assign(extra=0.), frame[list(frame.columns[::-1])]):
        with pytest.raises(A.InvalidInput, match='Trace fields'):
            A.reconstruct(lock, bad, rows)
    with pytest.raises(A.InvalidInput, match='Trace rows'):
        A.reconstruct(lock, frame.iloc[1:], rows.iloc[1:].set_axis(rows.index[:-1]))
    with pytest.raises(A.InvalidInput, match='registered anchor_only trace'):
        A.reconstruct(A.Lock(A.fit(rows, y, 'stage3_raw', inf), .2), frame, rows)
    assert lock.digest != other.digest and lock.digest == A.Lock(model, .2).digest


def test_locks_keep_selected_cuts_exactly_including_saturated_ones():
    rows, y = _rows(600)
    model = A.fit(rows, y, 'stage3_raw', inf)
    for cut in (-1e-12, 1 + 1e-12, 1.5, float('nan'), inf):
        with pytest.raises(ValueError):
            A.Lock(model, cut)
    assert (A.Lock(model, 0.).cut, A.Lock(model, 1.).cut) == (0., 1.)
    steep = _anchor_only(alpha=15., intercept=-2.)          # eta > 36.74 (anchor above about 0.93): p == 1.0
    p = A.score(steep, rows)['probability']
    matched = V.matched_cut(p, (p == 1.).astype(int), .9)
    assert (p == 1.).sum() > 10 and matched['cut'] == 1.                 # matched_cut selects a saturated cut
    lock = A.Lock.matched(steep, matched)
    frame = A.trace(lock, rows)
    assert lock.cut == 1. and frame.cut.eq(1.).all() and np.isneginf(frame.margin).all()
    assert np.array_equal(frame.decision.to_numpy(), V.apply_cut(p, matched))
    assert frame.decision.sum() == (p == 1.).sum()
    assert A.reconstruct(lock, frame, rows)['exact']
    everything = A.trace(A.Lock(steep, 0.), rows)
    assert everything.decision.eq(1).all() and np.isposinf(everything.margin).all()
    with pytest.raises(ValueError, match='infeasible'):
        A.Lock.matched(model, dict(status='infeasible', cut=None))
    assert A.Lock.matched(model, dict(status='attained', cut=None)).threshold == inf
    assert A.Lock.matched(model, V.matched_cut(A.score(model, rows)['probability'], y, .65)).cut is not None


@pytest.mark.parametrize('change, message', [
    (lambda r: r.assign(stage1_proba=np.r_[np.nan, r.stage1_proba.to_numpy()[1:]]), 'stage1_proba'),
    (lambda r: r.assign(stage3_raw=np.r_[1.2, r.stage3_raw.to_numpy()[1:]]), 'stage3_raw'),
    (lambda r: r.assign(route=np.r_[['pass3'], r.route.to_numpy()[1:]]), 'routing state'),
    (lambda r: r.assign(router_base_rate=0.), 'strictly inside'),
    (lambda r: r.drop(columns='router_score'), 'Missing columns'),
    (lambda r: r.assign(router_score=np.where(r.route.eq('pass2'), .01, r.router_score)), 'rule'),
])
def test_invalid_inputs_are_refused_not_imputed(change, message):
    rows, y = _rows(600)
    m = A.fit(rows, y, 'stage3_raw', .1)
    with pytest.raises(A.InvalidInput, match=message):
        A.score(m, change(rows))


def test_boundary_scores_are_clipped_flagged_and_finite():
    rows, y = _rows(600)
    m = A.fit(rows, y, 'stage3_raw', .1)
    edge = rows.assign(stage3_raw=np.r_[0., 1., rows.stage3_raw.to_numpy()[2:]])
    out = A.score(m, edge)
    assert np.isfinite(out['logit']).all() and out['flags']['anchor_clipped'][:2].all()
    assert not out['flags']['anchor_clipped'][2:].any()
    with pytest.raises(A.FitFailure):
        A.fit(rows, np.zeros(len(rows), int), 'stage3_raw', .1)
    with pytest.raises(ValueError):
        A.fit(rows, y, 'stage3_raw', 0.)


def test_matched_decisions_do_not_depend_on_the_monotone_link():
    rows, y = _rows()
    m = A.fit(rows.iloc[:4000], y[:4000], 'stage3_raw', .1)
    inner, outer = A.score(m, rows.iloc[:4000]), A.score(m, rows.iloc[4000:])
    on_p = V.matched_cut(inner['probability'], y[:4000], .65)
    on_eta = V.matched_cut(inner['logit'], y[:4000], .65)
    assert on_p['status'] == on_eta['status'] == 'attained' and on_p['called'] == on_eta['called']
    assert np.array_equal(V.apply_cut(outer['probability'], on_p), V.apply_cut(outer['logit'], on_eta))


def test_a_hard_selector_has_only_a_degenerate_two_level_ap():
    rng = np.random.default_rng(3)
    y = (rng.random(3000) < .12).astype(int)
    d = np.where(y == 1, rng.random(3000) < .6, rng.random(3000) < .1).astype(int)
    recall, precision = d[y == 1].mean(), y[d == 1].mean()
    assert np.isclose(average_precision_score(y, d), recall * precision + (1 - recall) * y.mean())


# --------------------------------------------------------------------------- raw Stage 3 contract fixtures
def test_the_serving_model_raw_path_is_the_preimage_of_the_calibrated_path():
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import FunctionTransformer
    from shared.stage3.calibration import Stage3Calibrator
    from shared.stage3.estimator import Stage3ServingModel
    rng = np.random.default_rng(1)
    X = pd.DataFrame(dict(f1=rng.normal(size=400), f2=rng.normal(size=400)))
    y = (rng.random(400) < expit(X.f1 - .5)).astype(int)
    model = LogisticRegression(class_weight='balanced').fit(X, y)
    calibrator = IsotonicRegression(out_of_bounds='clip').fit(model.predict_proba(X)[:, 1], y)
    serving = Stage3ServingModel(FunctionTransformer(), FunctionTransformer(), model, calibrator, False, ['f1', 'f2'])
    raw = serving.predict_proba_raw(X)
    assert np.array_equal(raw, model.predict_proba(X)[:, 1])
    assert np.array_equal(serving.predict_proba_calibrated(X), Stage3Calibrator._apply(calibrator, raw))
    assert not np.array_equal(serving.predict_proba_calibrated(X), raw)
    assert len(np.unique(serving.predict_proba_calibrated(X))) < len(np.unique(raw))   # isotonic ties


def test_an_ebm_raw_logit_is_its_additive_score():
    interpret = pytest.importorskip('interpret.glassbox')
    rng = np.random.default_rng(2)
    X = pd.DataFrame(dict(a=rng.normal(size=500), b=rng.normal(size=500), c=rng.integers(0, 3, 500).astype(float)))
    y = (rng.random(500) < expit(X.a - .5 * X.b)).astype(int)
    ebm = interpret.ExplainableBoostingClassifier(interactions=1, outer_bags=2, inner_bags=0, max_rounds=60,
                                                  random_state=0, n_jobs=1).fit(X, y)
    additive = np.asarray(ebm.intercept_, float).ravel()[0] + ebm.eval_terms(X).sum(axis=1)
    assert np.max(np.abs(logit(ebm.predict_proba(X)[:, 1]) - additive)) < 1e-9


# --------------------------------------------------------------------------- the registration
def test_registration_is_pinned_and_a_changed_copy_is_refused(tmp_path):
    p = P.registration()
    assert (p['id'], p['version']) == (P.ID, P.VERSION) and P.REGISTRATION_SHA256 != S.SUPPLEMENT_SHA256
    changed = json.loads(P.REGISTRATION.read_text(encoding='utf-8'))
    changed['budget']['caps']['glass'] = 151
    path = tmp_path / 'predictive_arbitration_v1.json'
    path.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(ValueError, match='register a new version'):
        P.registration(path)


def test_check_authenticates_the_accepted_records_without_opening_artifacts_or_archives(monkeypatch):
    import joblib

    def refuse(*args, **kwargs):
        raise AssertionError('Step 3A opened an artifact or archive')
    monkeypatch.setattr(np, 'load', refuse)
    monkeypatch.setattr(joblib, 'load', refuse)
    monkeypatch.setattr(pd, 'read_pickle', refuse)
    out = P.check()
    assert out['parents']['step2a'] == dict(S.STEP2A) and out['parents']['step2b'] == P.STEP2B
    assert out['population']['stage_io_split_fingerprint'] == 'd6cddadc3439'
    assert {k: out['population'][k] for k in V.EXPECTED} == V.EXPECTED
    assert out['fits'] == P.FITS and out['fits']['test_rows_read'] == 0
    assert out['eligibility']['glass']['used'] == ['R2_alternative_fusion', 'R4_raw_stage3_evidence']
    assert out['eligibility']['blackbox']['used'] == ['R2_alternative_fusion']
    assert out['eligibility']['blackbox']['stopped'] == ['R4_raw_stage3_evidence', 'R5_residual_correction',
                                                         'R6_independent_reliability']
    assert out['raw_contract']['arms'] == ['glass']
    assert out['raw_contract']['bound']['glass.stage3_raw'].startswith('aede9291')
    assert [len(t['T_k']) for t in out['targets'].values()] == [5, 5]
    assert out['chains']['chains']['glass.A.ap'] == ['C vs F', 'C vs S*_AP', 'C vs A0']
    assert out['chains']['carry'] == ['C', 'B'] and out['constants']['row_trace'] == dict(anchor_only=9, fusion=16)


def test_the_record_is_deterministic(body):
    assert V.records.content_digest(body) == V.records.content_digest(P.check())


def test_eligibility_refuses_stopped_directions_changed_dispositions_and_added_blocks():
    p = P.registration()
    summary = S.summary(P.STEP2B['run'])
    P.eligibility(p, summary)

    def refused(mutate, table=None, match=''):
        q = copy.deepcopy(p)
        t = copy.deepcopy(summary)
        mutate(q) if table is None else table(t)
        with pytest.raises(ValueError, match=match):
            P.eligibility(q, t)

    refused(lambda q: q['components']['blackbox']['C']['directions'].append('R4_raw_stage3_evidence'),
            match='does not advance')
    refused(lambda q: q['components']['blackbox']['C'].update(anchor='stage3_raw'), match='stage3_raw used')
    refused(lambda q: q['simple_reference']['members']['blackbox'].append('stage3_raw'), match='stage3_raw used')
    refused(lambda q: q['dispositions']['glass'].update(R5_residual_correction='stop'), match='dispositions')
    refused(lambda q: q['evidence']['blocks']['blackbox']['added'].append('stage3_raw'), match='added evidence')
    refused(lambda q: q['components']['blackbox']['C']['gaps'].append('G2'), match='gap G2')
    refused(None, table=lambda t: t['arms']['glass']['directions'].update(R4_raw_stage3_evidence='stop'),
            match='dispositions')


def test_fit_tree_is_exact_capped_and_recomputed_from_its_components():
    p = P.registration()
    tree = P.fit_tree(p)
    assert (tree['glass']['total'], tree['blackbox']['total']) == (90, 70)
    assert tree['glass']['C'] == dict(inner=60, outer=5, total=65) and tree['glass']['A0']['total'] == 20
    assert tree['glass']['F'] == dict(inner=0, outer=5, total=5, cache_hits=15)
    assert tree['glass']['stage3_research_control'] == tree['blackbox']['calibration'] == dict(total=0)
    rows = P.accounting(p, tree)
    assert [r['total'] for r in rows if r['component'] == 'total'] == [90, 70]
    over = copy.deepcopy(p)
    over['components']['glass']['A0'].update(specs='candidate_space', inner=dict(per_spec=3, specs=4))
    with pytest.raises(ValueError):
        P.fit_tree(over)
    capped = copy.deepcopy(p)
    capped['budget']['caps']['blackbox'] = 69
    with pytest.raises(ValueError, match='exceed the cap'):
        P.fit_tree(capped)


def test_registered_constants_inputs_and_counts_are_the_executed_code():
    p = P.registration()
    assert P.constants(p)['lam'] == ['inf', '1.0', '0.1', '0.01']
    for path, value in ((('procedure', 'candidate_space', 'lam'), ['inf', 1.0, 0.1]),
                        (('procedure', 'transforms', 'EPS'), 1e-5),
                        (('procedure', 'estimation', 'solver', 'maxiter'), 400),
                        (('family', 'm'), 6),
                        (('components', 'glass', 'F', 'inputs'), ['stage3_raw', 'stage1_proba']),
                        (('components', 'blackbox', 'F', 'kind'), 'fusion'),
                        (('traceability', 'glass', 'row_trace', 'anchor_only', 'numeric'), 16),
                        (('traceability', 'glass', 'model_quantities', 'kinds', 'anchor_only',
                          'fitting_local_statistics'), 7)):
        q = copy.deepcopy(p)
        node = q
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with pytest.raises(ValueError):
            P.constants(q)


def test_companion_chains_put_F_first_and_add_no_promotion_opportunity():
    p = P.registration()
    assert P.chains(p)['chains']['blackbox.A.loss'] == ['C vs F', 'C vs S*_L']
    for mutate in (lambda q: q['family']['chains'].update({'glass.A.ap': ['C vs S*_AP', 'C vs F', 'C vs A0']}),
                   lambda q: q['family']['chains'].update({'blackbox.A.ap': ['C vs F', 'C vs S*_AP', 'C vs A0']}),
                   lambda q: q['family']['chains'].update({'glass.B.ap': ['C vs F']}),
                   lambda q: q['family']['chains'].pop('blackbox.B.loss'),
                   lambda q: q['family']['labels']['added_stage4_value'].update(requires=['C vs S*']),
                   lambda q: q['carry'].update(candidates=['C', 'B', 'F']),
                   lambda q: q['family']['labels']['new_evidence'].update(tested_after=['route A slot']),
                   lambda q: q['family']['chains'].update({'glass.A.loss': ['C vs A0', 'C vs F', 'C vs S*_L']})):
        q = copy.deepcopy(p)
        mutate(q)
        with pytest.raises(ValueError):
            P.chains(q)


def test_register_writes_one_record_that_verifies_and_detects_changes(tmp_path):
    run_id, digest = P.register(root=tmp_path)
    saved = P.verify(run_id, root=tmp_path)
    assert run_id.startswith('c3_') and saved['content_sha256'] == digest and saved['run']['commit'] == 3
    assert sorted(p.name for p in (tmp_path / run_id).iterdir()) == ['predictive_registration.json',
                                                                       'predictive_registration.json.sha256']
    with pytest.raises(V.records.RecordError, match='used once'):
        V.records.start_run(commit=3, seeds={}, root=tmp_path, run_id=run_id)
    path = tmp_path / run_id / 'predictive_registration.json'
    path.write_text(path.read_text(encoding='utf-8').replace('"m": 8', '"m": 9'), encoding='utf-8')
    with pytest.raises(V.records.RecordError, match='sidecar'):
        P.verify(run_id, root=tmp_path)
    changed = P.check()
    changed['family']['m'] = 9
    other = V.records.start_run(commit=3, seeds={}, root=tmp_path, run_id='c3_20990101_000000', code_files=())
    V.records.write_run_record(other, P.NAME, changed)
    with pytest.raises(ValueError, match='differs from its registration or parents'):
        P.verify(other.run_id, root=tmp_path)
