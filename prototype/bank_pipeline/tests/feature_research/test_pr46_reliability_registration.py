"""PR 46 Commit 4, Step 4A: reliability target, estimators, call lineage and subfits, review policy, registration and
contract.

Synthetic and fixture tests only. The registration tests read the accepted, tracked Step 2A, 2B, 3A and 3B records;
the raw-contract test builds its own fixture artifact. No model artifact, prediction archive or test row is opened.
"""
import copy
import inspect
import json
from fractions import Fraction
from io import BytesIO
from math import inf
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from feature_research import reliability_registration as RG
from feature_research import review_reliability as RR
from feature_research import stage_value as S
from feature_research import stage_value_inputs as V
from feature_research.linear_arbiter import FitFailure


# --------------------------------------------------------------------------- synthetic partitions
def _partition(n=9000, seed=0, router=0.):
    """Rows like one fitting partition: a class-weighted raw score, labels, router states, three inner folds and their
    halves, the sealed reference's inner decisions, and the formula and Meta inputs (router scores that are GLASS rule
    blends of the base rate, as the formula requires). ``router`` adds route information beyond the score."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    route = rng.choice(np.array(RR.STATES), size=n, p=[.35, .2, .45])
    shift = router * np.where(route == 'pass1', -1., np.where(route == 'pass2', 1., 0.))
    y = (rng.random(n) < expit(-2.3 + 1.2 * z + shift)).astype(int)
    raw = expit(-.2 + 1.3 * z + .4 * rng.normal(size=n))
    inner = np.tile([0, 1, 2], n // 3 + 1)[:n]
    rng.shuffle(inner)
    ref_d = (expit(-.3 + 1.2 * z + .6 * rng.normal(size=n)) >= .45).astype(int)
    base, rate = np.full(n, .11), expit(z + rng.normal(size=n))
    frame = pd.DataFrame(dict(y=y, stage1_proba=expit(z + .8 * rng.normal(size=n) - 1.5),
                              stage3_proba=expit(z + .6 * rng.normal(size=n) - 1.5),
                              router_score=np.where(route == 'pass1', rate * base,
                                                    np.where(route == 'pass2', base + rate * (1 - base), base)),
                              route=route, router_base_rate=base), index=np.arange(n) + 100_000)
    return dict(raw=raw, y=y, z=z, route=route, inner=inner, halves=RR.half_folds(y, inner), ref_d=ref_d,
                frame=frame)


def _toy(z, y):
    """A stand-in reference subfit with the formula's lineage: a recall-0.70 cut on ``z`` among the training rows'
    positives only, scoring any other rows. Like ``meta_subfit`` it returns a ranking in [0, 1], the decision at 0.5
    and the scored rows (positions). No training positive is a registered fit failure."""
    def subfit(train):
        if not np.any(train & (y == 1)):
            raise FitFailure('no training positives')
        cut = np.quantile(z[train & (y == 1)], .3)

        def predict(rows):
            ranking = expit(z[rows] - cut)
            return dict(ranking=ranking, decision=(ranking >= .5).astype(np.int8), rows=np.flatnonzero(rows))
        return predict
    return subfit


def _sealed(subfit, inner):
    """Sealed-style inner OOF outputs: each fold scored by the subfit fitted on the two other folds."""
    ranking, decision = np.zeros(len(inner)), np.zeros(len(inner), np.int8)
    for j in range(3):
        out = subfit(inner != j)(inner == j)
        ranking[inner == j], decision[inner == j] = out['ranking'], out['decision']
    return ranking, decision


META = dict(params=dict(learning_rate=.1, max_depth=2, min_child_weight=1., n_estimators=20, reg_alpha=0.,
                        reg_lambda=1., subsample=1.), cut=.5)


def _fitted(part, kappa=10.):
    calls = RR.glass_calls(part['raw'], part['y'], part['inner'], part['halves'], _toy(part['z'], part['y']))
    d = calls['outer']
    e = (part['y'] != d).astype(int)
    control = RR.fit_control(part['raw'], d, e)
    regions = RR.fit_regions(control, part['raw'], d, e, part['route'], kappa)
    return calls, d, e, control, regions


@pytest.fixture(scope='module')
def part():
    return _partition()


@pytest.fixture(scope='module')
def body():
    return RG.check()


# --------------------------------------------------------------------------- target and probability semantics
def test_error_and_positive_probabilities_are_inverse_and_their_proper_scores_coincide():
    rng = np.random.default_rng(1)
    p, d, y = rng.uniform(.01, .99, 500), rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    q = RR.error_probability(p, d)
    assert np.allclose(RR.positive_probability(q, d), p, rtol=0, atol=1e-15)        # 1 - (1 - p) rounds
    assert np.array_equal(q, np.where(d == 1, 1 - p, p))
    e = (y != d).astype(int)
    assert np.allclose((q - e) ** 2, (p - y) ** 2, atol=1e-15)                   # Brier, row by row
    assert np.isclose(RR.log_loss(e, logit(q)), RR.log_loss(y, logit(p)), atol=1e-12)


def test_expected_costs_and_review_loss_match_their_definitions_for_every_scenario():
    q, d = np.array([.1, .9, .3, .6]), np.array([0, 1, 0, 1])
    for name, (s, t) in RR.REVIEWERS.items():
        for c in RR.REVIEW_COSTS:
            out = RR.expected(q, d, c, (s, t))
            p = np.where(d == 1, 1 - q, q)
            assert np.allclose(out['p'], p) and np.allclose(out['auto'], np.where(d == 1, q, 2 * q))
            assert np.allclose(out['review'], c + 2 * p * (1 - s) + (1 - p) * (1 - t))
            # the decision-time expectation is the mean realized loss over y ~ Bernoulli(p)
            for i in range(len(q)):
                reviewed = [RR.row_loss([yy], [d[i]], [True], c, (s, t))[0] for yy in (0, 1)]
                kept = [RR.row_loss([yy], [d[i]], [False], c, (s, t))[0] for yy in (0, 1)]
                assert np.isclose(out['review'][i], (1 - p[i]) * reviewed[0] + p[i] * reviewed[1])
                assert np.isclose(out['auto'][i], (1 - p[i]) * kept[0] + p[i] * kept[1])


def test_the_perfect_reviewer_is_the_pr45_loss_and_benefit_rises_with_q_in_each_issued_class():
    y, d = np.array([1, 0, 1, 0, 1, 0]), np.array([1, 1, 0, 0, 1, 0])
    review = np.array([False, False, False, False, True, True])
    assert np.array_equal(RR.row_loss(y, d, review), [0, 1, 2, 0, .25, .25])
    assert np.array_equal(RR.row_loss(y, d, review), S.row_loss(y, d, ~review))
    grid = np.linspace(.001, .999, 200)
    for scenario in RR.REVIEWERS.values():
        for c in (0, 1):
            benefit = RR.expected(grid, np.full(200, c), RR.PRIMARY_COST, scenario)['benefit']
            assert np.all(np.diff(benefit) > 0)


def test_effective_recall_excludes_reviewed_positives_and_review_inclusive_recall_is_a_scenario():
    y = np.array([1, 1, 1, 1, 0, 0])
    d = np.array([1, 1, 0, 0, 1, 0])
    review = np.array([True, False, True, False, False, False])
    assert RR.effective_recall(y, d, review) == .25                              # one issued TP of four positives
    assert RR.review_inclusive_recall(y, d, review, 1.) == .75
    assert RR.review_inclusive_recall(y, d, review, .8) == pytest.approx((1 + .8 * 2) / 4)
    assert np.array_equal(RR.auto_reject(d, review), [0, 1, 0, 0, 1, 0])
    assert RR.effective_recall(y, RR.auto_reject(d, review), np.zeros(6, bool)) == .25


# --------------------------------------------------------------------------- estimators
def test_the_control_is_an_issued_class_calibration_monotone_in_the_score(part):
    _, d, e, control, _ = _fitted(part)
    x, _ = RR.score_logit(part['raw'])
    est = RR.predict(control, part['raw'], d)
    for c in RR.ISSUED:
        at = d == c
        a, b = control.coef[str(c)]
        m = expit(a + b * x[at])
        grad = np.array([np.sum(e[at] - m), np.sum((e[at] - m) * x[at])])
        assert np.max(np.abs(grad)) < 1e-6 * at.sum()                            # first-order conditions
        assert RR.SIGNS[c] * b > 0
        order = np.argsort(part['raw'][at])
        q = est['q'][at][order]
        assert np.all(np.diff(q) <= 0) if c == 1 else np.all(np.diff(q) >= 0)    # the classifier's own ordering
    assert np.array_equal(est['p'], np.where(d == 1, 1 - est['q'], est['q']))


def test_the_control_refuses_single_outcome_classes_and_a_wrong_slope_sign():
    rng = np.random.default_rng(3)
    s = rng.uniform(.05, .95, 400)
    d = (s >= .5).astype(int)
    with pytest.raises(RR.FitFailure, match='only errors or only correct'):
        RR.fit_control(s, d, np.where(d == 1, 1, rng.integers(0, 2, 400)))
    wrong = (rng.random(400) < np.where(d == 1, s, 1 - s)).astype(int)            # errors grow away from the cut
    with pytest.raises(RR.FitFailure, match='wrong sign'):
        RR.fit_control(s, d, wrong)


def test_regions_nest_the_control_shrink_towards_it_and_meet_their_first_order_conditions(part):
    calls, d, e, control, regions = _fitted(_partition(router=.6), kappa=10.)
    raw, route = _partition(router=.6)['raw'], _partition(router=.6)['route']
    same = RR.fit_regions(control, raw, d, e, route, inf)
    assert same.cells == {} and np.array_equal(RR.predict(control, raw, d, route, same)['eta'],
                                               RR.predict(control, raw, d)['eta'])
    x, _ = RR.score_logit(raw)
    eta0 = RR.predict(control, raw, d)['eta']
    strong = RR.fit_regions(control, raw, d, e, route, 100.)
    for key, cell in regions.cells.items():
        at = RR._cell(d, route) == key
        assert cell['supported']
        m = expit(eta0[at] + cell['delta'])
        assert abs(np.sum(e[at] - m) - 10. * cell['delta']) < 1e-6                # penalized score equation
        assert abs(strong.cells[key]['delta']) <= abs(cell['delta']) + 1e-12      # more shrinkage, smaller offset
    assert abs(regions.cells['0|pass2']['delta']) > .05                           # the injected router effect
    est = RR.predict(control, raw, d, route, regions)
    assert np.array_equal(est['eta'], est['c_control'] + est['delta'])
    other = RR.fit_control(raw[::-1], d[::-1], e[::-1])
    with pytest.raises(RR.InvalidInput, match='another control'):
        RR.predict(other, raw, d, route, regions)


def test_unsupported_cells_keep_the_control_and_are_flagged(part):
    _, d, e, control, _ = _fitted(part)
    route = part['route'].copy()
    issued_positive_pass1 = np.flatnonzero((d == 1) & (route == 'pass1'))
    route[(d == 1) & (route == 'pass1')] = 'uncertain'
    route[issued_positive_pass1[:12]] = 'pass1'                                   # fewer than 30 rows
    regions = RR.fit_regions(control, part['raw'], d, e, route, 10.)
    cell = regions.cells['1|pass1']
    assert cell['rows'] == 12 and not cell['supported'] and cell['delta'] == 0.
    est = RR.predict(control, part['raw'], d, route, regions)
    flagged = RR._cell(d, route) == '1|pass1'
    assert np.array_equal(est['region_fallback'], flagged) and np.all(est['delta'][flagged] == 0)
    assert S.supported_cell(30, 5) and not S.supported_cell(29, 5) and not S.supported_cell(30, 4)


@pytest.mark.parametrize('change, message', [
    (lambda a: a.update(raw=np.r_[a['raw'][:-1], 1.2]), 'in \\[0, 1\\]'),
    (lambda a: a.update(raw=np.r_[a['raw'][:-1], np.nan]), 'finite'),
    (lambda a: a.update(route=np.append(a['route'][:-1], 'pass3')), 'route'),
    (lambda a: a.update(d=np.r_[a['d'][:-1], 2]), '0/1'),
    (lambda a: a.update(route=a['route'][:-1]), 'route'),
])
def test_invalid_inputs_are_refused_not_imputed(part, change, message):
    _, d, e, control, regions = _fitted(part)
    a = dict(raw=part['raw'].copy(), route=part['route'].copy(), d=d.copy())
    change(a)
    with pytest.raises(RR.InvalidInput, match=message):
        RR.predict(control, a['raw'], a['d'], a['route'], regions)


def test_boundary_scores_are_clipped_flagged_and_finite():
    x, clipped = RR.score_logit([0., 1e-9, .5, 1 - 1e-9, 1.])
    assert np.isfinite(x).all() and clipped.tolist() == [True, True, False, True, True]
    assert x[0] == x[1] == logit(RR.EPS) and x[2] == 0.


def test_kappa_selection_uses_inner_log_loss_and_prefers_the_control_on_ties():
    e = np.array([0, 1, 1, 0])
    eta = logit(np.array([.2, .7, .6, .3]))
    choice, losses = RR.select_kappa(e, {inf: eta, 100.: eta.copy(), 10.: eta + 1e-15})
    assert choice == inf and set(losses) == {inf, 100., 10.}
    better = eta + np.array([-.1, .1, .1, -.1])
    assert RR.select_kappa(e, {inf: eta, 100.: better, 10.: better})[0] == 100.
    assert RR.select_kappa(e, {100.: better})[0] == 100. and RR.select_kappa(e, {}) == (None, {})


def test_fit_identity_is_exactly_what_a_fit_consumes(part):
    _, d, e, control, _ = _fitted(part)
    x, _ = RR.score_logit(part['raw'])
    ids = np.arange(len(d))
    base = RR.fit_identity('regions', ids, e, x, d, part['route'], 10., control.identity)
    assert base == RR.fit_identity('regions', ids.copy(), e.copy(), x.copy(), d.copy(), part['route'].copy(), 10.,
                                   control.identity)
    for changed in (dict(kappa=100.), dict(anchor='other'), dict(e=np.r_[1 - e[0], e[1:]]),
                    dict(rows=ids[::-1])):
        args = dict(rows=ids, e=e, x=x, d=d, route=part['route'], kappa=10., anchor=control.identity)
        args.update(changed)
        assert RR.fit_identity('regions', args['rows'], args['e'], args['x'], args['d'], args['route'],
                               args['kappa'], args['anchor']) != base
    assert RR.fit_regions(control, part['raw'], d, e, part['route'], inf).identity != control.identity


# --------------------------------------------------------------------------- classifier-call lineage
def test_the_accepted_outer_cut_keeps_the_sealed_target(part):
    everything = np.ones(len(part['y']), bool)
    target = RR.recall_target(part['ref_d'], part['y'], everything)
    assert RR.matched_on(part['raw'], part['y'], part['ref_d'], everything) == dict(
        V.matched_cut(part['raw'], part['y'], target), rows=len(part['y']))


def _flip(y, inner, folds):
    out = y.copy()
    out[np.isin(inner, folds)] = 1 - out[np.isin(inner, folds)]
    return out


def _isolated(base, again, inner, x):
    """Every call (or score) whose own fold or validation fold is x is unchanged."""
    def same(a, b):
        return np.array_equal(a, b, equal_nan=np.asarray(a).dtype.kind == 'f')
    assert same(again['outer'][inner == x], base['outer'][inner == x])                        # own fold
    assert same(again['inner'][x], base['inner'][x])                                            # validation fold
    for v in set(range(3)) - {x}:
        assert same(again['inner'][v][inner == x], base['inner'][v][inner == x])                # own fold, inner level


def test_glass_calls_are_isolated_through_the_complete_formula_construction(part):
    """Complete new-layer isolation with the registered formula procedure: every label of fold x flipped at once (in
    the matched cuts, the targets and the formula subfits) leaves every call whose own fold or validation fold is x
    unchanged, while the calls that fold x legitimately informs do change."""
    raw, inner, halves, frame = part['raw'], part['inner'], part['halves'], part['frame']

    def calls(y):
        return RR.glass_calls(raw, y, inner, halves, RR.formula_subfit(frame.assign(y=y)))

    base = calls(part['y'])
    assert sorted(base['subfits']) == sorted([f'single.{x}' for x in range(3)] +
                                             [f'half.{b}.{h}' for b in range(3) for h in (0, 1)])
    assert all(r['status'] == 'attained' for level in base['receipts'].values() for r in level.values())
    for x in range(3):
        again = calls(_flip(part['y'], inner, [x]))
        _isolated(base, again, inner, x)
        assert not np.array_equal(again['outer'][inner != x], base['outer'][inner != x])


def test_opaque_inner_calls_are_isolated_through_fixed_configuration_meta_subfits(part):
    """Subfit isolation with the registered Meta procedure at a fixed configuration, for rankings and decisions alike:
    sealed pairs come from subfits on the two other folds and inner-training pairs from single-fold subfits, so
    flipping fold x's labels leaves every call and every score whose own fold or validation fold is x unchanged. No
    proposal or cut is re-selected, and every score pairs with its call at the locked cut."""
    inner, frame, index = part['inner'], part['frame'], part['frame'].index.to_numpy()

    def calls(y):
        subfit = RR.meta_subfit(frame.assign(y=y), META)
        return RR.blackbox_calls(*_sealed(subfit, inner), inner, subfit, META['cut'], index)

    def scores(c):
        return dict(outer=c['scores']['outer'], inner=c['scores']['inner'])

    base = calls(part['y'])
    assert sorted(base['subfits']) == ['single.0', 'single.1', 'single.2']
    for v in range(3):
        used = base['inner'][v] >= 0
        assert np.array_equal(used, np.isfinite(base['scores']['inner'][v])) and np.array_equal(used, inner != v)
        assert np.array_equal(base['inner'][v][used], (base['scores']['inner'][v][used] >= .5).astype(np.int8))
    assert np.array_equal(base['outer'], (base['scores']['outer'] >= .5).astype(np.int8))
    for x in range(3):
        again = calls(_flip(part['y'], inner, [x]))
        _isolated(base, again, inner, x)
        _isolated(scores(base), scores(again), inner, x)
        third = [v for v in range(3) if v != x]
        for got, was in ((again['inner'], base['inner']), (again['scores']['inner'], base['scores']['inner'])):
            assert any(not np.array_equal(got[v][inner == 3 - x - v], was[v][inner == 3 - x - v]) for v in third)


def test_registered_lineage_exposure_matches_the_construction_by_channel(part):
    """Every registered exposure row, by perturbation: flipping a role's labels through one channel changes the called
    fold's calls exactly when the row lists that role for that channel. Direct channel: the labels the construction
    reads itself, subfits fixed. Reference channel: the subfits refitted, direct labels fixed."""
    rows = RG.registration()['lineage']['exposure']['rows']
    levels = ('outer_training', 'inner_training', 'inner_validation')
    assert sorted((r['arm'], r['level']) for r in rows) == sorted((a, lv) for a in ('glass', 'blackbox')
                                                                  for lv in levels)
    raw, y, inner, halves, z = part['raw'], part['y'], part['inner'], part['halves'], part['z']

    def observed(r, called, v, direct_y, ref_y):
        subfit = _toy(z, ref_y)
        if r['arm'] == 'blackbox':                       # OPAQUE reads no label itself; its subfits make the calls
            got = RR.blackbox_calls(*_sealed(subfit, inner), inner, subfit, .5, np.arange(len(y)))
            pick = (lambda c: c['inner'][v]) if r['level'] == 'inner_training' else (lambda c: c['outer'])
            return np.r_[pick(got), pick(got['scores'])][np.r_[inner, inner] == called]     # calls and scores
        got = RR.glass_calls(raw, direct_y, inner, halves, subfit)
        return (got['inner'][v] if r['level'] == 'inner_training' else got['outer'])[inner == called]

    def assignments(level):
        if level == 'inner_training':
            return [dict(v=v, a=a, b=3 - a - v) for v in range(3) for a in range(3) if a != v]
        key = 'j' if level == 'outer_training' else 'v'
        return [{key: f, 'o': [g for g in range(3) if g != f]} for f in range(3)]

    for r in rows:
        for roles in assignments(r['level']):
            called, v = roles[r['called']], roles.get('v')
            before = observed(r, called, v, y, y)
            for role, folds in roles.items():
                direct = observed(r, called, v, _flip(y, inner, folds), y)
                refit = observed(r, called, v, y, _flip(y, inner, folds))
                assert (not np.array_equal(direct, before)) == (role in r['direct']), (r, role, 'direct')
                assert (not np.array_equal(refit, before)) == (role in r['reference']), (r, role, 'reference')
    assert all(r['called'] not in r['direct'] + r['reference'] and
               (r['validation'] is None or r['validation'] not in r['direct'] + r['reference']) for r in rows)


def test_the_subfit_plan_is_registered_shared_and_never_scores_its_own_rows(part):
    inner, halves = part['inner'], part['halves']
    for arm in ('glass', 'blackbox'):
        plan, roles = RR.subfit_plan(arm, inner, halves if arm == 'glass' else None), {}
        for key, (train, scored) in plan.items():
            roles[key.split('.')[0]] = roles.get(key.split('.')[0], 0) + 1
            assert train.any() and scored.any() and not np.any(train & scored), key
        assert roles == RR.SUBFITS[arm]
    fitted, scored = [], []

    def counting(train):
        fitted.append(int(train.sum()))
        predict = _toy(part['z'], part['y'])(train)

        def score(rows):
            scored.append(rows.copy())
            return predict(rows)
        return score

    RR.glass_calls(part['raw'], part['y'], inner, halves, counting)
    assert len(fitted) == len(scored) == RR.SUBFITS['glass']['single'] + RR.SUBFITS['glass']['half']   # once each
    fitted.clear(), scored.clear()
    sealed = _sealed(_toy(part['z'], part['y']), inner)
    got = RR.blackbox_calls(*sealed, inner, counting, .5, np.arange(len(inner)))
    assert len(fitted) == len(scored) == RR.SUBFITS['blackbox']['single']       # rankings cost no fit or scoring
    toy = _toy(part['z'], part['y'])
    for v in range(3):                                         # the scores are the cached outputs of the call subfits
        for a in set(range(3)) - {v}:
            out = toy(inner == 3 - a - v)(inner == a)
            assert np.array_equal(got['scores']['inner'][v][inner == a], out['ranking'])
            assert np.array_equal(got['inner'][v][inner == a], out['decision'])
    with pytest.raises(RR.InvalidInput, match='half 0 or 1'):
        RR.subfit_plan('glass', inner, np.full(len(inner), 2))


def test_half_folds_are_deterministic_stratified_halves_of_each_inner_fold(part):
    halves = RR.half_folds(part['y'], part['inner'])
    assert np.array_equal(halves, part['halves']) and np.isin(halves, (0, 1)).all()
    for b in range(3):
        at = part['inner'] == b
        n0, n1 = (int(np.sum(at & (halves == h))) for h in (0, 1))
        p0, p1 = (int(np.sum(at & (halves == h) & (part['y'] == 1))) for h in (0, 1))
        assert abs(n0 - n1) <= 2 and abs(p0 - p1) <= 1


def test_the_reproduction_gate_requires_the_sealed_predictions_and_configurations(part):
    inner, frame = part['inner'], part['frame']
    formula = RR.formula_subfit(frame)
    sealed = {c: np.zeros((len(inner), 3)) if c == 'terms' else np.zeros(len(inner))
              for c in ('decision', 'ranking', 'confidence', 'terms')}
    configurations = {}
    for j in range(3):
        predict = formula(inner != j)
        configurations[j] = predict.configuration
        for c, v in predict(inner == j).items():
            sealed[c][inner == j] = v
    ok = RR.reproduce(formula, sealed, inner, 'glass', configurations)
    assert ok['passed'] and ok['tolerance'] == 1e-12 and ok['exact'] == ['decision']
    assert all(f['configuration']['max_abs_difference'] == 0. for f in ok['folds'].values())
    first = np.flatnonzero(inner == 1)[0]
    for column, value in (('ranking', sealed['ranking'][first] + 1e-9), ('decision', 1 - sealed['decision'][first])):
        tampered = {c: v.copy() for c, v in sealed.items()}
        tampered[column][first] = value
        bad = RR.reproduce(formula, tampered, inner, 'glass', configurations)
        assert not bad['passed'] and not bad['folds']['1']['columns'][column]['passed']
        assert bad['folds']['0']['columns'][column]['passed']
    shifted = {j: dict(c, lr=c['lr'] + 1e-9) for j, c in configurations.items()}
    assert not RR.reproduce(formula, sealed, inner, 'glass', shifted)['passed']
    for malformed in ({j: {} for j in range(3)}, {j: dict(c, weights={}) for j, c in configurations.items()}):
        assert not RR.reproduce(formula, sealed, inner, 'glass', malformed)['passed']      # fails, never raises
    meta = RR.meta_subfit(frame, META)
    ref = dict(decision=np.zeros(len(inner), np.int8), ranking=np.zeros(len(inner)))
    for j in range(3):
        out = meta(inner != j)(inner == j)
        ref['decision'][inner == j], ref['ranking'][inner == j] = out['decision'], out['ranking']
    assert RR.reproduce(meta, ref, inner, 'blackbox')['passed']
    ref['ranking'][np.flatnonzero(inner == 2)[0]] *= 1 + 1e-15                       # Meta: exact, no tolerance
    assert not RR.reproduce(meta, ref, inner, 'blackbox')['passed']


def test_a_scoring_failure_is_a_registered_subfit_failure_that_never_raises(part, monkeypatch):
    """Scoring belongs to the registered procedure. A subfit that cannot score its registered rows fails before any
    use, so every target or call it serves is unavailable, and the reproduction gate records it as failed."""
    raw, inner, halves, frame = part['raw'], part['inner'], part['halves'], part['frame']
    toy = _toy(part['z'], part['y'])

    def unscorable(train):
        if np.array_equal(train, inner == 1):

            def predict(rows):
                raise FitFailure('synthetic scoring failure')
            return predict
        return toy(train)

    calls = RR.glass_calls(raw, part['y'], inner, halves, unscorable)
    assert calls['subfits']['single.1'] == dict(status='failed', rows=int(np.sum(inner == 1)),
                                                reason='synthetic scoring failure')
    assert [calls['receipts']['outer'][j]['status'] for j in '012'] == ['infeasible', 'attained', 'infeasible']
    assert calls['outer'] is None and all(calls['inner'][v] is not None for v in range(3))
    bad = frame.copy()
    bad.loc[bad.index[(inner == 2) & (part['route'] == 'pass1')], 'router_score'] = .9    # not a GLASS rule blend
    with pytest.raises(FitFailure, match='formula scoring: ValueError'):
        RR.formula_subfit(bad)(inner == 0)(inner == 2)
    gate = RR.reproduce(RR.formula_subfit(bad), dict(decision=np.zeros(len(inner))), inner, 'glass')
    assert not gate['passed'] and gate['folds']['2']['reason'].startswith('formula scoring: ValueError')

    def refuse(*args, **kwargs):
        raise RuntimeError('cannot score')

    monkeypatch.setattr(RR.pred.n.MetaXGB, 'score', refuse)
    with pytest.raises(FitFailure, match='meta scoring: RuntimeError'):
        RR.meta_subfit(frame, META)(inner == 0)(inner == 1)


def test_subfit_identity_is_what_a_subfit_consumes(part):
    rows, cfg = part['frame'].iloc[:3000], dict(RR.pred.n.FORMULA)
    base = RR.subfit_identity('stage4_nested.Formula', cfg, rows)
    assert base == RR.subfit_identity('stage4_nested.Formula', dict(cfg), rows.copy())
    changed = [RR.subfit_identity('stage4_nested.MetaXGB', cfg, rows),
               RR.subfit_identity('stage4_nested.Formula', dict(cfg, alpha=.4), rows),
               RR.subfit_identity('stage4_nested.Formula', cfg, part['frame'].iloc[1:3001]),
               RR.subfit_identity('stage4_nested.Formula', cfg, rows.assign(y=1 - rows.y)),
               RR.subfit_identity('stage4_nested.Formula', cfg, rows.assign(route=rows.route.to_numpy()[::-1]))]
    assert base not in changed and len(set(changed)) == len(changed)


def test_an_undefined_target_or_a_failed_subfit_makes_only_the_affected_levels_unavailable(part):
    raw, inner, halves, z = part['raw'], part['inner'], part['halves'], part['z']
    y = part['y'].copy()
    y[inner == 2] = 0                                                     # no positives in fold 2: T*(I_2) undefined
    calls = RR.glass_calls(raw, y, inner, halves, _toy(z, part['y']))
    assert calls['receipts']['single']['2']['status'] == 'infeasible'
    assert calls['inner'][0] is None and calls['inner'][1] is None and calls['inner'][2] is not None
    assert calls['outer'] is not None
    toy = _toy(z, part['y'])

    def failing(train):
        if np.array_equal(train, (inner == 1) & (halves == 0)):
            raise FitFailure('synthetic failure')
        return toy(train)

    calls = RR.glass_calls(raw, part['y'], inner, halves, failing)
    assert calls['subfits']['half.1.0'] == dict(status='failed', rows=int(np.sum((inner == 1) & (halves == 0))),
                                                reason='synthetic failure')
    assert calls['receipts']['single']['1']['reason'] == 'subfit half.1.0 failed'
    assert calls['inner'][0] is None and calls['inner'][2] is None and calls['inner'][1] is not None
    assert calls['outer'] is not None

    def failing_single(train):
        if np.array_equal(train, inner == 0):
            raise FitFailure('synthetic failure')
        return toy(train)

    opaque = RR.blackbox_calls(*_sealed(toy, inner), inner, failing_single, .5, np.arange(len(inner)))
    assert opaque['inner'][1] is None and opaque['inner'][2] is None and opaque['inner'][0] is not None
    assert opaque['scores']['inner'][1] is None and opaque['scores']['inner'][2] is None
    assert opaque['scores']['inner'][0] is not None
    with pytest.raises(RR.InvalidInput, match='three inner folds'):
        RR.glass_calls(raw, part['y'], np.zeros(len(y), int), halves, toy)


def test_meta_calls_must_be_the_fixed_cut_decisions_of_the_sealed_ranking():
    r = np.array([.2, .5, .7, .49])
    assert np.array_equal(RR.meta_calls(r, [0, 1, 1, 0], .5), [0, 1, 1, 0])
    for ranking, decision, match in ((r, [0, 1, 1, 1], 'ranking >= cut'), (r[:3], [0, 1, 1, 0], 'misaligned'),
                                     (np.r_[r[:3], np.nan], [0, 1, 1, 0], 'finite'),
                                     (np.r_[r[:3], 1.2], [0, 1, 1, 1], r'\[0, 1\]'), (r, [0, 1, 2, 0], '0/1')):
        with pytest.raises(RR.InvalidInput, match=match):
            RR.meta_calls(ranking, decision, .5)


def test_scores_and_calls_pair_or_take_the_registered_failure_disposition(part):
    """Alignment, row identity, finiteness, [0, 1] and exact reconstruction at the locked cut. A sealed pair that
    fails is refused; an isolated subfit output that fails is a failed subfit, so only the levels it serves are
    unavailable and nothing raises."""
    inner, toy, index = part['inner'], _toy(part['z'], part['y']), np.arange(len(part['y']))
    ranking, decision = _sealed(toy, inner)

    def corrupt(change):
        def subfit(train):
            predict = toy(train)
            return (lambda rows: change(dict(predict(rows)))) if np.array_equal(train, inner == 1) else predict
        return subfit

    first = np.arange(int(np.sum(inner != 1))) == 0
    for change, reason in ((lambda o: dict(o, ranking=np.where(first, np.nan, o['ranking'])), 'finite'),
                           (lambda o: dict(o, ranking=o['ranking'][1:]), 'aligned'),
                           (lambda o: {k: v for k, v in o.items() if k != 'ranking'}, 'aligned'),
                           (lambda o: dict(o, ranking=o['ranking'] * 1.5 + .1), '[0, 1]'),
                           (lambda o: dict(o, decision=1 - o['decision']), 'ranking >= cut'),
                           (lambda o: dict(o, rows=o['rows'][::-1]), 'row identity')):
        got = RR.blackbox_calls(ranking, decision, inner, corrupt(change), .5, index)
        journal = got['subfits']['single.1']
        assert journal['status'] == 'failed' and journal['reason'].startswith('invalid output') and \
            reason in journal['reason'], (reason, journal)
        assert [got['inner'][v] is None for v in range(3)] == [True, False, True]
        assert [got['scores']['inner'][v] is None for v in range(3)] == [True, False, True]
    bad = ranking.copy()
    bad[0] = np.inf
    for r, d, idx, match in ((bad, decision, index, 'finite'), (ranking, 1 - decision, index, 'ranking >= cut'),
                             (ranking[1:], decision[1:], index, 'aligned'),
                             (ranking, decision, np.r_[index[:-1], 0], 'row identity'),
                             (ranking, decision, index[1:], 'row identity')):
        with pytest.raises(RR.InvalidInput, match=match):
            RR.blackbox_calls(r, d, inner, toy, .5, idx)


# --------------------------------------------------------------------------- review policy
def test_capacity_uses_the_registered_integer_denominators():
    y = np.r_[np.ones(3712, int), np.zeros(29238, int)]
    assert RR.caps(y, RR.CAPS['primary']) == (74, 584)
    assert RR.caps(y, RR.CAPS['sensitivity']) == (185, 1461)
    assert RR.CAPS['primary'] == S.BUDGETS['primary'] and RR.CAPS['sensitivity'] == S.BUDGETS['scenario']


def test_thresholds_keep_ties_whole_and_review_at_most_the_fraction():
    q = np.array([.9, .9, .8, .7, .7, .7, .6, .5, .4, .3] * 20)
    d = np.ones(len(q), int)
    grid = dict(positive=(Fraction(0), Fraction(1, 10), Fraction(15, 100), Fraction(1, 2), Fraction(1)),
                negative=(Fraction(0),))
    taus = RR.thresholds(q, d, grid)['positive']
    assert taus[0] == inf and taus[1] == inf                                      # 20 rows, but the top tie has 40
    assert taus[2] == inf                                                         # 30 rows: still inside one tie
    assert taus[3] == .8 and taus[4] == .3                                        # 100 rows: 40 + 20, not + 60
    for tau, f in zip(taus, grid['positive']):
        reviewed = int(np.sum(q >= tau))
        assert reviewed <= (f.numerator * len(q)) // f.denominator
    assert RR.thresholds(q, np.zeros(len(q), int), grid)['positive'] == [inf] * 5  # no issued positives


def _review_case(seed=4, n=9000, dense=.97, frac=.03):
    """A partition with a small group of error-dense issued positives: review pays when ``dense`` is high."""
    rng = np.random.default_rng(seed)
    d = (rng.random(n) < .3).astype(int)
    q = np.where(d == 1, rng.uniform(.4, .8, n), rng.uniform(.01, .2, n))
    near = (d == 1) & (rng.random(n) < frac)
    q[near] = .99
    p = np.where(d == 1, 1 - q, q)
    p[near] = 1 - dense
    y = (rng.random(n) < p).astype(int)
    inner = np.tile([0, 1, 2], n // 3)
    return y, d, q, inner


def test_selection_meets_capacity_and_recall_floor_in_the_pool_and_every_inner_fold():
    y, d, q, inner = _review_case()
    out = RR.select(y, d, q, inner)
    assert out['status'] == 'review' and out['gain'] >= RR.FALLBACK_GAIN and out['evaluated'] == 221
    review = RR.review_mask(q, d, out['tau'])
    for rows in [np.ones(len(y), bool)] + [inner == j for j in range(3)]:
        ev = RR.evaluate(y[rows], d[rows], review[rows], RR.CAPS['primary'])
        assert ev['feasible'] and ev['reviewed_positives'] <= ev['cap_positives']
        assert ev['reviewed_negatives'] <= ev['cap_negatives'] and ev['recall_drop'] <= RR.RECALL_TOLERANCE + 1e-12
    loose = RR.select(y, d, q, inner, budget=RR.CAPS['sensitivity'])
    assert loose['pool']['loss'] <= out['pool']['loss'] + 1e-12


def test_selection_falls_back_below_the_gain_and_reports_infeasibility():
    y, d, q, inner = _review_case(dense=.5)
    weak = RR.select(y, d, q, inner)
    assert weak['status'] == 'fallback' and weak['tau'] == [inf, inf] and 0 < weak['gain'] < RR.FALLBACK_GAIN
    assert weak['selected']['reviewed'] > 0                                       # the best pair, not adopted
    y2 = np.zeros(60, int)
    y2[:10] = 1
    out = RR.select(y2, np.zeros(60, int), np.linspace(.01, .5, 60), np.tile([0, 1, 2], 20))
    assert out['status'] == 'infeasible' and out['tau'] == [inf, inf] and out['selected'] is None


def test_selection_ties_go_to_fewer_reviews_then_smaller_fractions():
    n = 4000
    d = np.zeros(n, int)
    d[:1000] = 1
    q = np.full(n, .01)
    q[:1000] = .2
    y = np.zeros(n, int)
    y[:200] = 1                                                                  # issued positives: TPs
    y[1000:1040] = 1
    q[1000:1320] = .125                                                          # top issued negatives: 1 in 8
    inner = np.tile([0, 1, 2, 0], n // 4)
    out = RR.select(y, d, q, inner)
    assert out['selected']['reviewed'] == 0 and out['selected']['positive'] == '0' and out['status'] == 'fallback'


# --------------------------------------------------------------------------- trace and reconstruction
def _lock(part, kappa=10.):
    calls, d, e, control, regions = _fitted(part, kappa)
    cut = calls['receipts']['outer']['0']['cut']
    return RR.Lock(stream='glass.B', cut=cut, control=control, regions=regions, tau=(.9, .2))


def test_every_trace_field_is_replayed_and_every_tampering_is_detected(part):
    lock = _lock(part)
    rows, route = part['raw'][:800], part['route'][:800]
    t = RR.trace(lock, rows, route)
    assert set(t['fields']) == set(RR.TRACE) | set(RR.TEXT) | set(RR.FLAGS)
    assert RR.reconstruct(lock, t, rows, route)['exact']
    f = t['fields']
    assert np.array_equal(f['eta'], f['c_control'] + f['delta']) and np.array_equal(f['q'], expit(f['eta']))
    assert np.array_equal(f['review'], (f['q'] >= f['threshold']).astype(np.int8))
    for name in RR.TRACE:
        bad = copy.deepcopy(t)
        bad['fields'][name] = np.asarray(bad['fields'][name]).copy()
        bad['fields'][name][3] = bad['fields'][name][3] + 1
        out = RR.reconstruct(lock, bad, rows, route)
        assert not out['exact'] and name in out['mismatched']
    other = RR.Lock(stream='glass.B', cut=lock.cut, control=lock.control, regions=lock.regions, tau=(.8, .2))
    assert RR.reconstruct(other, t, rows, route)['mismatched'] == ['lock']
    control_only = RR.Lock(stream='blackbox.meta', cut=.5, control=lock.control)
    t0 = RR.trace(control_only, rows)
    assert RR.reconstruct(control_only, t0, rows)['exact'] and np.all(t0['fields']['delta'] == 0)
    assert np.all(t0['fields']['review'] == 0) and np.all(np.isinf(t0['fields']['threshold']))


def test_contributions_add_on_the_log_odds_scale_never_on_probabilities(part):
    lock = _lock(_partition(router=.6))
    f = RR.trace(lock, part['raw'][:500], part['route'][:500])['fields']
    shifted = f['delta'] != 0
    assert shifted.any()
    q0 = expit(f['c_control'])
    assert not np.allclose(f['q'][shifted], q0[shifted] + f['delta'][shifted])
    assert np.allclose(logit(f['q']), f['c_control'] + f['delta'])


# --------------------------------------------------------------------------- the raw Stage 3 extension and contract
class _Serving:
    """A stand-in serving model whose raw path returns given values (for the output checks)."""

    def __init__(self, values):
        self.values = values

    def predict_proba_raw(self, rows):
        return self.values[:len(rows)]


def test_the_raw_score_extension_refuses_invalid_frames_and_outputs():
    rows = pd.DataFrame(dict(a=[1., 2., 3.], b=[0., 1., 0.]), index=[10, 11, 12])
    good = _Serving(np.array([.1, .5, .9]))
    assert RR.raw_scores(good, rows, ['a', 'b']).tolist() == [.1, .5, .9]
    for bad_rows, message in ((rows.to_numpy(), 'DataFrame'), (rows.iloc[:0], 'no rows'),
                              (rows.iloc[[0, 0]], 'duplicated'), (rows.drop(columns='b'), 'missing raw columns')):
        with pytest.raises(RR.InvalidInput, match=message):
            RR.raw_scores(good, bad_rows, ['a', 'b'])
    for values in (np.array([.1, np.nan, .9]), np.array([.1, 1.5, .9]), np.array([.1, .5])):
        with pytest.raises(RR.InvalidInput, match='serving path'):
            RR.raw_scores(_Serving(values), rows, ['a', 'b'])


def _batch_engineer(X, column, at, full):
    """A deterministic stand-in for batch-size-dependent feature engineering: the raw value ``at`` becomes the float
    just below it in a batch of ``full`` rows and the float just above it in any other batch (two ULPs apart)."""
    X = X.copy()
    hit = X[column].to_numpy(float) == at
    X.loc[hit, column] = np.nextafter(at, -inf) if len(X) == full else np.nextafter(at, inf)
    return X


class _Shifted:
    """An EBM whose probabilities are not its additive terms: a genuine reconstruction discrepancy of ``shift`` on the
    logit scale."""

    def __init__(self, ebm, shift):
        self.ebm, self.shift, self.classes_ = ebm, shift, ebm.classes_
        self.intercept_, self.term_names_ = ebm.intercept_, ebm.term_names_

    def eval_terms(self, X):
        return self.ebm.eval_terms(X)

    def predict_proba(self, X):
        p = expit(logit(self.ebm.predict_proba(X)[:, 1]) + self.shift)
        return np.column_stack([1 - p, p])


def _fixture_artifact(batch_sensitive=False, shift=0.):
    """A consistent Stage 3 EBM artifact on synthetic raw rows (identity feature pipeline and cleaner).

    ``batch_sensitive``: one raw value (position 5 of the training order) is placed on the EBM bin boundary with the
    largest contribution step, and the pipeline moves it one ULP below the boundary in the full training batch and one
    ULP above it in any other batch (``_batch_engineer``), deterministically and independently of any BLAS. ``shift``
    wraps the EBM in ``_Shifted``. Returns the artifact, X, y, the features, the OOF scores and that position."""
    glassbox = pytest.importorskip('interpret.glassbox')
    from sklearn.isotonic import IsotonicRegression
    from sklearn.preprocessing import FunctionTransformer
    from shared.stage3.artifact import Stage3Artifact
    from shared.stage3.estimator import Stage3ServingModel
    rng = np.random.default_rng(5)
    n, ids = 400, np.arange(5000, 5400)
    X = pd.DataFrame(dict(age=rng.integers(18, 90, n), campaign=rng.integers(1, 10, n).astype(float),
                          euribor3m=rng.normal(3, 1, n)), index=ids)
    y = pd.Series((rng.random(n) < expit(-2.5 + .03 * (X.age - 40) + .5 * X.euribor3m)).astype(int), index=ids)
    features = ['age', 'campaign', 'euribor3m']
    ebm = glassbox.ExplainableBoostingClassifier(interactions=0, outer_bags=1, inner_bags=0, max_rounds=40,
                                                 random_state=0, n_jobs=1).fit(X[features], y)
    calibrator = IsotonicRegression(out_of_bounds='clip').fit(ebm.predict_proba(X[features])[:, 1], y)
    pipeline, position = FunctionTransformer(), 5
    if batch_sensitive:
        probe = X.iloc[:2].copy()

        def step(cut):
            probe['euribor3m'] = [np.nextafter(cut, -inf), np.nextafter(cut, inf)]
            terms = ebm.eval_terms(probe[features])[:, 2]
            return abs(terms[0] - terms[1])
        cut = max(ebm.bins_[2][0], key=step)
        assert step(cut) > 1e-3
        X.iloc[position, X.columns.get_loc('euribor3m')] = cut
        pipeline = FunctionTransformer(_batch_engineer, kw_args=dict(column='euribor3m', at=cut, full=n))
    model = _Shifted(ebm, shift) if shift else ebm
    serving = Stage3ServingModel(pipeline, FunctionTransformer(), model, calibrator, False, features)
    raw = serving.predict_proba_raw(X)
    oof = np.clip(raw + .02 * rng.normal(size=n), 0, 1)
    art = Stage3Artifact(stage='stage3', model_family='ebm', created_at='fixture', config={}, mirror_report={},
                         features=features, index_train=list(ids), y_train=[int(v) for v in y], oof=dict(proba=oof),
                         refit=dict(serving_model=serving, train_proba=raw,
                                    train_proba_calibrated=serving.predict_proba_calibrated(X)))
    return art, X, y, features, oof, position


def _contract(monkeypatch, art, X, y, features, oof):
    buffer = BytesIO()
    joblib.dump(art, buffer)
    blob = buffer.getvalue()
    p = copy.deepcopy(RG.registration())
    p['raw_stage3_contract']['bound']['sha256'] = V.n._array_digest(np.ascontiguousarray(oof))
    monkeypatch.setattr(RG, 'read_verified', lambda pin, root: blob)
    reader = RG.records.read_run_record

    def read(run_id, name, root=None):
        if name == 'r5_plan':
            return dict(content_sha256=RG.R5_PLAN['content_sha256'],
                        binding=dict(contracts=dict(baseline=dict(features=features))))
        return reader(run_id, name, root=root)
    monkeypatch.setattr(RG.records, 'read_run_record', read)
    shuffled = X.sample(frac=1, random_state=2)
    side = SimpleNamespace(X_train=shuffled, y_train=y.loc[shuffled.index], identities=dict(V.EXPECTED))
    import feature_research.training_side as training_side
    monkeypatch.setattr(training_side, 'draw_training_side', lambda verbose=False, indices_only=True: side)
    view = SimpleNamespace(tables=dict(glass=pd.DataFrame(dict(y=y.to_numpy(), stage3_raw=oof), index=X.index)))
    return RG.contract_evidence(p, view)


def test_the_contract_passes_on_a_consistent_artifact_and_detects_each_break(monkeypatch):
    art, X, y, features, oof, _ = _fixture_artifact()
    out = _contract(monkeypatch, art, X, y, features, oof)
    assert out['status'] == 'passed' and tuple(out['checks']) == RG.CONTRACT_CHECKS, out
    assert out['checks']['reproduction']['rows_differing'] == 0 and out['test_fields_read'] == 0
    assert out['checks']['trace']['max_abs_difference'] <= RG.TRACE_TOLERANCE
    batch = out['observations']['batch_sensitivity']
    assert batch['invariant'] and batch['cross_batch_max_abs_difference'] <= RG.TRACE_TOLERANCE
    assert all(v.startswith('refused') for v in out['checks']['invalid_inputs']['cases'].values())
    assert out['checks']['invalid_inputs']['missing_value']['column'] == 'age'
    broken = copy.deepcopy(art)
    broken.refit['train_proba'] = art.refit['train_proba'] + 1e-12
    out = _contract(monkeypatch, broken, X, y, features, oof)
    assert out['status'] == 'failed' and not out['checks']['reproduction']['passed']
    moved = copy.deepcopy(art)
    moved.oof['proba'] = oof[::-1].copy()
    out = _contract(monkeypatch, moved, X, y, features, oof)
    assert out['status'] == 'failed' and not out['checks']['oof_alignment']['passed']


def test_the_trace_compares_like_for_like_inputs_and_records_batch_sensitivity_apart(monkeypatch):
    """A deterministic batch-size-dependent engineered value on an EBM bin boundary. The cross-batch comparison the
    earlier trace made fails; both same-input traces pass at the unchanged 1e-9; the sensitivity is recorded apart, not
    concealed. A genuine additive discrepancy still fails, and exact full-training reproduction is still required."""
    art, X, y, features, oof, position = _fixture_artifact(batch_sensitive=True)
    out = _contract(monkeypatch, art, X, y, features, oof)
    trace, batch = out['checks']['trace'], out['observations']['batch_sensitivity']
    assert out['status'] == 'passed' and trace['passed'] and trace['tolerance'] == RG.TRACE_TOLERANCE == 1e-9
    for side in ('full_batch', 'sample_batch'):
        assert trace[side]['representation'] and trace[side]['max_abs_difference'] <= RG.TRACE_TOLERANCE
    assert batch['cross_batch_max_abs_difference'] > 1e-3 > RG.TRACE_TOLERANCE          # the earlier check fails here
    assert batch['invariant'] is False and batch['rows'] == RG.SAMPLE
    assert batch['engineered']['rows_differing'] == 1 and batch['engineered']['positions'] == [position]
    assert batch['engineered']['features']['euribor3m']['max_ulps'] == 2
    assert batch['terms']['positions'] == [position] and batch['terms']['names'] == ['euribor3m']
    assert batch['probability']['rows_differing'] == 1
    summary = RG.summarize(contract=out)['contract']['batch_sensitivity']
    assert summary['invariant'] is False and summary['term_rows'] == 1

    out = _contract(monkeypatch, *_fixture_artifact(shift=1e-6)[:5])
    assert out['status'] == 'failed' and [k for k, v in out['checks'].items() if not v['passed']] == ['trace']
    assert out['checks']['trace']['full_batch']['max_abs_difference'] > 9e-7
    assert out['checks']['trace']['sample_batch']['max_abs_difference'] > 9e-7

    stale = copy.deepcopy(art)            # train_proba from a smaller batch: the same-input trace does not excuse it
    serving = art.refit['serving_model']
    stale.refit['train_proba'] = np.r_[serving.predict_proba_raw(X.iloc[:300]), art.refit['train_proba'][300:]]
    out = _contract(monkeypatch, stale, X, y, features, oof)
    assert out['status'] == 'failed' and [k for k, v in out['checks'].items() if not v['passed']] == ['reproduction']
    assert out['checks']['reproduction']['rows_differing'] == 1


def test_the_contract_code_reads_no_test_field_and_opens_only_the_pinned_producer():
    source = inspect.getsource(RG.contract_evidence)
    code = source.split('"""', 2)[2]                                              # without the docstring
    for helper in (RG.raw_trace, RG.batch_sensitivity, RG._additive):
        code += inspect.getsource(helper).split('"""', 2)[-1]
    for field in RG.TEST_FIELDS:
        assert field not in code, field
    assert 'read_verified(pin, BANK)' in code and code.count('joblib.load(BytesIO(blob))') == 2


# --------------------------------------------------------------------------- the registration
def test_registration_is_pinned_and_a_changed_copy_is_refused(tmp_path):
    p = RG.registration()
    assert (p['id'], p['version']) == (RG.ID, RG.VERSION)
    changed = json.loads(RG.REGISTRATION.read_text(encoding='utf-8'))
    changed['review']['recall']['tolerance'] = .02
    path = tmp_path / 'reliability_policy_v1_1.json'
    path.write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(ValueError, match='register a new version'):
        RG.registration(path)


def test_check_authenticates_the_accepted_parents_without_opening_artifacts_or_archives(monkeypatch, body):
    def refuse(*args, **kwargs):
        raise AssertionError('Step 4A check opened an artifact or archive')
    monkeypatch.setattr(np, 'load', refuse)
    monkeypatch.setattr(joblib, 'load', refuse)
    out = RG.check()
    assert out == body
    assert out['parents']['step3b'] == RG.STEP3B and out['parents']['step3a']['run'] == 'c3_20261206_193423'
    assert out['handoff']['glass']['carried'] == 'B' and out['handoff']['blackbox']['carried'] is None
    assert out['handoff']['glass']['cuts'][1] == 0.40866324074891264
    assert out['eligibility']['glass']['rich'] == ['regions'] and out['eligibility']['blackbox']['rich'] == []
    assert out['eligibility']['blackbox']['used'] == ['R7_review_objective']
    assert out['eligibility']['blackbox']['inputs'] == ['issued_class', 'meta_score']
    assert out['raw_contract']['bound']['glass.stage3_raw'].startswith('aede9291')
    assert (out['tree']['glass']['total'], out['tree']['blackbox']['total']) == (115, 50)
    assert out['subfits']['per_partition'] == RR.SUBFITS and len(out['subfits']['meta']) == 5
    assert out['family']['slots'] == list(RG.SLOTS) and out['fits']['test_rows_read'] == 0
    assert out['targets']['glass']['R_ref'] == pytest.approx(.6939655172413793)


def test_the_record_is_deterministic(body):
    assert V.records.content_digest(body) == V.records.content_digest(RG.check())


def test_parents_and_handoff_refuse_changed_pins(body):
    p = RG.registration()
    for mutate, match in ((lambda q: q['commit3']['handoff']['glass']['cuts'].__setitem__(0, .4), 'handoff'),
                          (lambda q: q['commit3']['handoff']['glass'].update(probability_claim=True), 'handoff'),
                          (lambda q: q['parents']['step3b'].update(arbitration_fits='0' * 64), 'Step 3B parent'),
                          (lambda q: q['parents']['step3a'].update(content_sha256='0' * 64), 'Step 3A parent')):
        q = copy.deepcopy(p)
        mutate(q)
        with pytest.raises(ValueError, match=match):
            _, _, _, _, step3b = RG.parents(q)
            RG.handoff(q, step3b)


def test_eligibility_refuses_stopped_directions_added_blocks_and_ineligible_inputs():
    p = RG.registration()
    summary = S.summary(RG.P.STEP2B['run'])
    step2a, *_ = RG.P.parents(p)
    RG.eligibility(p, summary, step2a)

    def refused(mutate, match, table=None):
        q, t = copy.deepcopy(p), copy.deepcopy(summary)
        mutate(q) if table is None else table(t)
        with pytest.raises(ValueError, match=match):
            RG.eligibility(q, t, step2a)

    refused(lambda q: q['components']['blackbox']['control']['directions'].append('R6_independent_reliability'),
            'R6_independent_reliability is stop')
    refused(lambda q: q['components']['blackbox']['control']['inputs'].append('route'), 'not registered for the arm')
    refused(lambda q: q['evidence']['inputs']['route']['arms'].append('blackbox') or
            q['components']['blackbox']['control']['inputs'].append('route'), 'added evidence block')
    refused(lambda q: q['evidence']['inputs']['route'].update(inventory='router_base_rate'), 'not reliability-eligible')
    refused(lambda q: q['components']['glass']['regions']['gaps'].append('G4'), 'gap G4')
    refused(lambda q: q['components']['glass']['regions'].update(hypothesis='H4_review_objective'), 'H4')
    refused(lambda q: q['dispositions']['glass'].update(R6_independent_reliability='stop'), 'dispositions')
    refused(lambda q: q['dispositions']['screens']['glass'].update(C_e='negative'), 'screens')
    refused(None, 'dispositions', table=lambda t: t['arms']['glass']['directions'].update(
        R6_independent_reliability='stop'))


def test_fit_tree_is_exact_capped_and_recomputed_from_its_components():
    p = RG.registration()
    tree = RG.fit_tree(p)
    assert tree['glass']['control'] == dict(inner=15, outer=5, total=20)
    assert tree['glass']['regions'] == dict(inner=30, outer=5, total=35, cache_hits=dict(inner=15, outer=5))
    assert tree['glass']['pooled'] == dict(total=0, reused=20)
    assert tree['glass']['formula_targets'] == dict(inner=45, outer=0, total=45)
    assert tree['glass']['formula_reproduction'] == dict(inner=15, outer=0, total=15)
    subfits = dict(inner=15, outer=0, total=15)
    assert tree['blackbox']['meta_inner_calls'] == tree['blackbox']['meta_reproduction'] == subfits
    rows = RG.accounting(p, tree)
    assert [r['total'] for r in rows if r['component'] == 'total'] == [115, 50]
    for mutate, match in ((lambda q: q['budget']['tree']['glass']['regions'].update(inner=29), 'differs'),
                          (lambda q: q['components']['glass']['regions']['kappas'].append(1.0), 'unused budget'),
                          (lambda q: q['budget']['caps'].update(glass=301), 'exceed'),
                          (lambda q: q['budget']['unused'].update(blackbox=249), 'unused'),
                          (lambda q: q['budget']['subfits']['glass']['formula_targets']['roles'].remove('half'),
                           'charged once'),
                          (lambda q: q['budget']['tree']['blackbox']['meta_inner_calls'].update(total=10), 'differs'),
                          (lambda q: q['budget']['seconds'].update(total=7201), 'Time caps')):
        q = copy.deepcopy(p)
        mutate(q)
        with pytest.raises(ValueError, match=match):
            RG.fit_tree(q)


def test_the_subfits_bind_the_code_and_the_sealed_locks(body):
    p = RG.registration()
    boundary = RG.parents(p, RG.ROOT, RG.PR45)[0][V.BOUNDARY]
    out = RG.subfits(p, boundary)
    assert out == body['subfits'] and out['formula'] == dict(target_recall=.7, alpha=.5)
    assert out['scores'] == dict(levels=list(RR.LEVELS), checks=list(RR.SCORE_CHECKS))
    for mutate, match in (
            (lambda q: q['lineage']['subfits']['blackbox']['configurations'].update({'2': '0' * 64}), 'fixed configur'),
            (lambda q: q['lineage']['subfits']['blackbox']['candidates'].reverse(), 'fixed configurations'),
            (lambda q: q['lineage']['subfits']['glass']['configuration'].update(alpha=.4), 'Formula configuration'),
            (lambda q: q['lineage']['subfits']['half_folds'].update(seed=42), 'Half-fold seed'),
            (lambda q: q['lineage']['subfits']['reproduction']['blackbox'].update(tolerance=1e-12), 'reproduction'),
            (lambda q: q['lineage']['subfits']['glass']['per_partition'].update(half=4), 'subfit plan'),
            (lambda q: q['lineage']['scores']['checks'].remove('row_identity'), 'Score checks'),
            (lambda q: q['lineage']['scores']['blackbox'].pop('inner_training'), 'every level'),
            (lambda q: q['lineage']['scores']['glass']['outer_evaluation'].pop('call'), 'every level')):
        q = copy.deepcopy(p)
        mutate(q)
        with pytest.raises(ValueError, match=match):
            RG.subfits(q, boundary)


def test_the_boundary_summary_reports_the_authenticated_subfit_references():
    boundary = dict(status='authenticated', step3b=dict(authenticated=True), glass=dict(effective_recall=.69),
                    blackbox=dict(inner=[dict(rows=n) for n in range(5)]), subfits=dict(partitions=[{}] * 5, fits=0))
    out = RG.summarize(boundary=boundary)['boundary']
    assert out['subfits'] == dict(references=5, fits=0) and out['meta_inner'] == list(range(5))


def test_registered_constants_are_the_executed_code():
    p = RG.registration()
    out = RG.constants(p)
    assert out['kappas'] == ['inf', 100.0, 10.0] and out['caps'] == dict(primary='1/50', sensitivity='1/20')
    assert out['grid']['positive'][-1] == '2/25' and out['fine_grid'] == ['97/100', '1', 31]
    for path, value in ((('reliability', 'estimators', 'regions', 'kappa'), ['inf', 10.0, 100.0]),
                        (('reliability', 'estimators', 'EPS'), 1e-5),
                        (('reliability', 'estimators', 'solver', 'max_iter'), 50),
                        (('reliability', 'estimators', 'control', 'signs'), {'1': 1, '0': 1}),
                        (('review', 'costs', 'primary'), .1),
                        (('review', 'reviewers', 'equal_90'), [.9, .85]),
                        (('review', 'capacity', 'primary'), '1/25'),
                        (('review', 'recall', 'tolerance'), .02),
                        (('review', 'selection', 'fallback_gain'), .01),
                        (('review', 'grids', 'supplementary', 'points'), 41),
                        (('traceability', 'glass', 'row_trace', 'numeric'), 15),
                        (('lineage', 'seeds', 'bootstrap'), 4505)):
        q = copy.deepcopy(p)
        node = q
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
        with pytest.raises(ValueError):
            RG.constants(q)
    q = copy.deepcopy(p)
    q['review']['family']['grid']['values']['negative'][1] = '2/400'
    with pytest.raises(ValueError, match='negative'):
        RG.constants(q)


def test_the_family_has_three_slots_and_each_companion_follows_its_slot():
    p = RG.registration()
    out = RG.chains(p)
    assert out['chains']['glass.review'] == ['glass.joint'] and out['level'] == pytest.approx(.05 / 6)
    for mutate in (lambda q: q['family']['chains'].update({'blackbox.review': ['blackbox.joint']}),
                   lambda q: q['family']['slots'].append('glass.joint'),
                   lambda q: q['family'].update(m=4),
                   lambda q: q['family']['labels']['promotion'].update(glass=['glass.review', 'safeguards']),
                   lambda q: q['endpoints']['operational']['review'].update(margin=.01),
                   lambda q: q['family'].update(level='Bonferroni at 1 - 0.05/2')):
        q = copy.deepcopy(p)
        mutate(q)
        with pytest.raises(ValueError):
            RG.chains(q)


def test_the_raw_contract_records_bind_the_producer_and_the_bound_array(body):
    p = RG.registration()
    step2a, *_ = RG.P.parents(p)
    boundary = step2a[V.BOUNDARY]
    out = RG.raw_contract_records(p, boundary, RG.P.registration())
    assert out['extension'][-1] == 'stage3_raw' and out['producer']['bytes'] == 8296795
    for mutate, match in ((lambda q: q['raw_stage3_contract']['producer'].update(sha256='0' * 64), 'producer'),
                          (lambda q: q['raw_stage3_contract']['bound'].update(rows=32951), 'Bound raw array'),
                          (lambda q: q['raw_stage3_contract']['checks'].pop('reload'), 'checks'),
                          (lambda q: q['raw_stage3_contract'].update(arms=['glass', 'blackbox']), 'arms'),
                          (lambda q: q['raw_stage3_contract']['observations'].clear(), 'observations'),
                          (lambda q: q['raw_stage3_contract']['claims'].pop('numerical_batch_invariance'), 'claims'),
                          (lambda q: q['deferred']['numerical_stability'].update(scope=[]), 'deferred task')):
        q = copy.deepcopy(p)
        mutate(q)
        with pytest.raises(ValueError, match=match):
            RG.raw_contract_records(q, boundary, RG.P.registration())
    assert out['observations'] == ['batch_sensitivity'] and out['claims'] == list(RG.CONTRACT_CLAIMS)


def _receipts(status='passed'):
    boundary = dict(step2a=dict(run=S.STEP2A['run'], restrictions=[]), step3b=dict(authenticated=True),
                    glass=dict(effective_recall=.6945), blackbox=dict(inner=[dict(rows=26360)]),
                    status='authenticated', fits=RG.FITS)
    contract = dict(status=status, checks={k: dict(passed=status == 'passed') for k in RG.CONTRACT_CHECKS},
                    fits=RG.FITS, test_fields_read=0)
    return boundary, contract


def test_register_writes_three_records_that_verify_authenticate_and_detect_changes(tmp_path, monkeypatch):
    boundary, contract = _receipts()
    monkeypatch.setattr(RG, 'boundary_evidence', lambda p, root=None, logs=None: (copy.deepcopy(boundary), None))
    monkeypatch.setattr(RG, 'contract_evidence', lambda p, view: copy.deepcopy(contract))
    run_id, digests, status = RG.register(root=tmp_path)
    assert run_id.startswith('c4_') and status == 'passed' and set(digests) == set(RG.NAMES)
    assert sorted(f.name for f in (tmp_path / run_id).iterdir()) == sorted(
        f'{n}.json{s}' for n in RG.NAMES for s in ('', '.sha256'))
    out = RG.authenticate(run_id, root=tmp_path)
    assert out['contract'] == 'passed' and out['records'] == digests and not out['recomputed']
    path = tmp_path / run_id / 'reliability_boundary.json'
    path.write_text(path.read_text(encoding='utf-8').replace('authenticated', 'authenticateD', 1), encoding='utf-8')
    with pytest.raises(V.records.RecordError, match='sidecar'):
        RG.verify(run_id, root=tmp_path)
    changed = copy.deepcopy(contract)
    changed['checks']['trace']['passed'] = False
    other = V.records.start_run(commit=4, seeds={}, root=tmp_path, run_id='c4_20990101_000000', code_files=())
    V.records.write_run_record(other, RG.NAMES[0], RG.check())
    V.records.write_run_record(other, RG.NAMES[1], boundary)
    V.records.write_run_record(other, RG.NAMES[2], changed)
    with pytest.raises(ValueError, match='raw_stage3_contract differs'):
        RG.verify(other.run_id, root=tmp_path)


def test_a_failed_contract_is_recorded_and_exits_two(tmp_path, monkeypatch, capsys):
    boundary, contract = _receipts('failed')
    contract['checks']['reproduction'].update(rows_differing=np.int64(3), max_abs_difference=float('nan'))
    monkeypatch.setattr(RG, 'boundary_evidence', lambda p, root=None, logs=None: (copy.deepcopy(boundary), None))
    monkeypatch.setattr(RG, 'contract_evidence', lambda p, view: copy.deepcopy(contract))
    monkeypatch.setattr(RG, 'ROOT', tmp_path)
    assert RG.main(['--contract']) == 2 and not any(tmp_path.iterdir())        # the preflight writes nothing
    printed = json.loads(capsys.readouterr().out.strip().splitlines()[-1])['contract']
    assert printed['status'] == 'failed' and printed['checks']['reproduction'] == dict(
        passed=False, rows_differing=3, max_abs_difference=None)              # canonical, as it would be sealed
    run_id, _, status = RG.register(root=tmp_path, allow_failed_contract=True)
    assert status == 'failed' and RG.authenticate(run_id, root=tmp_path)['contract'] == 'failed'
    monkeypatch.setattr(RG, 'authenticate', lambda run, root=tmp_path: dict(contract='failed'))
    assert RG.main(['--authenticate', run_id]) == 2


def test_a_failed_contract_is_sealed_only_with_explicit_authorization(tmp_path, monkeypatch, capsys):
    """The registration procedure itself, not only the Windows preflight, refuses to seal a failed contract."""
    boundary, contract = _receipts('failed')
    monkeypatch.setattr(RG, 'boundary_evidence', lambda p, root=None, logs=None: (copy.deepcopy(boundary), None))
    monkeypatch.setattr(RG, 'contract_evidence', lambda p, view: copy.deepcopy(contract))
    monkeypatch.setattr(RG, 'ROOT', tmp_path)
    with pytest.raises(RG.UnauthorizedFailedContract, match='nothing is registered'):
        RG.register(root=tmp_path)
    assert RG.main(['--register']) == 2 and not any(tmp_path.iterdir())        # refused before anything is written
    assert 'explicit authorization' in capsys.readouterr().err
    with pytest.raises(SystemExit):
        RG.main(['--check', '--allow-failed-contract'])                       # the authorization belongs to --register
    capsys.readouterr()
    assert RG.main(['--register', '--allow-failed-contract']) == 2
    run_id = capsys.readouterr().out.split()[0]
    assert RG.authenticate(run_id, root=tmp_path)['contract'] == 'failed'
