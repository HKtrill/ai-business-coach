import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from feature_research import arbiter_landscape as land, arbiter_operating as op, arbiter_refinement as R
from feature_research import arbiter_transfer as transfer, linear_arbiter as linear
from tests.feature_research.test_pr45_operating_landscape import formula_frame


def test_supplement_is_authenticated_and_immutable(tmp_path, monkeypatch):
    value = R.supplement()
    assert value['parent_protocol']['canonical_sha256'] == op.reg.DIGEST and value['linear']['budget']['cap'] == R.CAP
    assert value['policy']['profiles'] == R.PROFILES and value['policy']['budgets']['values'] == list(R.BUDGETS)
    assert value['version'] == '1.1.0' and value['amendment']['supersedes']['canonical_sha256'] == R.canonical(R.SUPERSEDED)
    changed = tmp_path / 'supplement.json'
    changed.write_text(json.dumps(dict(value, version='1.1.1')), encoding='utf-8')
    with monkeypatch.context() as m:
        m.setattr(R, 'SUPPLEMENT', changed)
        with pytest.raises(ValueError, match='Changed Step 5A supplement'):
            R.supplement()
    old = json.loads(R.SUPERSEDED.read_text(encoding='utf-8'))      # 1.0.0 must stay as provisionally used
    changed.write_text(json.dumps(dict(old, provenance='rewritten')), encoding='utf-8')
    monkeypatch.setattr(R, 'SUPERSEDED', changed)
    with pytest.raises(ValueError, match='Superseded supplement'):
        R.supplement()


def evidence(n=900, seed=1):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .2).astype(float)
    x = np.column_stack([rng.normal(y, 1), rng.normal(.8*y, 1), np.where(rng.random(n) < .5, 0, rng.normal(y, 1))])
    state = np.where(x[:, 2] == 0, 2, np.where(x[:, 2] > 0, 1, 0))
    return x, state, y


def test_indicator_ridge_matches_l0_objective_and_respects_bounds():
    x, state, y = evidence()
    reference, _ = linear.ridge(x, state, y, .01)
    beta, _, caught = R.indicator_ridge(x, y, [(0., None)]*3)
    np.testing.assert_allclose(beta, reference, atol=1e-5)
    assert caught == []
    signed, _, _ = R.indicator_ridge(R.design(x, state, 'L2s'), y, [(0., None)]*3 + R.BOUNDS['L2s'])
    free, _, _ = R.indicator_ridge(R.design(x, state, 'L2u'), y, [(0., None)]*3 + R.BOUNDS['L2u'])
    assert signed[4] <= 0 <= signed[5] and min(signed[1:4]) >= 0
    if free[4] <= 0 <= free[5]:              # feasible unrestricted optimum: the convex problem shares it
        np.testing.assert_allclose(signed, free, atol=1e-5)


def test_ridge_cap_counts_failures_reuse_and_replay_never_optimizes(monkeypatch):
    x, state, y = evidence()
    monkeypatch.setattr(R, 'CAP', 2)
    calls = iter([linear.FitFailure('no convergence'), None])

    def fit(*args, **kwargs):
        outcome = next(calls)
        if outcome:
            raise outcome
        return np.ones(4), 7, []
    monkeypatch.setattr(R, 'indicator_ridge', fit)
    ridge = R.Ridge()
    with pytest.raises(linear.FitFailure):
        ridge('a', x, y, [])
    ridge('b', x, y, [])
    ridge('c', x, y, [], reuse='b')
    with pytest.raises(R.CapReached):
        ridge('d', x, y, [])
    assert ridge.accounting() | dict(seconds=0) == dict(cap=2, launched=2, completed=1, failed=1, reused=1, seconds=0,
                                                        warnings=0)
    monkeypatch.setattr(R, 'indicator_ridge', lambda *a, **k: pytest.fail('optimization during replay'))
    replay = R.Ridge(ridge.receipts)
    with pytest.raises(linear.FitFailure):
        replay('a', x, y, [])
    assert replay('b', x, y, []).tolist() == [1.]*4 and replay('c', x, y, [], reuse='b').tolist() == [1.]*4
    assert replay.receipts == ridge.receipts and replay.accounting()['launched'] == 2


def test_profile_lock_enforces_target_budget_floors_and_ties():
    rng = np.random.default_rng(5)
    y = (rng.random(600) < .3).astype(int)
    s = np.round(rng.normal(size=600) + 1.2*y, 1)
    ids = np.arange(600) % 3
    parts = [np.ones(600, bool), *(ids == j for j in range(3))]
    engine, score = land.TwoCut(y, s, parts), dict(s=s, strict=False)
    need = int(.6*y.sum())
    for budget in R.BUDGETS:
        lock = R.profile_lock(y, parts, engine, score, need, budget)
        d, keep = land.apply_policy(score, lock)
        assert np.count_nonzero(keep & (d == 1) & (y == 1)) >= need
        assert lock['deferred']['positive'] <= np.floor(budget*y.sum() + 1e-9)
        assert lock['deferred']['negative'] <= np.floor(budget*(600 - y.sum()) + 1e-9)
        assert all(lock['inner_folds_supported']) and (budget > 0 or keep.all())
        for value in np.unique(s):                       # every score tie group lies in one region
            assert len({(int(a), bool(b)) for a, b in zip(d[s == value], keep[s == value])}) == 1
    assert R.profile_lock(y, parts, engine, score, int(y.sum()) + 1, .02) is None


def tied_scores(strict, n=240, seed=3):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .3).astype(int)
    s = np.round(rng.normal(size=n) + y, 1) if strict else np.round(rng.random(n)*.6 + .3*y, 2)
    return y, (np.r_[s[:-3], 0., 0., -.1] if strict else s)


@pytest.mark.parametrize('strict', [True, False])
def test_locked_actions_agree_with_two_cut_policy_at_every_cut_pair(strict):
    y, s = tied_scores(strict)
    engine = land.TwoCut(y, s, [np.ones(len(y), bool)])
    v = engine.values
    outer = np.r_[v, (v[1:] + v[:-1])/2, v[0] - 1, v[-1] + 1]          # ties, between-cut and unseen values
    for g in range(engine.G + 1):
        for h in range(engine.G + 1 - g):
            pol = engine.policy(g, h)
            pol['class_threshold'] = land.implied_threshold(dict(s=s, strict=strict), pol)
            score = dict(s=outer, strict=strict)
            d, keep, conf = R.locked_actions(score, pol)
            native_d, native_keep = land.apply_policy(score, pol)
            assert np.array_equal(keep, native_keep) and np.array_equal(d[keep], native_d[keep])
            u, lo = pol['upper'], pol['lower']
            if not pol['full']:                                       # band: s >= u call, s <= l reject, else review
                none = np.zeros(len(outer), bool)
                assert np.array_equal(keep, (none if u is None else outer >= u) | (none if lo is None else outer <= lo))
                if u is not None:
                    assert d[outer >= u].all()
                if lo is not None:
                    assert not d[outer <= lo].any()
            elif strict and lo is not None:                           # native formula tie rule m > l
                assert keep.all() and np.array_equal(d, (outer > lo).astype('i1'))
            elif not strict and u is not None:
                assert keep.all() and np.array_equal(d, (outer >= u).astype('i1'))
            assert (conf is None) == (pol['class_threshold'] is None)
    if strict:                                                        # l = 0 reproduces the native formula decision
        h = int(np.flatnonzero(v == 0)[0]) + 1
        pol = dict(engine.policy(engine.G - h, h), class_threshold=0.)
        assert np.array_equal(R.locked_actions(dict(s=outer, strict=True), pol)[0], (outer > 0).astype('i1'))
    pol = dict(engine.policy(2, 2), class_threshold=float(v[-1]) + 1)  # threshold outside the band
    with pytest.raises(ValueError, match='Locked two-cut decisions'):
        R.locked_actions(dict(s=outer, strict=strict), pol)


def test_outer_compliance_checks_each_partition_obligation():
    fold = np.repeat(np.arange(5), 100)
    y = np.tile(np.r_[np.ones(20), np.zeros(80)], 5).astype(int)
    d, keep = y.copy(), np.ones(500, bool)
    d[(fold == 0) & (y == 1)] = np.r_[np.ones(10), np.zeros(10)]      # fold 0: recall 0.50
    keep[(fold == 1) & (y == 0)] = np.r_[np.zeros(3), np.ones(77)].astype(bool)   # fold 1 defers 3 of 80 negatives
    requested = [.6, .5, .5, .5, .5]
    out = R.outer_compliance(y, fold, d, keep, requested, .02)
    assert out['target']['achieved'][0] == .5 and out['target']['met'] == [False, True, True, True, True]
    assert out['target']['pooled_requested'] == pytest.approx(.52) and out['target']['pooled_achieved'] == .9
    assert out['target']['pooled_met'] and not out['all_folds'] and not out['compliant']
    review = out['review_budget']['negative']
    assert review['allowed'] == [1]*5 and review['deferred'] == [0, 3, 0, 0, 0] and review['met'][1] is False
    assert review['pooled_allowed'] == 8 and review['pooled_met']           # pooled within budget, fold 1 over it
    d[(fold == 0) & (y == 1)] = 1
    keep[(fold == 1) & (y == 0)] = True
    assert R.outer_compliance(y, fold, d, keep, requested, .02)['compliant']


def test_matched_coverage_is_label_free_and_keeps_own_band():
    rng = np.random.default_rng(2)
    fold = np.repeat(np.arange(5), 50)
    conf = rng.random(250)
    own = conf >= .1
    assert np.array_equal(R.matched_coverage(fold, conf, own), own)
    reference = rng.random(250) < .9
    keep = R.matched_coverage(fold, conf, reference)
    for k in range(5):
        at = fold == k
        assert keep[at].sum() == reference[at].sum() and conf[at][keep[at]].min() >= conf[at][~keep[at]].max()
    conf[:3], conf[50:52] = 2., 2.                    # ties are never split: nearest group boundary, larger on a tie
    keep = R.matched_coverage(fold, conf, np.r_[True, np.zeros(49, bool), True, np.zeros(49, bool), np.ones(150, bool)])
    assert keep[fold == 0].sum() == 0 and keep[fold == 1].sum() == 2 and keep[fold > 1].all()


def test_verdict_rule():
    assert R.verdict(.006, .02, .013, .005, True, 0.) == 'improved'
    assert R.verdict(.006, .02, .013, .02, True, 0.) == 'noninferior'      # fold SD exceeds the benefit
    assert R.verdict(-.004, .004, 0., .01, True, .009) == 'comparable'
    assert R.verdict(-.02, -.006, -.01, .01, True, 0.) == 'worse'
    assert R.verdict(-.01, .004, 0., .01, True, 0.) == 'inconclusive'
    assert R.verdict(.006, .02, .013, .005, True, -.011) == 'not recall-matched'
    assert R.verdict(.006, .02, .013, .005, False, 0.) == 'descriptive'


def test_contrasts_use_one_set_of_draws_for_loss_secondary_metrics_and_calibration(monkeypatch):
    rng = np.random.default_rng(4)
    y, fold = (rng.random(400) < .3).astype(int), np.repeat(np.arange(5), 80)
    p = np.clip(.3*y + .5*rng.random(400), 0, 1)
    acts = [((rng.random(400) < .4).astype('i1'), rng.random(400) < .95, rng.random(400)) for _ in range(2)]
    pairs = dict(pair=dict(reference=acts[0], candidate=acts[1], alpha=.05, role='primary', matched=True))
    monkeypatch.setattr(R, 'REPLICATES', 3)
    monkeypatch.setattr(R, 'stratified_row_weights', lambda *a: (np.ones(400, int) for _ in range(3)))
    out, calibration = R.contrasts(y, fold, pairs, dict(linear=p))
    row = out['pair']
    delta = R.row_loss(y, *acts[0][:2]) - R.row_loss(y, *acts[1][:2])
    assert row['benefit'] == pytest.approx(delta.mean()) and row['interval'] == pytest.approx([delta.mean()]*2)
    for m, v in row['secondary'].items():                                 # unit weights reproduce every point value
        assert v['interval'] == pytest.approx([v['difference']]*2, abs=1e-12), m
    assert row['coverage_gap'] == pytest.approx(acts[1][1].mean() - acts[0][1].mean())
    area = row['partial_aurc']
    assert area['difference'] == pytest.approx(area['candidate'] - area['reference'])
    c = calibration['linear']
    assert c['ece_interval'] == pytest.approx([c['ece']]*2) and c['brier_interval'] == pytest.approx([c['brier']]*2)


# --------------------------------------------------------------------------- sealed synthetic environment
def environment(n=1500, seed=8):
    """Upstream evidence with real L0 fits, so the sealed-reconstruction and threshold checks run for real."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .25).astype(int)
    fold, ids, b = np.tile(np.arange(5), n//5), np.arange(n) % 3, .25
    route = np.where(rng.random(n) < .4, 'uncertain', np.where(rng.random(n) < .4 + .4*y, 'pass2', 'pass1'))
    u = rng.uniform(.1, .9, n)
    table = pd.DataFrame(dict(stage1_proba=np.round(expit(rng.normal(-1.8 + 1.4*y, 1)), 3),
                              stage3_proba=np.round(expit(rng.normal(-1.9 + 1.6*y, 1)), 3), route=route,
                              router_score=np.where(route == 'pass2', b + (1 - b)*u, np.where(route == 'pass1', b*u, .5)),
                              router_base_rate=b, outer_fold=fold), index=np.arange(n) + 100)
    formula = formula_frame(n, seed)
    formula['terms'][:, 0] += np.round(.4*(y - .3), 2)
    pos, neg = np.maximum(formula['terms'], 0).sum(1), -np.minimum(formula['terms'], 0).sum(1)
    formula.update(decision=(pos > neg).astype('i1'), confidence=np.maximum(pos, neg))
    meta = np.round(.3 + .3*table.stage3_proba.to_numpy() + .2*y, 2)
    streams = dict(formula=formula, normalized=formula,
                   meta=dict(ranking=meta, decision=(meta >= .5).astype('i1'), confidence=np.abs(meta - .5)))
    fits, linear_p = {}, {}
    for k in range(5):
        at = fold == k
        train, p, fits[k] = table[~at].assign(y=y[~at]), np.empty(n), {}
        inner = np.empty(int((~at).sum()))
        for key, fit, test in [(str(j), train[ids[~at] != j], train[ids[~at] == j]) for j in range(3)] + \
                [('outer', train, table[at])]:
            thresholds = linear.cuts(fit)
            beta, nit = linear.ridge(*linear.evidence(fit, thresholds), fit.y.to_numpy(), .01)
            fits[k][f"('{key}', 0.01, False, False)"] = dict(thresholds=thresholds, beta=beta.tolist(), iterations=nit)
            score = expit(linear.logits(beta, linear.evidence(test, thresholds)))
            if key == 'outer':
                p[at] = score
            else:
                inner[ids[~at] == int(key)] = score
        p[~at] = inner
        linear_p[k] = dict(ranking=p, decision=(p >= 1/3).astype('i1'), confidence=np.abs(p - 1/3))
    return y, fold, ids, table, streams, fits, linear_p


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    root = tmp_path / 'pr45'                       # parents are addressed as pr45/<run>/<record>
    root.mkdir()
    protocol = op.reg.protocol()
    protocol['endpoints']['uncertainty']['replicates'] = 4
    monkeypatch.setattr(op.reg, 'protocol', lambda: protocol)
    monkeypatch.setattr(op.reg, 'ROOT', root)
    serial = iter(range(1, 100))
    monkeypatch.setattr(op.records, 'new_run_id', lambda commit: f'c{commit}_20990101_{next(serial):06d}')
    monkeypatch.setattr(R, 'REPLICATES', 50)
    y, fold, ids, table, streams, fits, linear_p = environment()
    arrays = dict(y=y, row_id=table.index.to_numpy(), outer_fold=fold)
    full = dict(metrics={}, paired_ap={})
    for arm, group in R.CANDIDATES.items():
        for name in group:
            full['metrics'][f'{arm}.{name}'] = dict(probability_by_fold=[False]*5, folds=[{}]*5,
                                                     pooled=dict(recall=1., ap=.4, roc_auc=.7))
            for k in range(5):
                for col, v in (linear_p[k] if name == 'linear' else streams[name]).items():
                    arrays[f'{arm}.{k}.{name}.outer.{col}'] = v[fold == k]
    for label in ('glass.linear / glass.formula', 'glass.normalized / glass.formula', 'blackbox.linear / blackbox.meta'):
        full['paired_ap'][label] = dict(role='primary AP', interval=[0, 0], benefit=0, sd=0)
    log = []

    def inner(run, arm, k, **kwargs):
        at = fold != k
        local = {f'inner_label.{k}': y[at], f'inner_row.{k}': table.index.to_numpy()[at], f'inner_fold.{k}': ids[at],
                 'stage1_proba': table.stage1_proba.to_numpy()[at]}
        locks = {}
        for name in R.CANDIDATES[arm]:
            key = (R.L0 if name == 'linear' else name) + '.inner'
            locks[name] = dict(inner_key=key, disposition='eligible', probability=name == 'linear',
                               cut=None if name in land.FORMULAS else (1/3 if name == 'linear' else .5))
            local.update({f'{arm}.{k}.{key}.{c}': v[at] for c, v in
                          (linear_p[k] if name == 'linear' else streams[name]).items()})
        locks['linear'].update(selected=R.L0, fits=fits[k])
        locks['formula']['configurations'] = [dict(lr=.08, ebm=.07)]*4
        return locks, local

    def outer(run):
        log.append(sorted(p.name for p in root.glob('*/*.json')))
        return {}, arrays
    monkeypatch.setattr(op, 'parents', lambda: full)
    monkeypatch.setattr(op.predictive, 'fitting_local', inner)
    monkeypatch.setattr(op.predictive, 'load', outer)
    monkeypatch.setattr(transfer, 'inventory', lambda: ({}, {}))
    operating = op.run_policy()
    landscape = land.run(operating=operating)
    value = R.supplement()
    value['parents'] = {f'pr45/{run}/{name}': op.records.read_run_record(run, name, root=root)['content_sha256']
                        for run, names in ((operating, ('operating_locks', 'operating_evaluation')),
                                           (landscape, ('landscape_locks', 'operating_landscape'))) for name in names}
    monkeypatch.setattr(R, 'supplement', lambda: value)
    monkeypatch.setattr(R, 'OPERATING', operating)
    monkeypatch.setattr(R, 'STEP4B', landscape)
    monkeypatch.setattr(R, 'inputs', lambda arm: table)
    log.clear()
    return root, log


def test_registered_locks_precede_outer_join_and_replay_is_fit_free(sealed, monkeypatch):
    root, log = sealed
    registration = R.register()
    run = R.run(registration)
    assert len(log) == 1 and 'refinement_locks.json' in log[0] and 'refinement_evaluation.json' not in log[0]
    (locks, _), (evaluation, _) = R.read(run)
    assert locks['registration']['run'] == registration and evaluation['refinement_locks'] == locks['content_sha256']
    accounting = locks['fits']['accounting']
    assert accounting['launched'] <= R.CAP and accounting['launched'] + accounting['reused'] == 120
    assert accounting['failed'] == 0 and evaluation['upstream_fits'] == 0
    for part in locks['partitions'].values():
        assert part['selected'] in ('L0', *R.SELECTABLE) and part['l0_reconstruction_max_abs'] <= 1e-12
        for name, group in part['policies'].items():
            for profile, by_budget in group.items():
                assert by_budget['0'] is None or by_budget['0']['inner']['coverage'] == 1
                for b, lock in by_budget.items():
                    assert lock is None or max(lock['deferred'].values()) <= float(b)*part['reference']['rows']
    for stream in evaluation['streams'].values():
        for ev in (ev for group in stream.get('policies', {}).values() for ev in group.values() if 'pooled' in ev):
            outer = ev['outer']
            assert ev['fitting_local']['feasible'] and len(outer['target']['met']) == 5
            assert outer['compliant'] == (all(outer['target']['met']) and outer['target']['pooled_met'] and all(
                all(r['met']) and r['pooled_met'] for r in outer['review_budget'].values()))
    roles = {c['role'] for c in evaluation['comparisons'].values()}
    assert roles >= {'primary', 'descriptive full coverage', 'descriptive budget 0.05', 'descriptive matched coverage'}
    for label, c in evaluation['comparisons'].items():
        if c['role'] == 'descriptive matched coverage' and 'secondary' in c:
            gap = np.subtract(c['retained']['candidate'], c['retained']['reference'])
            assert c['verdict'] == 'descriptive' and abs(c['coverage_gap'] - gap.sum()/1500) < 1e-12
    assert 'ece_interval' in evaluation['streams']['glass.linear']['variants_outer']['L0']
    assert len(evaluation['mechanisms']['observed_fitting_local']) == 10
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from feature_research import operating_figures as figures
    for fig in (figures.routing_coefficients(locks), figures.profile_policies(evaluation)):
        assert fig.axes
        plt.close(fig)
    monkeypatch.setattr(R, 'indicator_ridge', lambda *a, **k: pytest.fail('optimization during replay'))
    assert R.run(registration, verify=run) == run
    path = root / run / 'refinement_evaluation.npz'
    path.write_bytes(path.read_bytes()[:-8] + bytes(8))
    with pytest.raises(Exception):
        R.run(registration, verify=run)


def test_changed_registration_parent_blocks_evaluation(sealed, monkeypatch):
    registration = R.register()
    changed = dict(R.supplement(), parents={k: '0'*64 for k in R.supplement()['parents']})
    monkeypatch.setattr(R, 'supplement', lambda: changed)
    with pytest.raises(ValueError, match='Changed supplement parent'):
        R.run(registration)
