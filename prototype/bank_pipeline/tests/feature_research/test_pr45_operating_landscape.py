from fractions import Fraction
from itertools import product
from math import ceil

import numpy as np
import pytest

from feature_research import arbiter_landscape as L, arbiter_operating as op, arbiter_transfer as transfer
from feature_research import stage4_policy

COLUMNS = ((1, 1), (1, 0), (0, 1), (0, 0))


def counts(y, d, keep):
    return [int(np.count_nonzero(keep & (d == a) & (y == b))) for a, b in COLUMNS]


def tied(n=240, seed=3):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < .3).astype(int)
    return y, (rng.random(n) < .4 + .3*y).astype('i1'), np.round(rng.random(n) + .3*y, 1)


def test_tie_curve_is_complete_preserves_ties_and_reports_zero_coverage():
    y, d, c = tied()
    cuts, curve = L.tie_curve(y, d, c)
    assert cuts[0] == np.inf and np.array_equal(cuts[1:], np.unique(c)[::-1]) and not curve[0].any()
    for cut, row in zip(cuts[1:], curve[1:]):
        assert row.tolist() == counts(y, d, c >= cut)
    reference = stage4_policy.risk_curve(y, d, c, op.COST)
    assert np.array_equal(curve[1:], reference[['tp', 'fp', 'fn', 'tn']].to_numpy())
    empty = L.measures(curve[0], y.sum(), len(y) - y.sum(), np.count_nonzero(d == y))
    assert np.isnan(empty['accuracy']) and np.isnan(empty['precision']) and empty['effective_recall'] == 0
    assert empty['loss_0.25'] == .25 and empty['coverage'] == 0
    strata = np.arange(len(y)) % 3
    assert np.array_equal(L.tie_curve(y, d, c, strata)[1].sum(axis=1), curve)


def test_measures_match_registered_summary():
    y, d, c = tied(seed=5)
    for keep in (c >= .6, np.ones(len(y), bool), c >= 1.2):
        row = op.summary(y, d, keep)
        m = L.measures(np.array(counts(y, d, keep)), y.sum(), len(y) - y.sum(), np.count_nonzero(d == y))
        for key in ('coverage', 'precision', 'recall', 'effective_recall', 'f1', 'f2', 'positive_retention',
                    'negative_retention', 'retained_prevalence', 'correct_deferred', 'wrong_deferred'):
            assert m[key] == pytest.approx(row[key])
        assert m['loss_0.25'] == pytest.approx(row['loss']) and m['loss_0.5'] == pytest.approx(row['sensitivity']['0.5'])
        assert m['accuracy'] == pytest.approx((row['tp'] + row['tn'])/row['kept'])


def test_prescriptions_keep_ties_match_commit4_and_distinguish_realized_coverage():
    y, d, c = tied(seed=7)
    cuts = L.prescribe(c)
    ordered = np.sort(c)[::-1]
    for g, cut in zip(L.PERCENT, cuts):
        expected = 0. if g == 1 else ordered[ceil(Fraction(str(float(g)))*len(c)) - 1]
        assert cut == expected and np.count_nonzero(c >= cut) >= ceil(g*len(c))
    realized = L.at_cuts(*L.tie_curve(y, d, c), cuts).sum(axis=1)/len(c)
    assert (realized > np.array(L.PERCENT, float) + 1e-9).any()       # ties overshoot some prescriptions


def brute(y, s, parts, floors, min_tp, strict):
    """Every (top g, bottom h) group pair, evaluated row by row."""
    values = np.unique(s)
    G, rows = len(values), []
    for g, h in product(range(G + 1), repeat=2):
        if g + h > G:
            continue
        upper = s >= values[G - g] if g else np.zeros(len(s), bool)
        lower = s <= values[h - 1] if h else np.zeros(len(s), bool)
        keep, d = upper | lower, upper.astype('i1')
        ok = True
        for m, (kept, pos, neg), need in zip(parts, floors, min_tp):
            tp, fp, fn, tn = counts(y[m], d[m], keep[m])
            ok &= tp + fp + fn + tn >= kept and tp + fn >= pos and fp + tn >= neg and tp >= need
        tp, fp, fn, tn = counts(y, d, keep)
        rows.append((g, h, ok, fp + 2*fn + .25*(len(y) - keep.sum()), tp + fp + fn + tn, fp + fn))
    return rows


@pytest.mark.parametrize('strict', [False, True])
def test_two_cut_engine_is_exact_and_translates_to_numeric_policies(strict):
    rng = np.random.default_rng(11)
    y = (rng.random(150) < .35).astype(int)
    s = np.round(rng.normal(size=150) + y, 1)
    parts = [np.ones(150, bool), np.arange(150) % 2 == 0, np.arange(150) % 2 == 1]
    engine = L.TwoCut(y, s, parts)
    floors = engine.floors(coverage=.5, retention=.5, count=5)
    need = [10, 4, 4]
    rows = brute(y, s, parts, floors, need, strict)
    h = engine.by_recall(floors, .25, need)
    for g in range(engine.G + 1):
        feasible = [r for r in rows if r[0] == g and r[2]]
        assert (h[g] < 0) == (not feasible)
        if feasible:
            assert min(r[3] for r in feasible) == pytest.approx(next(r[3] for r in rows if r[:2] == (g, h[g])))
    for errors, bins in ((True, 20), (False, 20)):
        gh = engine.by_coverage(errors, engine.floors(coverage=0., count=5), bins=bins)
        free = [r for r in brute(y, s, parts, engine.floors(coverage=0., count=5), [0, 0, 0], strict) if r[2]]
        for b in range(bins + 1):
            inside = [r for r in free if (bins*r[4])//150 == b]
            assert (gh[b, 0] < 0) == (not inside)
            if inside:
                value = (lambda r: r[5]) if errors else (lambda r: r[3])
                got = next(r for r in free if r[:2] == tuple(gh[b]))
                assert value(got) == pytest.approx(min(map(value, inside)))
    score = dict(s=s, strict=strict)
    for g, hh in ((3, 4), (0, 5), (5, 0), (engine.G - 7, 7)):
        pol = engine.policy(g, hh)
        d, keep = L.apply_policy(score, pol)
        assert counts(y, d, keep) == engine.counts(g, hh).tolist()
    if strict:                                 # formula semantics: native decision m > 0 at full coverage
        h0 = int(np.count_nonzero(np.unique(s) <= 0))
        d, keep = L.apply_policy(score, engine.policy(engine.G - h0, h0))
        assert keep.all() and np.array_equal(d == 1, s > 0)


def test_swept_families_never_beat_the_exact_frontier():
    rng = np.random.default_rng(2)
    y = (rng.random(400) < .3).astype(int)
    fold = np.arange(400) % 5
    score = dict(s=np.round(rng.normal(size=400) + 1.2*y, 2), strict=False)
    engine, gh, _ = L.exact_frontiers(y, fold, score)
    thresholds = np.quantile(score['s'], np.linspace(0, 1, 30))
    for kind in ('distance', 'probability'):
        best, heat = L.family_frontier(y, fold, dict(score, s=1/(1+np.exp(-score['s']))) if kind == 'probability'
                                       else score, kind, thresholds, np.linspace(0, 1, 5))
        assert heat.shape == (30, 5, 4)
    best, _ = L.family_frontier(y, fold, score, 'distance', np.r_[score['s'].min() - 1, np.unique(score['s'])])
    gap = L._gap(engine, gh, best, 'test')
    assert all(v is None or v >= -1e-12 for v in gap.values())


def formula_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    terms = np.round(rng.normal(size=(n, 3))*[.3, .2, .1], 2)
    terms[rng.random(n) < .4, 2] = 0
    pos, neg = np.maximum(terms, 0).sum(1), -np.minimum(terms, 0).sum(1)
    return dict(terms=terms, decision=(pos > neg).astype('i1'), confidence=np.maximum(pos, neg),
                ranking=rng.random(n))


def test_formula_semantics_vote_margin_and_registered_alternative():
    frame = formula_frame()
    score = L.decision_score('formula', frame)
    d, c = L.joint(score, 0., 'vote')
    assert np.array_equal(d, frame['decision']) and np.array_equal(c, frame['confidence'])
    d, conf = L.constructions('formula', frame, score, 0., False)
    lock = dict(class_cut=None, confidence='absolute signed sum', cut=0.)
    assert np.array_equal(conf['margin'], op.actions(frame, lock)[1])
    assert np.array_equal(conf['registered'], op.actions(frame, dict(lock, confidence='winning vote'))[1])
    broken = dict(frame, confidence=frame['confidence'] + 1e-9)
    with pytest.raises(ValueError, match='parity'):
        L.decision_score('formula', broken)


def test_rank_map_is_label_free_and_tie_preserving():
    d = np.array([1, 1, 1, 0, 0, 0, 0])
    c = np.array([.9, .5, .5, .1, .2, .2, .3])
    apply, _ = L.rank_map(d, c)
    r = apply(d, c)
    assert r[1] == r[2] and r[5] == r[4] and r.max() == 1 and np.all(r > 0)
    assert apply(np.array([0, 1]), np.array([.05, 1.])).tolist() == [0., 1.]


# --------------------------------------------------------------------------- end-to-end boundary and replay
def synthetic(n=1500, seed=4):
    rng = np.random.default_rng(seed)
    p = 1/(1 + np.exp(-rng.normal(-1.2, 1.3, n)))
    y = (rng.random(n) < p).astype(int)
    fold = np.tile(np.arange(5), n//5)
    frame = formula_frame(n, seed)
    frame['terms'][:, 0] += np.round(.4*(y - .3), 2)
    pos, neg = np.maximum(frame['terms'], 0).sum(1), -np.minimum(frame['terms'], 0).sum(1)
    frame.update(decision=(pos > neg).astype('i1'), confidence=np.maximum(pos, neg), ranking=np.round(p, 3))
    scaled = frame['terms']*.9
    side = np.maximum(scaled, 0).sum(1), -np.minimum(scaled, 0).sum(1)
    streams = dict(formula=frame, normalized=dict(frame, terms=scaled, confidence=np.maximum(*side),
                                                  decision=(side[0] > side[1]).astype('i1')),
                   linear=dict(ranking=np.round(p, 3)), meta=dict(ranking=np.round(.5*p + .25 + .1*y, 2)))
    for name in ('linear', 'meta'):
        cut = 1/3 if name == 'linear' else .5
        streams[name].update(decision=(streams[name]['ranking'] >= cut).astype('i1'),
                             confidence=np.abs(streams[name]['ranking'] - cut))
    return y, fold, streams


@pytest.fixture
def sealed(tmp_path, monkeypatch):
    protocol = op.reg.protocol()
    protocol['endpoints']['uncertainty']['replicates'] = 4
    monkeypatch.setattr(op.reg, 'protocol', lambda: protocol)
    monkeypatch.setattr(op.reg, 'ROOT', tmp_path)
    serial = iter(range(1, 100))
    monkeypatch.setattr(op.records, 'new_run_id', lambda commit: f'c{commit}_20990101_{next(serial):06d}')
    y, fold, streams = synthetic()
    ids = np.arange(len(y)) % 3
    arrays = dict(y=y, row_id=np.arange(len(y)), outer_fold=fold)
    full = dict(metrics={}, paired_ap={})
    names = dict(glass=('formula', 'normalized', 'linear', 'meta'), blackbox=('formula', 'linear', 'meta'))
    for arm, group in names.items():
        for name in group:
            full['metrics'][f'{arm}.{name}'] = dict(probability_by_fold=[False]*5, folds=[{}]*5,
                                                     pooled=dict(recall=1., ap=.4, roc_auc=.7))
            for k in range(5):
                for col, v in streams[name].items():
                    arrays[f'{arm}.{k}.{name}.outer.{col}'] = v[fold == k]
    for label in ('glass.linear / glass.formula', 'glass.normalized / glass.formula', 'blackbox.linear / blackbox.meta'):
        full['paired_ap'][label] = dict(role='primary AP', interval=[0, 0], benefit=0, sd=0)
    log = []

    def inner(run, arm, k, **kwargs):
        at = fold != k
        local = {f'inner_label.{k}': y[at], f'inner_row.{k}': arrays['row_id'][at], f'inner_fold.{k}': ids[at],
                 'stage1_proba': np.full(at.sum(), .3)}
        locks = {}
        for name in names[arm]:
            locks[name] = dict(inner_key=name + '.inner', disposition='eligible', probability=name == 'linear',
                               cut=None if name in L.FORMULAS else (1/3 if name == 'linear' else .5))
            local.update({f'{arm}.{k}.{name}.inner.{c}': v[at] for c, v in streams[name].items()})
        return locks, local

    def outer(run):
        log.append(sorted(p.name for p in tmp_path.glob('*/*.json')))
        return {}, arrays
    monkeypatch.setattr(op, 'parents', lambda: full)
    monkeypatch.setattr(op.predictive, 'fitting_local', inner)
    monkeypatch.setattr(op.predictive, 'load', outer)
    monkeypatch.setattr(transfer, 'inventory', lambda: ({}, {}))
    operating = op.run_policy()
    log.clear()
    fit = lambda *a, **k: pytest.fail('model fitting in a fit-free landscape')
    monkeypatch.setattr(transfer.pred.comp.FORMULA, 'fit', fit)
    monkeypatch.setattr(transfer.pred.linear, 'ridge', fit)
    monkeypatch.setattr(transfer.pred, 'balance_ridge', fit)
    return tmp_path, operating, log


def test_locks_precede_outer_join_and_verify_replays_fit_free(sealed):
    root, operating, log = sealed
    run = L.run(operating=operating)
    assert 'landscape_locks.json' in log[0] and 'operating_landscape.json' not in log[0]
    record, arrays = L.read(run)
    locks = op.records.read_run_record(run, L.LOCKS, root=root)
    assert record['landscape_locks'] == locks['content_sha256'] and record['predictive_fits'] == 0
    assert set(record['streams']) == {'glass.formula', 'glass.normalized', 'glass.linear', 'glass.meta',
                                      'blackbox.formula', 'blackbox.linear', 'blackbox.meta'}
    for key, stream in record['streams'].items():
        assert stream['role'] == ('crossover cell' if key.split('.')[1] in L.CROSSOVER else 'registered challenger')
        locked = stream['deciles']['locked']['registered']
        assert [r['prescribed'] for r in locked] == pytest.approx(np.arange(.1, 1.01, .1))
        assert all(r['coverage'] >= 0 and len(r['cut']) == 5 for r in locked)
        assert arrays[f'locked.{key}.registered.counts'].shape == (100, 4)
    assert L.run(verify=run, operating=operating) == run
    path = root / run / 'operating_landscape.npz'
    path.write_bytes(path.read_bytes()[:-8] + bytes(8))
    with pytest.raises(Exception):
        L.run(verify=run, operating=operating)


def test_inventory_reports_executed_not_permitted_searches(sealed):
    root, operating, _ = sealed
    locks, _, inventory = L.commit4(operating)
    for key, entry in inventory['candidates'].items():
        arm, name = key.split('.')
        parts = [locks['partitions'][f'{arm}.{k}'][name] for k in range(5)]
        assert entry['expansion_executed'] == [bool(p['expanded']) for p in parts]
        assert sum(len(v['partitions']) for v in entry['searched'].values()) == \
            sum(len(p['base']) + len(p['expanded']) for p in parts)
        low = [v for label, v in entry['searched'].items() if label.endswith('| 0.3')]
        assert all(v['exclusions'].get('prescription below the 0.50 deployable minimum') == 5 for v in low)


def test_figures_render_from_the_record(sealed):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from feature_research import operating_figures as figures
    root, operating, _ = sealed
    record, arrays = L.read(L.run(operating=operating))
    built = 0
    for _, fig in figures.all_figures(record, arrays):
        built += bool(fig.axes)
        plt.close(fig)
    assert built == 9 + sum(len(s['joint_constructions']) for s in record['streams'].values())
    assert set(figures.tables(record)) == {'inventory', 'quality', 'points', 'frontier', 'deciles'}
    assert len(figures.percent_table(record, arrays, 'glass.linear')) == 100
