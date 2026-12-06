"""PR 46 Commit 2, Step 2B: stage value, recoverable errors, deferral headroom, screens and the decision table."""
import json
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from feature_research import stage_value as S
from feature_research import stage_value_inputs as V
from tests.feature_research.test_pr43_stage4_nested import _table
from upstream_regeneration.records import file_sha256_lf

land = V.land
STEP2A_RUN = 'c2_20261205_142337'
LANDSCAPE_RUN = 'c4_20990101_000000'
CONTRACT = 'feature_research/arbiter_landscape.py'


# --------------------------------------------------------------------------- synthetic boundary
def _calibrated(raw, fold):
    """Isotonic-like fold maps: monotone steps of raw (ties within a fold), except fold 4 (no map applied)."""
    p = np.minimum(np.floor(raw * 8) / 8 + .02 + .001 * fold, .999)
    return np.where(fold == 4, raw, p)


def _stream(name, t, rng):
    p1, p3 = t.stage1_proba.to_numpy(), t.stage3_proba.to_numpy()
    if name in ('formula', 'normalized'):
        terms = np.column_stack([np.log(np.clip(p1, 1e-3, 1) / .15), np.log(np.clip(p3, 1e-3, 1) / .15),
                                 rng.normal(0, .05, len(t))])
        pos, neg = np.maximum(terms, 0).sum(1), -np.minimum(terms, 0).sum(1)
        return dict(decision=(pos > neg).astype('i1'), ranking=pos - neg, confidence=np.maximum(pos, neg),
                    terms=terms)
    if name == 'linear':
        p = 1 / (1 + np.exp(-(S.clipped_logit(p1) + S.clipped_logit(p3)) / 2))
        return dict(decision=(p >= 1 / 3).astype('i1'), ranking=p, confidence=np.abs(p - 1 / 3))
    raw = np.clip(.5 * p1 + .5 * p3 + rng.normal(0, .08, len(t)), 0, 1)
    return dict(decision=(raw >= .5).astype('i1'), ranking=raw, confidence=np.abs(raw - .5))


def _frontier(y, d, c, recall_bins):
    """A per-bin store of attainable retained sets of fixed calls (stand-in for the PR 45 exact frontiers)."""
    cuts, counts = land.tie_curve(y, d, c)
    P, N = int(y.sum()), len(y)
    out = np.full((1001, 4), -1, np.int64)
    best = np.full(1001, np.inf)
    for row in counts:
        b = (1000 * row[0]) // P if recall_bins else (1000 * row.sum()) // N
        loss = (row[1] + 2 * row[2] + .25 * (N - row.sum())) / N
        if loss < best[b]:
            best[b], out[b] = loss, row
    return out


def _landscape(view):
    arrays, fold = {}, view.outer_fold
    for arm, names in land.CANDIDATES.items():
        y = view.tables[arm].y.to_numpy().astype(int)
        for name in names:
            s = view.streams[f'{arm}.{name}']
            d, c = s['decision'].astype(int), s['confidence']
            counts = np.zeros((100, 4), np.int64)
            for k in range(5):
                at = fold == k
                counts += land.at_cuts(*land.tie_curve(y[at], d[at], c[at]), land.prescribe(c[~at]))
            arrays[f'locked.{arm}.{name}.registered.counts'] = counts.astype(np.int32)
            curve = land.tie_curve(y, d, c)
            arrays[f'outer.{arm}.{name}.registered.prescribed_counts'] = land.at_cuts(
                *curve, land.prescribe(c)).astype(np.int32)
            for label in ('recall_loss', 'recall_loss_c10', 'recall_loss_c50', 'coverage_loss'):
                arrays[f'frontier.{arm}.{name}.{label}.counts'] = _frontier(y, d, c, label != 'coverage_loss')
    return arrays


def _cuts(name):
    return [None if name in land.FORMULAS else 1 / 3 if name == 'linear' else .5] * 5


def _provenance(view):
    """Authenticated-record stand-ins for the PR 45 landscape and its locks, consistent with a synthetic view."""
    b = view.boundary
    streams = {f'{arm}.{name}': dict(points=dict(full_coverage=dict(pooled=S._counts(
        view.tables[arm].y.to_numpy().astype(int), view.streams[f'{arm}.{name}']['decision']))))
        for arm, names in land.CANDIDATES.items() for name in names}
    locks = dict(content_sha256='k' * 64, parent=b['bound']['seal']['content_sha256'],
                 partitions={f'{arm}.{k}': {name: dict(class_cut=_cuts(name)[k]) for name in names}
                             for arm, names in land.CANDIDATES.items() for k in range(5)})
    landscape = dict(content_sha256=b['bound']['landscape']['content_sha256'], parent=locks['parent'],
                     landscape_locks=locks['content_sha256'], streams=streams,
                     code=dict(files_sha256_lf={CONTRACT: file_sha256_lf(V.BANK / CONTRACT)}))
    return dict(run=LANDSCAPE_RUN, landscape=landscape, locks=locks)


@pytest.fixture(autouse=True)
def synthetic_provenance(monkeypatch):
    monkeypatch.setattr(S, 'landscape_provenance', _provenance)


def _view(n=2400, seed=5, landscape=True, inner_decision=None, parent=None):
    rng = np.random.default_rng(seed)
    glass = _table(n=n, seed=seed)
    fold = glass.stage3_fold.to_numpy()
    glass['stage3_raw'] = np.clip(glass.stage3_proba + rng.normal(0, .04, n), 0, 1)
    glass['stage3_proba'] = _calibrated(glass.stage3_raw.to_numpy(), fold)
    opaque = glass.copy()
    opaque['stage1_proba'] = np.clip(glass.stage1_proba + rng.normal(0, .03, n), .001, .999)
    opaque['stage3_raw'] = np.clip(glass.stage3_raw + rng.normal(0, .04, n), 0, 1)
    opaque['stage3_proba'] = _calibrated(opaque.stage3_raw.to_numpy(), fold)
    tables = dict(glass=glass, blackbox=opaque)
    streams, meta = {}, {}
    for arm, names in land.CANDIDATES.items():
        for name in names:
            streams[f'{arm}.{name}'] = _stream(name, tables[arm], rng)
            meta[f'{arm}.{name}'] = dict(probability=name == 'linear', cuts=_cuts(name))
    y = glass.y.to_numpy().astype(int)
    inner = {}
    for k in range(5):
        fit = fold != k
        inner[k] = dict(row=np.flatnonzero(fit), label=y[fit], fold=fold[fit])
        for arm in V.ARMS:
            ref = streams[f'{arm}.{land.REFERENCE[arm]}']['decision'][fit]
            inner[k][arm] = ref if inner_decision is None else inner_decision(ref)
    adopted = {arm: dict(effective_recall=float(np.sum((streams[f'{arm}.{land.REFERENCE[arm]}']['decision'] == 1)
                                                       & (y == 1)) / y.sum())) for arm in V.ARMS}
    b = dict(stage4=dict(streams=meta, adopted=adopted,
                         voter_cuts={arm: [dict(stage1=.2 + .01 * k, stage3=.25) for k in range(5)] for arm in V.ARMS}),
             production_thresholds={arm: dict(stage1=dict(cut=.3), stage3=dict(cut=.5)) for arm in V.ARMS},
             calibration=V.calibration_structure(tables),
             bound=dict(seal=dict(content_sha256='s' * 64, arrays={}),
                        landscape=dict(content_sha256='l' * 64, arrays={},
                                       record=f'{LANDSCAPE_RUN}/operating_landscape')),
             parents=dict(commit4_and_step4b={f'pr45/{LANDSCAPE_RUN}/landscape_locks': 'k' * 64}),
             producers=dict(roles={'stage1.lr': dict(sha256='p' * 64)}, tables_sha256=dict(glass='t', blackbox='u')))
    inventory = V.records.read_run_record(STEP2A_RUN, V.INVENTORY, root=V.ROOT)
    run_id = 'c2_20990101_000000'
    recs = {V.BOUNDARY: dict(b, content_sha256='b' * 64), V.INVENTORY: inventory,
            V.REGISTERED: dict(content_sha256='r' * 64)}
    if parent is not None:                                         # a written, authenticable Step 2A parent run
        current = V.records.start_run(commit=2, seeds={}, notebook=S.n.NOTEBOOK, root=parent, code_files=())
        bodies = {V.BOUNDARY: dict(b, dependencies=[]), V.INVENTORY: dict(arms=inventory['arms']),
                  V.REGISTERED: dict(registration=V.REGISTRATION_SHA256)}
        for name, body in bodies.items():
            V.records.write_run_record(current, name, body)
        run_id = current.run_id
        recs = {name: V.records.read_run_record(run_id, name, root=parent) for name in bodies}
    view = V.Boundary(run_id=run_id, records=recs, registration=V.registration(), tables=tables,
                      outer_fold=fold, streams=streams, inner=inner,
                      current=dict(status={}, restrictions=[], newly_unavailable=[]))
    if landscape:
        view.landscape = _landscape(view)
    return view


@pytest.fixture(scope='module')
def view():
    return _view()


@pytest.fixture(scope='module')
def glass(view):
    data = S.arm_data(view, 'glass')
    return data, S.members(data, view)


# --------------------------------------------------------------------------- supplement and boundary
def test_supplement_is_pinned_governs_the_registration_and_is_immutable(tmp_path, monkeypatch):
    spec = S.supplement()
    assert spec['governs']['canonical_sha256'] == V.REGISTRATION_SHA256 and spec['version'] == '1.1.0'
    conv = spec['conventions']
    assert {'S19_gate_evidence', 'S20_fixed_call_binding', 'S21_authentication'} <= set(conv)
    assert 'E5 median-split band screen' in conv['S19_gate_evidence']['rule']
    assert all(c['rule'] for c in conv.values())
    assert 'm = 0, ..., cap_P + cap_Q' in conv['S1_count_resolution']['rule']
    assert '91-point grid is reported unchanged' in conv['S1_count_resolution']['rule']
    assert set(conv['S15_research_directions']['directions']) == set(S.DIRECTIONS)
    changed = tmp_path / 'changed.json'
    changed.write_text(json.dumps(dict(spec, version='1.0.1')), encoding='utf-8')
    monkeypatch.setattr(S, 'SUPPLEMENT', changed)
    with pytest.raises(ValueError, match='Changed Step 2B supplement'):
        S.supplement()


def test_boundary_requires_the_accepted_step2a_digests(monkeypatch, view):
    accepted = {k: V.records.read_run_record(STEP2A_RUN, k, root=V.ROOT)['content_sha256'] for k in V.CONTENT}
    assert accepted == {k: S.STEP2A[k] for k in V.CONTENT}
    seen = []
    monkeypatch.setattr(V, 'read_boundary', lambda run_id, root=None: seen.append(run_id) or view)
    with pytest.raises(ValueError, match='Accepted Step 2A record changed: input_boundary'):
        S.boundary()
    assert seen == [STEP2A_RUN]


# --------------------------------------------------------------------------- groupings, matching, members
def test_equal_count_groups_keep_ties_whole_and_leave_spanned_groups_empty():
    s = np.r_[np.arange(10, 0, -1), np.zeros(10)]                 # one tie group spans the last half
    g = S.groups_by_count(s, 10)
    assert list(g[:10]) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4] and set(g[10:]) == {5}
    rng = np.random.default_rng(0)
    s = rng.integers(0, 40, 997).astype(float)
    g = S.groups_by_count(s, 10)
    for v in np.unique(s):
        assert len(set(g[s == v])) == 1                            # whole ties
    assert np.all(np.diff(g[np.argsort(-s, kind='stable')]) >= 0)  # descending score order


def test_matched_members_attain_each_partition_target_on_fitting_rows(glass):
    data, ms = glass
    y, fold = data['y'], data['fold']
    for name, score in (('stage1.b', data['p1']), ('stage3.b', data['r3'])):
        m = ms[name]
        assert m['available'] and m['tier'] == 'locked_outer'
        for k, rec in enumerate(m['matching']):
            fit = fold != k
            called = score[fit] >= rec['cut'] if rec['cut'] is not None else np.zeros(fit.sum(), bool)
            assert np.sum(called & (y[fit] == 1)) / np.sum(y[fit]) >= data['targets'][k] - 1e-12
            assert np.array_equal(m['d'][fold == k], score[fold == k] >= rec['cut'])
    gate = ms['c_gate.b']
    assert np.array_equal(gate['d'][data['routed']], (data['route'][data['routed']] == 'pass2').astype('i1'))
    assert ms['stage1.a']['tier'] == ms['stage3.a']['tier'] == 'historical_threshold'
    assert np.array_equal(ms['stage3.a']['d'], (data['r3'] >= .5).astype('i1'))   # C2: raw score
    assert ms['stage2']['matching'].startswith('unavailable') and np.all(ms['stage2']['d'][~data['routed']] == -1)
    assert ms['c_gate.full']['score'] is None and ms['glass.linear']['probability'] is not None
    assert ms['glass.formula']['probability'] is None and ms['glass.meta']['probability'] is None


def test_an_unattainable_target_makes_the_member_unavailable_and_nothing_is_relaxed():
    view = _view(n=1200, inner_decision=lambda d: np.ones_like(d))   # T_k = 1
    data = S.arm_data(view, 'glass')
    ms = S.members(data, view)
    assert data['targets'] == [1.0] * 5
    gate = ms['c_gate.b']                                          # routed pass1 positives cap its recall below 1
    assert not gate['available'] and gate['d'] is None
    assert any(r['status'] == 'infeasible' and r['reason'].startswith('unattainable') for r in gate['matching'])
    for k, r in enumerate(ms['stage1.b']['matching']):                # attained at the lowest positive score
        fit = data['fold'] != k
        assert r['status'] == 'attained' and r['recall'] == 1.0
        assert r['cut'] == data['p1'][fit & (data['y'] == 1)].min()
    boot = S.Replicates(data['y'], data['fold'])
    _, contrasts = S.stagewise(data, ms, boot)
    assert contrasts['loss.c_gate.b'] == dict(endpoint='whole-population loss at review cost 0.25',
                                              member='c_gate.b', available=False, classification='unavailable',
                                              reason='matched decisions unavailable (infeasible partition)')
    assert 'glass.loss.c_gate.b' not in boot.columns
    assert contrasts['loss.stage2']['classification'] == 'unavailable'
    tables = S.error_tables(data, ms, S.Replicates(data['y'], data['fold']))
    assert tables['c_gate.b'] == dict(available=False, tier='locked_outer')


# --------------------------------------------------------------------------- D2, D3, D4
def test_error_table_denominators_on_the_shared_issued_population(glass):
    data, ms = glass
    tables = S.error_tables(data, ms, S.Replicates(data['y'], data['fold']))
    y, ref = data['y'], ms['glass.formula']['d']
    t = tables['stage2']
    routed = data['routed']
    assert t['rows'] == routed.sum() and t['outside_shared'] == dict(member=0, reference=int((~routed).sum()))
    up = ms['stage2']['d']
    err, cor = routed & (up != y), routed & (up == y)
    rec, reg = err & (ref == y), cor & (ref != y)
    p = t['pooled']
    assert (p['recoveries'], p['regressions']) == (rec.sum(), reg.sum())
    assert p['recovery_rate'] == rec.sum() / err.sum() and p['regression_rate'] == reg.sum() / cor.sum()
    assert p['net_correction_rate'] == (rec.sum() - reg.sum()) / routed.sum()
    cost = np.where(y == 1, 2, 1)
    assert p['net_cost_correction'] == pytest.approx((cost[rec].sum() - cost[reg].sum()) / routed.sum())
    assert t['by_route']['uncertain']['rows'] == 0 and t['by_route']['uncertain']['recovery_rate'] is None
    assert sum(t['by_fold'][str(k)]['recoveries'] for k in range(5)) == p['recoveries']
    assert sum(t['by_class'][c]['regressions'] for c in '10') == p['regressions']


def test_voter_categories_outcomes_and_recovery_accounting(glass):
    data, ms = glass
    body, cats = S.voter_recovery(data, ms)
    pooled = body['strata']['pooled']
    assert sum(pooled[c]['rows'] for c in S.CATEGORIES) == len(data['y'])
    assert sum(pooled['outcomes'].values()) == len(data['y'])
    assert pooled['recoveries']['joint_miss'] == pooled['outcomes']['joint_miss_recovered']
    assert pooled['regressions']['unanimous_correct'] == pooled['outcomes']['introduced_error']
    lr, ebm, routed = data['lr'], data['ebm'], data['routed']
    two = ~routed & (lr != ebm)                                    # two active votes, one right: split, sole correct
    assert set(cats['category'][two]) == {'split'}
    assert pooled['sole_correct']['rows'] >= int(two.sum())
    y = data['y']
    wrong_all = (lr != y) & (ebm != y) & (~routed | ((data['route'] == 'pass2').astype(int) != y))
    assert np.array_equal(cats['category'] == 'joint_miss', wrong_all)
    a = pooled['association']['router']
    assert a['rows'] == routed.sum() and a['difference'] == pytest.approx(
        a['reference_wrong_given_voter_wrong'] - a['reference_wrong_given_voter_right'])
    assert {j['route'] for j in body['vote_counts']['pooled']['joint']} == set(np.unique(data['route']))


def test_hard_selector_ceiling_is_the_best_single_member_per_row(glass):
    data, ms = glass
    sel = S.hard_selector(data, ms, S.Replicates(data['y'], data['fold']))
    y = data['y']
    right = ((ms['stage1.b']['d'] == y) | (ms['stage3.b']['d'] == y) |
             (data['routed'] & (ms['stage2']['d'] == y)))
    u = sel['U_b']
    assert u['pooled']['recoverable'] == right.sum() and u['tier'] == 'locked_outer'
    loss = (np.sum(~right & (y == 0)) + 2 * np.sum(~right & (y == 1))) / len(y)
    assert u['pooled']['ceiling_loss'] == pytest.approx(loss)
    ref = S.row_loss(y, ms['glass.formula']['d'], np.ones(len(y), bool)).mean()
    assert u['delta_sel'] == pytest.approx(ref - loss)
    assert sel['U_a']['tier'] == 'historical_threshold'
    assert sel['U_b_reference']['pooled']['recoverable'] >= u['pooled']['recoverable']


# --------------------------------------------------------------------------- D5
def _brute(y, d, m, caps=None, floor=0):
    """Least retained error cost over every set of exactly m deferrals (exhaustive)."""
    best = None
    for rows in combinations(range(len(y)), m):
        keep = np.ones(len(y), bool)
        keep[list(rows)] = False
        dp, dq = int(np.sum(~keep & (y == 1))), int(np.sum(~keep & (y == 0)))
        tp = int(np.sum(keep & (d == 1) & (y == 1)))
        if caps and (dp > caps[0] or dq > caps[1]) or tp < floor:
            continue
        cost = int(np.sum(keep & (d == 1) & (y == 0)) + 2 * np.sum(keep & (d == 0) & (y == 1)))
        best = cost if best is None else min(best, cost)
    return best


def test_integer_resolved_headroom_matches_exhaustive_search(monkeypatch):
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1])
    d = np.array([1, 0, 1, 1, 0, 0, 1, 0, 0, 0, 0, 1])
    full = S._counts(y, d)
    N = len(y)
    budget = Fraction(1, 2)                                       # caps 2 positives, 3 negatives
    cap_p, cap_q, floor = S._caps(full, budget)
    assert (cap_p, cap_q, floor) == (2, 3, full['tp'] - 0)
    for label, path, caps, fl in (('unrestricted', S.oracle_path(y, d, full, 6), None, 0),
                                  ('safe', S.oracle_path(y, d, full, cap_p + cap_q, budget), (cap_p, cap_q), floor)):
        for c in S.COSTS:
            h = S._headroom(path, full, N, c)
            gains = [((full['fp'] + 2 * full['fn']) - b - c * m) / N
                     for m in range(len(path)) if (b := _brute(y, d, m, caps, fl)) is not None]
            assert h['headroom'] == pytest.approx(max(gains)), (label, c)
            assert h['headroom'] >= 0 and path[0, 0] >= 0                # m = 0 is always feasible


def test_deferral_references_use_the_same_calls_and_bound_executable_points(glass, view):
    data, ms = glass
    y, d = data['y'], ms['glass.formula']['d']
    binding = S.fixed_call_binding(view, data, 'glass.formula', d, view.landscape, _provenance(view))
    body, paths = S.deferral(y, d, 'glass.formula', view.landscape, None, binding)
    N = body['N']
    assert body['fixed_calls']['status'] == 'established'
    assert len(body['grid']) == 91 and body['grid'][0]['g'] == .1 and body['grid'][-1]['m'] == 0
    assert body['deployable_counts'] == [0, N - (N + 1) // 2]
    prim = body['safeguards']['primary']
    assert len(paths['primary']) == prim['cap_positives'] + prim['cap_negatives'] + 1
    for row in body['grid']:
        assert row['random']['label'] == 'expected'
        u = row['oracle_unrestricted']
        assert u['error_count_improvement'] >= row['random']['error_count_improvement'] - 1e-9
        if row['m'] > len(paths['primary']) - 1:
            assert row['oracle_primary'] == dict(feasible=False)
    h = body['headroom']
    for c in ('0.1', '0.25', '0.5'):
        assert h[c]['H_unres']['headroom'] >= h[c]['H_safe_scenario']['headroom'] >= h[c]['H_safe_primary']['headroom']
        assert h[c]['objective_imposed_primary'] == pytest.approx(h[c]['H_unres']['headroom'] -
                                                                  h[c]['H_safe_primary']['headroom'])
    ex = body['executable']
    assert ex['available'] and len(ex['points']) == 100 and ex['points'][-1]['m'] == 0
    for p in ex['points']:
        assert p['oracle_unrestricted']['cost_improvement']['0.25'] >= p['cost_improvement']['0.25'] - 1e-12
        if p['safeguards']['primary']['compliant'] and p['m'] > 0:
            assert p['shortfall'] >= -1e-12 and (p['capture'] is None or p['capture'] <= 1 + 1e-12)
            assert set(p['ordering']) == {'0.1', '0.25', '0.5', 'errors'}
            assert all(v['shortfall'] >= -1e-12 for v in p['ordering'].values())
    assert len(ex['exploratory']['points']) == 100 and ex['exploratory']['points'][-1]['m'] == 0
    changed = dict(view.landscape)
    changed['locked.glass.formula.registered.counts'] = changed['locked.glass.formula.registered.counts'] + 1
    unbound = S.fixed_call_binding(view, data, 'glass.formula', d, changed, _provenance(view))
    assert unbound['status'] == 'not established' and not unbound['checks']['locked_curve_full_row']
    other, _ = S.deferral(y, d, 'glass.formula', changed, None, unbound)
    assert other['executable']['available'] is False and other['executable']['reason'].startswith('fixed-call')
    assert other['headroom'] == body['headroom'] and other['frontier'] == body['frontier']
    restricted, _ = S.deferral(y, d, 'glass.formula', None, None)
    assert restricted['executable']['available'] is False and restricted['headroom'] == body['headroom']
    assert restricted['fixed_calls']['status'] == 'unavailable'


def test_fixed_call_binding_needs_row_level_identity_not_equal_counts(view):
    data = S.arm_data(view, 'glass')
    prov = _provenance(view)
    for stream in ('glass.formula', 'glass.meta', 'glass.linear'):
        d = np.asarray(view.streams[stream]['decision']).astype('i1')
        b = S.fixed_call_binding(view, data, stream, d, view.landscape, prov)
        assert b['status'] == 'established' and all(b['checks'].values()), stream
    d = np.asarray(view.streams['glass.meta']['decision']).astype('i1')
    y = data['y']
    called, missed = np.flatnonzero((d == 1) & (y == 1))[0], np.flatnonzero((d == 0) & (y == 1))[0]
    swapped = d.copy()
    swapped[[called, missed]] = swapped[[missed, called]]          # same confusion counts, different rows
    assert S._counts(y, swapped) == S._counts(y, d)
    b = S.fixed_call_binding(view, data, 'glass.meta', swapped, view.landscape, prov)
    assert b['status'] == 'not established'
    assert [k for k, v in b['checks'].items() if not v] == ['contract_reproduces_calls_row_by_row']
    moved = dict(prov, locks=dict(prov['locks'], partitions={**prov['locks']['partitions'],
                                                             'glass.2': dict(prov['locks']['partitions']['glass.2'],
                                                                             meta=dict(class_cut=.45))}))
    b = S.fixed_call_binding(view, data, 'glass.meta', d, view.landscape, moved)
    assert not b['checks']['class_cuts_are_sealed_cuts'] and b['status'] == 'not established'
    orphan = dict(prov, landscape=dict(prov['landscape'], parent='x' * 64))
    b = S.fixed_call_binding(view, data, 'glass.meta', d, view.landscape, orphan)
    assert not b['checks']['landscape_and_locks_descend_from_bound_seal']
    edited = dict(prov, landscape=dict(prov['landscape'], code=dict(files_sha256_lf={CONTRACT: '0' * 64})))
    assert not S.fixed_call_binding(view, data, 'glass.meta', d, view.landscape,
                                    edited)['checks']['construction_contract_unchanged']
    assert S.fixed_call_binding(view, data, 'glass.meta', d, None, prov)['status'] == 'unavailable'


# --------------------------------------------------------------------------- E5 and D6
def test_fold_local_e5_groups_and_weighted_concordance(glass):
    data, _ = glass
    group = S.e5_groups(data, V.calibration_structure({'glass': data['table']})['arms']['glass'])
    f3 = data['stage3_fold']
    assert np.all(group[f3 == 4] == -1)                           # fold 4: no map applied
    for g in np.unique(group[group >= 0]):
        at = group == g
        assert len(set(f3[at])) == 1 and len(set(data['p3'][at])) == 1 and len(set(data['r3'][at])) >= 2
    recorded = V.calibration_structure({'glass': data['table']})['arms']['glass']
    recorded['0'] = dict(recorded['0'], eligible_groups=recorded['0']['eligible_groups'] + 1)
    with pytest.raises(ValueError, match='E5 groups differ'):
        S.e5_groups(data, recorded)
    rng = np.random.default_rng(1)
    strata, raw = rng.integers(0, 3, 60), rng.integers(0, 6, 60).astype(float)
    y, w = rng.integers(0, 2, 60), rng.integers(0, 3, 60).astype(float)
    num = den = 0.
    for i in range(60):
        for j in range(60):
            if strata[i] == strata[j] and y[i] == 1 and y[j] == 0:
                den += w[i] * w[j]
                num += w[i] * w[j] * (1. if raw[i] > raw[j] else .5 if raw[i] == raw[j] else 0.)
    c, p = S.concordance(S._plan(strata, raw, y), w[None, :])
    assert c[0] == pytest.approx(num) and p[0] == pytest.approx(den)


def test_e5_screen_support_and_fold_rules():
    folds = {str(k): dict(value=.6, pairs=500, supported=True) for k in range(5)}
    split = {k: dict(value=.58, pairs=900) for k in ('route', 'stage1_quintile', 'reference_quintile')}
    entry = dict(value=.6, pairs=5000, ci95=[.55, .65], folds=folds, confounding=split)
    assert S.e5_screen(dict(entry)) == 'positive'
    assert S.e5_screen(dict(entry, pairs=999)) == 'insufficient evidence'
    few = {k: dict(v, supported=k < '3', pairs=50 if k >= '3' else 500) for k, v in folds.items()}
    assert S.e5_screen(dict(entry, folds=few)) == 'insufficient evidence'
    one_off = dict(folds, **{'0': dict(value=.4, pairs=500, supported=True),
                             '1': dict(value=.45, pairs=500, supported=True)})
    assert S.e5_screen(dict(entry, folds=one_off)) == 'negative'
    assert S.e5_screen(dict(entry, ci95=[.49, .65])) == 'negative'
    weak = dict(split, route=dict(value=.505, pairs=900))
    assert S.e5_screen(dict(entry, confounding=weak)) == 'negative'


def test_band_screen_counts_supported_cells_and_fold_signs(glass):
    data, ms = glass
    group = S.e5_groups(data, V.calibration_structure({'glass': data['table']})['arms']['glass'])
    d = ms['glass.formula']['d']
    body, band = S.band_screen(data, 'glass.formula', d, ms['glass.formula']['score'], group)
    assert set(body['items']) == set(S.EVIDENCE) and band.min() == 0 and band.max() == 9
    e1 = body['items']['E1_disagreement']
    assert len(e1['cells']) == 20 and e1['supported_cells'] == sum(c['supported'] for c in e1['cells'])
    for c in e1['cells']:
        if c['supported']:
            assert min(c['first']['rows'], c['second']['rows']) >= 30
    e5 = body['items']['E5_calibration_residual']
    assert e5['eligible_rows'] == int((group >= 0).sum())
    strata = S.evidence_strata(data, d, group)
    assert not strata['E5_calibration_residual'][0][group < 0].any()
    assert np.array_equal(strata['E3_router_support'][0], ~data['routed'])


# --------------------------------------------------------------------------- run, replay, stops, decision table
def _no_fits(monkeypatch):
    import sklearn.isotonic
    import sklearn.linear_model
    for cls in (sklearn.isotonic.IsotonicRegression, sklearn.linear_model.LogisticRegression):
        monkeypatch.setattr(cls, 'fit', lambda *a, **k: pytest.fail('a model was fitted'))
    monkeypatch.setattr(V, 'producers', lambda *a, **k: pytest.fail('a producer was opened'))
    monkeypatch.setattr(V, 'read_boundary', lambda *a, **k: pytest.fail('the boundary was re-read'))


def test_run_writes_bound_records_replays_and_classifies(tmp_path, monkeypatch, view):
    _no_fits(monkeypatch)
    monkeypatch.setattr(S, 'REPLICATES', 60)
    monkeypatch.setattr(S, 'CHUNK', 25)
    run_id = S.run(root=tmp_path, view=view)
    folder = tmp_path / run_id
    assert sorted(p.name for p in folder.glob('*.json')) == sorted(f'{r}.json' for r in (*S.RECORDS, S.RUNTIME))
    recs = {r: V.records.read_run_record(run_id, r, root=tmp_path) for r in (*S.RECORDS, S.RUNTIME)}
    binding = recs['stage_value']['binding']
    assert all(recs[r]['binding'] == binding for r in S.RECORDS)
    assert binding['registration']['canonical_sha256'] == V.REGISTRATION_SHA256
    assert binding['supplement']['canonical_sha256'] == S.SUPPLEMENT_SHA256
    assert binding['step2a'] == dict(run=view.run_id, input_boundary='b' * 64,
                                     evidence_inventory=S.STEP2A['evidence_inventory'],
                                     diagnostic_registration='r' * 64)
    assert binding['fits'] == S.FITS and binding['availability']['landscape_used'] is True
    manifest = recs['stage_value']['archive']['arrays']
    with np.load(folder / S.ARCHIVE) as z:
        assert set(z.files) == set(manifest)
        assert z['replicates.__rows__'].shape == (60,) and np.all(z['replicates.__rows__'] == len(view.outer_fold))
    assert {'glass.decision.stage1.b', 'glass.band.reference', 'blackbox.oracle.meta.primary',
            'glass.strata.reference.E5_calibration_residual', 'glass.e5_group'} <= set(manifest)
    assert recs[S.RUNTIME]['stops'] == [] and recs[S.RUNTIME]['fits'] == S.FITS
    for arm in V.ARMS:
        for key, body in recs['headroom']['arms'][arm]['d5'].items():
            assert body['fixed_calls']['status'] == 'established' and body['executable']['available'], (arm, key)
            assert body['fixed_calls']['decision_sha256'] == manifest[
                f"{arm}.decision.{body['stream']}"]['sha256']
    for arm in V.ARMS:
        t = recs['decision_table']['arms'][arm]
        for gap in ('G1_selection_headroom', 'G2_discarded_evidence', 'G3_error_ordering', 'G4_objective_limit'):
            assert t['gaps'][gap] in ('supported', 'not supported', 'insufficient evidence')
        assert t['gaps']['G0_stage4_value']['status'] in ('supported', 'not supported', 'insufficient evidence')
        assert set(t['hypotheses']) == {'H1_stage4_value', 'H2_fusion', 'H3_reliability', 'H4_review_objective'}
        assert t['abstention_dilemma']['primary'] in ('ordering', 'constraints', 'review cost', 'combination',
                                                      'none flagged', 'insufficient evidence')
        assert set(t['research']['by_commit']) == {'3', '4', 'deferred'}
        assert t['research']['directions']['R8_rule_identity']['disposition'] == 'deferred'
        c = recs['stage_value']['arms'][arm]['contrasts']
        assert all(v['classification'] for v in c.values())
    assert S.run(verify=run_id, root=tmp_path, view=view) == run_id
    with pytest.raises(ValueError, match='another Step 2A boundary'):
        S.summary(run_id, root=tmp_path)                             # synthetic run: not the accepted boundary
    accepted = dict(binding['step2a'], run=view.run_id)
    summary = S.summary(run_id, root=tmp_path, step2a=accepted)
    assert summary['stops'] == [] and set(summary['arms']) == set(V.ARMS) and summary['fits'] == S.FITS


def test_a_reached_time_cap_stops_and_replay_reproduces_the_stops(tmp_path, monkeypatch, view):
    monkeypatch.setattr(S, 'CAP_SECONDS', -1)                      # every diagnostic starts after the cap
    run_id = S.run(root=tmp_path, view=view)
    rt = V.records.read_run_record(run_id, S.RUNTIME, root=tmp_path)
    assert 'bootstrap' in rt['stops'] and 'glass.D1' in rt['stops'] and 'blackbox.E5' in rt['stops']
    table = V.records.read_run_record(run_id, 'decision_table', root=tmp_path)['arms']
    for t in table.values():
        assert t['gaps']['G0_stage4_value']['status'] == 'insufficient evidence'
        assert {t['gaps'][g] for g in ('G1_selection_headroom', 'G2_discarded_evidence', 'G3_error_ordering',
                                       'G4_objective_limit')} == {'insufficient evidence'}
        assert t['abstention_dilemma']['primary'] == 'insufficient evidence' and not any(
            v for k, v in t['stops'].items() if k != 'rule')
    monkeypatch.setattr(S, 'CAP_SECONDS', 3600)
    assert S.run(verify=run_id, root=tmp_path, view=view) == run_id


def _interrupt(where):
    """A deadline that reaches the cap at the first interruptible boundary of one kind (bootstrap or oracle)."""
    class Interrupt(S.Deadline):
        fired = False

        def check(self, at=''):
            if self.cap is not None and at == where and not Interrupt.fired:
                Interrupt.fired = True
                raise S.Stopped(at)
    return Interrupt


def test_the_cap_interrupts_a_running_bootstrap_and_dependents_become_insufficient(tmp_path, monkeypatch, view):
    monkeypatch.setattr(S, 'REPLICATES', 60)
    monkeypatch.setattr(S, 'CHUNK', 20)
    monkeypatch.setattr(S, 'Deadline', _interrupt('bootstrap'))     # cap reached after the first chunk
    run_id = S.run(root=tmp_path, view=view)
    rt = V.records.read_run_record(run_id, S.RUNTIME, root=tmp_path)
    assert rt['stops'] == ['bootstrap']
    stage = V.records.read_run_record(run_id, 'stage_value', root=tmp_path)
    assert stage['bootstrap']['complete'] is False
    assert not any(k.startswith('replicates.') for k in stage['archive']['arrays'])
    assert all('ci95' not in c for c in stage['arms']['glass']['contrasts'].values())
    t = V.records.read_run_record(run_id, 'decision_table', root=tmp_path)['arms']['glass']
    assert t['gaps']['G0_stage4_value']['status'] == 'insufficient evidence'
    assert t['evidence']['concordance'] == dict(C_y='insufficient evidence', C_e='insufficient evidence')
    assert t['gaps']['G1_selection_headroom'] in ('supported', 'not supported')      # point estimate (registered)
    assert t['gaps']['G4_objective_limit'] in ('supported', 'not supported')
    assert t['research']['directions']['R4_raw_stage3_evidence']['disposition'] == 'unresolved'
    assert S.run(verify=run_id, root=tmp_path, view=view) == run_id   # replay skips the stopped bootstrap


def test_the_cap_interrupts_a_running_oracle_scan(tmp_path, monkeypatch, view):
    monkeypatch.setattr(S, 'REPLICATES', 30)
    monkeypatch.setattr(S, 'Deadline', _interrupt('oracle'))        # first scan: the GLASS reference
    run_id = S.run(root=tmp_path, view=view)
    assert V.records.read_run_record(run_id, S.RUNTIME, root=tmp_path)['stops'] == ['glass.D5.formula']
    head = V.records.read_run_record(run_id, 'headroom', root=tmp_path)['arms']
    assert 'reference' not in head['glass']['d5'] and 'glass.meta' in head['glass']['d5']
    manifest = V.records.read_run_record(run_id, 'stage_value', root=tmp_path)['archive']['arrays']
    assert not any(k.startswith('glass.oracle.formula.') for k in manifest)
    table = V.records.read_run_record(run_id, 'decision_table', root=tmp_path)['arms']
    g = table['glass']['gaps']
    assert g['G3_error_ordering'] == g['G4_objective_limit'] == 'insufficient evidence'
    assert table['glass']['abstention_dilemma']['primary'] == 'insufficient evidence'
    assert 'reference' in head['blackbox']['d5']                     # the other arm is unaffected
    assert {table['blackbox']['gaps'][g] for g in ('G3_error_ordering', 'G4_objective_limit')} <= {
        'supported', 'not supported'}
    assert table['blackbox']['abstention_dilemma']['primary'] != 'insufficient evidence'
    assert S.run(verify=run_id, root=tmp_path, view=view) == run_id


def test_authenticate_checks_records_parent_and_archive_without_replay(tmp_path, monkeypatch):
    parent = tmp_path / 'parent'
    parent.mkdir()
    view = _view(n=1500, parent=parent)
    monkeypatch.setattr(S, 'REPLICATES', 30)
    root = tmp_path / 'runs'
    run_id = S.run(root=root, view=view)
    step2a = dict(run=view.run_id, **{k: view.records[k]['content_sha256'] for k in V.CONTENT})
    monkeypatch.setattr(S, 'compute', lambda *a, **k: pytest.fail('authentication replayed a diagnostic'))
    monkeypatch.setattr(V, 'current_status', lambda manifest: dict(status={'x': 'verified'}, restrictions=[],
                                                                   newly_unavailable=[]))
    out = S.authenticate(run_id, root=root, step2a=step2a, parent_root=parent)
    assert out['authenticated'] and out['current']['boundary_holds'] is True
    h = out['historical']
    assert h['parent'] == step2a and h['archive']['arrays'] == len(
        V.records.read_run_record(run_id, 'stage_value', root=root)['archive']['arrays'])
    assert h['availability_at_run']['landscape_used'] is True and h['stops'] == []

    def changed(manifest):
        raise ValueError('Step 2A boundary no longer holds: producer.stage1.lr: changed since Step 2A')
    monkeypatch.setattr(V, 'current_status', changed)
    now = S.authenticate(run_id, root=root, step2a=step2a, parent_root=parent)['current']
    assert now == dict(boundary_holds=False, reason='Step 2A boundary no longer holds: producer.stage1.lr: changed '
                                                    'since Step 2A')
    with pytest.raises(ValueError, match='another Step 2A boundary'):
        S.authenticate(run_id, root=root, parent_root=parent, current=False)
    path = root / run_id / S.ARCHIVE
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    arrays['glass.e5_group'] = arrays['glass.e5_group'] + 1
    path.unlink()
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match='archive mismatch'):
        S.authenticate(run_id, root=root, step2a=step2a, parent_root=parent, current=False)


def test_restricted_landscape_makes_dependent_gaps_insufficient(tmp_path, monkeypatch):
    view = _view(n=1500, landscape=False)
    view.current = dict(status={}, restrictions=list(V.RESTRICTS['landscape']['step2b']), newly_unavailable=[])
    monkeypatch.setattr(S, 'REPLICATES', 30)
    run_id = S.run(root=tmp_path, view=view)
    t = V.records.read_run_record(run_id, 'decision_table', root=tmp_path)['arms']['glass']
    assert t['gaps']['G3_error_ordering'] == 'insufficient evidence' and t['gaps']['G4_cost_recall_conflict'] is None
    assert t['gaps']['G4_objective_limit'] in ('supported', 'not supported')
    assert t['abstention_dilemma']['primary'] == 'insufficient evidence'
    binding = V.records.read_run_record(run_id, 'decision_table', root=tmp_path)['binding']
    assert binding['availability']['effective'] == sorted(V.RESTRICTS['landscape']['step2b'])
    assert binding['availability']['landscape_used'] is False
    head = V.records.read_run_record(run_id, 'headroom', root=tmp_path)['arms']['glass']['d5']['reference']
    assert head['executable']['available'] is False


def _contrasts(ap, loss):
    out = {f'ap.{k}': dict(member=k, classification=ap, benefit=.01, ci95=[0, .02]) for k in S.PRIMARY}
    out.update({f'loss.{k}': dict(member=k, available=True, gap=0., classification=loss, benefit=.01,
                                  ci95=[0, .02]) for k in S.MATCHED})
    return out


D1 = {name: dict(ranking=dict(whole=dict(ap=.3 + i / 100)), whole=dict(loss={'0.25': .3 - i / 100}))
      for i, name in enumerate((*S.PRIMARY.values(), *S.MATCHED, 'glass.formula'))}


def _d5(H_unres, H_safe, best):
    cost = {c: dict(H_unres=dict(headroom=H_unres), H_safe_primary=dict(headroom=H_safe, m=3),
                    H_safe_scenario=dict(headroom=H_safe), objective_imposed_primary=H_unres - H_safe,
                    objective_imposed_scenario=H_unres - H_safe) for c in ('0.1', '0.25', '0.5')}
    return dict(reference=dict(stream='glass.formula', headroom=dict(cost, error_counts={}),
                               executable=dict(available=True, best_compliant=best), frontier=dict(conflict=False),
                               fixed_calls=dict(status='established')))


def _screens(v, **items):
    return dict(reference=dict(items={k: dict(screen=items.get(k, v)) for k in S.EVIDENCE}))


def _e5(v, **stats):
    return {k: dict(screen=stats.get(k, v)) for k in ('C_y', 'C_e')}


def _table_for(screens, e5, best=dict(H_exec=.002, capture=.2), ap='comparable', loss='comparable'):
    inventory = V.records.read_run_record(STEP2A_RUN, V.INVENTORY, root=V.ROOT)
    return S.decision_table('glass', S.supplement(), V.registration(), inventory, D1, _contrasts(ap, loss),
                            dict(U_b=dict(available=True, delta_sel=.001)), _d5(.02, .01, best), screens, e5)


def test_g2_and_h3_follow_the_registered_evidence_exactly():
    # The E5 median-split band screen alone is descriptive: it supports neither G2 nor H3 nor any direction.
    t = _table_for(_screens('negative', E5_calibration_residual='positive'), _e5('negative'))
    assert t['gaps']['G3_error_ordering'] == 'supported'
    assert t['gaps']['G2_discarded_evidence'] == 'not supported' and t['stops']['added_evidence_blocks']
    assert t['hypotheses']['H3_reliability']['status'] == 'not supported'
    assert t['evidence']['descriptive']['E5_median_split_band'] == 'positive'
    assert set(t['evidence']['registered_items']) == set(S.REGISTERED_ITEMS)
    d = {k: v['disposition'] for k, v in t['research']['directions'].items()}
    assert d['R5_residual_correction'] == d['R6_independent_reliability'] == d['R4_raw_stage3_evidence'] == 'stop'
    # C_e (reliability) supports G2 and H3, advances R6 and not the predictive R4 or R5.
    t = _table_for(_screens('negative'), _e5('negative', C_e='positive'))
    assert t['gaps']['G2_discarded_evidence'] == 'supported' and t['hypotheses']['H3_reliability']['status'] == \
        'supported'
    d = {k: v['disposition'] for k, v in t['research']['directions'].items()}
    assert (d['R6_independent_reliability'], d['R5_residual_correction'], d['R4_raw_stage3_evidence']) == (
        'advance', 'stop', 'stop')
    # C_y (predictive) supports G2, advances R4 and R5, and does not support H3.
    t = _table_for(_screens('negative'), _e5('negative', C_y='positive'))
    assert t['gaps']['G2_discarded_evidence'] == 'supported'
    assert t['hypotheses']['H3_reliability']['status'] == 'not supported'
    d = {k: v['disposition'] for k, v in t['research']['directions'].items()}
    assert (d['R4_raw_stage3_evidence'], d['R5_residual_correction'], d['R6_independent_reliability']) == (
        'advance', 'advance', 'stop')
    # A registered band item supports G2 and H3; E3 (router support) is registered for G2 but not for R2.
    t = _table_for(_screens('negative', E3_router_support='positive'), _e5('negative'))
    assert t['gaps']['G2_discarded_evidence'] == 'supported' and t['hypotheses']['H3_reliability']['status'] == \
        'supported'
    assert t['research']['directions']['R2_alternative_fusion']['disposition'] == 'stop'
    # Insufficient registered evidence without a positive one leaves G2 and H3 insufficient, not negative.
    t = _table_for(_screens('negative'), _e5('negative', C_e='insufficient evidence'))
    assert t['gaps']['G2_discarded_evidence'] == 'insufficient evidence'
    assert t['hypotheses']['H3_reliability']['status'] == 'insufficient evidence'
    assert not t['stops']['added_evidence_blocks']
    # H3 is not supported whenever G3 is not supported, whatever the evidence.
    t = _table_for(_screens('positive'), _e5('positive'), best=dict(H_exec=.008, capture=.8))
    assert t['gaps']['G3_error_ordering'] == 'not supported'
    assert t['hypotheses']['H3_reliability']['status'] == 'not supported'


def test_decision_rules_for_h1_and_gaps():
    contrasts, d1, d5, screens, e5 = _contrasts, D1, _d5, _screens, _e5
    sel = dict(U_b=dict(available=True, delta_sel=.01))
    spec, reg = S.supplement(), V.registration()
    inventory = V.records.read_run_record(STEP2A_RUN, V.INVENTORY, root=V.ROOT)
    t = S.decision_table('glass', spec, reg, inventory, d1, contrasts('improved', 'comparable'), sel,
                         d5(.02, .001, None), screens('negative'), e5('negative'))
    assert t['gaps']['G0_stage4_value']['status'] == 'supported' and t['hypotheses']['H1_stage4_value']['status'] == \
        'supported'
    assert t['gaps']['G1_selection_headroom'] == 'supported' and t['gaps']['G2_discarded_evidence'] == 'not supported'
    assert t['gaps']['G3_error_ordering'] == 'not supported' and t['gaps']['G4_objective_limit'] == 'supported'
    assert t['stops']['added_evidence_blocks'] and t['stops']['review_under_primary_safeguards']
    assert t['abstention_dilemma']['primary'] == 'constraints'
    assert t['research']['directions']['R7_review_objective']['disposition'].startswith('advance')
    assert t['research']['directions']['R1_simple_reference']['disposition'] == 'reported comparator'
    t = S.decision_table('glass', spec, reg, inventory, d1, contrasts('worse', 'improved'), sel,
                         d5(.02, .01, dict(H_exec=.002, capture=.2)), screens('positive'), e5('insufficient evidence'))
    assert t['hypotheses']['H1_stage4_value']['status'] == 'insufficient evidence'
    assert t['gaps']['G3_error_ordering'] == 'supported' and t['hypotheses']['H3_reliability']['status'] == 'supported'
    assert t['research']['directions']['R4_raw_stage3_evidence']['disposition'] == 'unresolved'
    t = S.decision_table('glass', spec, reg, inventory, d1, contrasts('comparable', 'noninferior'), sel,
                         d5(.02, .01, dict(H_exec=.008, capture=.8)), screens('negative'), e5('negative'))
    assert t['hypotheses']['H1_stage4_value']['status'] == 'not supported'
    assert t['research']['directions']['R1_simple_reference']['disposition'].startswith('advance (mandatory')
    assert t['gaps']['G3_error_ordering'] == 'not supported' and t['stops']['reliability_estimation']
    assert t['abstention_dilemma']['primary'] == 'none flagged'
