"""
PR 47 Step 3A, fit-free: the partition graph of both designs, its isolation on
the fixture rows, the fit ledger, the contracts' sensitivity to every fitting
dependency and their invariance to evaluation labels, and the Stage 4 nesting
helpers. Nothing is fitted.
"""

from __future__ import annotations

import numpy as np
import pytest

from corrected_cascade import graph as G
from tests.support import graph_world as GW


@pytest.fixture(scope="module")
def pop():
    return GW.population()


@pytest.fixture(scope="module")
def desc():
    return GW.fixture_describe()


@pytest.fixture(scope="module")
def base(pop, desc):
    g = G.build("excluded_block")
    return g, G.contracts(g, pop.X, pop.y, pop.fold, desc, code="code", env={"env": 1})


def _digests(contracts):
    return {n: G.digest(c) for n, c in contracts.items()}


@pytest.mark.parametrize("design", G.DESIGNS)
def test_every_structural_check_passes(design):
    g = G.build(design)
    checks = G.verify(g)
    assert all(c["passed"] for c in checks), [c for c in checks if not c["passed"]]


def test_excluded_block_design_has_ten_pair_four_block_and_full_bundles():
    g = G.build("excluded_block")
    roles = [c.role for c in g.contexts.values()]
    assert (roles.count("pair"), roles.count("outer"), roles.count("full")) == (10, 5, 1)
    assert len({frozenset(c.excluded) for c in g.contexts.values()}) == 16
    assert len(g.nodes) == 16 * len(G.KINDS) and len(g.requests) == 2 * (10 * 2 + 5)


def test_one_pair_bundle_serves_both_directions_without_refitting(base):
    g, contracts = base
    a, b = contracts["pair_0_1.glass.score_b1"], contracts["pair_0_1.glass.score_b0"]
    assert a["producers"] == b["producers"] and a["target"]["block"] == 1 and b["target"]["block"] == 0
    assert "pair_0_1.glass.score_b1" in g.stage4["folds"][0]["fit"]["glass"]
    assert "pair_0_1.glass.score_b0" in g.stage4["folds"][1]["fit"]["glass"]
    producers = {r.context for r in g.requests.values() if r.purpose == "stage4_fit"}
    assert len(producers) == 10


def test_outer_and_final_dependencies():
    g = G.build("excluded_block")
    for k, f in g.stage4["folds"].items():
        assert all(g.requests[f["outer"][a]].context == f"outer_{k}" and g.requests[f["outer"][a]].target == k
                   for a in G.ARMS)
        assert sorted(g.requests[r].target for r in f["fit"]["opaque"]) == [b for b in range(5) if b != k]
    final = g.stage4["final"]
    assert all(sorted(g.requests[r].target for r in final["fit"][a]) == list(range(5)) for a in G.ARMS)
    assert final["deployment"]["glass"] == ["full.lr", "full.glass_router", "full.ebm_producer"]
    assert final["deployment"]["opaque"] == ["full.mlp", "full.rf_router", "full.xgb_producer"]


@pytest.mark.parametrize("design", G.DESIGNS)
def test_outer_block_rows_reach_no_fitting_dependency_of_their_fold(pop, design):
    g = G.build(design)
    for k, f in g.stage4["folds"].items():
        block = pop.fold == k
        for a in G.ARMS:
            for r in f["fit"][a]:
                req = g.requests[r]
                ctx = g.contexts[req.context].mask(pop.fold)
                assert not (ctx & block).any()                              # no producer saw block k
                assert not (ctx & (pop.fold == req.target)).any()           # nor the block it scores
                assert req.target != k


def test_the_excluded_block_contexts_are_the_accepted_step2a_contexts(pop):
    from feature_research import pr47_asof_features as D
    g = G.build("excluded_block")
    step2a = {name: fit for name, fit, _ in D.contexts(pop.fold)}
    assert set(step2a) == set(g.contexts)
    assert all(np.array_equal(step2a[n], g.contexts[n].mask(pop.fold)) for n in step2a)


def test_economical_split_is_disjoint_positional_and_keeps_the_outer_rules():
    for k in range(5):
        stack, upstream = G.stack_split(k)
        assert set(stack).isdisjoint(upstream) and set(stack) | set(upstream) == set(range(5)) - {k}
    g, e = G.build("excluded_block"), G.build("economical")
    shared = {c for c in g.contexts if not c.startswith("pair")}
    assert shared == {c for c in e.contexts if not c.startswith("upstream")}
    assert g.stage4["final"] == e.stage4["final"]
    assert [e.requests[r].target for r in e.stage4["folds"][0]["fit"]["glass"]] == [1, 2]


def test_ledger_reproduces_and_extends_the_step2b_expansion():
    L = G.ledger(G.build("excluded_block"))
    t, c = L["total"]["fixed"], L["total"]["conditional_max"]
    assert (t["lr_fits"], t["mlp_fits"], t["glass_fits"], t["rule_selections"], t["cbc_phases"]) == \
        (1776, 1776, 96, 672, 1344)
    assert (t["ranker_forests"], t["rf_forests"], t["ebm_fits"], t["xgb_fits"]) == (576, 3552, 592, 400)
    assert (c["glass_fits"], c["cbc_phases"], c["lr_fits"]) == (96, 1344, 32)   # M3 repeats; SAGA guard
    assert L["cbc_theoretical_ceiling_hours"] == {"fixed": 112.0, "with_m3": 224.0}
    b = L["per_bundle"]["pair_0_1"]["fixed"]
    assert (b["lr_fits"], b["glass_fits"], b["rule_selections"], b["rf_forests"], b["ebm_fits"], b["xgb_fits"]) == \
        (111, 6, 42, 222, 37, 25)
    e = G.ledger(G.build("economical"))["total"]["fixed"]
    assert e["glass_fits"] == 66 and e["rf_forests"] == 11 * 222


def test_contracts_change_with_every_fitting_dependency(pop, desc, base):
    g, contracts = base
    ref = _digests(contracts)
    pair = [n for n in ref if n.startswith("pair_0_1.")]
    # a fitting label of the pool (a block-2 row)
    y = pop.y.copy()
    row = pop.X.index[np.flatnonzero(pop.fold == 2)[0]]
    y.loc[row] = 1 - y.loc[row]
    got = _digests(G.contracts(g, pop.X, y, pop.fold, desc, code="code", env={"env": 1}))
    assert all(got[n] != ref[n] for n in pair)
    # a learner setting: only its node and descendants change
    changed = dict(desc, lr={**desc["lr"], "lr": {**desc["lr"]["lr"], "cv_folds": 4}})
    got = _digests(G.contracts(g, pop.X, pop.y, pop.fold, changed, code="code", env={"env": 1}))
    moved = {n for n in ref if got[n] != ref[n]}
    assert "pair_0_1.lr" in moved and "pair_0_1.mlp" not in moved and "pair_0_1.ebm_lock" in moved
    assert "pair_0_1.glass.score_b1" in moved and "pair_0_1.opaque.score_b1" not in moved
    # code, environment and row order
    assert all(v != ref[n] for n, v in _digests(G.contracts(g, pop.X, pop.y, pop.fold, desc, code="other",
                                                            env={"env": 1})).items())
    assert all(v != ref[n] for n, v in _digests(G.contracts(g, pop.X, pop.y, pop.fold, desc, code="code",
                                                            env={"env": 2})).items())
    i, j = np.flatnonzero(pop.fold == 3)[:2]                               # two rows of block 3, swapped
    order = np.arange(len(pop.y))
    order[[i, j]] = order[[j, i]]
    X2, y2, f2 = pop.X.iloc[order], pop.y.iloc[order], pop.fold[order]
    got = _digests(G.contracts(g, X2, y2, f2, desc, code="code", env={"env": 1}))
    for n in ref:
        assert (got[n] != ref[n]) == (n in g.nodes and 3 in g.contexts[n.split(".")[0]].blocks
                                      or n in g.requests and (3 in g.contexts[n.split(".")[0]].blocks
                                                              or g.requests[n].target == 3)), n


def test_contracts_ignore_the_labels_of_excluded_and_scored_blocks(desc, base):
    g, contracts = base
    ref = _digests(contracts)
    p = GW.perturbed_population((0, 1))
    got = _digests(G.contracts(g, p.X, p.y, p.fold, desc, code="code", env={"env": 1}))
    same = {n for n in ref if got[n] == ref[n]}
    assert {n for n in ref if n.startswith("pair_0_1.")} <= same           # its producers and both requests
    assert all(n not in same for n in ref if n.startswith("outer_2."))      # outer_2 fits blocks 0 and 1


def _with(pop, block, column="age", delta=1):
    """The population with one raw predictor of the first row of ``block`` changed (rows, labels, days kept)."""
    X = pop.X.copy()
    row = X.index[np.flatnonzero(pop.fold == block)[0]]
    X.loc[row, column] = X.loc[row, column] + delta
    return X


def test_a_changed_fitting_predictor_changes_every_dependent_producer_contract(pop, desc, base):
    g, contracts = base
    ref = _digests(contracts)
    got = _digests(G.contracts(g, _with(pop, 2), pop.y, pop.fold, desc, code="code", env={"env": 1}))
    pair = [n for n in ref if n.startswith("pair_0_1.")]                   # its pool fits block 2
    assert all(got[n] != ref[n] for n in pair)                             # producers and, through them, requests
    untouched = [n for n in ref if n.startswith("pair_2_3.") or n.startswith("pair_2_4.")]  # block 2 excluded
    assert untouched and all(got[n] == ref[n] for n in untouched if not n.endswith("score_b2"))
    assert all(got[n] != ref[n] for n in untouched if n.endswith("score_b2"))   # block 2 is their target


def test_a_changed_target_predictor_changes_the_request_only(pop, desc, base):
    g, contracts = base
    ref = _digests(contracts)
    got = _digests(G.contracts(g, _with(pop, 0, "euribor3m", 0.5), pop.y, pop.fold, desc, code="code",
                               env={"env": 1}))
    assert all(got[n] == ref[n] for n in g.nodes if n.startswith("pair_0_1."))  # fitted producers kept
    assert got["pair_0_1.glass.score_b0"] != ref["pair_0_1.glass.score_b0"]
    assert got["pair_0_1.opaque.score_b0"] != ref["pair_0_1.opaque.score_b0"]
    assert got["pair_0_1.glass.score_b1"] == ref["pair_0_1.glass.score_b1"]    # the other target block


def test_identical_dependencies_keep_every_contract_and_inputs_bind_dtype_and_order(pop, desc, base):
    g, contracts = base
    rebuilt = pop.X.copy(deep=True)
    assert _digests(G.contracts(g, rebuilt, pop.y.copy(), pop.fold.copy(), desc, code="code",
                                env={"env": 1})) == _digests(contracts)
    m = G.contexts_for("pair_0_1").mask(pop.fold)
    one = G.inputs_sha256(pop.X.loc[m])
    assert one == G.inputs_sha256(pop.X.loc[m].copy())
    assert one != G.inputs_sha256(pop.X.loc[m].astype({"age": "float64"}))
    assert one != G.inputs_sha256(pop.X.loc[m].iloc[::-1])
    assert one != G.inputs_sha256(pop.X.loc[m][list(pop.X.columns[::-1])])


def test_requests_hold_no_target_labels(pop, base):
    g, contracts = base
    assert all("labels_sha256" not in c["target"] for n, c in contracts.items() if n in g.requests)
    req = g.requests["pair_0_1.glass.score_b0"]
    target = dict(G.target_identity(pop.X, pop.fold, 0), labels_sha256="x")
    with pytest.raises(G.GraphError):
        G.request_contract(req, target, {p: "d" for p in req.parents}, code="c", env={})


def test_stage4_nesting_plans_are_disjoint_deterministic_and_fitting_side(pop):
    y = pop.y.to_numpy()[pop.fold != 0]                                   # fold 0's fitting rows only
    inner = G.stage4_inner_plan(y)
    assert set(np.unique(inner)) == {0, 1, 2} and np.array_equal(inner, G.stage4_inner_plan(y))
    for j in range(3):
        assert abs(y[inner == j].mean() - y.mean()) < 0.02
    sub = G.stage4_subsets(y)
    stacked = np.vstack([sub[r] for r in ("classifier", "risk", "policy")])
    assert (stacked.sum(axis=0) == 1).all()                                 # disjoint and covering
    assert abs(sub["classifier"].mean() - 0.5) < 0.01 and abs(sub["risk"].mean() - 0.25) < 0.01


def test_contexts_resolve_in_both_designs():
    assert G.contexts_for("upstream_3").excluded == (0, 3, 4)
    assert G.contexts_for("pair_1_4").blocks == (0, 2, 3)
    with pytest.raises(G.GraphError):
        G.contexts_for("pair_9_9")
