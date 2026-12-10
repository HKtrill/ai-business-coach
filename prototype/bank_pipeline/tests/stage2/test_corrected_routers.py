"""
PR 47 Step 2B: both two-pass routers on the corrected ordered bins through
their ordinary procedures (``corrected_cascade.stage2``) on a bounded pool.

GLASS runs its real ``fit`` (Pass 1, five honest out-of-fit inner Pass 1
routings, the remainder, nested rankers, Pass 2 on the remainder, selection
reports) with the scripted rule search of the PR 38 fixtures (``wired``), as
the real CBC phases take minutes each; the RF Router runs unscripted under the
PR 38 loose test contract. Fit evidence, first-issued union recounts and the
frozen protocol's fit status come from ``stage2_crossfit.evidence``.
"""

from __future__ import annotations

import numpy as np
import pytest

from shared.features.schemas import STAGE2_ROUTER_SCHEMA
from tests.support import corrected_world as CW
from tests.support import stage2_crossfit_world as W


@pytest.fixture(scope="module")
def outer():
    return CW.split_pool(0)


@pytest.fixture(scope="module")
def settings():
    return W.make_settings(W.LOOSE)


@pytest.fixture(scope="module")
def rf(outer, settings):
    from corrected_cascade import stage2
    return stage2.fit_rf(outer[0], settings)


def _script(monkeypatch):
    """The scripted search's rules, chosen on this fixture's corrected bins (feasible under LOOSE)."""
    monkeypatch.setattr(W, "PASS1_SEGMENT", [("jed_cold", 1)])
    monkeypatch.setattr(W, "PASS2_SEGMENT", [("behav_hot", 1)])
    W.wired(monkeypatch, W.wired_glass_class())


@pytest.fixture
def glass(outer, settings, monkeypatch):
    from corrected_cascade import stage2
    _script(monkeypatch)
    return stage2.fit_glass(outer[0], settings)


def test_rf_router_fits_corrected_bins_with_honest_remainder_and_isolated_inner_bins(rf, outer):
    pool = outer[0]
    assert tuple(rf.bins.columns) == tuple(STAGE2_ROUTER_SCHEMA["bins"])
    assert rf.bins.index.equals(pool.y_fit.index)
    iso = rf.evidence["isolation"]
    assert iso["inner_features_match_the_fit"] is True and all(iso["eligibility_solves_exclude_their_fold"])
    assert rf.router.inner_feature_pathway_["pathway"] == "asof_fold_label_excluded"
    assert rf.status["accepted"], rf.status
    # Pass 2 eligibility is the fitting-local OOF remainder: p1_oof >= t1_j (checked by the evidence
    # function itself) and it holds fitting rows only.
    rem = np.asarray(rf.router.remainder_mask_, bool)
    assert rf.evidence["remainder"]["rows"] == int(rem.sum()) and 0 < rem.sum() < len(rem)


def test_rf_router_serves_raw_rows_through_its_own_reference(rf, outer):
    _, held, _ = outer
    p, c, d, proba = rf.route_rows(held)
    q = rf.router.predict_with_proba(rf.engineer.transform(held))
    for a, b in zip((p, c, d, proba), q):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert set(np.unique(d)) <= {"pass1", "pass2", "uncertain"}


def test_glass_router_fits_the_honest_oof_remainder_on_corrected_bins(glass, outer):
    pool = outer[0]
    rep = glass.router.fit_report_
    rem = np.asarray(rep["remainder_mask"], bool)
    assert glass.router.config.pass2_population == "oof_remainder"
    assert len(np.unique(glass.router.inner_fold_id_)) == glass.router.config.pass1_oof_folds
    # the remainder is the rows no inner Pass 1 rule (fitted without them) routed
    inner = np.asarray(glass.router.inner_fold_id_)
    routed = np.zeros(len(rem), bool)
    frames = glass.provider(glass.bins, pool.y_fit, inner)
    for j, rules in enumerate(glass.router.inner_pass1_rules_):
        m = inner == j
        routed[m] = glass.router._rules_mask(rules, frames[j][m])
    assert np.array_equal(rem, ~routed)
    iso = glass.evidence["isolation"]
    assert iso["inner_features_match_the_fit"] is True
    assert glass.status["accepted"], glass.status


def test_glass_first_issued_union_counts_are_recounted_from_the_rules(glass, outer):
    """The evidence recounts each selection's union on the rows it was selected on (first-issued rows)."""
    pool = outer[0]
    counts = glass.evidence["counts"]
    y = pool.y_fit.to_numpy()
    p1 = glass.router._rules_mask(glass.router.pass1_rules, glass.bins)
    assert counts["pass1"] == {"population_rows": len(y), "population_positives": int(y.sum()),
                               "routed_rows": int(p1.sum()), "routed_positives": int(y[p1].sum())}
    rem = np.asarray(glass.router.fit_report_["remainder_mask"], bool)
    p2 = glass.router._rules_mask(glass.router.pass2_rules, glass.bins[rem])
    assert counts["pass2"] == {"population_rows": int(rem.sum()), "population_positives": int(y[rem].sum()),
                               "routed_rows": int(p2.sum()), "routed_positives": int(y[rem][p2].sum())}
    assert glass.status["by_key"]["pass1"] == glass.status["by_key"]["pass2"] == "valid_optimal"
    # served decisions: Pass 1 is issued first; Pass 2 only on rows Pass 1 did not route
    out = glass.route_rows(outer[1])
    dec = np.asarray(out["decisions"] if isinstance(out, dict) else out.decisions)
    held_bins = glass.bins_for_rows(outer[1])
    first = glass.router._rules_mask(glass.router.pass1_rules, held_bins)
    assert (dec[first] == "pass1").all() and not (dec[~first] == "pass1").any()


def test_router_cross_fits_route_every_fitting_row_once_and_ignore_held_out_labels(outer, monkeypatch):
    from corrected_cascade import stage2
    from tests.stage2.test_stage2_operating_contract_v2 import _v2
    pool = outer[0]
    # LOOSE with the Pass 1 NPV floor at 0.82: feasible in every fold of this smaller fixture
    settings = W.make_settings(_v2(min_pass1_npv=0.82, max_pass1_leakage_rate=0.5, min_pass2_precision=0.20,
                                   min_pass1_support=20, min_pass2_support=10))
    plan = stage2.folds(pool)
    a = stage2.crossfit_rf(pool, settings, plan=plan)
    deferred = stage2.deferred(a, "rf", pool.y_fit.index)
    assert deferred.index.equals(pool.y_fit.index) and deferred.dtype == bool
    # swap 15 positive and 15 negative held-out labels of fold 0 (fixed plan): fold 0's routes do not move
    va = plan[0][1]
    yv = pool.y_fit.to_numpy()[va]
    swap = np.r_[va[yv == 1][:15], va[yv == 0][:15]]
    flipped = pool.y_fit.copy()
    flipped.iloc[swap] = 1 - flipped.iloc[swap]
    other = type(pool).__new__(type(pool))
    other.__dict__.update(pool.__dict__)
    other.y_fit = flipped
    b = stage2.crossfit_rf(other, settings, plan=plan)
    for key in ("pred", "decisions", "proba"):
        np.testing.assert_array_equal(np.asarray(a.oof[key])[va], np.asarray(b.oof[key])[va])
    _script(monkeypatch)
    g = stage2.crossfit_glass(pool, settings, plan=plan)
    gd = stage2.deferred(g, "glass", pool.y_fit.index)
    assert gd.index.equals(pool.y_fit.index) and np.isin(g.glass_decisions, ["pass1", "pass2", "uncertain"]).all()


def test_router_serves_new_rows_after_reload_and_refuses_inconsistent_contact_days(rf, outer, tmp_path):
    import joblib
    from corrected_cascade import stage2
    from shared.features.asof import AsOfError
    pool, held, _ = outer
    fresh = CW.new_rows(held)
    path = tmp_path / "rf.joblib"
    joblib.dump(rf.artifact(), path)
    art = joblib.load(path)
    assert set(art) == {"arm", "router", "engineer", "reference_sha256"}
    assert art["engineer"].reference_.digest() == art["reference_sha256"]
    for a, b, c in zip(rf.route_rows(held), stage2.artifact_route(art, fresh), rf.route_new_rows(fresh)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        np.testing.assert_array_equal(np.asarray(a), np.asarray(c))
    with pytest.raises(AsOfError, match="canonical timeline"):
        rf.route_rows(CW.shifted(held.iloc[:5]))
    with pytest.raises(AsOfError, match="canonical timeline"):
        rf.route_rows(fresh.iloc[:5])
    with pytest.raises(AsOfError, match="canonical timeline"):
        rf.route_new_rows(CW.shifted(held.iloc[:5]))
    with pytest.raises(AsOfError):
        stage2.artifact_route(art, CW.shifted(pool.X_fit.iloc[:5]))            # reference rows, after reload


def test_a_router_fit_builds_one_bins_context_and_one_per_inner_fold(outer, settings, monkeypatch):
    """The registered feature-state accounting: 1 + 5 per router fit (the provider reuses the fit's state)."""
    from corrected_cascade import stage2
    from shared.features import schemas
    fits = []
    real = schemas.Stage2AsOfEngineer.fit
    monkeypatch.setattr(schemas.Stage2AsOfEngineer, "fit", lambda self, *a, **k: fits.append(1) or real(self, *a, **k))
    stage2.fit_rf(outer[0], settings)
    assert len(fits) == 1 + settings.rf_config_factory().n_oof_folds
