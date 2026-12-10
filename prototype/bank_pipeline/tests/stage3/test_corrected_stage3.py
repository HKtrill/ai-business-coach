"""
PR 47 Step 2B: the shared corrected ``jed_alone`` Stage 3 block and the
registered EBM interaction, XGBoost weighting, calibration-gate and raw-cut
procedures (``corrected_cascade.stage3``) on a bounded fixture pool.

The gate decisions are exercised two ways: the real R6 / weighting procedures
on fixture fits (whatever they decide), and the decision rules on scripted
evidence (eligibility, margin, complexity tie-break, fixed-two fallback,
20% time rule, balanced fallback). Fixture outcomes are not research results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shared.features.asof import AsOfError, IneligibleRowsError
from shared.features.fitting import HistoryBoundEngineer
from shared.features.schemas import STAGE3_CONTRACT
from tests.support import corrected_world as W


@pytest.fixture(scope="module")
def outer():
    return W.split_pool(0)


@pytest.fixture(scope="module")
def block(outer):
    from corrected_cascade import stage3
    return stage3.make_block(outer[0])


@pytest.fixture(scope="module")
def rows(block, outer):
    from corrected_cascade import stage3
    flags, deferred = W.streams(outer[0].y_fit.index)
    return stage3.selection_rows(block, flags, deferred)


@pytest.fixture(scope="module")
def ebm_lock(block, rows):
    from corrected_cascade import stage3
    ledger = []
    out = stage3.ebm_interaction_lock(block, rows, W.EBM, W.policy(), margin=0.002, ledger=ledger)
    return out, ledger


@pytest.fixture(scope="module")
def xgb_lock(block, rows):
    from corrected_cascade import stage3
    ledger = []
    return stage3.xgb_training_lock(block, rows, W.XGB, W.policy(), ledger=ledger), ledger


# block ------------------------------------------------------------------------------------------------
def test_both_arms_share_one_ordered_jed_alone_block_built_from_the_pool(block, outer):
    pool = outer[0]
    names = list(STAGE3_CONTRACT["features"])
    assert list(block.X_train.columns) == names and len(names) == 13
    assert "joint_economic_decay" in names and "decay_x_density" not in names
    assert block.X_train.index.equals(pool.y_fit.index)
    assert isinstance(block.pipeline, HistoryBoundEngineer)
    assert block.pipeline.serving_builder.reference_.n_rows == pool.identity()["rows"]
    for frames in [block.tune_folds, *block.inner_folds]:
        for f in frames:                                    # fitting-local class-balanced weights
            y = np.asarray(f.y_tr)
            w = np.asarray(f.w_tr)
            assert np.isclose(w[y == 1].sum(), w[y == 0].sum())
            assert list(f.X_tr.columns) == names


def test_no_preprocessing_step_imputes_an_ineligible_row(block, outer):
    pool = outer[0]
    with pytest.raises(IneligibleRowsError):
        block.pipeline.transform(pool.X_history)
    # The cleaner can impute nothing (impute_missing off); a missing value could only come from a
    # refused row, so it is never replaced by a fitted median.
    assert block.cleaner.impute_missing is False and block.cleaner.clean_inf is False
    holed = block.X_train.iloc[:5].copy()
    holed.iloc[0, 0] = np.nan
    assert np.isnan(block.cleaner.transform(holed).iloc[0, 0])


# EBM interaction lock -----------------------------------------------------------------------------------
def test_ebm_lock_runs_r6_on_the_compact_candidates_against_the_fixed_two_reference(ebm_lock):
    from corrected_cascade import stage3
    out, ledger = ebm_lock
    assert set(out["designs"]) == {"fixed_two", "zero", "campaign"}
    assert out["designs"]["fixed_two"]["pairs"] == [list(p) for p in stage3.FIXED_TWO]
    assert out["designs"]["campaign"]["pairs"] == [["campaign", "emp_var_rate_sigmoid_slope"]]
    assert out["designs"]["zero"]["pairs"] == []
    assert len(ledger) == 36                                # 3 designs x (3 tuning + 9 inner) fits
    assert set(out["results"]) == {"zero", "campaign"}
    assert out["lock"] in ("zero", "campaign", "fixed_two")
    assert (out["lock"] == "fixed_two") == (out["choice"] is None)
    for r in out["results"].values():
        assert np.isclose(r["floor"], out["floor"])


def _scripted(monkeypatch, results, block):
    from corrected_cascade import stage3
    r5, r6, *_ = stage3._research()
    n = 60
    stream = {"raw": np.linspace(0.01, 0.99, n), "cut": np.full(n, 0.5)}
    monkeypatch.setattr(stage3, "_fit", lambda *a, **k: (dict(stream), {}))
    monkeypatch.setattr(stage3, "net_floor", lambda rows, ref: 0.0)
    answers = iter(results)                                  # zero, then campaign
    monkeypatch.setattr(r6, "evaluate", lambda rows, ref, cand, orig, floor, policy: dict(next(answers)))
    rows = pd.DataFrame({"y": np.arange(n) % 2, "fold": np.arange(n) % 3, "deferred": True})
    return stage3.ebm_interaction_lock(block, rows, {}, {}, margin=0.002)


@pytest.mark.parametrize("zero, campaign, lock", [
    ((True, 0.300), (True, 0.299), "zero"),          # within the margin: fewer terms
    ((True, 0.310), (True, 0.300), "campaign"),      # campaign better by more than the margin
    ((False, 0.200), (True, 0.300), "campaign"),     # only campaign eligible
    ((False, 0.200), (False, 0.200), "fixed_two"),   # neither: the experimental fallback
])
def test_ebm_selection_rule(monkeypatch, block, zero, campaign, lock):
    res = [{"eligible": e, "deferred_loss": l} for e, l in (zero, campaign)]
    out = _scripted(monkeypatch, res, block)
    assert out["lock"] == lock
    if lock == "fixed_two":
        assert out["choice"] is None and "fallback" in out["status"]


def test_ebm_diagnostics_record_shapes_cells_contributions_and_trace(ebm_lock, block, outer):
    from corrected_cascade import stage3
    out, _ = ebm_lock
    lock = out["lock"]
    d = stage3.ebm_diagnostics(block, outer[0].timeline, out["designs"][lock], out["streams"][lock])
    assert set(d) == {"main", "decay", "pairs", "ablations", "raw_link_errors"}
    assert set(d["main"]) == set(STAGE3_CONTRACT["features"])
    assert max(d["raw_link_errors"]) <= stage3.TRACE_TOLERANCE
    assert len(d["pairs"]) == len(out["designs"][lock]["pairs"]) or lock == "zero"


# XGBoost training lock ----------------------------------------------------------------------------------
def test_xgb_lock_compares_both_weightings_on_identical_partitions(xgb_lock):
    out, ledger = xgb_lock
    assert len(ledger) == 24 and out["lock"] in ("balanced", "unweighted")
    assert set(out["matched_fit_seconds"]) == {"balanced", "unweighted"}
    rank = out["result"]["rankings"]
    if rank is not None:
        assert set(rank["all"]["scores"]["balanced"]["mean"]) == {"f2_at_half", "log_loss", "average_precision"}
    np.testing.assert_array_equal(out["streams"]["balanced"]["calibration_oof"].shape,
                                  out["streams"]["unweighted"]["calibration_oof"].shape)


@pytest.mark.parametrize("guards, benefit, times, choice", [
    ({"all": True}, None, None, "balanced"),                              # inconclusive support
    ({"all": False, "deferred": True}, 0.5, None, "balanced"),           # safeguard failure
    ({"all": True}, 0.003, None, "unweighted"),                           # benefit beyond the margin
    ({"all": True}, 0.0, {"balanced": 10.0, "unweighted": 7.9}, "unweighted"),   # 20% faster in the tie band
    ({"all": True}, 0.0, {"balanced": 10.0, "unweighted": 8.1}, "balanced"),
    ({"all": True}, -0.003, {"balanced": 10.0, "unweighted": 1.0}, "balanced"),  # worse beyond the margin
])
def test_xgb_weighting_rule(guards, benefit, times, choice):
    from corrected_cascade import stage3
    _, _, wt, *_ = stage3._research()
    assert wt.select(guards, benefit, 0.002, times)[0] == choice


# producers ----------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def producers(block, ebm_lock, xgb_lock):
    from corrected_cascade import stage3
    return (stage3.fit_producer(block, ebm_lock[0], W.EBM), stage3.fit_producer(block, xgb_lock[0], W.XGB))


def test_producers_keep_raw_calibrated_flag_and_cut_separate_and_follow_the_registered_gate(
        producers, block, ebm_lock, outer):
    from corrected_cascade import stage3
    *_, opt, _ = stage3._research()
    e, _ = ebm_lock
    ebm, xgb = producers
    _, held, _ = outer
    for prod in (ebm, xgb):
        s = prod.scores_rows(held)
        assert list(s.columns) == ["raw", "calibrated", "flag", "margin"]
        np.testing.assert_array_equal(s.flag.to_numpy(), s.raw.to_numpy() >= prod.cut)
        assert (prod.identity["calibration"] == "isotonic") == prod.calibration_gate
        if not prod.calibration_gate:
            np.testing.assert_array_equal(s.calibrated, s.raw)
    oof = e["streams"][e["lock"]]["raw"]
    want = opt.selector(W.EBM["config"]).select(block.y_train, oof, keep_sweep=False).threshold
    assert ebm.cut == want and ebm.identity["additive_trace_error"] <= stage3.TRACE_TOLERANCE


def test_the_calibration_gate_activates_above_the_ece_threshold_only(block, ebm_lock):
    from corrected_cascade import stage3
    e, _ = ebm_lock
    oof = e["streams"][e["lock"]]["raw"]
    on = dict(W.EBM["config"], ece_threshold=0.0)
    off = dict(W.EBM["config"], ece_threshold=1.0)
    assert stage3.calibration_gate(on, oof, block.y_train)[1] is True
    assert stage3.calibration_gate(off, oof, block.y_train) == (None, False)


def test_producer_scores_are_batch_invariant_and_served_from_raw_rows(producers, outer):
    _, held, _ = outer
    for prod in producers:
        full = prod.scores_rows(held)
        rev = prod.scores_rows(held.iloc[::-1]).loc[held.index]
        sub = prod.scores_rows(held.iloc[7:19])
        one = pd.concat([prod.scores_rows(held.iloc[[i]]) for i in range(5)])
        pd.testing.assert_frame_equal(rev, full)
        pd.testing.assert_frame_equal(sub, full.iloc[7:19])
        pd.testing.assert_frame_equal(one, full.iloc[:5])


def test_saturation_report_counts_exact_values_by_class_and_their_log_loss():
    from corrected_cascade import stage3
    y = np.array([0, 1, 0, 1, 1, 0])
    p = np.array([0.0, 0.0, 1.0, 1.0, 0.5, 0.2])
    r = stage3.saturation_report(y, p)
    assert (r["exact_zero_class0"], r["exact_zero_class1"], r["exact_one_class0"], r["exact_one_class1"]) == (1, 1, 1, 1)
    assert r["wrong_label_zero"] == 1 and r["wrong_label_one"] == 1 and r["rows"] == 6
    eps = np.finfo(float).eps
    assert np.isclose(r["exact_zero_class1_log_loss_sum"], -np.log(eps))
    assert np.isclose(r["exact_one_class0_log_loss_sum"], -np.log1p(-(1 - eps)))
    assert r["exact_zero_class0_log_loss_sum"] < 1e-12


def test_full_stage2_coverage_is_inconclusive_support_with_both_fallbacks(block, outer, monkeypatch):
    """No Stage 2 abstention (a valid operating result): balanced weights and the fixed-two fallback."""
    from corrected_cascade import stage3
    flags, _ = W.streams(outer[0].y_fit.index)
    none = pd.Series(False, index=outer[0].y_fit.index)
    rows = stage3.selection_rows(block, flags, none)
    stream = {"raw": np.linspace(0.01, 0.99, len(rows)), "cut": np.full(len(rows), 0.5)}
    monkeypatch.setattr(stage3, "_fit", lambda *a, **k: (dict(stream), {}))
    e = stage3.ebm_interaction_lock(block, rows, W.EBM, W.policy(), margin=0.002)
    assert e["lock"] == "fixed_two" and e["support"]["abstentions"] == 0
    assert all(r["status"] == stage3.INCONCLUSIVE for r in e["results"].values())
    x = stage3.xgb_training_lock(block, rows, W.XGB, W.policy(), fit_times={"balanced": 1.0, "unweighted": 0.1})
    assert x["lock"] == "balanced" and "inconclusive support" in x["reason"]


def test_new_rows_are_served_after_reload_and_inconsistent_contact_days_are_refused(producers, outer, tmp_path):
    """
    Scoring boundary: training-population rows through the authenticated path,
    new rows through the serving builder, before and after reload.
    """
    import joblib
    from corrected_cascade import stage3
    pool, held, _ = outer
    fresh = W.new_rows(held)
    for prod in producers:
        path = tmp_path / f"{prod.arm}.joblib"
        joblib.dump(prod.artifact(), path)
        art = joblib.load(path)
        assert set(art) == {"arm", "contract", "weighting", "serving", "cut", "calibration_gate", "identity"}
        assert getattr(art["serving"].pipeline, "timeline", None) is None          # nothing of the timeline
        want = prod.scores_rows(held).set_axis(fresh.index)
        pd.testing.assert_frame_equal(stage3.artifact_scores(art, fresh), want)     # legitimate new rows
        pd.testing.assert_frame_equal(prod.scores_new_rows(fresh), want)
        with pytest.raises(AsOfError, match="canonical timeline"):
            prod.scores_rows(W.shifted(held.iloc[:5]))                            # held-out training rows
        with pytest.raises(AsOfError, match="canonical timeline"):
            prod.scores_rows(fresh.iloc[:5])                                      # new rows are not training rows
        with pytest.raises(AsOfError, match="canonical timeline"):
            prod.scores_new_rows(W.shifted(held.iloc[:5]))                        # a known id keeps its day
        with pytest.raises(AsOfError):
            stage3.artifact_scores(art, W.shifted(pool.X_fit.iloc[:5]))            # reference rows, after reload


# corrections (review 1) ---------------------------------------------------------------------------------
def test_the_pool_map_is_the_registered_mapping_with_one_fit(block, ebm_lock, outer, monkeypatch):
    from corrected_cascade import stage3
    r5, _, _, opt, _ = stage3._research()
    e, _ = ebm_lock
    oof = np.asarray(e["streams"][e["lock"]]["raw"], dtype=float)
    held_raw = np.linspace(0.0, 1.0, 37)
    for cfg in (dict(W.EBM["config"], ece_threshold=0.0), dict(W.EBM["config"], ece_threshold=1.0),
                W.EBM["config"]):
        mapper, gate = stage3.calibration_gate(cfg, oof, block.y_train)
        for raw in (oof, held_raw):
            mapped, registered = opt.mapping(dict(cfg), oof, block.y_train.to_numpy(), raw)
            assert registered == gate
            np.testing.assert_array_equal(mapped, r5.Stage3Calibrator._apply(mapper, raw) if gate else raw)
    fits = []
    real = r5.Stage3Calibrator._fit_mapper
    monkeypatch.setattr(r5.Stage3Calibrator, "_fit_mapper", lambda self, s, y: fits.append(1) or real(self, s, y))
    forced = {"config": dict(W.EBM["config"], ece_threshold=0.0), "params": W.EBM["params"]}
    prod = stage3.fit_producer(block, e, forced)
    assert prod.calibration_gate and len(fits) == 1                    # the accounting's one map per producer
    s = prod.scores_rows(outer[1])
    want, _ = opt.mapping(forced["config"], oof, block.y_train.to_numpy(), s.raw.to_numpy())
    np.testing.assert_array_equal(s.calibrated.to_numpy(), want)


def test_a_producer_refuses_a_substituted_or_misaligned_oof_stream(block, ebm_lock, xgb_lock):
    import copy
    from corrected_cascade import stage3
    e, _ = ebm_lock
    x, _ = xgb_lock

    def tamper(lock, how):
        out = copy.copy(lock)
        out["streams"] = {k: dict(v) for k, v in lock["streams"].items()}
        out["identities"] = dict(lock["identities"])
        how(out)
        return out

    other = "zero" if e["lock"] != "zero" else "campaign"
    swap = lambda o: o["streams"][o["lock"]].update(raw=e["streams"][other]["raw"])          # another design
    perm = lambda o: o["streams"][o["lock"]].update(raw=np.asarray(o["streams"][o["lock"]]["raw"])[::-1])
    for bad, why in ((tamper(e, swap), "raw_sha256"), (tamper(e, perm), "raw_sha256")):
        with pytest.raises(ValueError, match=why):
            stage3.fit_producer(block, bad, W.EBM)
    flip = "unweighted" if x["lock"] == "balanced" else "balanced"
    with pytest.raises(ValueError, match="recorded decision"):
        stage3.fit_producer(block, tamper(x, lambda o: o.update(lock=flip)), W.XGB)
    swap_mode = lambda o: o["streams"].update({o["lock"]: x["streams"][flip]})
    with pytest.raises(ValueError, match="raw_sha256"):
        stage3.fit_producer(block, tamper(x, swap_mode), W.XGB)
    relabel = lambda o: o["identities"].update({o["lock"]: dict(o["identities"][o["lock"]], weighting=flip)})
    with pytest.raises(ValueError, match="weighting"):
        stage3.fit_producer(block, tamper(x, relabel), W.XGB)
    with pytest.raises(ValueError, match="EBM lock"):
        stage3.fit_producer(block, tamper(e, lambda o: o.update(lock="fixed_two" if e["choice"] else "zero")), W.EBM)


def test_a_lock_from_another_pool_is_refused(ebm_lock):
    from corrected_cascade import stage3
    other = stage3.make_block(W.split_pool(1)[0])                       # feature states only, no model fit
    with pytest.raises(ValueError, match="labels_sha256|plan_sha256|reference_sha256|rows_sha256"):
        stage3.fit_producer(other, ebm_lock[0], W.EBM)


@pytest.mark.parametrize("case", ["duplicate", "missing_row", "extra_row", "nan", "non_binary", "not_series"])
def test_selection_rows_refuse_misaligned_or_invalid_streams(block, outer, case):
    from corrected_cascade import stage3
    flags, deferred = W.streams(outer[0].y_fit.index)
    bad = deferred.astype(float)
    if case == "duplicate":
        bad = pd.concat([bad, bad.iloc[:1]])
    elif case == "missing_row":
        bad = bad.iloc[1:]
    elif case == "extra_row":
        bad = pd.concat([bad, pd.Series([1.0], index=[outer[1].index[0]])])
    elif case == "nan":
        bad.iloc[3] = np.nan
    elif case == "non_binary":
        bad.iloc[3] = 2.0
    elif case == "not_series":
        bad = bad.to_numpy()
    with pytest.raises(ValueError):
        stage3.selection_rows(block, flags, bad)
    with pytest.raises(ValueError):
        stage3.selection_rows(block, bad, deferred)
    shuffled = deferred.sample(frac=1.0, random_state=3)                 # order is not alignment
    rows = stage3.selection_rows(block, flags, shuffled)
    np.testing.assert_array_equal(rows.deferred.to_numpy(), deferred.loc[block.y_train.index].to_numpy())
