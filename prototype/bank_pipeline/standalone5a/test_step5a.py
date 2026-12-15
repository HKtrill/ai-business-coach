"""Focused Step 5A checks. All training data here are synthetic."""
from types import SimpleNamespace
import numpy as np
import pytest
from shared.features import asof
from tests.support.asof_timeline import dated_frame, split
from . import __main__ as runner
from . import cells as c
from corrected_stage4.step4a import Step4AError


def test_contracts_and_budget():
    reg, _ = runner.registration()
    assert reg["allocation"]["total"] == 208 and reg["allocation"]["producer_credit"] == 0
    assert len(reg["cells"]) == 8
    for name in c.LEARNERS:
        a, b = (reg["cells"][name + "_" + view] for view in ("original", "engineered"))
        assert a["params"] == b["params"] and a["config"] == b["config"]
        assert len(a["columns"]) == 17 and not set(a["columns"]) & {"y", "duration", "pdays", "poutcome", "contact_day"}
        assert b["columns"] == list(c.schemas.STAGE1_FEATURES if name in c.FIRST else c.schemas.STAGE3_FEATURES)


def test_shared_oof_and_fit_only_lock():
    X, y = split(dated_frame(110, calendar=((2008, 5, 10),)))
    T = asof.contact_day_index(X)
    pool = runner.FittingPool(X.iloc[120:], y.iloc[120:], timeline=T)
    q = X.iloc[:120]
    q = q.loc[q.contact_day >= pool.first_eligible_day]
    ledger, locks = [], []
    def seal(inner, frozen, fits):
        assert ledger == ["inner0", "inner1", "inner2", "map"]
        assert set(fits) == set(ledger[:3])
        assert not np.intersect1d(q.index, inner["rows"]).size
        locks.append((inner, frozen))
    for view in ("original", "engineered"):
        spec = c.specifications()["lr_" + view]
        ledger.clear()
        out, _ = c.fit_site(spec, pool, q, {}, ledger.append, seal)
        assert ledger[-1] == "outer" and len(ledger) == 5
        inner, frozen = locks[-1]
        assert frozen == c.lock(spec, inner, pool.y_fit.values, frozen["mapping"])
        assert np.array_equal(out["rows"], q.index)
        assert np.array_equal(out["action"], np.where(out["review"], -1, out["full"]))
    for k in ("rows", "inner"):
        np.testing.assert_array_equal(locks[0][0][k], locks[1][0][k])


def test_prior_day_and_stopping_isolation():
    X, y = split(dated_frame(130, calendar=((2008, 5, 10),)))
    pool = runner.FittingPool(X, y, timeline=asof.contact_day_index(X))
    tr = np.arange(len(pool.y_fit))[1:]
    q = pool.X_fit.iloc[[0]]
    spec = c.specifications()["mlp_engineered"]
    _, _, _, stop, info = c.design(spec, pool, tr, q, {}, "probe")
    gradient, expected = c.stage1.stopping_split({"fixed": spec["params"]}).split(pool.y_fit.iloc[tr].values)
    np.testing.assert_array_equal(stop, expected)
    assert info["gradient"] == c.rows_sha256(pool.y_fit.index[tr[gradient]])
    engineer = pool.stage1_engineer()()
    train, labels = pool.X_fit.iloc[tr], pool.y_fit.iloc[tr].copy()
    before = engineer.fit(train, labels).transform(q)
    mask = train.contact_day >= int(q.contact_day.iloc[0])
    labels.loc[mask] = 1 - labels.loc[mask]
    np.testing.assert_array_equal(before, engineer.fit(train, labels).transform(q))


def test_identity_and_isotonic_gate():
    spec = c.specifications()["ebm_original"]
    y = np.tile([0, 1], 100)
    calls = []
    assert c.calibrate(spec, y.astype(float), y, calls.append)["method"] == "identity" and not calls
    raw = np.linspace(.01, .99, len(y))
    m = c.calibrate(spec, raw, y, calls.append)
    assert calls == ["map"] and m["method"] == "isotonic"
    fitted, _ = c.stage3.calibration_gate(spec["config"], raw, y)
    np.testing.assert_allclose(c.mapped(m, raw), fitted.predict(raw), atol=1e-9, rtol=0)


def test_journal_and_archive(tmp_path):
    run = SimpleNamespace(folder=tmp_path)
    ledger = runner.Journal(run, 0)
    ledger.debit("f0_lr_original", "inner0")
    for name in ("inner0", "inner3", "probe", "refit"):
        with pytest.raises(Step4AError):
            runner.Journal(run, 0).debit("f0_lr_original", name)
    with pytest.raises(Step4AError):
        runner.Journal(run, 5401).debit("f0_lr_original", "inner1")
    arc = runner.archive(run, "test", {"raw": np.arange(4)})
    np.testing.assert_array_equal(runner.reopen(run, "test", arc)["raw"], np.arange(4))
    (tmp_path / arc["file"]).write_bytes(b"changed")
    with pytest.raises(Step4AError, match="step5a_test.npz"):
        runner.reopen(run, "test", arc)
    with pytest.raises(ValueError, match="policy.tau"):
        runner.exact("policy", {"tau": [0.1]}, {"tau": [0.2]})
