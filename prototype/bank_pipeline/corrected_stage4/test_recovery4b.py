"""Target this module explicitly. Fixtures do not train any estimator."""
from types import SimpleNamespace as NS
from time import perf_counter

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from . import recovery4b as r
from .step4a import Step4AError


def test_reported_discrepancy_is_diagnostic_only():
    x = np.full(160, .27107392652666046)
    y = x.copy()
    y[:83] = .2710739265266604
    y[82] = x[82] + 5.551115123125783e-16
    ref = dict(rf_p1=x, rf_p2=x, action=np.ones(160), stage2_confidence=x, meta=x)
    alt = dict(ref, rf_p1=y)
    counts = dict.fromkeys(r.RF, 500)
    cuts = dict.fromkeys(r.RF, .25)
    evidence = r.native_delta(ref, alt, counts, cuts)["rf_p1"]
    assert evidence["max_abs"] == 5.551115123125783e-16 and evidence["differing"] == 83
    for batch in (True, False):
        with pytest.raises(ValueError):
            r.channels("serial", ref, alt, batch)
    for drift in (dict(action=x), dict(stage2_confidence=y), dict(meta=y), dict(rf_p1=x+.001),
                  dict(rf_p2=np.full(160, np.nan))):
        with pytest.raises((ValueError, Step4AError)):
            r.native_delta(ref, {**ref, **drift}, counts, cuts)
    with pytest.raises(ValueError):
        r.native_delta(ref, alt, counts, dict(cuts, rf_p1=x[0]))
    with pytest.raises(Step4AError, match="adjacency"):
        r.native_delta(ref, ref, counts, dict(cuts, rf_p2=x[0]))


def test_guard_blocks_estimator_entry():
    with pytest.raises(RuntimeError, match="fit forbidden"):
        with r.no_fits():
            StandardScaler().fit(np.zeros((2, 3)))


def test_history_and_budget(tmp_path, monkeypatch):
    reg = r.registration()
    saved, _, _ = r.history(reg)
    assert r.accounting(saved, 2, 3)["replay_left"] == pytest.approx(3353.5718865)
    altered = {**reg, "bytes": {**reg["bytes"], "failure": "0"*64}}
    with pytest.raises(Step4AError, match="step4b_failure"):
        r.history(altered)
    fake = tmp_path / "claim"
    fake.write_text("{}")
    monkeypatch.setattr(r.b, "CLAIM", fake)
    with pytest.raises(Step4AError, match="claim"):
        r.history(reg)


def test_changed_artifact_never_deserializes(tmp_path):
    (tmp_path / "opaque.joblib").write_bytes(b"changed")
    with pytest.raises(Step4AError, match="opaque.joblib"):
        r.artifacts({"artifacts": {"opaque.joblib": "0"*64}}, {}, tmp_path)


def test_receipts_and_independent_authentication(tmp_path, monkeypatch):
    reg = r.registration()
    saved, old, parents = r.history(reg)
    original = [r.b.CLAIM, r.b.ROOT / r.SOURCE / "step4b_failure.json"]
    before = [p.read_bytes() for p in original]
    import pandas as pd
    X = pd.DataFrame({"contact_day": [4, 4]}, index=[8, 9])
    ref = dict(rows=np.array([8, 9]), action=np.array([0, 1]))
    arrays = {arm + "." + k: v for arm in r.ARMS for k, v in ref.items()}
    monkeypatch.setattr(r, "ROOT", tmp_path)
    monkeypatch.setattr(r.b, "ROOT", tmp_path)
    ids = iter(f"c4_20261213_19{i:02d}00" for i in range(4))
    monkeypatch.setattr(r.records, "new_run_id", lambda commit: next(ids))
    monkeypatch.setattr(r, "registration", lambda: reg)
    monkeypatch.setattr(r, "history", lambda _: (saved, old, parents))
    monkeypatch.setattr(r, "inputs", lambda *_: (NS(full_replay=lambda arm: {"rows": ref["rows"]}),
                                                NS(X=X, identity={})))
    monkeypatch.setattr(r, "load", lambda _: None)
    monkeypatch.setattr(r, "diagnose", lambda *_: {"synthetic": True})
    monkeypatch.setattr(r, "fixture", lambda *_: (arrays, {a: {"trace": {}} for a in r.ARMS}))
    monkeypatch.setattr(r, "score", lambda *args, **kw: (ref, {}, 0))
    with r.no_fits():
        for mode in r.MODES:
            response = r.session(mode, perf_counter())
            assert response["passed"]
        assert response["result"]["replayed"]
        assert [p.read_bytes() for p in original] == before
        replay = tmp_path / response["result"]["run_id"] / "step4br_replay.json"
        replay.write_bytes(replay.read_bytes() + b" ")
        with pytest.raises(r.records.RecordError):
            r.sessions()
