"""
PR 47 Step 2B: ``python -m corrected_cascade --pools`` (the fit-free Windows
gate) on a synthetic population and a synthetic Step 2A-style record: every
partition context's pool must reproduce the record's eligible rows, its
history-only rows and its reference digest; a disagreement fails the gate.
"""

from __future__ import annotations

import numpy as np
import pytest

from shared.features.asof import AsOfReference, QUERY_COLUMNS, encode, timeline_identity
from tests.support import corrected_world as W


@pytest.fixture
def world(monkeypatch):
    from feature_research import pr47_asof_features as D
    from feature_research import research_records as records
    from glass_pipeline.glass_router.pipeline import make_folds
    X, y, _ = W.population(rows_per_day=60, seed=5)
    fold = np.full(len(y), -1)
    for k, (_, va) in enumerate(make_folds(y, 5, 42)):
        fold[va] = k
    contexts = {}
    for name, fit, _ in D.contexts(fold):
        ref = AsOfReference(X.loc[fit, list(QUERY_COLUMNS)], y.loc[fit])
        st = encode(ref, X.loc[fit]).availability["status"].to_numpy()
        yy = y.loc[fit].to_numpy()
        side = {s: {"rows": int((st == s).sum()), "positives": int(yy[st == s].sum())}
                for s in ("eligible", "cold_start", "insufficient_history")}
        contexts[name] = {"fitting_side": side, "reference": {"sha256": ref.digest()}}
    rec = {"content_sha256": "synthetic", "timeline": timeline_identity(X), "availability": {"contexts": contexts}}
    ids = {"train_rows": len(y), "train_positives": int(y.sum()), "train_label_fingerprint": "synthetic"}
    monkeypatch.setattr(D, "registration", lambda: {})
    monkeypatch.setattr(D, "population", lambda reg: (X, y, fold, ids))
    monkeypatch.setattr(records, "read_run_record", lambda run, name, root: rec)
    return rec


def test_every_context_pool_reproduces_the_step2a_record(world):
    from corrected_cascade.__main__ import pools
    out = pools("c2_synthetic")
    assert out["passed"] and out["failing"] == [] and len(out["contexts"]) == 16
    assert out["timeline_matches"] and out["estimator_fits"] == 0
    full = next(c for c in out["contexts"] if c["context"] == "full")
    assert full["history_only_rows"] > 0 and full["fitting_rows"] > 0


def test_a_disagreeing_record_fails_the_gate(world):
    from corrected_cascade.__main__ import pools
    world["availability"]["contexts"]["outer_2"]["fitting_side"]["eligible"]["rows"] += 1
    out = pools("c2_synthetic")
    assert not out["passed"] and out["failing"] == ["outer_2"]
