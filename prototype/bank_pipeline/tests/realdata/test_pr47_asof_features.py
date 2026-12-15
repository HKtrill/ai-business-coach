"""
PR 47 Commit 2, Step 2A on the real training rows: the fit-free authentication
(``--check``) and the as-of contract's availability on the full context.

Run with ``pytest -m realdata``. Reads the training side only
(``draw_training_side(indices_only=True)``); the test split is never loaded.
"""

from __future__ import annotations

import numpy as np
import pytest

from feature_research import pr47_asof_features as P
from shared.features import asof as A

pytestmark = pytest.mark.realdata


def test_check_authenticates_the_registration_parents_code_and_training_rows():
    out = P.check()
    assert out["registration"] == P.REGISTRATION_SHA256 and out["construction"] == A.construction_digest()
    assert out["population"] == {"train_rows": 32950, "train_positives": 3712,
                                 "train_label_fingerprint": "b984d2a50527", "shared_fold_fingerprint": "8aea082fcaf371b7"}
    assert out["timeline"]["contact_days"] == 485 and out["parents"]["status"] == "authenticated"


def test_the_full_context_reproduces_the_pr42_lag0_availability():
    X, y, fold, _ = P.population(P.registration())
    enc = A.encode(A.AsOfReference(X, y), X)
    counts = enc.counts()
    assert counts["eligible"] == 32033 and counts["cold_start"] == 917          # PR 42 Step 3B, lag 0
    assert np.isfinite(enc.features[enc.eligible].to_numpy()).all()
