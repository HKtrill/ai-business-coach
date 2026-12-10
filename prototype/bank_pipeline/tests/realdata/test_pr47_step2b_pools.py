"""
PR 47 Step 2B, real data (``pytest -m realdata``): the fitting pools of all 16
partition contexts reproduce the accepted Step 2A record ``c2_20261209_191247``
(eligible rows, history-only rows, reference digests). Fit-free; training rows
only (``draw_training_side(indices_only=True)``).
"""

from __future__ import annotations

import pytest

STEP2A_RUN = "c2_20261209_191247"
STEP2A_CONTENT = "c92b4123d480bf11d2991f0b3a1ff212b543909d1bf428b5177f109d92c8e65f"


@pytest.mark.realdata
def test_corrected_fitting_pools_reproduce_the_accepted_step2a_contexts():
    from corrected_cascade.__main__ import pools
    out = pools(STEP2A_RUN)
    assert out["step2a_content_sha256"] == STEP2A_CONTENT
    assert out["passed"], out["failing"]
    full = next(c for c in out["contexts"] if c["context"] == "full")
    assert (full["fitting_rows"], full["history_only_rows"]) == (32033, 917)
