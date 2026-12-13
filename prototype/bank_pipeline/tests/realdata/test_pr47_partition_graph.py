"""
PR 47 Commit 3, Step 3A on the real training rows: the fit-free preflight of
the partition graph (``corrected_cascade.preflight``). Every pool of both
designs equals the registered populations, isolation holds on the real rows,
and nothing is fitted.

Run with ``pytest -m realdata``. Reads the training side only
(``draw_training_side(indices_only=True)``); the test split is never loaded.
"""

from __future__ import annotations

import pytest

from corrected_cascade import graph as G
from corrected_cascade import preflight

pytestmark = pytest.mark.realdata


@pytest.fixture(scope="module")
def record():
    return preflight.run()


def test_the_preflight_passes_without_fitting(record):
    assert record["passed"], record["failing"]
    assert record["estimator_fits"] == 0
    assert record["population"]["blocks_fingerprint"] == G.FOLD_FINGERPRINT
    assert (record["population"]["rows"], record["population"]["positives"]) == (32950, 3712)


def test_both_designs_have_their_registered_size_and_populations(record):
    d = record["designs"]
    assert (d["excluded_block"]["bundles"], d["excluded_block"]["contracts"]["count"]) == (16, 242)
    assert (d["economical"]["bundles"], d["economical"]["contracts"]["count"]) == (11, 162)
    assert d["excluded_block"]["stage4"]["final"]["fit_rows"] == 32033
    assert all(r["overlap_with_pool"] == 0 for x in d.values() for r in x["requests_accounting"])


def test_every_request_accounts_for_every_row_of_its_block(record):
    for x in record["designs"].values():
        for r in x["requests_accounting"]:
            assert r["eligible"] + r["refused"] == r["rows"] and r["eligible"] > 0
