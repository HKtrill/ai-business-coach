"""
PR 47 Step 3A: the node store. Completed entries authenticate; partial,
failed, stale and corrupted state is classified or rejected, never accepted
and never rebuilt under the same identity.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from corrected_cascade import graph as G
from corrected_cascade.store import NodeStore, StateError, slug

NAME = "pair_0_1.lr"


@pytest.fixture
def store(tmp_path):
    s = NodeStore(tmp_path, "c3_20261210_120000")
    s.start(seeds={"outer_blocks": 42}, plan={"design": "excluded_block", "contracts": {}})
    return s


def _contract(value=1):
    return {"format": G.NODE_FORMAT, "kind": "lr", "value": value}


def _complete(store, name=NAME, value=1):
    c = _contract(value)
    d = G.digest(c)
    a = store.begin(name, c, d, worker="test")
    store.complete(name, a, d, objects={"stage": {"model": [1, 2, 3]}},
                   arrays={"rows": np.arange(5, dtype=np.int64), "oof_proba": np.linspace(0, 1, 5)},
                   record={"seconds": 1.0})
    return d


def test_a_completed_node_authenticates_and_its_outputs_reload(store):
    d = _complete(store)
    status, rec = store.status(NAME, d)
    assert status == "completed" and rec["contract_sha256"] == d and rec["attempt"] == 1
    assert store.load_object(NAME, "stage", d) == {"model": [1, 2, 3]}
    assert np.array_equal(store.load_arrays(NAME, d)["rows"], np.arange(5))
    assert slug("pair_0_1.glass.score_b1") == "pair_0_1__glass__score_b1"


def test_a_completed_node_is_never_re_executed(store):
    d = _complete(store)
    with pytest.raises(StateError):
        store.begin(NAME, _contract(), d, worker="test")


def test_corrupted_outputs_are_rejected(store):
    d = _complete(store)
    out = store.node_dir(NAME) / "outputs"
    (out / "streams.npz").write_bytes(b"corrupt")
    with pytest.raises(StateError, match="corrupted"):
        store.status(NAME, d)


def test_an_extra_or_missing_output_is_rejected(store):
    d = _complete(store)
    out = store.node_dir(NAME) / "outputs"
    (out / "extra.joblib").write_bytes(b"x")
    with pytest.raises(StateError):
        store.status(NAME, d)


def test_a_changed_receipt_fails_authentication(store):
    d = _complete(store)
    p = store.receipt_path(NAME)
    p.write_text(p.read_text(encoding="utf-8").replace('"attempt": 1', '"attempt": 2'), encoding="utf-8")
    with pytest.raises(StateError, match="authenticate"):
        store.status(NAME, d)


def test_stale_state_under_another_contract_is_rejected(store):
    _complete(store)
    with pytest.raises(StateError, match="stale"):
        store.status(NAME, G.digest(_contract(2)))
    with pytest.raises(StateError):
        store.begin(NAME, _contract(2), G.digest(_contract(2)), worker="test")


def test_a_tampered_contract_file_is_rejected(store):
    c = _contract()
    d = G.digest(c)
    store.begin(NAME, c, d, worker="test")
    p = store.node_dir(NAME) / "contract.json"
    body = json.loads(p.read_text(encoding="utf-8"))
    body["contract"]["value"] = 99
    p.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(StateError, match="corrupted"):
        store.status(NAME, d)


def test_a_contract_must_have_its_planned_digest(store):
    with pytest.raises(StateError):
        store.begin(NAME, _contract(1), G.digest(_contract(2)), worker="test")


def test_an_interrupted_attempt_is_never_a_cache_entry_and_is_set_aside(store):
    c = _contract()
    d = G.digest(c)
    a = store.begin(NAME, c, d, worker="test")
    (store.node_dir(NAME) / "outputs").mkdir()                        # outputs moved into place, no receipt
    (store.node_dir(NAME) / "outputs" / "stage.joblib").write_bytes(b"partial")
    assert store.status(NAME, d)[0] == "interrupted"
    b = store.begin(NAME, c, d, worker="test")
    assert (a, b) == (1, 2) and (store.node_dir(NAME) / "partial_1" / "stage.joblib").is_file()
    assert not (store.node_dir(NAME) / "outputs").exists()


def test_a_failed_attempt_records_its_cause(store):
    c = _contract()
    d = G.digest(c)
    a = store.begin(NAME, c, d, worker="test")
    store.fail(NAME, a, cause="not_accepted", error="M4", record={"evidence": [1]})
    status, detail = store.status(NAME, d)
    assert status == "failed" and detail["cause"] == "not_accepted" and detail["record"] == {"evidence": [1]}


def test_a_session_must_reopen_the_run_before_completing(tmp_path):
    s = NodeStore(tmp_path, "c3_20261210_120001")
    s.start(seeds={}, plan={"design": "excluded_block", "contracts": {}})
    other = NodeStore(tmp_path, "c3_20261210_120001")
    c = _contract()
    d = G.digest(c)
    a = other.begin(NAME, c, d, worker="test")
    with pytest.raises(StateError, match="reopen"):
        other.complete(NAME, a, d, objects={}, arrays={}, record={})
    other.reopen()                                                     # code and environment authenticate
    other.complete(NAME, a, d, objects={}, arrays={"rows": np.arange(2)}, record={})
    assert other.status(NAME, d)[0] == "completed"
