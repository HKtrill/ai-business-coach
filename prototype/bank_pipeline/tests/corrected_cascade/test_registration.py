"""
PR 47 Step 2B: the procedure registration is pinned, authenticated against
every historical record it binds settings from, and is the only settings
source of the corrected procedures (no historical default is used silently).
"""

from __future__ import annotations

import json
import shutil

import pytest

from corrected_cascade import registration as R
from tests.support import corrected_world as W


def test_the_registration_is_pinned_and_its_sources_reproduce():
    reg = R.load()
    assert (reg["id"], reg["version"]) == (R.ID, R.VERSION)
    failing = [c for c in R.verify_sources(reg) if not c["passed"]]
    assert failing == []


def test_a_changed_registration_is_refused(tmp_path):
    copy = tmp_path / R.PATH.name
    shutil.copy(R.PATH, copy)
    data = json.loads(copy.read_text(encoding="utf-8"))
    data["procedures"]["stage3"]["margin"] = 0.003
    copy.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(R.RegistrationError, match="canonical SHA-256"):
        R.load(copy)


def test_layout_and_line_endings_do_not_change_the_canonical_digest(tmp_path):
    copy = tmp_path / R.PATH.name
    copy.write_bytes(json.dumps(json.loads(R.PATH.read_text(encoding="utf-8")), indent=4)
                     .replace("\n", "\r\n").encode("utf-8"))
    assert R.canonical(copy) == R.SHA256


def test_fixture_settings_differ_from_the_registration_only_in_bounded_sizes():
    p = R.procedures()
    # every key the procedures read is registered; the fixtures shrink folds, epochs, rounds and trees only
    assert set(W.LR) <= set(p["stage1"]["lr"]) and W.LR["params"] == p["stage1"]["lr"]["params"]
    assert set(W.MLP) <= set(p["stage1"]["mlp"]) and set(W.MLP["fixed"]) == set(p["stage1"]["mlp"]["fixed"])
    for arm, fixture in (("EBM", W.EBM), ("XGB", W.XGB)):
        assert fixture["config"] == p["stage3"][arm]["config"]
        assert set(fixture["params"]) == set(p["stage3"][arm]["params"])
    assert p["stage3"]["features"] == list(__import__("shared.features.schemas", fromlist=["x"])
                                           .STAGE3_CONTRACT["features"])


def test_the_compact_ebm_space_and_reference_are_the_registered_ones():
    from corrected_cascade import stage3
    p = R.procedures()["stage3"]["ebm_interactions"]
    d = stage3.designs()
    assert d["fixed_two"]["pairs"] == p["reference"]["pairs"]
    assert {k: d[k]["pairs"] for k in ("zero", "campaign")} == p["candidates"]
    assert R.procedures()["stage3"]["margin"] == 0.002


def test_the_stage3_gates_read_the_registered_policy():
    policy = R.registered_policy()
    assert policy["rules"]["loss3"]["margin"] == 0.002
    assert policy["uncertainty"]["seed"] == R.procedures()["stage3"]["uncertainty"]["seed"]
