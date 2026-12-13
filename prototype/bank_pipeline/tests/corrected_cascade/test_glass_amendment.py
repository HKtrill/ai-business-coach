"""
PR 47 Step 3A revision 4: the registered Step 2B GLASS amendment
(``research_logs/pr47/step2b_glass_amendment_v1.json``, ``corrected_cascade.amendment``).

Contract
1. The amendment authenticates (pinned canonical digest, identity) and amends
   the pinned Step 2B registration; it changes one field within registered
   bounds (``min_pass1_rules`` 2 -> 1) and nothing else.
2. Historical configurations are unchanged: the Step 2B file, the frozen
   PR 37 GLASS profile and the PR 38 primary settings keep ``min_pass1_rules``
   = 2; only the corrected settings provider applies the amendment.
3. The corrected provider's GLASS config differs from the PR 38 primary in
   the amended field only; every other router setting is the primary's.
4. Amending refuses a config that is not in the registered ``from`` state or
   whose preserved constraints differ; loading refuses changes outside the
   registered bounds and amendments of another Step 2B registration.
5. The mechanism: on candidates that overlap too much for any two of them to
   keep the 20% unique-row floor, a minimum of two rules is proven
   infeasible and a minimum of one is feasible; every union obligation still
   binds a one-rule selection.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json

import numpy as np
import pytest

from corrected_cascade import amendment as A, registration as R, stage2
from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import SelectorInfeasibleError
from tests.stage2.test_glass_union_obligations import run
from tests.stage2.test_ilp_rule_selector_union import P1, FakeRule, ids, make_selector, rng


def _primary():
    from stage2_crossfit import runner
    with contextlib.redirect_stdout(io.StringIO()):
        return runner.primary_settings()


def test_amendment_authenticates_and_amends_the_pinned_step2b():
    a = A.load()
    assert R.canonical(A.PATH) == A.SHA256
    assert (a["amends"]["id"], a["amends"]["version"], a["amends"]["canonical_sha256"]) == (R.ID, R.VERSION, R.SHA256)
    assert a["changes"] == [{"field": "min_pass1_rules", "from": 2, "to": 1}]
    assert A.AMENDABLE == {"min_pass1_rules": (1,)}
    assert all(c["passed"] for c in A.verify(a)), [c for c in A.verify(a) if not c["passed"]]


def test_historical_configurations_are_unchanged():
    assert R.canonical() == R.SHA256 == "4cb9a60a25a786f3b41ad861d64658f09e1f9b8651a41e375b5c082116bbdeb3"
    profile = json.loads((R.BANK_ROOT / "glass_pipeline/glass_router/profiles/glass_router_primary_v1.json")
                         .read_text(encoding="utf-8"))
    assert '"min_pass1_rules": 2' in json.dumps(profile)
    assert _primary().glass_config.min_pass1_rules == 2
    assert "amendments" not in R.load()["procedures"]["stage2"]          # the registration file itself


def test_the_corrected_provider_applies_the_amendment_and_nothing_else():
    primary, corrected = _primary(), stage2.settings()
    want, got = primary.glass_config.to_dict(), corrected.glass_config.to_dict()
    assert sorted(k for k in want if want[k] != got[k]) == ["min_pass1_rules"]
    assert got["min_pass1_rules"] == 1
    a = A.load()
    assert {k: got[k] for k in a["unchanged"]} == a["unchanged"]
    for k in ("max_pass1_rules", "min_novelty_ratio_pass1", "min_union_npv_pass1", "max_union_leakage_rate_pass1",
              "min_union_support_pass1", "min_pass2_rules", "min_union_precision_pass2", "min_union_support_pass2"):
        assert got[k] == want[k]
    assert corrected.checks[A.CHECK_KEY] == A.identity(a)
    assert dict(corrected.ranker) == dict(primary.ranker) and corrected.role == primary.role
    assert R.procedures()["stage2"]["amendments"] == [A.identity(a)]


def test_amending_refuses_configs_outside_the_registered_state():
    primary = _primary().glass_config
    with pytest.raises(R.RegistrationError, match="not the amended"):
        A.amend_glass_config(dataclasses.replace(primary, min_pass1_rules=3))
    with pytest.raises(R.RegistrationError, match="preserved GLASS fields"):
        A.amend_glass_config(dataclasses.replace(primary, min_union_npv_pass1=0.9))
    assert A.amend_glass_config(primary).min_pass1_rules == 1 and primary.min_pass1_rules == 2


@pytest.mark.parametrize("edit, match", [
    (lambda a: a["changes"][0].update(to=0), "outside its registered bounds"),
    (lambda a: a["changes"].append({"field": "min_union_npv_pass1", "from": 0.95, "to": 0.9}),
     "outside its registered bounds"),
    (lambda a: a["amends"].update(canonical_sha256="0" * 64), "does not amend the pinned"),
])
def test_loading_refuses_unregistered_amendments(tmp_path, monkeypatch, edit, match):
    a = json.loads(A.PATH.read_text(encoding="utf-8"))
    edit(a)
    path = tmp_path / A.PATH.name
    path.write_text(json.dumps(a), encoding="utf-8")
    with pytest.raises(R.RegistrationError, match="canonical SHA-256"):
        A.load(path)                                         # the pinned digest refuses it first
    monkeypatch.setattr(A, "SHA256", R.canonical(path))
    with pytest.raises(R.RegistrationError, match=match):
        A.load(path)


def _overlapping_case():
    """Two clean rules sharing 95% of their rows; positives outside both; a third rule leaking positives."""
    n = 600
    y = np.zeros(n, int)
    y[400:] = 1
    A = FakeRule("A", rng(0, 199), n)
    B = FakeRule("B", rng(0, 189) + rng(200, 209), n)
    C = FakeRule("C", rng(300, 599), n)            # half positives: fails the union NPV and leakage obligations
    return n, y, A, B, C


def test_one_rule_minimum_admits_what_two_cannot_and_keeps_every_union_obligation():
    n, y, A, B, C = _overlapping_case()
    kw = dict(ratio=0.95, support=125, leak_rate=0.15)
    with pytest.raises(SelectorInfeasibleError) as err:
        run(make_selector(), [A, B, C], y, 2, 8, P1, **kw)
    assert err.value.proven is True
    chosen = run(make_selector(), [A, B, C], y, 1, 8, P1, **kw)
    assert len(chosen) == 1 and ids(chosen) <= {"A", "B"}
    # a one-rule selection still meets every obligation: alone, the leaking rule is refused
    with pytest.raises(SelectorInfeasibleError):
        run(make_selector(), [C], y, 1, 8, P1, **kw)
    # and the union support floor still binds
    small = FakeRule("S", rng(0, 99), n)
    with pytest.raises(SelectorInfeasibleError):
        run(make_selector(), [small], y, 1, 8, P1, **kw)
