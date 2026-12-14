"""Fit-free regression for the independent process boundary."""
from copy import deepcopy

import pytest

from .step4a import Step4AError
from .verify4b import check_trace, stage3


def test_cross_process_trace():
    sealed = dict(feature_seconds=0.4, additive_error=4.440892098500626e-16, cuts=[.25, .3, .5],
                  columns=[["eci_cold", "cci_low"]], references=[{"identity": {"sha256": "abc"}}],
                  rules=[dict(rule_id=5796, route="pass1", confidence=.9497010200492437,
                              segment=[["cci_low", 0], ["eci_cold", 1], ["jed_transition", 1]]),
                         dict(rule_id=6436, route="pass2", confidence=.25, segment=[["nsd_warm", 0]])])
    live = deepcopy(sealed)
    live["rules"][0]["segment"].reverse()
    live.update(feature_seconds=.8, additive_error=stage3.TRACE_TOLERANCE)
    audit = []
    check_trace("glass", sealed, live, audit)
    assert [x["path"] for x in audit] == ["glass.trace.additive_error", "glass.trace.rules[0].segment"]
    assert sealed["rules"][0]["segment"][0] == ["cci_low", 0]
    for value in (-1e-16, 1.01 * stage3.TRACE_TOLERANCE, float("nan"), None):
        with pytest.raises(Step4AError, match="additive_error"):
            check_trace("glass", sealed, dict(live, additive_error=value), [])
    for key, changed in (("rules", live["rules"][::-1]), ("columns", [["cci_low", "eci_cold"]]),
                         ("references", [{"identity": {"sha256": "def"}}]), ("cuts", [.25, .3, .5000000000000001])):
        with pytest.raises(Step4AError, match="glass.trace." + key):
            check_trace("glass", sealed, {**live, key: changed}, [])
    live["rules"][0]["segment"][0][1] = 0
    with pytest.raises(Step4AError, match=r"rules\[0\].segment"):
        check_trace("glass", sealed, live, [])
    with pytest.raises(Step4AError, match="opaque.trace.bands"):
        check_trace("opaque", {"bands": {"pass1_support": 13275}}, {"bands": {"pass1_support": 13276}}, [])
