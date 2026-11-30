import numpy as np
import pandas as pd
import pytest

from feature_research import router_rule_evidence as rules


def test_overlap_pass_population_and_row_identity():
    rows = np.array([9,4,2,7])
    labels = pd.Series([0,1,1,0],index=rows)
    masks = np.array([[1,0,0,0],[1,0,0,0],[1,1,1,0],[0,1,1,0],[0,1,0,1],[0,0,0,1]],bool)
    data = dict(row=rows,matches=masks,route=np.array(["pass1","pass2","pass2","pass2"]))
    selected = [dict(route=p,precision=.75) for p in ("pass1","pass2","pass2")]
    a,b,c = rules.measure(1,labels,data,selected,"producer")
    assert b["matched"]["rows"] == 3 and b["eligible_matches"]["rows"] == 2
    assert b["eligible"]["rows"] == 3 and b["first_issued"]["positives"] == 2
    assert b["unique_stored_match"]["rows"] == 1 and b["first_issued_also_matched_later"]["rows"] == 1
    assert c["earlier_overlap"]["positives"] == 1 and c["marginal_incorrect"] == 1
    assert a["issued_reliability"] == 1 and b["issued_class_lift"] == 1.5
    with pytest.raises(ValueError,match="ordered fold labels"):
        rules.measure(1,labels.iloc[::-1],data,selected,"producer")


@pytest.mark.parametrize("counts,supported",[([99,300,99],False),([100,100,0],True)])
def test_identity_and_transfer_scope(counts,supported):
    segment = [["z",0],["a",1]]
    historical = dict(route="pass2",segment=segment,id=123)
    target = ["pass2",segment]
    other = ["pass1",segment]
    source = dict(rule_evidence=dict(producers=[historical,dict(historical,route="pass1")],
        triggered_rules=[target],unsupported=[dict(rule=other,rows=3)],
        inner_gate=[dict(rule=target,counts=counts,transfer_supported=supported)]))
    key = rules.identity("pass2",segment[::-1])
    current = {key:[dict(fold=i,id=90+i,sequence=2,first_issued={"rows":900}) for i in range(2)]}
    missing, recurring = rules.historical_targets(source,current)
    assert missing["outer_occurrences"] == [] and not missing["historical_support"]
    assert [r["id"] for r in recurring["outer_occurrences"]] == [90,91]
    assert recurring["historical_support"] == supported
    assert recurring["current_confidence_transfer"] == "unavailable"


def test_verifier_rejects_changed_derived_evidence(monkeypatch):
    evidence = dict(cumulative={"glass":{"complete_fits":9}},additional_fits=0)
    monkeypatch.setattr(rules,"derive",lambda: evidence)
    saved = dict(evidence=evidence.copy())
    monkeypatch.setattr(rules.outer,"get",lambda *args:saved)
    assert rules.read("fixture") is saved
    saved["evidence"]["cumulative"] = {"glass":{"complete_fits":10}}
    with pytest.raises(ValueError,match="differs"):
        rules.read("fixture")
