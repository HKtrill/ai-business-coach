"""PR 45 prospective registration; no predictions or artifacts are needed."""
import json

import pytest

from feature_research import arbiter_registration as reg


def test_accepted_registration_and_budget():
    p = reg.protocol()
    saved = reg.verify("c3_20261201_161036")
    assert saved["candidate_fits"] == 0
    assert saved["population"]["train_rows"] == 32950
    assert saved["population"]["train_positives"] == 3712
    assert p["policy"]["prescribed_coverage"] == [.3, .4, .5, .6, .7, .8, .85, 1.]
    assert p["policy"]["review_cost"] == [.10, .25, .50]
    assert len(p["contrasts"]["primary"]) * 2 == 6
    assert len(p["nesting"]["order"]) == 5
    costs = p["budget"]["per_partition"]
    assert costs["meta_tree_fits"] == 12 * 3 + 2 + 4
    assert costs["linear_ridge_planned"] == 5 * 3 + 9 + 1
    assert costs["linear_ridge_cap"] == 5 * 3 + 9 + 12 + 24 + 2
    assert p["budget"]["ten_partition_cold"]["maximum"] == {
        "formula": 10 * costs["formula_fits"], "trees": 10 * costs["meta_tree_fits"],
        "ridge": 10 * costs["linear_ridge_cap"], "maps": 10 * costs["sigmoid_cap"]}


def test_amendment_adds_only_three_provisions_and_links_original():
    original = reg.verify(reg.PRIOR_RUN)
    amended = reg.verify("c3_20261201_161036")
    assert amended["amends"] == {"run_id": reg.PRIOR_RUN, "protocol_sha256": reg.BASE_DIGEST,
                                 "content_sha256": original["content_sha256"]}
    effective = reg.protocol()
    assert effective["version"] == amended["protocol"]["version"] == "1.0.1"
    for section, field in (("transfer", "challenger_precedence"), ("endpoints", "direct_glass_role"),
                           ("policy", "inner_support_scope")):
        assert effective[section].pop(field)
    effective["version"] = original["protocol"]["version"]
    assert effective == reg._base_protocol()


@pytest.mark.parametrize("section", ["nesting", "policy", "reuse", "transfer", "predictors", "boundary"])
def test_procedure_edit_invalidates_registration(tmp_path, section):
    original = reg.protocol()
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(original, sort_keys=True), encoding="utf-8")
    assert reg.protocol(path) == original
    del original[section]
    path.write_text(json.dumps(original), encoding="utf-8")
    with pytest.raises(ValueError, match="Changed PR 45"):
        reg.protocol(path)


def test_substituted_table_refused(monkeypatch):
    original = reg.records.read_run_record

    def changed(run_id, name, **kwargs):
        record = original(run_id, name, **kwargs)
        if name == "final_upstream_inputs":
            return {**record, "tables_sha256": {**record["tables_sha256"], "glass": "stale"}}
        return record

    monkeypatch.setattr(reg.records, "read_run_record", changed)
    with pytest.raises(ValueError, match="upstream receipt"):
        reg.registration()


M = .005
WIN = (.006, .01, .008, .003, M)
TIE = (-M, M, 0, M, M)


@pytest.mark.parametrize("a,b,safe,transfer,expected", [
    (WIN, TIE, True, True, "improved"), (TIE, WIN, True, True, "improved"),
    (TIE, TIE, True, True, "comparable"), ((M, .01, .008, 0, M), TIE, True, True, "inconclusive"),
    ((.006, .01, .008, .008, M), TIE, True, True, "inconclusive"),
    (WIN, (-.02, -.006, -.01, 0, M), True, True, "rejected"),
    (WIN, TIE, False, True, "rejected"), (WIN, TIE, True, False, "rejected"),
    (WIN, TIE, True, None, "inconclusive"), (None, TIE, True, True, "inconclusive"),
])
def test_disposition_boundaries(a, b, safe, transfer, expected):
    assert reg.disposition([a, b], safe, transfer) == expected
