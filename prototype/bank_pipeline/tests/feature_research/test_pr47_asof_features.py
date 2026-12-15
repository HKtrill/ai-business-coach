"""
PR 47 Commit 2, Step 2A: the fit-free diagnostic of the as-of feature contract
(``feature_research.pr47_asof_features``) on a small dated population.

The registration is pinned and must agree with the code; the parent records
authenticate; a run writes one write-once record pair and a digest-bound
archive, refuses to write when a registered requirement fails, and reproduces
under ``verify``. The real training rows are covered by
``tests/realdata/test_pr47_asof_features.py`` and the Windows wrapper.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from feature_research import pr47_asof_features as P
from feature_research import research_records as R
from shared.features import asof as A
from tests.support.asof_timeline import dated_frame, split


@pytest.fixture(scope="module")
def fixture_population():
    from glass_pipeline.glass_router.pipeline import make_folds
    X, y = split(dated_frame())
    fold = np.full(len(y), -1, dtype=np.int64)
    for k, (_, va) in enumerate(make_folds(y, P.OUTER, 42)):
        fold[va] = k
    ids = {"train_rows": len(y), "train_positives": int(y.sum()), "train_label_fingerprint": "fixture",
           "shared_fold_fingerprint": "fixture", "stage1_fold_fingerprint": "fixture"}
    return dict(X=X, y=y, fold=fold, ids=ids)


@pytest.fixture(scope="module")
def written(tmp_path_factory, fixture_population):
    root = tmp_path_factory.mktemp("pr47")
    return root, P.run(root=root, **fixture_population)


def test_the_registration_is_pinned_and_agrees_with_the_code(tmp_path, monkeypatch):
    reg = P.registration()
    assert P.canonical() == P.REGISTRATION_SHA256
    assert reg["construction"]["sha256"] == A.construction_digest() and reg["diagnostic"]["estimator_fits"] == 0
    changed = tmp_path / "reg.json"
    changed.write_text(json.dumps(dict(reg, version="1.0.1")), encoding="utf-8")
    with pytest.raises(P.DiagnosticError, match="register a new version"):
        P.registration(changed)
    monkeypatch.setattr(A, "construction_digest", lambda: "0" * 64)
    with pytest.raises(P.DiagnosticError, match="construction"):
        P.registration()


def test_the_parent_records_authenticate_with_their_registered_digests():
    auth = P.parents(P.registration())
    assert auth["status"] == "authenticated"
    assert auth["temporal_protocol"].startswith("26de64937438") and auth["stage3_simplification"].startswith("d70330e1")


def test_the_partition_graph_is_the_roadmaps():
    fold = np.repeat(np.arange(5), 4)
    graph = P.contexts(fold)
    assert [g[0] for g in graph][:6] == ["full", "outer_0", "outer_1", "outer_2", "outer_3", "outer_4"]
    assert len(graph) == 16 and sum(n.startswith("pair_") for n, _, _ in graph) == 10
    for name, fit, scored in graph[1:]:
        assert scored is not None and not (fit & scored).any() and (fit | scored).all()


def test_a_run_writes_once_and_reproduces(written, fixture_population):
    root, run_id = written
    rec = R.read_run_record(run_id, P.RECORD, root=root)
    assert rec["binding"]["registration"]["canonical_sha256"] == P.REGISTRATION_SHA256
    assert rec["scope"]["estimator_fits"] == 0 and rec["timeline"]["equals_pr42_builder"]
    assert set(rec["availability"]["contexts"]) == {g[0] for g in P.contexts(fixture_population["fold"])}
    assert rec["changes"]["label_free_rows_changed"] == 0
    assert all(c["passed"] for c in rec["invariance"]["checks"])
    assert all(v == 0 for c in rec["batch"]["comparisons"] for v in c["values_differing"].values())
    with np.load(root / run_id / P.ARCHIVE) as z:
        assert {k: P._array_digest(z[k]) for k in z.files} == rec["arrays"]
        held = z["heldout_status"]
    totals = rec["availability"]["totals"]["outer_heldout"]
    assert sum(v["rows"] for v in totals.values()) == len(held) == len(fixture_population["y"])
    assert R.read_run_record(run_id, P.RUNTIME, root=root)["seconds"] > 0
    out = P.verify(run_id, root=root, **fixture_population)
    assert out["reproduced"] and out["arrays_reproduced"] and out["archive_matches"] is True
    summary = P.summary(run_id, root=root)
    assert summary["content_sha256"] == rec["content_sha256"] and summary["invariance_checks"] > 0
    with pytest.raises(R.RecordError):
        R.write_run_record(R.Run(run_id=run_id, commit=2, notebook="x", seeds={}, started_utc="",
                                 code={}, environment={}, root=root, written=[P.RECORD]), P.RECORD, {"x": 1})


def test_a_failed_requirement_writes_nothing(tmp_path, fixture_population, monkeypatch):
    monkeypatch.setattr(P, "invariance", lambda *a, **k: P.require(False, "an invariance check failed"))
    with pytest.raises(P.DiagnosticError, match="invariance"):
        P.run(root=tmp_path, **fixture_population)
    assert list(tmp_path.iterdir()) == []


def test_the_wall_time_cap_stops_the_run_before_writing(tmp_path, fixture_population, monkeypatch):
    reg = P.registration()
    capped = json.loads(json.dumps(reg))
    capped["diagnostic"]["wall_time_cap_seconds"] = 0
    monkeypatch.setattr(P, "registration", lambda *a, **k: capped)
    with pytest.raises(P.DiagnosticError, match="wall-time cap"):
        P.run(root=tmp_path, **fixture_population)
    assert list(tmp_path.iterdir()) == []
