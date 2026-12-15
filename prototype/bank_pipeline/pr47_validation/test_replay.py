"""No local model files, kernel or research execution needed for these checks."""
import pytest

from pr47_validation import guard, history, notebooks, replay


def test_reconciliation_rejects_even_a_changed_replacement_test(monkeypatch):
    history.restored()
    path = next(iter(history.TESTS))
    old, _ = history.TESTS[path]
    monkeypatch.setitem(history.TESTS, path, (old, "0" * 64))
    with pytest.raises(history.a.Step4AError, match=path):
        history.restored()


def test_sections_exclude_training_and_retain_all_evidence_cells():
    for name, ids in (("pr46", ["checkpoint", "predictive", "reliability", "review", "freeze"]),
                      ("pr47", ["systems", "stages", "landscape"])):
        cells = notebooks.section(name).cells
        assert "no_fits()" in cells[0].source
        assert [c.id for c in cells[1:] if c.cell_type == "code"] == [name + "-" + x for x in ids]


def test_guard_allows_metric_label_indexing_and_rejects_estimator_fits():
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.preprocessing import LabelEncoder
    from xgboost import XGBClassifier
    from feature_research import arbiter_predictive, arbiter_predictors
    rng = np.random.default_rng(0)
    y, X = (rng.random(300) < .2).astype(int), rng.normal(size=(300, 3))
    scores = [SimpleNamespace(ranking=pd.Series(rng.random(300))) for _ in range(2)]
    with guard.no_fits():   # the PR 45 selection replay that failed on Windows: F2 and log loss
        arbiter_predictive.meta_choices(scores, y, np.repeat(np.arange(3), 100))
        arbiter_predictors.trial_stats((.01, False, True, False), y, rng.random(300), np.repeat(np.arange(3), 100))
        average_precision_score(y, X[:, 0]), roc_auc_score(y, X[:, 0])
    for fit in (lambda: LogisticRegression().fit(X, y), lambda: XGBClassifier(n_estimators=2).fit(X, y),
                lambda: LabelEncoder().fit(y)):
        with pytest.raises(RuntimeError, match="fit forbidden"), guard.no_fits():   # a rejection ends the guard
            fit()


@pytest.mark.realdata
def test_independent_thresholds_reject_a_changed_fold_count():
    locked = replay.b.read(replay.RUN, "step5b_locks")
    archive = replay.b.read(replay.RUN, "step5b_evaluation")["archive"]
    arrays = replay.a._arrays_read(replay.b.ROOT / replay.RUN, replay.five.ARCHIVE, archive["arrays"])
    locks = locked["locks"]["arms"]["glass"]
    replay.certainty(arrays, "glass", locks)
    arrays["glass.counts.F.grid.reliability"][0, 0, 0] += 1
    with pytest.raises(replay.a.Step4AError, match="F.grid.reliability"):
        replay.certainty(arrays, "glass", locks)
