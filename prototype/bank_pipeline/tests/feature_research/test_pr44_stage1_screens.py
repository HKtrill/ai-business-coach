import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from feature_research import stage1_screens as s
from tests.feature_research.test_pr42_temporal_validity import _dated
from tests.support.synthetic_bank import TARGET


@pytest.mark.parametrize("contrast", ["R1", "R2"])
def test_stopping_preprocessing_isolation_on_fixed_partitions(contrast, monkeypatch):
    frame = _dated()
    X, y = frame.drop(columns=TARGET), frame[TARGET].to_numpy().copy()
    T = s.audit.build_time_index(X)
    cell = np.zeros(len(X))
    fit, query = s._folds(y, np.arange(len(y)), 3)[0]
    monkeypatch.setattr(s.tv, "MIN_STATE_ROWS", 2)
    monkeypatch.setattr(s.tv, "MIN_STATE_POSITIVES", 1)
    settings = s.tv.accepted_settings()

    def build():
        return s._design(X, y, T, cell, fit, query, "mlp", contrast, True, settings)
    a, b, rows, evaluated, grad, stop, _ = build()
    assert not set(rows[grad]) & set(rows[stop])
    assert np.array_equal(evaluated, query[np.isin(query, evaluated)])
    assert not set(fit) & set(query)
    assert np.array_equal(s.tv._es_split(y[rows], settings)[1], stop)
    # Flip labels after drawing the stopping split. Stratification may otherwise redraw it.
    monkeypatch.setattr(s.tv, "_es_split", lambda *_: (grad, stop))
    y[rows[stop]] ^= 1
    y[query] ^= 1
    repeat = build()
    np.testing.assert_array_equal(a, repeat[0])
    np.testing.assert_array_equal(b, repeat[1])


def test_gate_resamples_paired_tied_scores_per_window():
    y = np.tile([0, 1], 30)
    frame = pd.DataFrame(dict(y=y, calibrated_ref=np.repeat(.5, 60), calibrated_new=y))
    design = {"uncertainty": {"replicates": 30, "seed": 4402}}
    gate = s._gate([frame]*5, design)
    delta = average_precision_score(y, y)-average_precision_score(y, frame.calibrated_ref)
    assert gate["lower"] == gate["upper"] == gate["mean_window_ap_delta"] == delta
    assert gate["status"] == "pass"
    assert s._gate([frame.iloc[:8]]*5, design)["status"] == "inconclusive"
