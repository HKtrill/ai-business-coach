"""
corrected_cascade.comparisons
=============================
The two procedures of ``research_logs/pr47/development_comparisons_v1.json``
that must be fixed in code before any outcome exists. Neither reads an outer
row: callers pass fold k's Stage 4 fitting rows only.

``select_control``
    The strongest fitting-local eligible upstream control of an arm on one
    fold (P3 / P4): the candidate with the largest average precision on the
    fold's Stage 4 fitting rows; ties within 1e-12 in the registered order.
``resampling_identity``
    The digest recorded before any outcome: the common rows (source order),
    their folds and classes, the seed and the replicate count of the paired
    stratified bootstrap.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Mapping

import numpy as np

#: Registered candidates, in tie order (the registered Step 4A control first).
CONTROLS = {"glass": ("stage3_raw", "stage3_calibrated", "stage1"),
            "opaque": ("stage3_raw", "stage3_calibrated", "stage1")}
SEED, REPLICATES = 4506, 12000
TIE = 1e-12


def select_control(arm: str, scores: Mapping[str, Any], y) -> Dict[str, Any]:
    """``{"choice", "ap": {candidate: AP}}`` on one fold's Stage 4 fitting rows."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y).astype(int)
    if set(scores) != set(CONTROLS[arm]):
        raise ValueError(f"{arm}: the candidates must be exactly {CONTROLS[arm]}")
    if y.ndim != 1 or not np.isin(y, (0, 1)).all() or y.sum() == 0:
        raise ValueError("labels must be binary with at least one positive")
    ap = {}
    for name in CONTROLS[arm]:
        s = np.asarray(scores[name], dtype=float)
        if s.shape != y.shape or not np.isfinite(s).all():
            raise ValueError(f"{name}: scores must be finite and aligned with the labels")
        ap[name] = float(average_precision_score(y, s))
    best = max(ap.values())
    choice = next(n for n in CONTROLS[arm] if ap[n] >= best - TIE)
    return {"choice": choice, "ap": ap, "rule": "largest fitting-local AP; ties within 1e-12 in registered order"}


def resampling_identity(ids, fold, y, *, seed: int = SEED, replicates: int = REPLICATES) -> str:
    """SHA-256 of the paired bootstrap's resampling frame (recorded before any outcome)."""
    ids, fold, y = (np.ascontiguousarray(np.asarray(a, dtype=np.int64)) for a in (ids, fold, y))
    if not (ids.shape == fold.shape == y.shape) or len(np.unique(ids)) != len(ids):
        raise ValueError("ids, folds and classes must be aligned and ids unique")
    h = hashlib.sha256(f"pr47-development-comparisons/1.0.0|seed={seed}|replicates={replicates}|".encode("ascii"))
    for a in (ids, fold, y):
        h.update(a.tobytes())
    return h.hexdigest()
