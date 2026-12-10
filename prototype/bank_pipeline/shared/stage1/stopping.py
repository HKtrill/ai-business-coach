"""
shared.stage1.stopping
======================
The black-box Stage 1 MLP's early-stopping split, as one function both the
estimator and the encoder-isolated feature construction call (PR 47 Step 2B).

``Stage1MLPClassifier.fit`` splits the rows it receives into gradient-fitting
and stopping rows with ``train_test_split(test_size=val_fraction, stratify=y,
random_state=split_seed)``. Encoder isolation (PR 42 ``MLP_ISOLATED_SPLIT``,
PR 44 R2) needs the same split BEFORE the supervised encoders and the scaler are
fitted, so the stopping labels never enter any encoding. Splitting row positions
rather than the arrays themselves draws exactly the same partition: the shuffle
depends only on the row count, the labels and the seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

__all__ = ["early_stopping_split", "EarlyStoppingSplit"]


def early_stopping_split(y, val_fraction: float, split_seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """``(gradient_rows, stopping_rows)``: positions in the order the estimator uses them."""
    y = np.asarray(y)
    gradient, stopping = train_test_split(np.arange(len(y)), test_size=val_fraction, stratify=y,
                                          random_state=split_seed)
    return np.asarray(gradient, dtype=np.int64), np.asarray(stopping, dtype=np.int64)


@dataclass(frozen=True)
class EarlyStoppingSplit:
    """The split an encoder-isolated feature engineer reproduces for one MLP fit."""

    val_fraction: float
    split_seed: int

    def split(self, y) -> Tuple[np.ndarray, np.ndarray]:
        return early_stopping_split(y, self.val_fraction, self.split_seed)

    def record(self) -> Dict[str, float]:
        return {"val_fraction": float(self.val_fraction), "split_seed": int(self.split_seed),
                "rule": "train_test_split(test_size=val_fraction, stratify=y, random_state=split_seed)"}
