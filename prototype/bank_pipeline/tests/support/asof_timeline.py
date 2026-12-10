"""
A small dated training population for the as-of feature contract (PR 47 Step 2A).

Rows follow ``BANK_SCHEMA``, are indexed by their source position, and carry
one macro state per contact day, as the real training rows do: euribor3m is a
daily rate (falling, with recurring values so later days reuse earlier bins),
nr.employed and emp.var.rate change by period. ``contact_day_index`` therefore
recovers the designed days. Returned in shuffled row order so nothing depends
on the supplied order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.support.synthetic_bank import BANK_SCHEMA, TARGET, make_bank_frame

#: (year, month, contact days), in source order.
CALENDAR = ((2008, 5, 6), (2008, 6, 6), (2008, 8, 6), (2008, 11, 6), (2009, 3, 6), (2009, 6, 6))


def dated_frame(rows_per_day: int = 60, seed: int = 11, calendar=CALENDAR) -> pd.DataFrame:
    """Features, ``y`` and no contact day; ``tests.support.asof_timeline.split`` separates them."""
    rows, day = [], 0
    for p, (year, month, k) in enumerate(calendar):
        for d in range(k):
            eur = round(4.2 + 0.7 * np.sin(1.7 * day) - 0.04 * day, 3)
            rows += [{"month": month, "day_of_week": d % 5, "euribor3m": eur,
                      "emp.var.rate": round(1.4 - 0.6 * p, 1), "nr.employed": 5228.1 - 25.0 * p,
                      "cons.price.idx": round(93.0 + 0.13 * p, 3), "cons.conf.idx": -36.0 - 1.5 * p}] * rows_per_day
            day += 1
    cal = pd.DataFrame(rows)
    frame = make_bank_frame(n=len(cal), seed=seed).reset_index(drop=True)
    for c in cal:
        frame[c] = cal[c].astype(BANK_SCHEMA[c])
    rng = np.random.default_rng(seed)
    score = (-0.9 * (frame["euribor3m"] - 3.0) + 0.8 * (frame["contact"] == 0) + 0.6 * frame["previous"]
             + 0.3 * (frame["month"] % 3) + rng.logistic(size=len(frame)))
    frame[TARGET] = (score > np.quantile(score, 0.82)).astype("int8")
    frame.index = pd.Index(3 * np.arange(len(frame)) + 1, dtype="int64")
    return frame.sample(frac=1.0, random_state=seed)


def split(frame: pd.DataFrame):
    """``(X, y)`` with ``contact_day`` attached from the production time index."""
    from shared.features.asof import attach_contact_day
    X = frame.drop(columns=[TARGET])
    return attach_contact_day(X), frame[TARGET].astype(int)
