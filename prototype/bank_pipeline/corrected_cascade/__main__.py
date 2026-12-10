"""
python -m corrected_cascade --check
    The Step 2B registration (pinned canonical digest) and every bound setting
    re-derived from its historical source. Reads records only; nothing is fitted.
python -m corrected_cascade --pools <step2a run id>
    Fit-free. Builds a ``FittingPool`` for each of the 16 partition contexts of
    the training rows and compares it with the accepted Step 2A record:
    fitting rows and positives = the record's eligible rows, history-only rows =
    its cold-start plus insufficient-history rows, the pool reference digest =
    the recorded reference digest, and the history-only rows a contact-day
    prefix. The test split is never loaded (``draw_training_side(indices_only=True)``).

Both print one JSON object and exit 1 on any failed check.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List


def check() -> Dict[str, Any]:
    from . import registration as R
    reg = R.load()
    checks = R.verify_sources(reg)
    failing = [c for c in checks if not c["passed"]]
    return {"registration": {"id": reg["id"], "version": reg["version"], "canonical_sha256": R.SHA256},
            "checks": len(checks), "failing": failing, "passed": not failing, "estimator_fits": 0}


def pools(run_id: str) -> Dict[str, Any]:
    from feature_research import pr47_asof_features as D
    from feature_research import research_records as records
    from shared.features.asof import contact_day_index, timeline_identity
    from shared.features.fitting import FittingPool

    reg = D.registration()
    rec = records.read_run_record(run_id, D.RECORD, root=D.ROOT)
    X, y, fold, ids = D.population(reg)
    T = contact_day_index(X.drop(columns=["contact_day"]))
    timeline = timeline_identity(X)
    out: List[Dict[str, Any]] = []
    recorded = rec["availability"]["contexts"]
    for name, fit, _ in D.contexts(fold):
        pool = FittingPool(X.loc[fit], y.loc[fit], timeline=T, label=name)   # prefix check inside
        got = pool.identity()
        fs, ref = recorded[name]["fitting_side"], recorded[name]["reference"]
        want = {"fitting_rows": fs["eligible"]["rows"], "fitting_positives": fs["eligible"]["positives"],
                "history_only_rows": fs["cold_start"]["rows"] + fs["insufficient_history"]["rows"],
                "history_only_positives": fs["cold_start"]["positives"] + fs["insufficient_history"]["positives"],
                "reference_sha256": ref["sha256"]}
        have = {k: got[k] for k in want}
        out.append({"context": name, **have, "first_eligible_day": got["first_eligible_day"],
                    "matches_step2a": have == want})
    failing = [o["context"] for o in out if not o["matches_step2a"]]
    if not all(timeline[k] == rec["timeline"][k] for k in ("rows", "contact_days", "sha256")):
        failing.append("timeline")
    return {"step2a_run": run_id, "step2a_content_sha256": rec["content_sha256"],
            "timeline_sha256": timeline["sha256"],
            "timeline_matches": all(timeline[k] == rec["timeline"][k] for k in ("rows", "contact_days", "sha256")),
            "population": {k: ids[k] for k in ("train_rows", "train_positives", "train_label_fingerprint")},
            "contexts": out, "failing": failing, "passed": not failing, "estimator_fits": 0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m corrected_cascade")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--pools", metavar="STEP2A_RUN_ID")
    a = ap.parse_args(argv)
    result = check() if a.check else pools(a.pools)
    print(json.dumps(result, indent=1, default=str))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
