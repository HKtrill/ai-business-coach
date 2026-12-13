"""
corrected_cascade.amendment
===========================
The registered Step 2B GLASS amendment (Step 3A revision 4):
``research_logs/pr47/step2b_glass_amendment_v1.json``,
``pr47-step2b-glass-pass1-cardinality`` 1.0.0.

It amends ``procedures.stage2`` of the pinned Step 2B registration in one
bounded field, ``min_pass1_rules`` 2 -> 1, for every corrected GLASS fit; every
other GLASS setting (``unchanged``: the per-rule gates, the novelty floor, the
eight-rule maximum, the Pass 1 union obligations, all of Pass 2), the
objective and the solver are the PR 38 primary's. It is loaded only after its
pinned canonical SHA-256 (the Step 2B convention) matches and it names the
pinned Step 2B digest, and is applied by the corrected settings provider
(``stage2.settings`` -> ``amended``), the only path the corrected procedures
take. The Step 2B file, the frozen PR 37 profile, the PR 38 primary settings
and every historical record keep ``min_pass1_rules = 2`` (``verify``).
There is no fallback: a selection infeasible under the amended
configuration fails its fit as registered.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
from pathlib import Path
from typing import Any, Dict, List

from . import registration as R

PATH = R.BANK_ROOT / "research_logs" / "pr47" / "step2b_glass_amendment_v1.json"
#: Canonical SHA-256 of the amendment; a change needs a new registered version.
SHA256 = "742fe669478bacbf648325d29c78a3495a0852920271df6f4ac98edd992feaa6"
ID, VERSION = "pr47-step2b-glass-pass1-cardinality", "1.0.0"
#: The GLASS fields this amendment may set and the values it may set them to: one bounded change.
AMENDABLE = {"min_pass1_rules": (1,)}
#: Where the corrected router settings record the amendment.
CHECK_KEY = "pr47_glass_amendment"


def load(path: Path = PATH) -> Dict[str, Any]:
    """The amendment, after its pinned canonical digest, identity, base and bounded changes are checked."""
    digest = R.canonical(path)
    if digest != SHA256:
        raise R.RegistrationError(f"{Path(path).name}: canonical SHA-256 {digest} is not the pinned {SHA256}")
    a = json.loads(Path(path).read_text(encoding="utf-8"))
    if (a.get("id"), a.get("version")) != (ID, VERSION):
        raise R.RegistrationError("unexpected amendment identity")
    base = a.get("amends") or {}
    if (base.get("id"), base.get("version"), base.get("canonical_sha256")) != (R.ID, R.VERSION, R.SHA256):
        raise R.RegistrationError("the amendment does not amend the pinned Step 2B registration")
    changes = a.get("changes") or []
    if (not changes or len({c.get("field") for c in changes}) != len(changes)
            or any(c.get("field") not in AMENDABLE or c.get("to") not in AMENDABLE[c["field"]] for c in changes)):
        raise R.RegistrationError("the amendment changes a field or value outside its registered bounds")
    return a


def identity(a: Dict[str, Any] = None) -> Dict[str, Any]:
    """What a node contract records of the amendment: identity, digest, the section amended and the changes."""
    a = a or load()
    return {"id": a["id"], "version": a["version"], "canonical_sha256": SHA256, "section": a["amends"]["section"],
            "changes": copy.deepcopy(a["changes"])}


def amend_glass_config(config: Any, a: Dict[str, Any] = None) -> Any:
    """
    A copy of the PR 38 primary GLASS config with the amendment applied. Refuses a config whose amended
    fields do not hold their registered ``from`` values or whose preserved fields (``unchanged``) differ.
    """
    a = a or load()
    for c in a["changes"]:
        if getattr(config, c["field"]) != c["from"]:
            raise R.RegistrationError(f"GLASS {c['field']} is {getattr(config, c['field'])!r}, not the amended "
                                      f"{c['from']!r}")
    out = dataclasses.replace(config, **{c["field"]: c["to"] for c in a["changes"]})
    want, got = config.to_dict(), out.to_dict()
    changed = sorted(k for k in set(want) | set(got) if want.get(k) != got.get(k))
    if changed != sorted(c["field"] for c in a["changes"]):
        raise R.RegistrationError(f"the amended GLASS config changes {changed}, not the registered fields")
    differ = sorted(k for k, v in a["unchanged"].items() if got.get(k) != v)
    if differ or set(a["unchanged"]) | set(AMENDABLE) != set(got):
        raise R.RegistrationError(f"preserved GLASS fields differ from the amendment: {differ}")
    return out


def amended(primary: Any, a: Dict[str, Any] = None) -> Any:
    """Router settings ``primary`` (``ArmSettings``) with the amended GLASS config, the amendment in its checks."""
    a = a or load()
    return dataclasses.replace(primary, glass_config=amend_glass_config(primary.glass_config, a),
                               checks={**primary.checks, CHECK_KEY: identity(a)})


def _check(name: str, passed: bool, detail: Any = None) -> Dict[str, Any]:
    return {"check": name, "passed": bool(passed), "detail": detail}


def verify(a: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    """
    The amendment against the code and the historical records: the frozen PR 37 profile and the PR 38 primary
    still hold the historical values, the amended config differs from the primary only in the registered
    fields and keeps every preserved value, the corrected provider applies it and nothing else, and the
    corrected procedures record it. Reads records and code only.
    """
    from glass_pipeline.glass_router import profile as glass_profile
    from stage2_crossfit import runner
    from . import stage2
    a = a or load()
    out = [_check("amendment canonical digest, identity and bounds", R.canonical(PATH) == SHA256, SHA256)]
    with contextlib.redirect_stdout(io.StringIO()):
        primary = runner.primary_settings()
        corrected = stage2.settings()
    ids = primary.checks["identities"]
    out.append(_check("the frozen PR 37 GLASS profile and contract are the historical ones",
                      ids["glass_profile"] == a["historical"]["glass_profile"]
                      and list(ids["contract"]) == list(a["historical"]["contract"]), ids["glass_profile"]))
    base = glass_profile.glass_base_config(glass_profile.load_glass_primary_profile()).to_dict()
    hist = primary.glass_config.to_dict()
    out.append(_check("historical values unchanged (frozen profile and PR 38 primary)",
                      all(base[c["field"]] == hist[c["field"]] == c["from"] for c in a["changes"]),
                      {c["field"]: [base[c["field"]], hist[c["field"]]] for c in a["changes"]}))
    try:
        want: Any = amend_glass_config(primary.glass_config, a).to_dict()
    except R.RegistrationError as exc:
        want = str(exc)
    out.append(_check("the amended config differs from the PR 38 primary only in the registered fields and keeps "
                      "every preserved value", isinstance(want, dict), None if isinstance(want, dict) else want))
    got = corrected.glass_config.to_dict()

    def rest(s):                        # every other part of the router settings
        return {"role": s.role, "ranker": dict(s.ranker), "feature_pathway": s.feature_pathway,
                "contract": s.contract.fingerprint(), "protocol": s.protocol.fingerprint(),
                "rf_constraints": s.rf_config_factory().constraints.to_dict(),
                "checks": {k: v for k, v in s.checks.items() if k != CHECK_KEY}}
    out.append(_check("the corrected settings provider applies the amendment and nothing else",
                      got == want and rest(corrected) == rest(primary) and corrected.checks.get(CHECK_KEY) == identity(a),
                      {c["field"]: got.get(c["field"]) for c in a["changes"]}))
    out.append(_check("the corrected procedures record the amendment",
                      R.procedures()["stage2"]["amendments"] == [identity(a)]))
    return out
