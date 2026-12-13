"""
corrected_cascade.registration
==============================
The Step 2B procedure registration (``research_logs/pr47/step2b_procedures_v1.json``):
loaded only after its canonical SHA-256 (the PR 46 / Step 2A convention:
``research_records.content_digest`` of ``{"registration": ...}``, independent of
line endings and layout) matches the pinned value, and
verifiable against every historical record it binds settings from
(``verify_sources``). The registration is the single source of the corrected
procedures' settings; nothing falls back to a historical default. The file is
unchanged; the registered Step 2B GLASS amendment (``corrected_cascade.amendment``,
Step 3A revision 4) is recorded where it applies (``procedures()["stage2"]``).
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
from typing import Any, Dict, List

BANK_ROOT = Path(__file__).resolve().parents[1]
PATH = BANK_ROOT / "research_logs" / "pr47" / "step2b_procedures_v1.json"
#: Canonical SHA-256 of the registration; a change needs a new registered version.
SHA256 = "4cb9a60a25a786f3b41ad861d64658f09e1f9b8651a41e375b5c082116bbdeb3"
ID, VERSION = "pr47-step2b-corrected-procedures", "1.0.0"


class RegistrationError(ValueError):
    pass


def canonical(path: Path = PATH) -> str:
    """The registration's canonical SHA-256."""
    from feature_research.research_records import content_digest
    return content_digest(dict(registration=json.loads(Path(path).read_text(encoding="utf-8"))))


def load(path: Path = PATH) -> Dict[str, Any]:
    """The registration, after its pinned canonical digest and identity are checked."""
    digest = canonical(path)
    if digest != SHA256:
        raise RegistrationError(f"{Path(path).name}: canonical SHA-256 {digest} is not the pinned {SHA256}")
    reg = json.loads(Path(path).read_text(encoding="utf-8"))
    if (reg.get("id"), reg.get("version")) != (ID, VERSION):
        raise RegistrationError("unexpected registration identity")
    return reg


def procedures(reg: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    A deep copy of the ``procedures`` section (callers may not mutate the registration), with the registered
    GLASS amendment in force recorded under the section it amends (``stage2.amendments``).
    """
    from . import amendment
    p = copy.deepcopy((reg or load())["procedures"])
    p["stage2"]["amendments"] = [amendment.identity()]
    return p


def registered_policy(reg: Dict[str, Any] = None) -> Dict[str, Any]:
    """The PR 44 policy the Stage 3 gates read, after its digest is checked against the registration."""
    from feature_research import upstream_registration as upstream
    reg = reg or load()
    if upstream.DIGEST != reg["sources"]["pr44_policy"]["digest"]:
        raise RegistrationError("the PR 44 policy is not the registered one")
    policy = upstream.policy()
    if policy["rules"]["loss3"]["margin"] != reg["procedures"]["stage3"]["margin"]:
        raise RegistrationError("the PR 44 loss3 margin is not the registered margin")
    return policy


def _check(name: str, passed: bool, detail: Any = None) -> Dict[str, Any]:
    return {"check": name, "passed": bool(passed), "detail": detail}


def verify_sources(reg: Dict[str, Any] = None) -> List[Dict[str, Any]]:
    """
    Re-derive every bound setting from its historical source and compare.
    Reads research records and frozen Stage 2 profiles only; no data, no fits.
    """
    from feature_research import research_records as rr, temporal_validity as tv
    from feature_research import upstream_registration as upstream
    from shared.features.asof import construction_digest
    from shared.features.schemas import schema_record

    reg = reg or load()
    p = reg["procedures"]
    src = reg["sources"]
    out = []

    s1 = tv.accepted_settings()
    out.append(_check("Stage 1 settings record SHA-256", s1["sha256"] == src["stage1_settings"]["sha256"],
                      s1["sha256"]))
    lr = p["stage1"]["lr"]["params"]
    out.append(_check("LR parameters equal the accepted PR 39 fit", lr == dict(s1["lr_params"]), lr))
    mlp = p["stage1"]["mlp"]
    out.append(_check("MLP parameters equal the accepted PR 39 fit",
                      mlp["params"] == dict(s1["mlp_params"]) and mlp["fixed"] == dict(s1["mlp_fixed"]),
                      {"params": mlp["params"], "fixed": mlp["fixed"]}))

    root = BANK_ROOT / "research_logs" / "pr44"
    for key in ("stage3_r5", "stage3_r6", "stage3_weighting", "stage3_optimization"):
        run = src[key]["run"]
        rec = rr.read_run_record(run, key, root=root)
        out.append(_check(f"{key} record authenticates", rec["content_sha256"] == src[key]["content_sha256"],
                          rec["content_sha256"]))
        if key == "stage3_r5":
            bound = rec["binding"]["settings"]
            for arm in ("EBM", "XGB"):
                same = (p["stage3"][arm]["params"] == bound[arm]["params"]
                        and p["stage3"][arm]["config"] == bound[arm]["config"])
                out.append(_check(f"Stage 3 {arm} settings equal the R5 binding", same, bound[arm]["params"]))
    policy = upstream.policy()
    out.append(_check("PR 44 policy digest", upstream.DIGEST == src["pr44_policy"]["digest"], upstream.DIGEST))
    out.append(_check("loss3 practical margin", policy["rules"]["loss3"]["margin"] == p["stage3"]["margin"],
                      policy["rules"]["loss3"]["margin"]))
    out.append(_check("bootstrap seed and replicates",
                      policy["uncertainty"]["seed"] == p["stage3"]["uncertainty"]["seed"]
                      and policy["uncertainty"]["replicates"] == p["stage3"]["uncertainty"]["replicates"],
                      policy["uncertainty"]))

    from stage2_crossfit import runner
    with contextlib.redirect_stdout(io.StringIO()):
        settings = runner.primary_settings()
    ids = settings.checks["identities"]
    got = {"contract": ids["contract"], "protocol": ids["protocol"],
           "glass_profile": ids["glass_profile"], "rf_profile": ids["rf_profile"]}
    out.append(_check("router identities equal the PR 38 primary", got == p["stage2"]["identities"], got))
    out.append(_check("GLASS ranker and RF parameters equal the PR 38 primary",
                      dict(settings.ranker) == p["stage2"]["ranker"], settings.ranker))

    out.append(_check("as-of construction digest", construction_digest() == src["asof_contract"]["construction_sha256"],
                      construction_digest()))
    schemas = schema_record()
    fp = {k: schemas[k].get("fingerprint") or schemas[k].get("ordered_bins_sha256")
          for k in ("stage1", "stage2_sources", "stage2_router_bins", "stage3")}
    out.append(_check("corrected schema identities", fp == src["asof_contract"]["schemas"], fp))
    return out
