"""Register or authenticate the PR 45 Stage 4 protocol without opening model artifacts."""
import argparse
import json
from math import isfinite
from pathlib import Path

from feature_research import research_records as records, stage4_policy

ROOT = records.BANK_ROOT / "research_logs/pr45"
SOURCE = ROOT / "stage4_protocol_v1.json"
BASE_DIGEST = "2c2ef21582608f6b2d149e8b7be10458e0b8ebd3314de2220554c63551a9cd0e"
AMENDMENT = ROOT / "stage4_protocol_v1_0_1.json"
DIGEST = "ba7fc0486dcae7e0cdfbfe401daa468248260c5e3a5084961398f84b9cd40ead"
PRIOR_RUN = "c3_20261201_152829"
PRIOR_CONTENT = "aa76679e23fd9a45dcb295931c90e6ad562ffc94745f675ff6b603e0e9080364"
NAME = "arbiter_registration"


def _base_protocol():
    value = json.loads(SOURCE.read_text(encoding="utf-8"))
    if records.content_digest({"protocol": value}) != BASE_DIGEST:
        raise ValueError("Changed PR 45 base protocol")
    return value


def protocol(path=None):
    """The authoritative effective protocol, including the prospective amendment."""
    if path is None:
        value = _base_protocol()
        amendment = json.loads(AMENDMENT.read_text(encoding="utf-8"))
        if (amendment["base_version"] != value["version"] or amendment["base_digest"] != BASE_DIGEST
                or amendment["parent_run"] != PRIOR_RUN or amendment["parent_content_sha256"] != PRIOR_CONTENT):
            raise ValueError("Amendment parent mismatch")
        value["version"] = amendment["version"]
        for section, fields in amendment["clarifications"].items():
            if value[section].keys() & fields.keys():
                raise ValueError("Clarifications must preserve existing provisions")
            value[section].update(fields)
    else:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    if records.content_digest({"protocol": value}) != DIGEST:
        raise ValueError("Changed PR 45 protocol: register an amendment before use")
    return value


def disposition(endpoints, safeguards, transfer):
    """Two (lower, upper, pooled benefit, fold SD, practical margin) tuples."""
    if len(endpoints) != 2:
        raise ValueError("Supply AP and loss evidence for the same paired contrast")
    if safeguards is False or transfer is False:
        return "rejected"
    if any(e is None for e in endpoints):
        return "inconclusive"
    for lo, hi, point, sd, margin in endpoints:
        if not all(map(isfinite, (lo, hi, point, sd, margin))) or lo > hi or sd < 0 or margin <= 0:
            raise ValueError("Invalid endpoint evidence")
    if any(hi < -m for _, hi, _, _, m in endpoints):
        return "rejected"
    if safeguards is None or transfer is None:
        return "inconclusive"
    if all(lo >= -m for lo, _, _, _, m in endpoints):
        if any(lo > m and point > sd for lo, _, point, sd, m in endpoints):
            return "improved"
        if all(hi <= m for _, hi, _, _, m in endpoints):
            return "comparable"
    return "inconclusive"


def registration(*, original=False):
    p = _base_protocol() if original else protocol()
    historical = stage4_policy.load_policy()
    if (historical["version"] != "1.0.0" or
            stage4_policy.POLICY_SHA256 != p["historical_policy"]["canonical_sha256"]):
        raise ValueError("PR 43 v1 policy changed")
    bound = p["boundary"]
    upstream = records.read_run_record(bound["run"], "final_upstream_inputs", root=ROOT)
    if (upstream["run"]["run_id"] != bound["run"] or upstream["content_sha256"] != bound["content_sha256"]
            or upstream["tables_sha256"] != bound["tables_sha256"]):
        raise ValueError("Final upstream receipt differs from the registered boundary")
    for rel, digest in p["parents"].items():
        folder, run_id, name = rel.split("/")
        record = records.read_run_record(run_id, name, root=ROOT.parent / folder)
        if record["run"]["run_id"] != run_id or record["content_sha256"] != digest:
            raise ValueError(f"Historical parent changed: {rel}")
    provenance = {}
    if not original:
        parent = verify(PRIOR_RUN)
        provenance["amends"] = {"run_id": PRIOR_RUN, "content_sha256": parent["content_sha256"],
                                "protocol_sha256": BASE_DIGEST}
    return dict(**provenance, protocol={"id": p["id"], "version": p["version"], "canonical_sha256": BASE_DIGEST if original else DIGEST},
                boundary=bound, historical_policy=p["historical_policy"], parents=p["parents"],
                population=upstream["population"], candidate_fits=0, scope=p["scope"])


def verify(run_id):
    saved = records.read_run_record(run_id, NAME, root=ROOT)
    original = run_id == PRIOR_RUN
    if original and saved["content_sha256"] != PRIOR_CONTENT:
        raise ValueError("Changed original Step 3A receipt")
    if (saved["run"]["run_id"] != run_id or saved["run"]["commit"] != 3
            or saved["content_sha256"] != records.content_digest(registration(original=original))):
        raise ValueError("Registration differs from its protocol or parents")
    return saved


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--verify", metavar="RUN_ID")
    args = cli.parse_args()
    if args.verify:
        receipt = verify(args.verify)
        print(args.verify, receipt["protocol"]["canonical_sha256"], receipt["content_sha256"])
    else:
        evidence = registration()
        run = records.start_run(commit=3, seeds={"outer_inner": 42, "calibration_subfold": 43,
                                                 "paired": 4503, "transfer": 4504},
                                notebook=stage4_policy.NOTEBOOK, root=ROOT,
                                code_files=("feature_research/arbiter_registration.py",
                                            "feature_research/final_upstream_inputs.py",
                                            "research_logs/pr45/stage4_protocol_v1.json",
                                            "research_logs/pr45/stage4_protocol_v1_0_1.json"))
        print(records.write_run_record(run, NAME, evidence))
        print(verify(run.run_id)["content_sha256"])
