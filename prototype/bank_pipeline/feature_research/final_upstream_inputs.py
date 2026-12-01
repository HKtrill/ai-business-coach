"""PR 45 Step 2B. Reopen the accepted six pins and return the two ordered OOF tables."""

import pandas as pd

from feature_research import f10_registration as f10, frozen_references as refs
from feature_research import research_records as records, stage4_nested as nested
from feature_research import training_inputs as inputs, upstream_baselines as baseline
from glass_pipeline.ebm.interactions import define_ebm_interactions
from shared.pinned_artifacts import PinnedFile, sha256_file, stage2_manifest_problems
from upstream_regeneration import acceptance


def verified_inputs():
    """Fail closed before exposing either arm. No estimator is fitted."""
    parent = f10._record("baseline")
    reference = f10._record("nested")
    frozen_id = parent["pr43"]["frozen_inputs"]["run_id"]
    frozen = records.read_run_record(frozen_id, "frozen_inputs", root=nested.LOGS)
    _, identity = nested.verified_inputs(frozen)
    f10.require_same(parent["pr43"], identity, "PR43 input provenance")
    f10.require_same(reference["inputs"]["tables_sha256"], parent["tables_sha256"], "ordered tables")
    for path, digest in frozen["source_records"].items():
        f10.require_same(digest, sha256_file(refs.BANK_ROOT / path), path)

    manifest = inputs.read_pins(refs.BANK_ROOT / refs.PINS_FILE)
    checks = stage2_manifest_problems()
    train = inputs.draw_training_side(indices_only=True)
    checks.extend(r["name"] for r in refs.frozen_references(train) if r["status"] == "MISMATCH")
    if checks:
        raise ValueError(f"Frozen contract mismatch: {checks}")
    f10.require_same(frozen["population"], dict(train.identities), "training identities")

    run_id = parent["upstream_run"]
    pins = acceptance.check(run_id)["roles"]
    f10.require_same(sorted(frozen["upstreams"]), sorted(pins), "retained roles")
    run = inputs.baseline_records.require_passed(run_id, "run_record")
    tables = {}
    for arm, stages in inputs.ARMS.items():
        table, sources = inputs._arm_table(train, arm, pins, run["identities"]["population"], run["evidence"])
        f10.require_same({role: frozen["upstreams"][role] for role, _ in stages}, sources, arm)
        f10.require_same(baseline.COLUMNS, tuple(table.columns), arm + " columns")
        f10.require_same(parent["tables_sha256"][arm], nested._digest(table), arm + " ordered OOF")
        tables[arm] = table

    f10.require_same(sorted(parent["tables_sha256"]), sorted(tables), "assembled arms")

    # The shared block contains both splits. Authenticate its bytes without deserializing it.
    inventory = manifest["inventory"]["files"]
    block, = (entry for entry in inventory if entry["path"] == refs.BLOCK_CACHE)
    f10.require_same(block["sha256"], sha256_file(refs.BANK_ROOT / refs.BLOCK_CACHE), refs.BLOCK_CACHE)
    # Versioned metadata/exports are ancillary. Report absent ones, and reject changed bytes.
    versions = tuple(p["path"].removesuffix(".joblib") for p in pins.values())
    sidecars = {}
    for entry in inventory:
        rel = entry["path"]
        if entry["kind"] == "sidecar" and rel.startswith(versions):
            path = refs.BANK_ROOT / rel
            if path.is_file():
                sidecars[rel] = sha256_file(path)
                f10.require_same(entry["sha256"], sidecars[rel], rel)
            else:
                sidecars[rel] = "absent"
    pin = PinnedFile("stage3.ebm", **pins["stage3.ebm"])
    ebm = inputs.joblib.load(inputs.BytesIO(inputs.read_verified(pin, refs.BANK_ROOT)))
    plan = records.read_run_record("c4_20261128_213225", "r5_plan", root=f10.ROOT)
    f10.require_same("3e902529bdf1ed02e580cc862a8815650ee54c04bded9966009c516286d62f66",
                     plan["content_sha256"], "PR44 registered R5 baseline contract")
    for learner, settings in plan["binding"]["settings"].items():
        f10.require_same(settings["artifact_sha256"], pins["stage3." + learner.lower()]["sha256"], learner)
    contract = plan["binding"]["contracts"]["baseline"]
    f10.require_same(contract["features"], list(ebm.features), "EBM features")
    pairs = define_ebm_interactions(pd.DataFrame(columns=ebm.features))
    for source, observed in (("production", pairs), ("artifact", ebm.extras["interactions"]),
                             ("refit", ebm.refit["estimator"]["interactions"])):
        f10.require_same(contract["pairs"], observed, source + " EBM interactions")

    evidence = dict(upstream_run=run_id, source_records=frozen["source_records"], roles=pins,
                    frozen_inputs=identity["frozen_inputs"], pr44_baseline=parent["content_sha256"],
                    population=dict(train.identities), tables_sha256=parent["tables_sha256"],
                    feature_contracts={k: v["sha256"] for k, v in run["identities"]["feature_contracts"].items()},
                    r5_plan=plan["content_sha256"], versioned_sidecars=sidecars,
                    ebm_pairs=contract["pairs"], block_cache_sha256=block["sha256"],
                    regeneration_fits=0, decision="reuse all six",
                    saga={"activated": False, "source": "accepted Step 2A Windows pinned full fit",
                          "iterations": 19, "cap": 5000, "artifact_sha256": pins["stage1.lr"]["sha256"]})
    return tables, evidence


if __name__ == "__main__":
    run = records.start_run(commit=2, seeds={"split_and_fold_seed": 42}, notebook=inputs.NOTEBOOK,
                            root=refs.BANK_ROOT / "research_logs/pr45",
                            code_files=("feature_research/final_upstream_inputs.py", *nested.PRODUCER_CODE))
    tables, evidence = verified_inputs()
    path = records.write_run_record(run, "final_upstream_inputs", evidence)
    records.read_run_record(run.run_id, "final_upstream_inputs", root=run.root)
    for arm, table in tables.items():
        print(arm, table.shape, evidence["tables_sha256"][arm])
    print(path)
