"""PR 47 Step 5B: the corrected cascades' final performance against the earlier cascade configurations, their stagewise
contributions, and unrestricted selective classification with shared and independent abstention thresholds.

Zero estimator fits. One command, ``run``: inputs through the existing readers, fitting-local locks (sealed before
any outer label is read), evaluation, archive, figures, handoff. Rerunning after an interruption continues the same
run: every record already sealed must recompute identically before a missing one is written; a complete run is never
run again. Run from prototype/bank_pipeline."""
from time import perf_counter
START = perf_counter()

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from threadpoolctl import threadpool_limits

from corrected_stage4 import step4a as a, step4b as b
from corrected_stage4.verify4b import differences
from feature_research import arbiter_landscape as land
from feature_research import research_records as records
from feature_research import stage_value as S
from upstream_regeneration.records import canonical, environment
from . import analysis as an
from . import figures as fg
from . import selective as sel
from . import sources as src
from .pin import SHA256

ROOT = b.ROOT
REG = "step5b_execution_v1.json"
CLAIM = ROOT / "step5b_claim.json"
ARCHIVE = "step5b_arrays.npz"
FIGURES = "step5b_figures"
CAP = 5400.
require = a.require
LIMITATIONS = [
    "Training-side development evidence on the five outer blocks; no independent or chronological generalization and "
    "no deployment claim; the previously exposed final test population stays closed.",
    "Registered after the Commit 4 outcomes were seen (both arms at full coverage under the historical review policy); "
    "they motivated the selective mode. Locks use fitting-local predictions only; outer matching is descriptive.",
    "Conditional on the frozen Stage 1-3 producers, the Step 4A classifiers and reliability estimates and the fixed "
    "splits (including the disclosed OPAQUE configuration-selection dependence).",
    "ROC-AUC is reported pooled and per fold without intervals; AP carries intervals.",
    "PR 39 values are recorded test-split results, never recomputed or compared with training-side columns."]
INDEX = dict(
    count_fields=list(sel.COUNT_FIELDS),
    cascade_tables="evaluation.arms.<arm>.policies (status, requested and achieved coverage; full reports with "
                   "denominators, fold values and fold SD at 0.10 ... 1.00, for C and for native)",
    complete_landscapes="archive <arm>.counts.<family> (policies x [fold0..fold4, pooled] x count_fields) with "
                        "<arm>.names.<family>",
    threshold_inputs="archive <arm>.native, <arm>.score, <arm>.conf.reliability, <arm>.conf.margin: any shared or "
                     "independent threshold can be applied with selective.apply_threshold / apply_class",
    curves="archive <arm>.curve.{reliability,margin,oracle,score}.{cuts,counts} (exploratory)",
    independent_thresholds="evaluation.arms.<arm>.policies F.grid.<ordering>@<g+>x<g->",
    stagewise="evaluation.arms.<arm>.stagewise",
    historical="evaluation.systems, evaluation.family (P1-P4), evaluation.descriptive_contrasts, "
               "evaluation.historical.pr39_recorded (recorded only)",
    external="evaluation.external (published results, descriptive)",
    actions="archive <arm>.actions.<policy> (1 positive, 0 negative, -1 abstain) at the report points",
    figures="step5b_figures/*.png, SHA-256 in this handoff")


def exact(label, expected, actual):
    diff = next(differences(label, canonical(expected), canonical(actual)), None)
    if diff:
        raise ValueError(json.dumps(diff))


def registration():
    """The registration at its pinned digest, this code at its registered identity, and the Windows environment of
    the accepted Commit 4 verification."""
    reg = json.loads((ROOT / REG).read_text(encoding="utf8"))
    require(records.content_digest({"registration": reg}) == SHA256, "Step 5B registration")
    code = records.code_identity(code_files=reg["files"])
    for field, want in (("head", reg["base"]), ("tree", reg["tree"]), ("files_sha256_lf", reg["files"])):
        exact(field, want, code[field])
    verify = b.read("c4_20261213_182647", "step4br_verify_end")
    require(verify["passed"] and verify["result"]["authentic"], "Commit 4 verification")
    return reg, verify["environment"]


def _read(run, name):
    rec = b.read(run.run_id, "step5b_" + name)
    require(rec["registration"] == SHA256, name + " registration")
    for field in ("head", "tree", "files_sha256_lf"):
        exact(name + "." + field, run.code[field], rec["code"][field])
    return rec


def seal(run, name, body):
    """Write a record once; a record sealed by an interrupted attempt must equal its recomputation."""
    if (ROOT / run.run_id / f"step5b_{name}.json").exists():
        rec = _read(run, name)
        if rec["content_sha256"] != records.content_digest(body):
            sealed = {k: v for k, v in rec.items() if k not in records.VOLATILE_KEYS}
            found = list(differences(name, canonical(sealed), canonical(body)))
            raise ValueError(f"{name}: the sealed record differs from its recomputation: {json.dumps(found[:5])}")
        return rec["content_sha256"]
    return a._write(run, "step5b_" + name, body, ROOT)


def plan_body(reg, inp) -> dict:
    import matplotlib
    return dict(registration=SHA256, identity=dict(id=reg["id"], version=reg["version"]), parents=reg["parents"],
                zero_fits=True, inputs=dict(rows=int(len(inp["rows"])),
                                            folds=[int((inp["fold"] == k).sum()) for k in range(5)]),
                software=dict(matplotlib=matplotlib.__version__))


def _figures(folder, body, arrays):
    """Render into a temporary folder and place it; a placed set must be byte-identical."""
    target = folder / FIGURES
    tmp = Path(tempfile.mkdtemp(prefix="step5b_fig_", dir=folder))
    try:
        files = fg.render(body, arrays, tmp / FIGURES)
        if not target.exists():
            shutil.move(str(tmp / FIGURES), str(target))
        placed = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(target.glob("*.png"))}
        require(placed == files, "placed figures differ from the rendering")
        return files
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def work(reg, run, inp, labels) -> str:
    deadline = S.Deadline(START, CAP)
    folder = ROOT / run.run_id
    plan = seal(run, "plan", plan_body(reg, inp))
    locks = an.lock_phase(inp, labels)
    locks_digest = seal(run, "locks", dict(registration=SHA256, zero_fits=True, locks=locks,
                                           labels="fitting rows only; outer labels are read after this record"))
    labels.release(locks_digest)
    deadline.check("evaluation")
    body, arrays = an.evaluate_phase(inp, labels, locks, deadline)
    manifest = land._manifest(arrays)
    require(a._arrays_write(folder, ARCHIVE, arrays) == manifest, "archive manifest")
    archive = dict(file=ARCHIVE, sha256=a._file_sha(folder / ARCHIVE), arrays=manifest)
    evaluation = seal(run, "evaluation", dict(registration=SHA256, release=locks_digest, archive=archive, **body))
    deadline.check("figures")
    files = _figures(folder, body, arrays)
    return seal(run, "handoff", dict(
        registration=SHA256, complete=True, records=dict(plan=plan, locks=locks_digest, evaluation=evaluation),
        archive=dict(file=ARCHIVE, sha256=archive["sha256"]), figures=dict(folder=FIGURES, files=files),
        family={k: {lvl: v.get(lvl) for lvl in ("family", "secondary")} | dict(benefit=v.get("benefit"),
                                                                              available=v.get("available"))
                for k, v in body["family"]["members"].items()},
        commit6=INDEX, limitations=LIMITATIONS))


def restore(reg):
    claim = json.loads(CLAIM.read_text(encoding="utf8"))
    require(claim.get("registration") == SHA256, "the Step 5B claim belongs to another registration")
    rid = claim["run_id"]
    require(not (ROOT / rid / "step5b_handoff.json").exists(), f"Step 5B run {rid} is already complete")
    plan = b.read(rid, "step5b_plan")
    require(claim.get("plan") == plan["content_sha256"], "the claim is not bound to this plan")
    run = records.Run(rid, 5, plan["run"]["notebook"], plan["seeds"], plan["run"]["started_utc"],
                      records.code_identity(code_files=reg["files"]), environment(), ROOT, ["step5b_plan"])
    for field in ("head", "tree", "files_sha256_lf"):
        exact("plan." + field, plan["code"][field], run.code[field])
    exact("plan.environment", plan["environment"], run.environment)
    return run


def execute(reg) -> dict:
    with threadpool_limits(limits=1):
        inp, labels = src.load(reg)
        if CLAIM.exists():
            run, continued = restore(reg), True
        else:
            run = records.start_run(commit=5, seeds=dict(bootstrap=S.SEED, replicates=S.REPLICATES), root=ROOT,
                                    code_files=tuple(reg["files"]), notebook="selective5b/__main__.py")
            plan = a._write(run, "step5b_plan", plan_body(reg, inp), ROOT)
            with CLAIM.open("x") as f:
                json.dump(dict(run_id=run.run_id, registration=SHA256, plan=plan), f)
            continued = False
        handoff = work(reg, run, inp, labels)
    return dict(run_id=run.run_id, continued=continued, complete=True, handoff=handoff,
                seconds=perf_counter() - START)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("run",))
    p.add_argument("receipt", type=Path)
    args = p.parse_args()
    require(not args.receipt.exists(), "the receipt file exists")
    reg, expected = registration()
    exact("Windows environment", expected, environment())
    require(shutil.disk_usage(ROOT).free >= 512 * 1024 ** 2, "insufficient disk space")
    result = execute(reg)
    with args.receipt.open("x") as f:
        json.dump(dict(result, registration=SHA256, passed=True), f, indent=2)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
