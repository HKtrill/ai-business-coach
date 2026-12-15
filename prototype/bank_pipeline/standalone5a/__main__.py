"""PR 47 Step 5A. Prepare once, run in fold order, independently replay from sealed scores."""
from time import perf_counter
START = perf_counter()

import argparse
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import platform
import os
import shutil

from corrected_cascade import execution as ex
from corrected_stage4 import step4a as a, step4b as b, recovery4b as recovery
from corrected_stage4.verify4b import differences
from data.bank_database import DEFAULT_CSV_PATH
from feature_research import research_records as records
from shared.features import asof
from shared.features.fitting import FittingPool, rows_sha256, labels_sha256
from upstream_regeneration.records import canonical, environment, file_sha256_lf
from . import cells as c
from .pin import SHA256

ROOT = b.ROOT
BANK = a.bank_root()
REG = "step5a_execution_v1.json"
CLAIM = ROOT / "step5a_claim.json"
SITES = [f"f{k}_{name}" for k in range(5) for name in c.CELLS]
UNITS = SITES + ["pooled_" + name for name in c.CELLS]
BASE = ("inner0", "inner1", "inner2", "outer")
require = a.require


def exact(label, expected, actual):
    diff = next(differences(label, canonical(expected), canonical(actual)), None)
    if diff:
        raise ValueError(json.dumps(diff))


def registration():
    reg = json.loads((ROOT / REG).read_text(encoding="utf8"))
    require(records.content_digest({"registration": reg}) == SHA256, "Step 5A registration")
    code = records.code_identity(code_files=reg["files"])
    for field, want in (("head", reg["base"]), ("tree", reg["tree"]), ("files_sha256_lf", reg["files"])):
        exact(field, want, code[field])
    for path, digest in reg["parents"].items():
        require(file_sha256_lf(ROOT / path) == digest, path)
    verify = b.read("c4_20261213_182647", "step4br_verify_end")
    hand = b.read("c4_20261213_181405", "step4br_handoff")
    require(verify["passed"] and verify["result"]["authentic"] and verify["result"]["replayed"]
            and verify["result"]["handoff"] == hand["content_sha256"] and verify["cost"]["standalone_left"] == 5400,
            "Commit 4 handoff")
    exact("cells", reg["cells"], c.specifications())
    exact("allocation", reg["allocation"], allocation())
    return reg, verify["environment"]


def allocation():
    base = len(SITES) * len(BASE)
    maps = len(SITES)
    pooled = len(UNITS) - maps
    return dict(base=base, fold_maps=maps, pooled_maps=pooled, total=base + maps + pooled,
                stopping_probes=0, policy_fits=0, recovery=0, producer_credit=0, optional_refits=0, seconds=5400)


def save(run, name, **body):
    return a._write(run, "step5a_" + name, dict(registration=SHA256, **body), ROOT)


def read(run, name):
    rec = b.read(run.run_id, "step5a_" + name)
    require(rec["registration"] == SHA256 and rec["environment"] == run.environment, name + " provenance")
    for field in ("head", "tree", "files_sha256_lf"):
        exact(name + "." + field, run.code[field], rec["code"][field])
    return rec


def archive(run, name, arrays):
    return b.archive(run.folder, "step5a_" + name + ".npz", arrays)


def reopen(run, name, arc):
    path = run.folder / ("step5a_" + name + ".npz")
    require(arc["file"] == path.name and a._file_sha(path) == arc["sha256"], path.name)
    return a._arrays_read(run.folder, path.name, arc["arrays"])


def prepare(reg):
    require(not CLAIM.exists(), "existing Step 5A claim")
    pop = ex.training_population()  # registered indices-only split, no held-out table
    exact("population", reg["population"], pop.identity)
    arrays = dict(rows=pop.X.index.to_numpy(), fold=pop.fold, y=pop.y.to_numpy(),
                  day=pop.X.contact_day.to_numpy(), eligible=np.zeros(len(pop.y), bool))
    counts = {}
    for k in range(5):
        test = pop.fold == k
        pool = FittingPool(pop.X.loc[~test], pop.y.loc[~test], timeline=pop.timeline)
        enc = asof.encode(pool.reference, pop.X.loc[test])
        arrays["eligible"][test] = enc.eligible
        truth = arrays["y"][test]
        counts[str(k)] = dict(query=enc.counts(), fitting=pool.availability, first_day=pool.first_eligible_day,
                              eligible_positives=int(truth[enc.eligible].sum()),
                              refused_positives=int(truth[~enc.eligible].sum()))
        expected = reg["outer"]["per_fold"][str(k)]
        got = counts[str(k)]
        require(got["query"]["eligible"] == expected["eligible"] and
                got["eligible_positives"] == expected["eligible_positives"] and
                got["refused_positives"] == expected["refused_positives"] and
                got["query"]["cold_start"] == expected["refused"] and not got["query"]["insufficient_history"]
                and not pool.availability["insufficient_history"] and pool.first_eligible_day == asof.COLD_START_DAYS,
                f"fold {k} eligibility")
    run = records.start_run(commit=5, seeds={"inner": 42}, root=ROOT, code_files=tuple(reg["files"]),
                            notebook="standalone5a/__main__.py")
    with CLAIM.open("x") as f:
        json.dump(dict(run_id=run.run_id, registration=SHA256), f)
    save(run, "plan", population=pop.identity, counts=counts, allocation=allocation(),
         hardware=dict(processor=platform.processor(), logical_cores=os.cpu_count(),
                       disk_free=shutil.disk_usage(ROOT).free),
         parents=reg["parents"], claim=a._file_sha(CLAIM))
    save(run, "population", archive=archive(run, "population", arrays), seconds=perf_counter()-START)
    return run.run_id


def restore(reg):
    rid = json.loads(CLAIM.read_text())["run_id"]
    plan = b.read(rid, "step5a_plan")
    run = records.Run(rid, 5, plan["run"]["notebook"], plan["seeds"], plan["run"]["started_utc"],
                      records.code_identity(code_files=reg["files"]), environment(), ROOT, ["step5a_plan"])
    require(read(run, "plan")["claim"] == a._file_sha(CLAIM), "claim")
    exact("plan.population", reg["population"], plan["population"])
    exact("plan.parents", reg["parents"], plan["parents"])
    rec = read(run, "population")
    z = reopen(run, "population", rec["archive"])
    y = pd.Series(z["y"], index=z["rows"])
    require(rows_sha256(y.index) == reg["population"]["rows_sha256"] and
            labels_sha256(y.index, y) == reg["population"]["labels_sha256"], "row or class binding")
    c.compare("outer fold", ex.G.outer_blocks(y), z["fold"])
    c.compare("eligible", z["day"] >= asof.COLD_START_DAYS, z["eligible"])
    return run, z, rec["seconds"]


class Journal:
    """Debit before each estimator entry. Never retry an unsealed attempt."""
    def __init__(self, run, prior):
        self.path = run.folder / "step5a_fits.jsonl"
        self.prior = prior
        self.calls = [json.loads(line) for line in self.path.read_text().splitlines()] if self.path.exists() else []
        self.used = {e["id"] for e in self.calls}
        require(len(self.used) == len(self.calls), "duplicate fit")

    def clock(self):
        seconds = self.prior + perf_counter() - START
        require(seconds <= 5400, "Step 5A time exhausted")
        return seconds

    def debit(self, unit, key):
        tag = unit + "." + key
        require(unit in UNITS and (key == "map" or (unit in SITES and key in BASE))
                and tag not in self.used and len(self.calls) < 208, tag + " unauthorized fit")
        event = dict(id=tag, seconds=self.clock())
        with self.path.open("a", encoding="ascii") as f:
            print(json.dumps(event), file=f)
        self.calls.append(event)
        self.used.add(tag)


def site(run, unit, spec, pool, query, cache, charge):
    def seal(inner, frozen, fits):
        save(run, unit + "_lock", frozen=frozen, inner_fits=fits, archive=archive(run, unit + "_inner", inner))
    out, fit = c.fit_site(spec, pool, query, cache, charge, seal)
    return dict(archive=archive(run, unit, out), fit=fit, lock=read(run, unit + "_lock")["content_sha256"])


def join(z, parts):
    rows = np.concatenate([p["rows"] for p in parts])
    idx = pd.Index(rows).get_indexer(z["rows"][z["eligible"]])
    require(len(idx) == len(rows) and (idx >= 0).all(), "outer row union")
    return {key: np.concatenate([p[key] for p in parts])[idx] for key in parts[0]}


def replay_site(run, unit, spec, z, rec):
    k = int(unit[1])
    fit = (z["fold"] != k) & z["eligible"]
    test = (z["fold"] == k) & z["eligible"]
    lock = read(run, unit + "_lock")
    require(rec["lock"] == lock["content_sha256"], unit + " lock identity")
    inner = reopen(run, unit + "_inner", lock["archive"])
    c.compare(unit + "/fit IDs", z["rows"][fit], inner["rows"])
    c.compare(unit + "/inner fold", c.partition(z["y"][fit]), inner["inner"])
    frozen = lock["frozen"]
    exact(unit + ".lock", frozen, c.lock(spec, inner, z["y"][fit], frozen["mapping"]))
    out = reopen(run, unit, rec["archive"])
    expected = dict(rows=z["rows"][test], **c.issue(spec, frozen, out["raw"]))
    require(set(out) == set(expected), unit + " channels")
    for name, value in expected.items():
        c.compare(unit + "/" + name, value, out[name])
    require(set(lock["inner_fits"]) == set(BASE[:3]), unit + " inner lineage")
    for key, evidence in {**lock["inner_fits"], "outer": rec["fit"]}.items():
        tag = unit + "." + key
        train = np.ones(fit.sum(), bool) if key == "outer" else inner["inner"] != int(key[-1])
        ids = inner["rows"][train]
        query = out["rows"] if key == "outer" else inner["rows"][~train]
        require(evidence["train"] == rows_sha256(ids) and evidence["query"] == rows_sha256(query),
                tag + " row lineage")
        if spec["learner"] == "mlp":
            split = c.stage1.stopping_split({"fixed": spec["params"]})
            grad, stop = split.split(z["y"][fit][train])
            require(evidence["gradient"] == rows_sha256(ids[grad]) and
                    evidence["stopping"] == rows_sha256(ids[stop]) and
                    1 <= evidence["epoch"] <= evidence["epochs"] <= spec["params"]["max_epochs"],
                    tag + " stopping isolation")
    return out, frozen["mapping"]["method"]


def pooled(spec, z, out, charge):
    # Every outer stream is already sealed. This descriptive map cannot affect any issued call.
    y = z["y"][z["eligible"]]
    mapping = c.calibrate(spec, out["raw"], y, charge)
    return dict(mapping=mapping, evaluation=c.evaluate(y, out),
                diagnostic_probability=c.mapped(mapping, out["raw"]))


def walk(run, reg, z, journal, execute=False, through=4):
    parts = {cell: [] for cell in c.CELLS}
    parent = read(run, "population")["content_sha256"]
    events, digests, summary = [], {}, {}
    current, X = None, None
    for unit in UNITS:
        fold, cell = unit.split("_", 1)
        spec = reg["cells"][cell]
        is_site = unit in SITES
        if is_site and int(fold[1]) > through:
            return None
        path = run.folder / ("step5a_" + unit + ".json")
        combined = None if is_site else join(z, parts[cell])
        if not path.exists():
            require(execute and events == [e["id"] for e in journal.calls], unit + " missing or unfinished work")
            journal.clock()
            started = perf_counter()
            print("START", unit, len(events), flush=True)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                def charge(key):
                    journal.debit(unit, key)
                if is_site:
                    if X is None:
                        X = recovery.raw_frame(pd.Index(z["rows"]), DEFAULT_CSV_PATH)
                        y = pd.Series(z["y"], index=X.index)
                        exact("training inputs", reg["population"], ex.population_identity(X, y, z["fold"]))
                        T = asof.contact_day_index(X)
                    if fold != current:
                        mask = z["fold"] == int(fold[1])
                        pool = FittingPool(X.loc[~mask], y.loc[~mask], timeline=T)
                        c.compare(fold + "/fit", z["rows"][~mask & z["eligible"]], pool.X_fit.index.to_numpy())
                        query = X.loc[mask & z["eligible"]]
                        cache, current = {}, fold
                    body = site(run, unit, spec, pool, query, cache, charge)
                else:
                    body = pooled(spec, z, combined, charge)
                    body["archive"] = archive(run, unit, {"diagnostic_probability": body.pop("diagnostic_probability")})
            save(run, unit, **body, previous=parent, seconds=perf_counter()-started,
                 warnings=[dict(category=w.category.__name__, message=str(w.message), line=w.lineno,
                                file=Path(w.filename).name) for w in caught], calls=journal.calls[len(events):])
        rec = read(run, unit)
        require(rec["previous"] == parent, unit + " chain")
        if is_site:
            out, method = replay_site(run, unit, spec, z, rec)
            parts[cell].append(out)
        else:
            y_eval = z["y"][z["eligible"]]
            method = c.gate(spec, combined["raw"], y_eval)
            require(method == rec["mapping"]["method"], unit + " pooled gate")
            diagnostic = reopen(run, unit, rec["archive"])["diagnostic_probability"]
            c.compare(unit + "/pooled map", diagnostic, c.mapped(rec["mapping"], combined["raw"]), 1e-9)
            exact(unit + ".evaluation", rec["evaluation"], c.evaluate(y_eval, combined))
            summary[cell] = rec["evaluation"]
        keys = list(BASE[:3]) if is_site else []
        if method != "identity":
            keys.append("map")
        if is_site:
            keys.append("outer")
        names = [unit + "." + key for key in keys]
        exact(unit + ".debits", names, [e["id"] for e in rec["calls"]])
        exact(unit + ".journal", rec["calls"], journal.calls[len(events):len(events)+len(names)])
        events.extend(names)
        parent = digests[unit] = rec["content_sha256"]
        print("SEALED", unit, len(events), flush=True)
    require(events == [e["id"] for e in journal.calls], "unbound ledger entry")
    return dict(units=digests, plan=read(run, "plan")["content_sha256"], population=read(run, "population")["content_sha256"],
                journal=a._file_sha(journal.path), total=len(events), base=sum(not x.endswith(".map") for x in events),
                pooled_maps=sum(x.startswith("pooled_") for x in events),
                fold_maps=sum(x.startswith("f") and x.endswith(".map") for x in events),
                evaluation=summary, external=reg["external"], recovery_fits=0, optional_refits=0, producer_credit=0)


def session(reg, mode, through):
    run, z, prior = restore(reg)
    folder = run.folder
    starts = sorted(folder.glob("step5a_session_*_start.json"))
    previous, bound = None, None
    for i, _ in enumerate(starts):
        prefix = f"session_{i:03d}"
        start, end = read(run, prefix + "_start"), read(run, prefix + "_end")
        require(start["previous"] == previous and end["start"] == start["content_sha256"]
                and end["seconds"] >= 0, prefix + " clock")
        require(start["prior"] == prior and end["cumulative"] == prior + end["seconds"], prefix + " time")
        if end["handoff"]:
            require(bound in (None, end["handoff"]), prefix + " changed handoff")
            bound = end["handoff"]
        prior += end["seconds"]
        previous = end["content_sha256"]
    complete = (folder / "step5a_handoff.json").exists()
    require(bound is None or (complete and read(run, "handoff")["content_sha256"] == bound), "lost handoff")
    require((mode == "verify" and complete) or
            (not complete and ((mode == "run" and not starts) or (mode == "resume" and starts))),
            "wrong continuation mode")
    prefix = f"session_{len(starts):03d}"
    start = save(run, prefix + "_start", previous=previous, prior=prior, mode=mode, through=through)
    error, digest = None, None
    try:
        journal = Journal(run, prior)
        journal.clock()
        with threadpool_limits(limits=1):
            body = walk(run, reg, z, journal, execute=not complete, through=through)
        journal.clock()
        if body is not None:
            if not complete:
                save(run, "handoff", body=body)
            hand = read(run, "handoff")
            exact("handoff", body, hand["body"])
            digest = hand["content_sha256"]
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = perf_counter()-START
        passed = error is None and elapsed + prior <= 5400
        end = save(run, prefix + "_end", start=start, seconds=elapsed, cumulative=prior+elapsed,
                   passed=passed, error=error, handoff=digest, mode=mode)
    require(passed, "standalone time cap")
    return dict(run_id=run.run_id, end=end, seconds=prior+elapsed, handoff=digest,
                complete=bool(digest), fits=len(journal.calls), independent=mode == "verify")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("prepare", "run", "resume", "verify"))
    p.add_argument("receipt", type=Path)
    p.add_argument("--through", type=int, choices=range(5), default=4)
    args = p.parse_args()
    require(not args.receipt.exists() and (args.through == 4 or args.mode in ("run", "resume")), "arguments")
    reg, expected = registration()
    exact("Windows environment", expected, environment())
    require(shutil.disk_usage(ROOT).free >= 512 * 1024**2, "insufficient disk space")
    result = dict(run_id=prepare(reg)) if args.mode == "prepare" else session(reg, args.mode, args.through)
    with args.receipt.open("x") as f:
        json.dump(dict(result, registration=SHA256, passed=True, mode=args.mode), f, indent=2)
    print(result, flush=True)


if __name__ == "__main__":
    main()
