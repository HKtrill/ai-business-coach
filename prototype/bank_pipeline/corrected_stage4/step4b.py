"""One-shot corrected integration. All accepted runs are read-only. Run from bank_pipeline."""
import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from corrected_cascade import design, execution as ex, graph, recovery, streams
from feature_research import research_records as records
from shared.features.asof import IneligibleRowsError
from shared.features.schemas import schema_record
from upstream_regeneration.records import code_identity, environment, file_sha256_lf
from . import step4a as a
from .inference import FORMAT, compare, infer, trace
from .pin4b import SHA256
from .step4a import require

ROOT = a.default_root()
C3 = a.SEAL["run_id"]
C4 = "c4_20261213_152316"
REG = "step4b_execution_v1.json"
FINAL = 5  # local site key only. Never an upstream fold.
CLAIM = ROOT / "step4b_claim.json"
BINARY = "step4b_local"


def read(run, name):
    rec = records.read_run_record(run, name, root=ROOT)
    require(rec["run"]["run_id"] == run, f"{name}: wrong run")
    return rec


def registration():
    reg = json.loads((ROOT / REG).read_text(encoding="utf-8"))
    require(records.content_digest({"registration": reg}) == SHA256, "Step 4B registration")
    for path, sha in reg["files"].items():
        require(file_sha256_lf(a.bank_root() / path) == sha, path)
    require(a.SHA256 == reg["step4a"] and a.SEAL == reg["seal"], "parent registration")
    old = a.registration()
    require(a.code_check(old)["authenticated"] and a.historical_pins(old)["authenticated"], "4A code/parents")
    require(old["ledger"]["tree"] == reg["tree"], "fit tree")
    removed = {key: None for key in reg["files"]}
    for parent in ("4a", "3b"):
        tree = code_identity(overrides=removed)
        require(tree["head"] == reg["base"] and [tree["code_sha256"], tree["files"]] == reg["trees"][parent],
                f"cannot restore accepted {parent} tree")
        removed.update({key: None for key in reg["step4a_files"]})
    require((a.bank_root() / "corrected_stage4/pin4b.py").read_text(encoding="utf-8") ==
            f'SHA256 = "{SHA256}"\n', "4B pin")
    require(design.code_reconciliation()["reconciled"], "Step 3B production identity")
    return reg


def parents(reg):
    rec = {}
    for run, names in reg["records"].items():
        for name, digest in names.items():
            obj = read(run, name)
            require(obj["content_sha256"] == digest, f"{run}/{name} content")
            rec[name] = obj
    seal = rec["step3b_streams"]
    require(graph.digest(ex.registered_settings().describe) == rec["plan"]["settings"]["describe_sha256"]
            and design.code_reconciliation()["executed_code_sha256"] == seal["plan"]["code_sha256"],
            "producer settings or code")
    require(seal["disposition"] == "complete" and len(seal["nodes"]) == 242
            and all(x["state"] == "completed" for x in seal["nodes"].values()), "upstream incomplete")
    require(seal["recovery"]["plan_content_sha256"] == rec["recovery_plan"]["content_sha256"], "recovery")
    require(rec["step4a_handoff"]["complete"] and
            rec["step4a_handoff"]["dispositions"] == reg["dispositions"], "operating handoff")
    return rec


def nodes(arm, context):
    return [f"{context}.{kind}" for kind in graph.REQUEST_PRODUCERS[arm]]


def preflight():
    reg = registration()
    rec = parents(reg)
    missing = []
    for rel, sha in reg["archives"].items():
        path = ROOT / rel
        if not path.is_file() or a._file_sha(path) != sha:
            missing.append(rel)
    require(not missing, f"missing or changed local artifacts: {missing}")
    require(environment() == rec["step4a_plan"]["environment"] == rec["plan"]["environment"], "environment")
    seal, rp = rec["step3b_streams"], rec["recovery_plan"]
    store = recovery.RecoveryStore(ROOT, C3, rp["authorized"])
    contracts = {**rec["plan"]["contracts"], **rp["contracts"]}
    paths = {}
    for arm in a.ARMS:
        for ctx in ["full", *(f"outer_{k}" for k in a.FOLDS)]:
            for n in nodes(arm, ctx):
                receipt = store.verify(n, contracts[n])
                require(receipt["content_sha256"] == seal["nodes"][n]["receipt_sha256"], f"{n}: receipt")
                paths[n] = dict(receipt_sha256=receipt["content_sha256"], receipt=store.receipt_path(n).name, outputs=receipt["outputs"],
                                directory=store.node_dir(n).relative_to(ROOT).as_posix(), contract=contracts[n])
    require(len(paths) == 36, "producer inventory")
    st = streams.Streams(ROOT, C3)
    pop = ex.training_population()
    data = a.assemble(st, pop, a.registration())
    auth = a.authenticate(C4, data=data, replay=False)
    require(auth["passed"] and auth["complete"] and auth["authentic"], str(auth["failing"]))
    spent = a.expenditure()
    require(not spent["lower_bound"] and spent["seconds"] == reg["step4a_seconds"], "Step 4A accounting")
    for arm in a.ARMS:
        require(not st.stage4_streams(arm, "final")[1].failing, "final contract")
        expected = pd.concat([data["tables"][arm][k]["outer"] for k in a.FOLDS])
        pd.testing.assert_frame_equal(a._table(st, st.site(arm, "final")["fit"]), expected, check_exact=True)
    receipt = dict(registration=SHA256, fit_count=0, archives=reg["archives"], checkpoints=paths,
                   checks=auth["checks"], upstream=seal["recovery"]["allocation"], step4a=spent)
    return reg, rec, store, contracts, st, pop, receipt


def bundle(arm, ctx, models, site, state):
    _, _, store, contracts, st, pop, _ = state
    names = nodes(arm, ctx)
    seal = st.record
    objects = []
    for n, key in zip(names, ("stage", "router", "producer")):
        require(store.verify(n, contracts[n])["content_sha256"] == seal["nodes"][n]["receipt_sha256"], n)
        objects.append(store.load_object(n, key, contracts[n]))
    s, r, p = objects
    pool = seal["bundles"][ctx]["pool"]
    allowed = pop.X.index[np.isin(pop.fold, graph.contexts_for(ctx).blocks)]
    for builder in (s.feature_state_.serving_builder, r.engineer, p.serving.pipeline):
        ref = builder.reference_
        require(pd.Index(ref.row_ids).isin(allowed).all(), f"{ctx}: history outside training context")
    require((r.arm, p.arm) == {"glass": ("glass", "EBM"), "opaque": ("rf", "XGB")}[arm],
            f"{ctx}: wrong router or Stage 3 arm")
    require(r.engineer.reference_.digest() == pool["reference_sha256"]
            and p.serving.pipeline.reference_.digest() == pool["reference_sha256"], f"{ctx}: reference")
    if "native" in site:
        require(site["native"]["cut"] == models["reference"]["cut"], f"{ctx}: lock")
    source = seal["full"][arm] if ctx == "full" else seal["streams"][f"{ctx}.{arm}.score_b{ctx[-1]}"]
    require(source["cuts"] == dict(stage1=float(s.optimal_threshold), stage3=float(p.cut)), "producer cuts")
    return dict(format=FORMAT, arm=arm, context=ctx, registration=SHA256, policy="full_coverage",
                parents={n: seal["nodes"][n]["receipt_sha256"] for n in names},
                schema=list(pop.X), contracts=schema_record(), upstream=tuple(objects), models=models, B=site["controls"]["B"])


def check_stream(name, expected, out, *, batch=False):
    errors = {}
    for key, values in expected.items():
        tol = streams.TOLERANCE if key in streams.REQUEST_COLUMNS or key in streams.DERIVED else 0
        if batch and not key.startswith(("features", "history", "fallback", "ebm_terms", "R.cut")):
            tol = streams.TOLERANCE
        errors[key] = compare(f"{name}/{key}", values, out[key], tol)
    return errors


def archive(local, filename, arrays):
    manifest = a._arrays_write(local, filename, arrays)
    return dict(file=filename, sha256=a._file_sha(local / filename), arrays=manifest)


def outer(state, local, guard):
    _, rec, _, _, st, pop, _ = state
    locks = rec["step4a_locks"]
    models = a._models_read(ROOT / C4, locks["archives"]["models"]["sha256"])
    saved = a._arrays_read(ROOT / C4, a.OUTER_ARCHIVE, rec["step4a_scores"]["archive"]["arrays"])
    results, arrays = {}, {}
    for arm in a.ARMS:
        for k in a.FOLDS:
            guard()
            ctx = f"outer_{k}"
            name = f"{arm}.fold{k}"
            print("Replay", name, flush=True)
            site = locks["sites"][arm][str(k)]
            b = bundle(arm, ctx, models[arm][k], site, state)
            request = st.record["sites"][name]["outer"]
            require(request == f"{ctx}.{arm}.score_b{k}" and site["site"] == name, "fold pairing")
            src = st.request(request)
            block = pop.X.loc[pop.fold == k]
            enc = b["upstream"][1].engineer.encode(block)
            X = block.loc[enc.eligible]
            compare(name, src.index, X.index)
            compare(name, st.refused(request), block.index[~enc.eligible])
            t = perf_counter()
            out = infer(b, X)
            elapsed = perf_counter() - t
            info = trace(b, X, out, training=True)
            errors = check_stream(name, {c: src[c].to_numpy() for c in src if c not in ("block", "producers")}, out)
            at = saved[arm + ".fold"] == k
            ref = {c: saved[arm + "." + c][at] for c in out if c.startswith(("R.", "B.", "policy."))}
            ref.update(rows=saved[arm + ".rows"][at], action=saved[arm + ".R.decision"][at],
                       stage2_decision=saved[arm + ".route"][at], stage1_proba=saved[arm + ".p1"][at])
            errors.update(check_stream(name, ref, out))
            results[name] = dict(trace=info, rows=len(X), availability=enc.counts(), parents=b["parents"],
                                 max_errors=errors, inference_seconds=elapsed)
            arrays.update({name + "." + c: v for c, v in out.items()})
            arrays[name + ".refused"] = st.refused(request)
    return dict(sites=results, archive=archive(local, "outer.npz", arrays))


def final_data(st, pop, proposals):
    tables, truth = {}, None
    for arm in a.ARMS:
        frame = a._table(st, st.site(arm, "final")["fit"])
        labels = st.fitting_labels(arm, "final", pop)
        require(frame.index.equals(labels.index) and frame.index.is_unique and set(frame.block) == set(a.FOLDS),
                "final fitting rows")
        require(truth is None or truth.equals(labels), "cross-arm labels")
        truth = labels
        tables[arm] = {FINAL: dict(fit=frame, outer=frame.iloc[:0])}
    y = truth.to_numpy()
    return dict(tables=tables, y={FINAL: y}, inner={FINAL: a.inner_folds(y, FINAL)}, proposals=proposals)


def fit(data, ledger):
    sites, models, arrays = {}, {}, {}
    for arm in a.ARMS:
        print("Lock final", arm, flush=True)
        part, model, arr = a.lock_site(arm, FINAL, data, ledger)
        ledger.check()
        require("reference" in model and part["reference"]["available"], f"final {arm}: {part['status']}")
        sites[arm], models[arm] = part, model
        arrays.update(arr)
    return sites, models, arrays


def freeze(local, b, lock_digest):
    path = local / (b["arm"] + ".joblib")
    with path.with_suffix(".partial").open("xb") as handle:
        joblib.dump(dict(**b, locks=lock_digest), handle, compress=3, protocol=5)
    path.with_suffix(".partial").rename(path)
    return dict(file=path.name, sha256=a._file_sha(path), parents=b["parents"], schema=b["schema"],
                locks=lock_digest, arm=b["arm"], registration=SHA256)


def reload_bundle(local, manifest):
    arm = manifest["arm"]
    require(arm in a.ARMS and manifest["file"] == arm + ".joblib" and manifest["registration"] == SHA256,
            "wrong artifact identity")
    path = local / manifest["file"]
    require(a._file_sha(path) == manifest["sha256"], "artifact SHA-256")
    b = joblib.load(path)
    require(b["contracts"] == schema_record(), "corrected schema")
    require(b["format"] == FORMAT and b["context"] == "full" and b["policy"] == "full_coverage" and
            all(b[k] == manifest[k] for k in ("arm", "registration", "locks", "parents", "schema")),
            "artifact binding")
    return b


def fixture(state, local, bundles, manifests, guard):
    st, pop = state[4:6]
    report, arrays = {}, {}
    for arm in a.ARMS:
        guard()
        b = bundles[arm]
        recorded = st.full_replay(arm)
        X = pop.X.loc[recorded["rows"]]
        require(len(X) == streams.REPLAY_ROWS_PER_BLOCK * len(a.FOLDS), "fixture size")
        manifest = manifests[arm]
        baseline = infer(b, X)
        info = trace(b, X, baseline, training=True)
        check_stream(arm, recorded, baseline)
        require(info["tied_rows"] > 0, "fixture has no contact-day ties")
        arrays.update({arm + "." + c: v for c, v in baseline.items()})
        reloaded = reload_bundle(local, manifest)
        cold = pop.X.loc[pop.X.contact_day == pop.X.contact_day.min()].iloc[:1]
        try:
            infer(reloaded, cold)
        except IneligibleRowsError:
            pass
        else:
            raise ValueError("cold start scored")
        # Exercise unknown IDs on the same eligible fields and dates, separate from the source-row proof.
        fresh = X.iloc[:8].copy()
        fresh.index = np.arange(int(pop.X.index.max()) + 1, int(pop.X.index.max()) + 1 + len(fresh))
        new_out = infer(reloaded, fresh)
        trace(reloaded, fresh, new_out)
        compare("fresh IDs", fresh.index, new_out["rows"])
        fresh_errors = check_stream(arm + "/fresh", {k: v[:len(fresh)] for k, v in baseline.items()
                                                      if k != "rows"}, new_out, batch=True)
        positions = np.arange(len(X))
        batches = {}
        for label, idx in (("full", positions), ("subset", positions[::5]), ("singleton", positions[:1]),
                           ("reverse", positions[::-1])):
            guard()
            rows = X.iloc[idx]
            times, costs = [], []
            maxima = {}
            for _ in range(3):
                t = perf_counter()
                out = infer(reloaded, rows)
                times.append(perf_counter() - t)
                detail = trace(reloaded, rows, out)
                costs.append(detail["feature_seconds"])
                require(set(out) == set(baseline) and detail["columns"] == info["columns"], "reload schema")
                errors = check_stream(arm + "/" + label, {c: v[idx] for c, v in baseline.items()}, out,
                                      batch=label != "full")
                for key, error in errors.items():
                    maxima[key] = max(maxima.get(key, 0), error)
            batches[label] = dict(size=len(idx), inference_seconds=times, feature_seconds=costs,
                                  median_seconds=float(np.median(times)), sd_seconds=float(np.std(times, ddof=1)),
                                  max_errors=maxima)
        report[arm] = dict(artifact=manifest, trace=info, batches=batches, cold_refused=True,
                           fresh_id_errors=fresh_errors,
                           fixture=streams.array_digest(X.index.to_numpy()))
    return dict(arms=report, archive=archive(local, "fixture.npz", arrays))


def verify(run_id):
    """Fit-free chain and binary verification, including the ordinary frozen fixture path."""
    reg = registration()
    parents(reg)
    local = ROOT / run_id / BINARY
    claim = json.loads(CLAIM.read_text())
    require(claim == dict(run_id=run_id, registration=SHA256), "claim")
    chain, previous = {}, None
    for phase in ("plan", "outer", "locks", "frozen", "replay", "handoff"):
        obj = read(run_id, "step4b_" + phase)
        require(obj["registration"] == SHA256 and obj["previous"] == previous, phase + " binding")
        previous = obj["content_sha256"]
        chain[phase] = obj
        if "archive" in obj:
            art = obj["archive"]
            require(a._file_sha(local / art["file"]) == art["sha256"], phase + " binary")
            a.land._archive(local, art["file"], None, art["arrays"], write=False)
    locks = chain["locks"]
    require(0 <= locks["seconds"] <= reg["fit_seconds"], "final-site time")
    for arm in a.ARMS:
        site = locks["sites"][arm]
        require(site["site"] == f"{arm}.fold{FINAL}" and site["reference"]["available"]
                and site["rows"]["outer"] == 0 and site["rows"]["blocks"] == list(a.FOLDS), "final site")
        for component, cap in reg["tree"][arm].items():
            calls = locks["ledger"]["sites"][arm][component]
            require(0 <= calls <= cap, "fit accounting")
    require(a._file_sha(local / "journal.jsonl") == locks["journal"], "ledger")
    require(chain["plan"]["inputs"]["archives"] == reg["archives"], "archive parents")
    require(chain["handoff"]["outer"] == chain["outer"]["content_sha256"], "outer binding")
    require(set(chain["outer"]["sites"]) == {f"{arm}.fold{k}" for arm in a.ARMS for k in a.FOLDS}, "sites")
    pop = ex.training_population()
    require(pop.identity == chain["plan"]["population"], "fixture population")
    with np.load(local / "fixture.npz", allow_pickle=False) as z:
        for arm in a.ARMS:
            manifest = chain["replay"]["arms"][arm]["artifact"]
            require(manifest == chain["frozen"]["artifacts"][arm], "artifact changed since freeze")
            require(manifest["arm"] == arm and manifest["locks"] == locks["content_sha256"], "lock binding")
            require(manifest["parents"] == {n: chain["plan"]["inputs"]["checkpoints"][n]["receipt_sha256"]
                                            for n in nodes(arm, "full")}, "full producer receipts")
            b = reload_bundle(local, manifest)
            expected = {k.split(".", 1)[1]: z[k] for k in z.files if k.startswith(arm + ".")}
            X = pop.X.loc[expected["rows"]]
            actual = infer(b, X)
            trace(b, X, actual)
            require(set(expected) == set(actual), "fixture channels")
            for key, values in expected.items():
                compare(arm + "." + key, values, actual[key])
    require(chain["handoff"]["complete"] and chain["handoff"]["operating"] == reg["dispositions"], "handoff")
    return dict(run_id=run_id, handoff=previous, authentic=True, complete=True, replayed=True)


def execute(prep):
    start = perf_counter()
    state = preflight()
    reg, rec, _, _, st, pop, receipt = state
    prior = json.loads(prep.read_text(encoding="utf-8"))
    require(prior["receipt"] == receipt and prior["passed"], "preparation changed")
    spent = sum(float(json.loads(path.read_text(encoding="utf-8"))["seconds"])
                for path in prep.parent.glob(f"step4b_preflight_{SHA256}_*.json"))
    require(spent >= float(prior["seconds"]) > 0, "preflight accounting")
    fitted = 0.0

    def guard():
        if spent + perf_counter() - start - fitted > reg["replay_seconds"]:
            raise a.Stopped("replay allocation exhausted")

    guard()
    require(0 <= spent <= reg["replay_seconds"], "prep time")
    require(not list(ROOT.glob("c4_*/step4b_plan.json")), "existing Step 4B attempt")
    run = records.start_run(commit=4, seeds=dict(inner_folds=a.n.INNER_SEED, meta=42), root=ROOT,
                            notebook="corrected_stage4/step4b.py", code_files=(*a.CODE, *reg["files"]))
    with CLAIM.open("x", encoding="ascii") as f:
        json.dump(dict(run_id=run.run_id, registration=SHA256), f)
    print("STEP4B RUN_ID", run.run_id, flush=True)
    previous = None
    ledger = None

    def seal(phase, **body):
        nonlocal previous
        previous = a._write(run, "step4b_" + phase, dict(previous=previous, registration=SHA256,
                                                         **a._jsonable(body)), ROOT)
        print("Sealed", phase, previous, flush=True)
        return previous

    seal("plan", inputs=receipt, population=pop.identity, schema=list(pop.X), prep_seconds=spent,
         hardware=dict(processor=platform.processor(), machine=platform.machine(), logical_cpus=os.cpu_count()))
    local = run.folder / BINARY
    local.mkdir()
    (local / ".gitignore").write_text("*\n", encoding="ascii")
    try:
        outer_digest = seal("outer", **outer(state, local, guard))
        guard()
        data = final_data(st, pop, a.proposals())
        ledger = a.Ledger(reg["tree"], a.registration()["ledger"]["caps"], reg["fit_seconds"], 0,
                          journal=local / "journal.jsonl", session=run.run_id)
        ledger.mark("session.start")
        sites, models, inner = fit(data, ledger)
        ledger.mark("session.end")
        fitted = ledger.elapsed()
        ledger.check()
        summary = ledger.summary()
        summary["sites"] = {arm: {c: ledger.counts.get((arm, FINAL, c), 0) for c in reg["tree"][arm]}
                            for arm in a.ARMS}
        locks = seal("locks", sites=sites, ledger=summary, events=ledger.timings(), seconds=fitted,
                     optional=a.optional_failures({arm: {str(FINAL): sites[arm]} for arm in a.ARMS}),
                     journal=a._file_sha(ledger.journal), archive=archive(local, "inner.npz", inner))
        guard()
        bundles = {arm: bundle(arm, "full", models[arm], sites[arm], state) for arm in a.ARMS}
        manifests = {arm: freeze(local, bundles[arm], locks) for arm in a.ARMS}
        seal("frozen", artifacts=manifests)
        replay = fixture(state, local, bundles, manifests, guard)
        seal("replay", **replay)
        guard()
        alloc = receipt["upstream"]
        research = alloc["total"] + receipt["step4a"]["seconds"] + fitted
        final_calls = {arm: [event for event in ledger.timings() if event["arm"] == arm and
                             event["key"] in ("R.formula.outer", "R.meta.outer")] for arm in a.ARMS}
        seal("handoff", final_classifier_refits=final_calls, complete=True, outer=outer_digest, operating=reg["dispositions"], fidelity="passed",
             performance=dict(development_only=rec["step4a_evaluation"]["content_sha256"], outer=outer_digest),
             transfer=reg["transfer"], deployment="not cleared", final_branch=sites["opaque"]["branch"],
             final_config={arm: sites[arm]["reference"]["outer" if arm == "glass" else "params"] for arm in a.ARMS},
             cost=dict(research_seconds=research, upstream=alloc, step4a_seconds=receipt["step4a"]["seconds"],
                       stage4_final_seconds=fitted, replay_seconds_before_verify=spent + perf_counter()-start-fitted,
                       full_node_seconds_nonadditive={k: v["seconds"] for k, v in st.record["nodes"].items()
                                                      if k.startswith("full.")}, standalone_seconds_used=0))
        result = verify(run.run_id)
        guard()
        result["replay_seconds"] = spent + perf_counter() - start - fitted
        seal("authentication", **result)
        return result
    except BaseException as exc:
        seal("failure", complete=False, reason=f"{type(exc).__name__}: {exc}", elapsed=perf_counter()-start,
             fit_events=ledger.timings() if ledger else [])
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "preflight", "run", "authenticate"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prep", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    start = perf_counter()
    require(not args.out.exists(), "receipt already exists")
    if args.mode == "check":
        parents(registration())
        result = dict(registration=SHA256)
    elif args.mode == "preflight":
        require(not CLAIM.exists(), "already claimed")
        result = dict(receipt=preflight()[-1])
    elif args.mode == "run":
        result = execute(args.prep)
    else:
        result = verify(args.run_id)
        auth = read(args.run_id, "step4b_authentication")
        require(auth["previous"] == result["handoff"] and auth["registration"] == SHA256 and
                all(auth[k] == v for k, v in result.items()) and auth["replay_seconds"] <= 3600 and
                not (ROOT / args.run_id / "step4b_failure.json").exists(), "incomplete authentication")
    result.update(passed=True, seconds=perf_counter()-start)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(args.mode, "passed", args.out)


if __name__ == "__main__":
    main()
