"""Fit-free continuation of the sealed PR 47 Step 4B failure. No historical writes."""
import argparse
import sys
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
import json
from pathlib import Path
from time import perf_counter

START = perf_counter()

import numpy as np
from joblib import effective_n_jobs
from sklearn.ensemble import RandomForestClassifier

from corrected_cascade import streams
from feature_research import research_records as records
from shared.features import asof
from shared.features.asof import IneligibleRowsError
from upstream_regeneration.records import environment, file_sha256_lf
from . import step4b as b
from .inference import compare, infer, trace
from .step4a import ARMS, _arrays_read, _file_sha, require
from .recovery4b_pin import SHA256

SOURCE = "c4_20261213_173854"
ROOT = b.ROOT
LOCAL = ROOT / SOURCE / b.BINARY
REG = "step4b_recovery_v1.json"
RF = ("rf_p1", "rf_p2")
MODES = ("prepare", "diagnose", "recover", "verify")


def registration():
    reg = json.loads((ROOT / REG).read_text(encoding="utf-8"))
    require(records.content_digest({"registration": reg}) == SHA256, "recovery pin")
    for name, digest in reg["files"].items():
        require(file_sha256_lf(b.a.bank_root() / name) == digest, name)
    require(Path(__file__).with_name("recovery4b_pin.py").read_text().strip() == f'SHA256 = "{SHA256}"',
            "pin text")
    return reg


def history(reg):
    old = b.registration()
    parents = b.parents(old)
    require(b.SHA256 == reg["original"] and _file_sha(b.CLAIM) == reg["claim_sha256"]
            and json.loads(b.CLAIM.read_text()) == dict(run_id=SOURCE, registration=b.SHA256), "one-shot claim")
    previous, saved = None, {}
    for phase in ("plan", "outer", "locks", "frozen", "failure"):
        name = "step4b_" + phase
        rec = b.read(SOURCE, name)
        require(rec["previous"] == previous and rec["registration"] == b.SHA256 and
                rec["content_sha256"] == reg["content"][phase] and
                _file_sha(ROOT / SOURCE / (name + ".json")) == reg["bytes"][phase], name)
        saved[phase] = rec
        previous = rec["content_sha256"]
    plan, locks = saved["plan"], saved["locks"]
    current = records.code_identity(code_files=(*b.a.CODE, *old["files"]))
    # The Windows dirty flag describes the original checkout. Authenticate file bytes and HEAD independently.
    for key in ("tree", "head", "files_sha256_lf"):
        require(current[key] == plan["code"][key], "executed code " + key)
    require(not saved["failure"]["complete"] and saved["failure"]["reason"] == reg["failure"], "failure")
    require(0 <= locks["seconds"] <= old["fit_seconds"] and plan["inputs"]["archives"] == old["archives"],
            "fit time or archive parents")
    require(set(saved["outer"]["sites"]) == {f"{arm}.fold{k}" for arm in ARMS for k in b.a.FOLDS}
            and set(saved["frozen"]["artifacts"]) == set(ARMS), "site inventory")
    for arm in ARMS:
        site = locks["sites"][arm]
        require(site["site"] == f"{arm}.fold{b.FINAL}" and site["reference"]["available"]
                and site["rows"]["outer"] == 0 and site["rows"]["blocks"] == list(b.a.FOLDS), "final site")
        for component, cap in old["tree"][arm].items():
            require(0 <= locks["ledger"]["sites"][arm][component] <= cap, "fit accounting")
    for arm, manifest in saved["frozen"]["artifacts"].items():
        require(manifest["locks"] == locks["content_sha256"] and manifest["arm"] == arm
                and manifest["sha256"] == reg["artifacts"][arm + ".joblib"]
                and manifest["parents"] == {key: plan["inputs"]["checkpoints"][key]["receipt_sha256"]
                                            for key in b.nodes(arm, "full")}
                and manifest["parents"] == {key: parents["step3b_streams"]["nodes"][key]["receipt_sha256"]
                                                       for key in b.nodes(arm, "full")}, "producer parents")
    return saved, old, parents


def artifacts(reg, saved, local):
    # Check every member before any unpickling, then verify all array identities independently.
    for name, digest in reg["artifacts"].items():
        require(_file_sha(local / name) == digest, name)
    for phase, name in (("outer", "outer.npz"), ("locks", "inner.npz")):
        arc = saved[phase]["archive"]
        require(arc["file"] == name and arc["sha256"] == reg["artifacts"][name], name)
        b.a.land._archive(local, name, None, arc["arrays"], write=False)
    require(saved["locks"]["journal"] == reg["artifacts"]["journal.jsonl"], "journal binding")


def raw_frame(ids, source):
    """Read only the authenticated training positions. Use the original SQL affinities and fixed job codes."""
    from data.preprocessing import BankPreprocessor
    import csv
    import sqlite3
    import pandas as pd
    from contextlib import closing

    selected = set(map(int, ids))
    with closing(sqlite3.connect(":memory:")) as db, source.open(encoding="utf-8", newline="") as f:
        db.execute((b.a.bank_root() / "data/preprocessing/sql/create_raw_bank.sql").read_text(encoding="utf-8"))
        header = next(csv.reader(f, delimiter=";"))
        query = "INSERT INTO raw_bank (rowid," + ",".join('"' + k + '"' for k in header) + ") VALUES (" + \
                ",".join("?" for _ in range(len(header) + 1)) + ")"
        db.executemany(query, ((i, *next(csv.reader([line], delimiter=";")))
                               for i, line in enumerate(f) if i in selected))
        raw = pd.read_sql_query("SELECT rowid AS source_id, * FROM raw_bank", db, index_col="source_id").loc[ids]
    pre = BankPreprocessor(drop_leaky=True, verbose=False)
    codes = "admin. blue-collar entrepreneur housemaid management retired self-employed services student technician unemployed unknown"
    pre._job_map = {name: i for i, name in enumerate(codes.split())}
    pre._is_fitted = True
    return asof.attach_contact_day(pre.transform(raw).drop(columns="y"))


def inputs(reg, saved):
    artifacts(reg, saved, LOCAL)
    require(environment() == saved["plan"]["environment"], "use the original Windows environment")
    st = streams.Streams(ROOT, b.C3)
    from data.bank_database import DEFAULT_CSV_PATH
    from shared.features.fitting import rows_sha256
    ids = load(saved["frozen"]["artifacts"]["glass"])["upstream"][1].timeline.index
    identity = saved["plan"]["population"]
    require(ids.is_unique and rows_sha256(ids) == identity["rows_sha256"], "training order")
    X = raw_frame(ids, DEFAULT_CSV_PATH)
    require(b.graph.inputs_sha256(X) == identity["inputs_sha256"] and
            asof.timeline_identity(X)["sha256"] == identity["timeline_sha256"], "raw training or timeline drift")
    pop = SimpleNamespace(X=X, identity=identity)
    require(st.record["content_sha256"] == b.a.SEAL["content_sha256"] and
            pop.identity == saved["plan"]["population"] == st.record["plan"]["population"], "source population")
    return st, pop


def forests(bundle):
    router = bundle["upstream"][1].router
    result = []
    for pipe in (router.pass1_model_, router.pass2_model_):
        clf = pipe.named_steps["clf"]
        require(isinstance(clf, RandomForestClassifier) and len(pipe.steps) == 1 and
                len(clf.estimators_) == clf.n_estimators and list(clf.classes_) == [0, 1], "RF contract")
        result.append(clf)
    return result


def load(manifest, serial=True):
    model = b.reload_bundle(LOCAL, manifest)
    if serial and model["arm"] == "opaque":
        for clf in forests(model):
            clf.n_jobs = 1  # ephemeral scheduling only, never saved
    return model


def bound(n):
    """Two orders, each at most n-1 additions and one division, terms in [0,1]."""
    u = 2.0 ** -53
    require(0 < n < 1 / u, "invalid tree count")
    return float(np.nextafter(2 * n * u / (1 - n * u), np.inf))


def channels(label, expected, actual, batch=False):
    require(set(expected) == set(actual), label + " channel set")
    if not batch:
        return {k: compare(label + "/" + k, v, actual[k]) for k, v in expected.items()}
    result = b.check_stream(label, expected, actual, batch=True)
    for k in (*RF, "stage2_confidence", "router_base_rate", "router_score", "stage2_decision",
              "stage2_pred", "stage1_flag", "stage3_flag", "action", "R.decision", "R.cut"):
        if k in expected:
            result[k] = compare(label + "/" + k, expected[k], actual[k])
    return result


def upstream_errors(arm, recorded, out):
    errors = b.check_stream(arm + "/3b", recorded, out)
    for key in ("stage2_confidence", "router_base_rate", "router_score"):
        if key in recorded:
            errors[key] = compare(arm + "/3b/" + key, recorded[key], out[key])
    return errors


def native_delta(ref, actual, counts, cuts):
    """The only non-exact full-batch comparison is native parallel vs ordered RF diagnostics."""
    require(set(ref) == set(actual), "native channels")
    result = {}
    for key in ref:
        if key not in RF:
            compare("propagation/" + key, ref[key], actual[key])
            continue
        x, y = ref[key], actual[key]
        valid = np.isfinite(x)
        require(x.shape == y.shape and x.dtype == y.dtype == np.float64 and
                np.array_equal(~valid, np.isnan(y)) and np.array_equal(~valid, np.isnan(x)) and
                (key != "rf_p1" or valid.all()), key + " remainder")
        cut = cuts[key]
        limit = bound(counts[key])
        for v in (x[valid], y[valid]):
            require(((v >= 0) & (v <= 1)).all(), key + " probability")
        side = np.less if key == "rf_p1" else np.greater
        compare(key + " cut", side(x, cut), side(y, cut))
        gap = np.abs(x[valid] - cut)
        require(not (gap <= limit).any(), f"{key}: unresolved cut adjacency, limit={limit}, gap={gap.min(initial=np.inf)}")
        result[key] = dict(max_abs=compare(key, x, y, limit), limit=limit, scored=int(valid.sum()),
                           differing=int(np.sum(x[valid] != y[valid])), cut=float(cut),
                           min_gap=float(gap.min()) if len(gap) else None)
    return result


def ordered_trees(model, X, out):
    """Check sklearn's single-worker result against a direct ordered pass over the same tree outputs."""
    r = model["upstream"][1]
    frame = r.router._align_predict_frame(r.bins_for_new_rows(X))
    hashes = {}
    for key, clf in zip(RF, forests(model)):
        rows = np.flatnonzero(np.isfinite(out[key]))
        if not len(rows):
            hashes[key] = None
            continue
        data = clf._validate_X_predict(frame.iloc[rows])
        values = np.stack([tree.predict_proba(data, check_input=False)[:, 1] for tree in clf.estimators_])
        require(np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all(), "tree outputs")
        total = np.zeros(len(rows))
        for v in values:
            total += v
        compare(key + " ordered tree mean", out[key][rows], total / len(values))
        hashes[key] = streams.array_digest(values)
    return hashes


@contextmanager
def no_fits():
    """Fail before any Python estimator fit in the recovery process or newly spawned threads."""
    def reject(frame, event, arg):
        if event == "call" and frame.f_code.co_name in ("fit", "fit_transform", "fit_predict", "partial_fit"):
            raise RuntimeError("fit forbidden: " + frame.f_code.co_filename)
    old, workers = sys.getprofile(), threading.getprofile()
    try:
        sys.setprofile(reject)
        threading.setprofile(reject)
        yield
    finally:
        sys.setprofile(old)
        threading.setprofile(workers)


def moments(X):
    """Dense unweighted single prefix. Use sklearn's exact float64 reductions on the original F-order data."""
    from sklearn.preprocessing._data import _handle_zeros_in_scale, _is_constant_feature
    from sklearn.utils.extmath import _incremental_mean_and_var
    require(X.dtype == np.float64 and X.flags.f_contiguous and np.isfinite(X).all(), "unexpected macro prefix")
    mean, var, n = _incremental_mean_and_var(X, 0., 0., np.zeros(X.shape[1], dtype=np.int64))
    require((n == len(X)).all(), "history counts")
    mask = _is_constant_feature(var, mean, n[0])
    scale = _handle_zeros_in_scale(np.sqrt(var), copy=False, constant_mask=mask)
    # Return the frozen-prefix transform, without fitting any sklearn estimator.
    return SimpleNamespace(transform=lambda x: (x - mean) / scale)


def warm(model, X):
    """The source drops prefix caches on pickle. Populate only these derived values before ordinary inference."""
    s, r, p = model["upstream"]
    builders = (s.feature_state_.serving_builder, r.engineer, p.serving.pipeline, p.engineer.serving_builder)
    start = perf_counter()
    with patch.object(asof, "StandardScaler", lambda: SimpleNamespace(fit=moments)):
        for builder in builders:
            ref = builder.reference_
            for size in np.unique(ref.history_size(X.contact_day.to_numpy() - asof.LAG_CONTACT_DAYS)):
                if size >= asof.MIN_HISTORY_ROWS:
                    ref.state_of_size(int(size))
    return perf_counter() - start


def score(model, X, training=False):
    warm(model, X)
    start = perf_counter()
    out = infer(model, X)
    elapsed = perf_counter() - start
    info = trace(model, X, out, training=training)
    return out, info, elapsed


def diagnose(manifest, X, upstream):
    serial = load(manifest)
    ref, info, _ = score(serial, X)
    errors = upstream_errors("opaque", upstream, ref)
    trees = ordered_trees(serial, X, ref)
    cuts = dict(zip(RF, info["rf_cuts"]))
    native = load(manifest, False)
    counts = {k: len(f.estimators_) for k, f in zip(RF, forests(native))}
    jobs = [(f.n_jobs, effective_n_jobs(f.n_jobs)) for f in forests(native)]
    trials, first = [], None
    for i in range(3):
        if i == 2:
            native = load(manifest, False)
        out, _, latency = score(native, X)
        if i != 1:
            require(ordered_trees(native, X, ref) == trees, "tree outputs changed")
        delta = native_delta(ref, out, counts, cuts)
        if first is None:
            first = out
        trials.append(dict(reloaded=i == 2, versus_serial=delta, versus_first=native_delta(first, out, counts, cuts),
                           seconds=latency))
    return dict(trees=counts, configured_and_effective_jobs=jobs, ordered_tree_hashes=trees,
                upstream_errors=errors, trials=trials)


def fixture(manifests, st, pop, guard):
    arrays, report = {}, {}
    for arm in ARMS:
        guard()
        recorded = st.full_replay(arm)
        X = pop.X.loc[recorded["rows"]]
        require(len(X) == len(b.a.FOLDS) * streams.REPLAY_ROWS_PER_BLOCK and X.index.is_unique, "fixture IDs")
        ref, info, _ = score(load(manifests[arm]), X, training=True)
        upstream = upstream_errors(arm, recorded, ref)
        require(info["tied_rows"] > 0, "contact ties")
        arrays.update({arm + "." + k: v for k, v in ref.items()})
        model = load(manifests[arm])
        warm_seconds = warm(model, X)
        try:
            infer(model, pop.X.loc[pop.X.contact_day == pop.X.contact_day.min()].iloc[:1])
        except IneligibleRowsError:
            pass
        else:
            raise ValueError("cold row scored")
        fresh = X.iloc[:8].copy()
        fresh.index = np.arange(int(pop.X.index.max()) + 1, int(pop.X.index.max()) + 1 + len(fresh))
        fresh_out, _, _ = score(model, fresh)
        expected = {k: v[:len(fresh)] for k, v in ref.items()}
        expected["rows"] = fresh.index.to_numpy()
        fresh_errors = channels("fresh", expected, fresh_out, True)
        ids = np.arange(len(X))
        batches = {}
        for label, idx in (("full", ids), ("subset", ids[::5]), ("singleton", ids[:1]), ("reverse", ids[::-1])):
            times, costs, peaks = [], [], {}
            for _ in range(3):
                guard()
                out, meta, elapsed = score(model, X.iloc[idx])
                require(info["columns"] == meta["columns"], "schema")
                errors = channels(arm + "/" + label, {k: v[idx] for k, v in ref.items()}, out, label != "full")
                for key, error in errors.items():
                    peaks[key] = max(peaks.get(key, 0), error)
                times.append(elapsed)
                costs.append(meta["feature_seconds"])
            batches[label] = dict(size=len(idx), inference_seconds=times, feature_seconds=costs,
                                  median_seconds=float(np.median(times)), sd_seconds=float(np.std(times, ddof=1)),
                                  max_errors=peaks)
        report[arm] = dict(trace=info, prefix_cache_seconds=warm_seconds, upstream_max=upstream, batches=batches, fresh_errors=fresh_errors,
                           cold_refused=True, rows_sha256=streams.array_digest(ref["rows"]))
    return arrays, report


def handoff(saved, old, parents, replay_digest):
    locks = saved["locks"]
    historical = saved["plan"]["inputs"]
    return dict(historical_status="failed", failure=saved["failure"]["content_sha256"],
                frozen=saved["frozen"]["content_sha256"], outer=saved["outer"]["content_sha256"],
                development_only=parents["step4a_evaluation"]["content_sha256"], replay=replay_digest,
                operating=old["dispositions"], transfer=old["transfer"], deployment="not cleared",
                final_branch=locks["sites"]["opaque"]["branch"],
                final_config={arm: locks["sites"][arm]["reference"]["outer" if arm == "glass" else "params"]
                              for arm in ARMS}, ledger=locks["ledger"],
                final_classifier_refits=[e for e in locks["events"] if e["key"] in ("R.formula.outer", "R.meta.outer")],
                full_node_seconds_nonadditive={k: v["seconds"] for k, v in parents["step3b_streams"]["nodes"].items()
                                               if k.startswith("full.")},
                research_seconds=historical["upstream"]["total"] + historical["step4a"]["seconds"] + locks["seconds"],
                standalone_seconds_used=0, recovery_fits=0)


def verify(run, manifests, st, pop, saved, old, parents):
    """Reopen the new seal using a fresh serial load. All fixture channels must match exactly."""
    replay = read(run, "replay")
    hand = read(run, "handoff")
    expected = handoff(saved, old, parents, replay["content_sha256"])
    require(hand["body"] == expected and replay["source"] == saved["failure"]["content_sha256"], "handoff binding")
    arc = replay["archive"]
    path = ROOT / run / "step4br_local"
    require(arc["file"] == "fixture.npz" and _file_sha(path / "fixture.npz") == arc["sha256"], "fixture bytes")
    sealed = _arrays_read(path, arc["file"], arc["arrays"])
    for arm in ARMS:
        upstream = st.full_replay(arm)
        X = pop.X.loc[upstream["rows"]]
        out, info, _ = score(load(manifests[arm]), X, training=True)
        upstream_errors(arm, upstream, out)
        ref = {k.split(".", 1)[1]: v for k, v in sealed.items() if k.startswith(arm + ".")}
        channels(arm + "/authenticate", ref, out)
        original = replay["report"][arm]["trace"]
        require(records.content_digest({"trace": {k: v for k, v in info.items() if k != "feature_seconds"}}) ==
                records.content_digest({"trace": {k: v for k, v in original.items() if k != "feature_seconds"}}),
                "trace metadata")
    return dict(run_id=run, authentic=True, replayed=True, handoff=hand["content_sha256"])


def read(run, phase):
    item = b.read(run, "step4br_" + phase)
    require(item["registration"] == SHA256, phase + " identity")
    return item


def sessions():
    """Charge successful and failed attempts. Never guess time lost to an abrupt process death."""
    prior, latest, previous = 0., {}, None
    paths = sorted(ROOT.glob("c4_*/step4br_start.json"))
    for path in paths:
        run = path.parent.name
        start = read(run, "start")
        end = read(run, "end")
        require(start["prior"] == previous and end["start"] == start["content_sha256"]
                and end["seconds"] >= 0 and end["mode"] == start["mode"], "session chain")
        prior += end["seconds"]
        previous = end["content_sha256"]
        if end["passed"]:
            require(set(end["seals"]) == ({"replay", "handoff"} if end["mode"] == "recover" else set()),
                    "incomplete recovery seals")
            if end["mode"] == "recover":
                require(read(run, "replay")["diagnostic"] == read(latest["diagnose"], "end")["content_sha256"],
                        "diagnostic binding")
            for name, digest in end["seals"].items():
                require(read(run, name)["content_sha256"] == digest, "session seal " + name)
            latest[end["mode"]] = run
    return prior, latest, previous


def accounting(saved, prior, elapsed):
    fit = saved["locks"]["seconds"]
    original = saved["failure"]["elapsed"]
    prep = saved["plan"]["prep_seconds"]
    replay = prep + original - fit + prior + elapsed
    return dict(original_seconds=original, preparation_seconds=prep, final_seconds=fit,
                final_left=1800 - fit, prior_recovery_seconds=prior, current_seconds=elapsed,
                replay_seconds=replay, replay_left=3600 - replay, standalone_left=5400)


def session(mode, started):
    reg = registration()
    prior, latest, previous = sessions()
    require(mode in MODES and all(k in latest for k in MODES[:MODES.index(mode)]), "missing earlier recovery gate")
    require(mode == "verify" or "recover" not in latest, "already recovered, use verify")
    run = records.start_run(commit=4, seeds={}, root=ROOT, code_files=tuple(reg["files"]),
                            notebook="corrected_stage4/recovery4b.py")
    seals = {}

    def write(phase, **body):
        return b.a._write(run, "step4br_" + phase, dict(registration=SHA256, **body), ROOT)

    start = write("start", prior=previous, mode=mode, source=SOURCE, historical_failure=reg["content"]["failure"])
    print("STEP4BR RUN_ID", run.run_id, flush=True)
    saved = None
    success, error = False, None
    result = {}

    def guard():
        cost = accounting(saved, prior, perf_counter() - started)
        require(cost["replay_left"] >= 0 and cost["final_left"] >= 0, "registered time limit")
        return cost

    try:
        saved, old, parents = history(reg)
        guard()
        st, pop = inputs(reg, saved)
        manifests = saved["frozen"]["artifacts"]
        guard()
        if mode == "prepare":
            result = dict(historical=reg["content"], artifacts=reg["artifacts"], population=pop.identity)
        elif mode == "diagnose":
            upstream = st.full_replay("opaque")
            result = diagnose(manifests["opaque"], pop.X.loc[upstream["rows"]], upstream)
        elif mode == "recover":
            diag = read(latest["diagnose"], "end")
            arrays, report = fixture(manifests, st, pop, guard)
            local = run.folder / "step4br_local"
            local.mkdir()
            (local / ".gitignore").write_text("*\n", encoding="ascii")
            arc = b.archive(local, "fixture.npz", arrays)
            seals["replay"] = write("replay", report=report, archive=arc, diagnostic=diag["content_sha256"],
                                    source=reg["content"]["failure"], reference=reg["reference"])
            seals["handoff"] = write("handoff", body=handoff(saved, old, parents, seals["replay"]))
            guard()
            result = verify(run.run_id, manifests, st, pop, saved, old, parents)
        else:
            target = latest["recover"]
            result = verify(target, manifests, st, pop, saved, old, parents)
            require(result == read(target, "end")["result"], "independent authentication")
        guard()
        success = True
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = perf_counter() - started
        cost = accounting(saved, prior, elapsed) if saved is not None else None
        passed = success and cost["replay_left"] >= 0
        digest = write("end", passed=passed, start=start, mode=mode, result=result, seconds=elapsed,
                       error=error, seals=seals, cost=cost, estimator_fits=0)
    require(passed, "time exhausted")
    return dict(passed=True, session=run.run_id, mode=mode, digest=digest, result=result, cost=cost)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), "refuse receipt overwrite")
    with no_fits():
        result = session(args.mode, START)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(args.mode, result["digest"], result["cost"], flush=True)


if __name__ == "__main__":
    main()
