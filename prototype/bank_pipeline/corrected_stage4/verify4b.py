"""Independent Verify continuation. Historical recovery code and seals remain read-only."""
from time import perf_counter
START = perf_counter()

import json
import math
import sys
from pathlib import Path

from upstream_regeneration.records import canonical
from . import recovery4b as r
from .inference import stage3
from .step4a import require

RECOVER = "c4_20261213_181405"
FAILED = "c4_20261213_181622"
REG = "step4br_verify_v1.json"
PREFIX = "step4br_verify_"


def differences(path, left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            if key not in left or key not in right:
                yield dict(path=f"{path}.{key}", missing="sealed" if key not in left else "live")
            else:
                yield from differences(f"{path}.{key}", left[key], right[key])
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            yield dict(path=path + ".length", sealed=len(left), live=len(right))
        for i, pair in enumerate(zip(left, right)):
            yield from differences(f"{path}[{i}]", *pair)
    elif type(left) is not type(right) or json.dumps(left) != json.dumps(right):
        yield dict(path=path, sealed=left, live=right)


def check_trace(arm, sealed, live, audit):
    """Compare canonical copies. Only the conjunction inside a GLASS rule is unordered."""
    left, right = canonical(sealed), canonical(live)
    path = arm + ".trace"
    for doc in (left, right):
        doc.pop("feature_seconds", None)  # same exclusion as recovery v1
    if arm == "glass":
        values = [doc.pop("additive_error", None) for doc in (left, right)]
        limit = stage3.TRACE_TOLERANCE
        ok = all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= limit for v in values)
        audit.append(dict(path=path + ".additive_error", sealed=values[0], live=values[1],
                          limit=limit, accepted=ok, kind="residual"))
        for i, (a, b) in enumerate(zip(left["rules"], right["rules"])):
            x, y = a.get("segment"), b.get("segment")
            if isinstance(x, list) and isinstance(y, list) and x != y:
                # Compare exact multisets of typed JSON pairs, never reorder the rule catalogue.
                if sorted(map(json.dumps, x)) == sorted(map(json.dumps, y)):
                    audit.append(dict(path=f"{path}.rules[{i}].segment", sealed=x, live=y,
                                      accepted=True, kind="conjunction order"))
                    a["segment"], b["segment"] = sorted(x, key=json.dumps), sorted(y, key=json.dumps)
    audit.extend(dict(**item, accepted=False, kind="structural") for item in differences(path, left, right))
    bad = [d for d in audit if not d["accepted"]]
    require(not bad, "trace mismatch " + json.dumps(bad, sort_keys=True))


def verify(saved, old, parents, st, pop, audit):
    replay = r.read(RECOVER, "replay")
    hand = r.read(RECOVER, "handoff")
    expected = r.handoff(saved, old, parents, replay["content_sha256"])
    require(hand["body"] == expected and replay["source"] == saved["failure"]["content_sha256"], "handoff binding")
    arc = replay["archive"]
    path = r.ROOT / RECOVER / "step4br_local"
    require(arc["file"] == "fixture.npz" and r._file_sha(path / "fixture.npz") == arc["sha256"], "fixture bytes")
    sealed = r._arrays_read(path, arc["file"], arc["arrays"])
    for arm in r.ARMS:
        upstream = st.full_replay(arm)
        X = pop.X.loc[upstream["rows"]]
        out, info, _ = r.score(r.load(saved["frozen"]["artifacts"][arm]), X, training=True)
        r.upstream_errors(arm, upstream, out)
        ref = {k.split(".", 1)[1]: v for k, v in sealed.items() if k.startswith(arm + ".")}
        r.channels(arm + "/authenticate", ref, out)
        check_trace(arm, replay["report"][arm]["trace"], info, audit)
    result = dict(run_id=RECOVER, authentic=True, replayed=True, handoff=hand["content_sha256"])
    require(result == r.read(RECOVER, "end")["result"], "independent authentication")
    return result


def continuation(pin):
    reg = json.loads((r.ROOT / REG).read_text(encoding="utf-8"))
    require(r.records.content_digest({"registration": reg}) == pin and reg["recovery"] == r.SHA256
            and reg["limit"] == stage3.TRACE_TOLERANCE, "Verify registration")
    for name, digest in reg["files"].items():
        require(r.file_sha256_lf(r.b.a.bank_root() / name) == digest, name)
    original = r.registration()
    prior, latest, previous = r.sessions()
    good, failed = r.read(RECOVER, "end"), r.read(FAILED, "end")
    require(latest.get("recover") == RECOVER and "verify" not in latest
            and good["content_sha256"] == reg["recover_end"] and failed["content_sha256"] == previous
            and r.read(FAILED, "start")["prior"] == good["content_sha256"]
            and failed["mode"] == "verify" and failed["passed"] is False and failed["estimator_fits"] == 0
            and failed["error"] == "Step4AError: trace metadata" and failed["seconds"] > 0
            and failed["code"] == good["code"] and failed["environment"] == good["environment"]
            and good["code"]["files_sha256_lf"] == original["files"], "wrong Verify history")
    for path in sorted(r.ROOT.glob("c4_*/" + PREFIX + "start.json")):
        start, end = (r.b.read(path.parent.name, PREFIX + phase) for phase in ("start", "end"))
        require(start["registration"] == end["registration"] == pin and start["prior"] == previous
                and end["start"] == start["content_sha256"] and end["seconds"] >= 0
                and not end["passed"], "invalid or already completed continuation")
        prior += end["seconds"]
        previous = end["content_sha256"]
    run = r.records.start_run(commit=4, seeds={}, root=r.ROOT, code_files=tuple(reg["files"]),
                              notebook="corrected_stage4/verify4b.py")

    def write(phase, **data):
        return r.b.a._write(run, PREFIX + phase, dict(registration=pin, **data), r.ROOT)

    start = write("start", prior=previous, recovery=RECOVER, recovery_end=good["content_sha256"],
                  failed_verify=FAILED, failed_end=failed["content_sha256"], failed_seconds=failed["seconds"])
    print("VERIFY", run.run_id, "failed Verify seconds", failed["seconds"], flush=True)
    saved, result, error, audit = None, {}, None, []
    try:
        saved, old, parents = r.history(original)
        require(failed["cost"] == r.accounting(saved, failed["cost"]["prior_recovery_seconds"], failed["seconds"])
                and failed["cost"]["prior_recovery_seconds"] == good["cost"]["prior_recovery_seconds"] + good["seconds"],
                "failed Verify clock")
        require(r.accounting(saved, prior, perf_counter() - START)["replay_left"] >= 0, "replay exhausted")
        st, pop = r.inputs(original, saved)
        require(r.accounting(saved, prior, perf_counter() - START)["replay_left"] >= 0, "replay exhausted")
        result = verify(saved, old, parents, st, pop, audit)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        elapsed = perf_counter() - START
        cost = r.accounting(saved, prior, elapsed) if saved is not None else None
        passed = bool(result) and not error and cost["replay_left"] >= 0
        digest = write("end", passed=passed, start=start, result=result, seconds=elapsed, error=error,
                       cost=cost, estimator_fits=0, trace_audit=audit)
        print(json.dumps(audit), flush=True)
    require(passed, "replay exhausted")
    return dict(mode="verify", passed=True, session=run.run_id, digest=digest, result=result,
                cost=cost, trace_audit=audit, failed_verify_seconds=failed["seconds"])


if __name__ == "__main__":
    output = Path(sys.argv[2])
    require(not output.exists(), "receipt exists")
    with r.no_fits():
        receipt = continuation(sys.argv[1])
    with output.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
