"""PR 47 development replay. Never start a producer, fit, release new outcomes or write a research record."""
import hashlib
import json
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from corrected_stage4 import recovery4b as recovery, verify4b
from feature_research import pr46_figures
from selective5b import __main__ as five, analysis, selective, sources
from standalone5a import __main__ as cells
from .guard import no_fits
from .history import a, b, records, registration, restored, tree

require = a.require
RUN = "c5_20261214_164848"
BASELINES = "c5_20261214_130252"
VERIFY = "c4_20261213_182647"
VERIFY_PIN = "73eaf046de798b46cfddcb3ce9b37eba3b02c601dc298efbce8553a4a0b1ec97"
HAND = "d06f927d092d0c29af1d67454b5e44c4a933a06b6af1c6bae879c790e8659a71"


def pinned(run, name, digest):
    rec = b.read(run, name)
    require(rec["content_sha256"] == digest, name)
    return rec


def commit4(local):
    old = registration(b.REG, b.SHA256)
    changes = restored()
    for stage, files in (("4a", old["files"]), ("3b", old["step4a_files"])):
        changes.update(dict.fromkeys(files))
        inv = tree.code_identity(overrides=changes)
        require([inv["code_sha256"], inv["files"]] == old["trees"][stage], stage)
    base = a.registration()
    require(a.code_check(base)["authenticated"] and a.historical_pins(base)["authenticated"], "Step 4A")
    parents = b.parents(old)
    reg = recovery.registration()
    saved = {}
    previous = None
    require(reg["original"] == b.SHA256 and a._file_sha(b.CLAIM) == reg["claim_sha256"], "original claim")
    for phase in ("plan", "outer", "locks", "frozen", "failure"):
        name = "step4b_" + phase
        rec = pinned(recovery.SOURCE, name, reg["content"][phase])
        require(a._file_sha(recovery.ROOT / recovery.SOURCE / (name + ".json")) == reg["bytes"][phase]
                and rec["registration"] == b.SHA256 and rec["previous"] == previous
                and rec["code"]["head"] == old["base"], name)
        previous = rec["content_sha256"]
        saved[phase] = rec
    require(not saved["failure"]["complete"], "original failure")
    _, latest, failed = recovery.sessions()
    end = pinned(VERIFY, "step4br_verify_end", "48be734b6506a044029977466e8ce348cfd9e4910f2d35492cf44a89bcf09825")
    start = pinned(VERIFY, "step4br_verify_start", end["start"])
    verify_reg = registration(verify4b.REG, VERIFY_PIN)
    require(start["registration"] == end["registration"] == VERIFY_PIN
            and start["prior"] == failed == start["failed_end"] and latest["recover"] == verify4b.RECOVER
            and start["recovery_end"] == verify_reg["recover_end"] and end["passed"] and end["estimator_fits"] == 0
            and end["result"]["authentic"] and end["result"]["replayed"], "Verify chain")
    hand = pinned(verify4b.RECOVER, "step4br_handoff", end["result"]["handoff"])["body"]
    require(hand["operating"] == parents["step4a_handoff"]["dispositions"] and
            all(x["operating"]["policy"] == "full_coverage" for x in hand["operating"].values()), "fallback")
    if local:
        for path, digest in old["archives"].items():
            require(a._file_sha(b.ROOT / path) == digest, path)
        # Authenticates every binary before loading either bundle. No session or claim is opened.
        streams, pop = recovery.inputs(reg, saved)
        require(verify4b.verify(saved, old, parents, streams, pop, []) == end["result"], "fixture")
    return hand


def standalone(local):
    reg = registration(cells.REG, cells.SHA256)
    for path, digest in reg["parents"].items():
        require(tree.file_sha256_lf(b.ROOT / path) == digest, path)
    plan = b.read(BASELINES, "step5a_plan")
    handle = SimpleNamespace(run_id=BASELINES, folder=b.ROOT / BASELINES, code=plan["code"],
                             environment=plan["environment"])
    for field, expected in (("head", reg["base"]), ("tree", reg["tree"]), ("files_sha256_lf", reg["files"])):
        require(plan["code"][field] == expected, "Step 5A " + field)
    rec = cells.read(handle, "handoff")
    body = rec["body"]
    require(rec["content_sha256"] == "0e4b899e051dc37516ee992ae9181531cd67da44953de524688ac7cb451fb73f"
            and plan["claim"] == a._file_sha(cells.CLAIM) and body["plan"] == plan["content_sha256"]
            and set(body["evaluation"]) == set(cells.c.CELLS), "Phase 3 handoff")
    receipt = cells.read(handle, "session_001_end")
    require(receipt["mode"] == "verify" and receipt["passed"] and receipt["handoff"] == rec["content_sha256"],
            "Step 5A verification")
    if local:
        pop = cells.read(handle, "population")
        require(pop["content_sha256"] == body["population"], "Step 5A population")
        z = cells.reopen(handle, "population", pop["archive"])
        # The verified handoff binds all eight evaluations. Only the population is needed for pairing.
        return pd.DataFrame(dict(y=z["y"], fold=z["fold"], eligible=z["eligible"]), index=z["rows"])


def certainty(z, arm, locks):
    """Apply both independent cut vectors directly to the archived confidence channels."""
    d, fold, y = (z[k] for k in (arm + ".native", "fold", "y"))
    for ordering in selective.ORDERINGS:
        family = "F.grid." + ordering
        conf = z[arm + ".conf." + ordering]
        names = z[arm + ".names." + family]
        require(len(set(names)) == len(names) == 100, family)
        for name, counts in zip(names, z[arm + ".counts." + family], strict=True):
            plus, minus = map(Fraction, name.split("@")[1].split("x"))
            action = np.empty_like(d)
            for k in analysis.FOLDS:
                part = fold == k
                grid = locks[str(k)][family]
                pos = grid["positive"][selective.DECILES.index(plus)]["threshold"]
                neg = grid["negative"][selective.DECILES.index(minus)]["threshold"]
                require((pos is not None or plus == 1) and (neg is not None or minus == 1), name)
                action[part] = selective.apply_class(d[part], conf[part], pos or 0., neg or 0.)
            require(np.array_equal(analysis.fold_counts(y, fold, action, d), counts), name)


def check_actions(z, evaluation, locks):
    y, fold = z["y"], z["fold"]
    require(len(np.unique(z["rows"])) == len(y) == 32033 and np.isin(y, [0, 1]).all() and y.sum() == 3697
            and np.bincount(fold).tolist() == evaluation["population"]["folds"], "paired population")
    for arm, section in evaluation["arms"].items():
        certainty(z, arm, locks["arms"][arm])
        native = z[arm + ".native"]
        for name, point in section["policies"].items():
            key = arm + ".actions." + name
            if key not in z:
                continue
            action = z[key]
            require(np.isin(action, [-1, 0, 1]).all(), key)
            family = point["family"]
            i, = np.flatnonzero(z[arm + ".names." + family] == name)
            counts = analysis.fold_counts(y, fold, action, native)
            require(np.array_equal(counts, z[arm + ".counts." + family][i]), key)
            if "folds" in point:
                for field, value in analysis.report(y, fold, action, native).items():
                    if field != "fold_sd":  # SD is authenticated in the seal, recomputed on the original environment.
                        five.exact(key + field, point[field], value)
        for name in ("native", "F.shared.reliability@1.00", "F.shared.margin@1.00"):
            require(np.array_equal(native, z[arm + ".actions." + name]), arm + " full coverage")


def replay_local(reg, locks, e, z, paired):
    # Read identifiers, blocks and labels from the Step 5A seal. No database rebuild or split generation.
    pins = reg["parents"]
    require(paired.index.is_unique and cells.rows_sha256(paired.index) == pins["population"]["rows_sha256"]
            and cells.labels_sha256(paired.index, paired.y) == pins["population"]["labels_sha256"], "training rows")
    tables = sources.upstream_tables()
    accepted = sources.step4a(pins["step4a"])
    result = a.authenticate(sources.C4, data={"tables": tables}, replay=True)
    require(result["passed"] and result["replayed"], str(result["failing"]))
    inp = sources.corrected(accepted, tables)
    earlier = sources.pr45(inp["rows"])
    require(earlier["record"]["content_sha256"] == pins["pr45"]["seal"]
            and earlier["full"]["content_sha256"] == pins["pr45"]["full_coverage"]
            and earlier["pr46"]["handoff"] == pins["pr46"]["handoff"], "prior comparisons")
    five.exact("PR 39", e["historical"]["pr39_recorded"], sources.pr39(pins["pr39"]))
    for field in ("y", "fold"):
        require(np.array_equal(paired.loc[earlier["rows"], field], earlier[field]), "historical " + field)
    inp.update(pr45=earlier, identities=sources.IDENTITIES)
    labels = sources.Labels(paired.index.to_numpy(), paired.y.to_numpy(), paired["fold"].to_numpy())
    paired = paired.loc[paired.eligible]
    labels.release(e["release"])
    y = labels.outer(inp["rows"]).astype(np.int8)
    require(paired.index.is_unique and len(paired) == len(y), "standalone population")
    for key, values in (("rows", inp["rows"]), ("fold", inp["fold"]), ("y", y)):
        require(np.array_equal(values, z[key]), key)
        if key != "rows":
            require(np.array_equal(paired.loc[z["rows"], key], values), "Step 5A " + key)
    for key, col in analysis.systems(inp, y).items():
        stats = analysis.column_statistics(y, z["fold"], col)
        five.exact(key, {k: v for k, v in e["systems"][key].items() if k != "matched"}, stats)
    for arm, section in e["arms"].items():
        source = inp["arms"][arm]
        for key, field in (("native", "d"), ("score", "score"), ("route", "route"), ("conf.margin", "confidence")):
            require(np.array_equal(z[arm + "." + key], source[field]), arm + key)
        require(np.array_equal(z[arm + ".conf.reliability"],
                               selective.reliability_confidence(source["eta"]["primary"])), arm + " reliability")
        policies, counts, actions = analysis.evaluate_arm(inp, locks, arm, y, source["route"])
        five.exact(arm, section["policies"], policies)
        for name, action in actions.items():
            require(np.array_equal(action, z[arm + ".actions." + name]), name)
        for name, count in counts.items():
            family = policies[name]["family"]
            i, = np.flatnonzero(z[arm + ".names." + family] == name)
            require(np.array_equal(count, z[arm + ".counts." + family][i]), name)
        matched = analysis.matched_decisions(inp, locks, arm, actions)
        for field, value in matched.items():
            if field.startswith("member.") or field == "control.d":
                key = arm + "." + field
                require((value is None and key not in z) or
                        (value is not None and np.array_equal(z[key], value)), key)
        primary = {k.split("@")[1]: v for k, v in actions.items() if k.startswith("F.shared.reliability@")}
        five.exact(arm + ".stages", section["stagewise"], analysis.stagewise(y, z["fold"], source, primary))


def read(*, local=False):
    """Portable sealed evidence for display. The Windows gate additionally requires all local parents."""
    with no_fits(), threadpool_limits(limits=1):
        for name, pin, checks in (
            ("temporal_validity", "26de649374387c5cd58a94d9ff1f637d958c2bc63969b63ec7f497638d483e2b",
             [("availability", "checks"), ("predictive", "reproduction"), ("invariance", "chronological")]),
            ("stage3_simplification", "d70330e1d8fa37de5cc7288f80b2d954d510b8579a0619ee8f32f6653e83f033",
             [("fits", "checks")]),
        ):
            historical = records.read_run_record("c5_20261124_223143", name, root=b.ROOT.parent / "pr42")
            require(historical["content_sha256"] == pin, name)
            for key, field in checks:
                require(all(c["passed"] for c in historical[key][field]), name + "." + key)
        pr46_figures.read()
        hand = commit4(local)
        paired = standalone(local)
        reg = registration(five.REG, five.SHA256)
        for path, digest in reg["parents"]["files"].items():
            require(sources.sha_lf(path) == digest, path)
        h = pinned(RUN, "step5b_handoff", HAND)
        claim = json.loads(five.CLAIM.read_text())
        require(h["complete"] and claim == dict(run_id=RUN, registration=five.SHA256, plan=h["records"]["plan"]),
                "Step 5B claim")
        saved = {k: pinned(RUN, "step5b_" + k, digest) for k, digest in h["records"].items()}
        for rec in [h, *saved.values()]:
            require(rec["registration"] == five.SHA256 and rec["code"]["head"] == reg["base"]
                    and rec["code"]["tree"] == reg["tree"] and rec["code"]["files_sha256_lf"] == reg["files"],
                    "Step 5B identity")
        e = saved["evaluation"]
        require(e["release"] == h["records"]["locks"] and saved["plan"]["parents"] == reg["parents"], "release")
        folder = b.ROOT / RUN
        arc = e["archive"]
        require(arc["file"] == five.ARCHIVE and a._file_sha(folder / five.ARCHIVE) == arc["sha256"]
                == h["archive"]["sha256"], "Step 5B archive")
        z = a._arrays_read(folder, five.ARCHIVE, arc["arrays"])
        require(a.land._manifest(z) == arc["arrays"], "array manifest")
        images = {}
        for name, digest in h["figures"]["files"].items():
            data = (folder / five.FIGURES / name).read_bytes()
            require(hashlib.sha256(data).hexdigest() == digest, name)
            images[name] = data
        check_actions(z, e, saved["locks"]["locks"])
        if local:
            replay_local(reg, saved["locks"]["locks"], e, z, paired)
        return e, images, hand["operating"]


if __name__ == "__main__":
    evaluation, figures, operating = read(local=True)
    print(json.dumps(dict(authenticated=HAND, population=evaluation["population"], figures=sorted(figures),
                          operating=operating, fits=0)))
