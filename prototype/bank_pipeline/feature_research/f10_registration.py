"""
PR 44 Step 6A.1. Prospective F10 registration (policy contrasts F10, transfer and advanced).

Binds the exact rows, labels, producer folds, Stage 3 streams, router deferrals, locked PR 43
Stage 4 controls, comparison definitions, transfer trigger and cost bounds before any F10
comparison exists. Nothing here passes a PR 44 Stage 3 stream through Stage 4.

``register`` runs on Windows, where the pinned Step 2A artifacts and the local PR 43 nested
scores live. ``read`` re-derives every binding from authenticated sources and rejects any stale
fingerprint; ``read(..., compatibility=True)`` also repeats the Windows-only checks.
"""
import argparse
from datetime import datetime

import numpy as np
import pandas as pd

from feature_research import research_records as records, router_outer, stage3_optimization as s3
from feature_research import stage3_r5 as r5, stage4_holdout, stage4_nested as nested, stage4_policy
from feature_research import upstream_baselines as baselines, upstream_registration as registration
from feature_research import voter_diagnostics as voters
from feature_research.training_side import draw_training_side
from glass_pipeline.glass_router.pipeline import fold_fingerprint
from shared.pinned_artifacts import sha256_file
from shared.stage3.data import FoldPlan
from upstream_regeneration.records import file_sha256_lf

NAME = "f10_registration"
ROOT = registration.ROOT
PR43 = nested.LOGS
NOTEBOOK = registration.NOTEBOOK
PROTOCOL = {"id": "pr44.f10", "version": "1.0.0"}
SOURCES = {  # name: (run id, record, content SHA-256, root)
    "receipt": ("c2_20261128_103601", "upstream_registration",
                "cbff3028a7a89e22778ccc61de1d1641670665502556a15c07ef3736731f58c1", ROOT),
    "baseline": ("c2_20261128_100705", "upstream_baselines",
                 "2d672becfba63f6d100911d3463855675da8eb232060fdcd6aad922d25c5f32f", ROOT),
    "stage3": ("c4_20261129_110110", "stage3_optimization",
               "ef6c32ad8504ca582176e9a2c6eb6a4c7dd26a914767f1aaa926cdb45094b4f8", ROOT),
    "finalists": ("c4_20261129_110110", "stage3_finalists",
                  "0925b593e2df936ed68abe3a3220c1ac098af885ccae28f9058fd5e6f0898c1e", ROOT),
    "plan": ("c4_20261129_110110", "optimization_plan",
             "4a4eb68de97799030614bf3ac284b3c66e7e6c70ce4da18fbde526709594c115", ROOT),
    "routers": ("c5_20261129_203014", "router_outer",
                "b2c891d3cce8eafec89235a0e26765d4ec1fb1d4d11832fc8c91b0e0b072ec3f", ROOT),
    "rules": ("c5_20261129_224417", "router_rule_evidence",
              "338e7424020c0df8a9f8a594eea3ed5d5137fb0cdd876e0f7b9614ea4c7075e6", ROOT),
    "nested": (voters.NESTED, "nested_references",
               "85db12425eb5ddbdb9a3d6df307d4d4d7cc63a8ea82976fda6804e68e756386e", PR43),
    "split": (*baselines.HOLDOUTS["blackbox"][:1], "holdout_blackbox", baselines.HOLDOUTS["blackbox"][1], PR43),
    "expansion": ("c5_20261126_104317", "simulated_decision",
                  "0b5d0ef0a0613775d5e47198aaba830070041c1796a24ebd81b4b15d062d97b4", PR43),
}
POPULATION = {"train_rows": 32950, "train_positives": 3712, "train_label_fingerprint": "b984d2a50527",
              "stage1_fold_fingerprint": "e4da0b4442f71ecf", "shared_fold_fingerprint": "8aea082fcaf371b7",
              "router_split_fingerprint": "fc3e73a5ef91aea4", "stage_io_split_fingerprint": "d6cddadc3439"}
# Audit S7: completed partitions of the removed Step 4B.2 attempt; its rerun is the accepted run.
INTERRUPTED = {"run_id": "c4_20261129_102027", "completed_partitions": 2, "rerun": SOURCES["stage3"][0]}
ROLES = {  # Stage 3 XGBoost streams on the black-box upstream; Stage 4 consumes ``calibrated``
    "frozen": {"calibrated": "XGB_historical_calibrated", "raw": "XGB_historical_raw"},
    "matched_reference": {"calibrated": "XGB_calibrated_ref", "raw": "XGB_raw_ref", "cut": "XGB_cut_ref",
                        "flag": "XGB_flag_ref", "margin": "XGB_margin_ref"},
    "candidate": {"calibrated": "XGB_calibrated_new", "raw": "XGB_raw_new", "cut": "XGB_cut_new",
                  "flag": "XGB_flag_new", "margin": "XGB_margin_new"},
}
COMPANION_ARRAYS = ("row_id", "y", "fold", "XGB_deferred", "XGB_upstream")
PRODUCER_CODE = ("feature_research/holdout_producers.py", "feature_research/stage4_holdout.py")
FILES = tuple(dict.fromkeys((
    "feature_research/f10_registration.py", *s3.FILES, *router_outer.FILES, *nested.CODE_FILES,
    "feature_research/voter_diagnostics.py", "feature_research/stage4_holdout.py",
    "feature_research/holdout_producers.py", "feature_research/upstream_baselines.py",
    "stage1_calibration/evidence.py")))
ABSENT = "<absent>"


# ----------------------------------------------------------------------
# helpers registered for Step 6A.2
# ----------------------------------------------------------------------
def substitute(table, row_id, calibrated):
    """Fixed companions: replace only ``stage3_proba``, the Stage 3 input both arbiters consume."""
    p = np.asarray(calibrated, dtype=float)
    if not np.array_equal(table.index.to_numpy(), np.asarray(row_id)) or p.shape != (len(table),):
        raise ValueError("Substituted stream is not aligned with the frozen Step 2A rows")
    if not (np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()):
        raise ValueError("Substituted Stage 3 stream is not a probability on every row")
    return table.assign(stage3_proba=p)


def saturation(y, p):
    """Exact boundary probabilities, reported separately; wrong-label ones dominate log-loss."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    zero, one = p == 0, p == 1
    return {"exact_zero": int(zero.sum()), "exact_one": int(one.sum()),
            "wrong_label_zero": int((zero & (y == 1)).sum()), "wrong_label_one": int((one & (y == 0)).sum())}


def transfer_trigger(deltas):
    """PR 43 thresholds and inclusive boundary (``stage4_holdout.trigger``) on F10 movements."""
    arms = {name: {"paired": {"upstream": {"delta": d}}} for name, d in deltas.items()}
    return stage4_holdout.trigger(arms, retained=False, missing=False)


def _differences(stored, observed, path):
    if isinstance(stored, dict) and isinstance(observed, dict):
        for k in sorted(set(stored) | set(observed)):
            yield from _differences(stored.get(k, ABSENT), observed.get(k, ABSENT), f"{path}.{k}")
    elif isinstance(stored, list) and isinstance(observed, list) and len(stored) == len(observed):
        for i, (a, b) in enumerate(zip(stored, observed)):
            yield from _differences(a, b, f"{path}[{i}]")
    elif stored != observed:
        yield path


def require_same(stored, observed, label):
    """Reject a stale binding and name every differing path."""
    bad = list(_differences(records._canonical(stored), records._canonical(observed), label))
    if bad:
        raise ValueError(f"Stale or changed F10 binding ({len(bad)}): {bad[:8]}")


def _record(name):
    run_id, record, digest, root = SOURCES[name]
    rec = records.read_run_record(run_id, record, root=root)
    if rec["content_sha256"] != digest:
        raise ValueError(f"{run_id}/{record}: content differs from the accepted record")
    return rec


def _folder(name):
    """Source runs resolve through their own bound roots, never the registration output root."""
    return SOURCES[name][3] / SOURCES[name][0]


def _population(mask, y):
    mask, y = np.asarray(mask, dtype=bool), np.asarray(y)
    rows, positives = int(mask.sum()), int(y[mask].sum())
    return {"rows": rows, "positives": positives, "negatives": rows - positives,
            "prevalence": positives / rows if rows else None, "mask_sha256": nested._array_digest(mask)}


# ----------------------------------------------------------------------
# authenticated sources and stream inventory (no Stage 4 scoring)
# ----------------------------------------------------------------------
def sources():
    recs = {name: _record(name) for name in SOURCES}
    receipt, stage3, routers = recs["receipt"], recs["stage3"], recs["routers"]
    checks = {
        "PR 44 policy": receipt["policy"]["digest"] == registration.DIGEST and bool(registration.policy()),
        "PR 43 Stage 4 policy v1": receipt["stage4_policy_sha256"] == stage4_policy.POLICY_SHA256
                                   == recs["nested"]["inputs"]["policy"]["canonical_sha256"]
                                   == recs["expansion"]["policy"] and bool(stage4_policy.load_policy()),
        "Commit 2 baseline": receipt["baseline"]["run_id"] == SOURCES["baseline"][0]
                             and receipt["baseline"]["content_sha256"] == SOURCES["baseline"][2],
        "Step 2A tables": receipt["baseline"]["tables_sha256"] == recs["baseline"]["tables_sha256"]
                          == recs["nested"]["inputs"]["tables_sha256"],
        "population": all(recs["baseline"]["population"][k] == v for k, v in POPULATION.items()),
        "Stage 3 dispositions": {a: (e["verdict"], e["disposition"]) for a, e in stage3["endpoints"].items()}
                                == {"EBM": ("inconclusive", "retain reference"), "XGB": ("comparable", "shortlist")},
        "shared contract deferred": stage3["shared_contract"]["disposition"] == "defer shared revision",
        "XGB settings unrevised": all(lock["XGB"]["choice"] == "control" for lock in recs["finalists"]["locks"]),
        "Stage 3 lineage": stage3["finalists"] == SOURCES["finalists"][2] and stage3["plan"] == SOURCES["plan"][2],
        "routers retained": routers["production"] is None and {a: {p: e["disposition"] for p, e in s["endpoints"].items()}
                            for a, s in routers["summaries"].items()} == {"glass": {"pass1": "comparable", "pass2": "comparable"},
                                                                          "blackbox": {"pass1": "rejected", "pass2": "rejected"}},
        "no symbolic transfer": recs["rules"]["evidence"]["transfer"]["eligible"] is False,
        "simulated split lineage": recs["expansion"]["blackbox_sha"] == SOURCES["split"][2],
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"F10 sources not verified: {failed}")
    return {"records": {name: {"run_id": run, "record": rec, "content_sha256": digest}
                        for name, (run, rec, digest, _) in SOURCES.items()},
            "policies": {"pr44": registration.DIGEST, "pr43_stage4_v1": stage4_policy.POLICY_SHA256},
            "checks": sorted(checks)}


def _stage3_archive(stage3, y):
    folder = _folder("stage3")
    for filename, digest in stage3["archives"].items():
        if sha256_file(folder / filename) != digest:
            raise ValueError(f"Changed Stage 3 archive: {filename}")
    with np.load(folder / "stage3_outer_oof.npz", allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    fold = FoldPlan.build(y, 5, 42).fold_id
    if ({k: nested._array_digest(v) for k, v in a.items()} != stage3["streams"]
            or not np.array_equal(a["row_id"], y.index) or not np.array_equal(a["y"], y)
            or not np.array_equal(a["fold"], fold) or fold_fingerprint(fold) != POPULATION["shared_fold_fingerprint"]):
        raise ValueError("Stage 3 stream rows, labels, folds or arrays differ from the accepted record")
    return a


def inventory(train):
    """Stream, score-space, cut, population and locked-control identities. No comparison."""
    if any(train.identities[k] != v for k, v in POPULATION.items()):
        raise ValueError("Training population differs from Commit 2")
    y = train.y_train
    stage3, finalists, plan = (_record(n) for n in ("stage3", "finalists", "plan"))
    base = _record("baseline")
    pr39 = baselines.inputs.baseline_records.require_passed(base["upstream_run"], "run_record")["evidence"]
    hist3, mlp = pr39["stage3"]["stage3.xgb"], pr39["stage1"]["stage1.mlp"]
    a = _stage3_archive(stage3, y)
    contracts = r5.contracts()
    frozen = {"producer": "PR 39 accepted Stage 3 XGBoost OOF (Step 2A stage3_proba, stage3_raw)",
              "producer_folds": hist3["fold_fingerprint"], "contract_sha256": contracts["baseline"]["ordered_sha256"],
              "calibration": hist3["calibration"], "cut": hist3["threshold"],
              "cut_space": "raw; one global F2 cut selected on all PR 39 OOF rows"}
    spaces = {}
    for k in range(5):
        at, lock = a["fold"] == k, finalists["locks"][k]["XGB"]
        if lock["contract"]["ordered_sha256"] != contracts["jed_alone"]["ordered_sha256"]:
            raise ValueError("Candidate contract is not the registered jed_alone revision")
        spaces[str(k)] = {"frozen": frozen}
        for side, role in (("ref", "matched_reference"), ("new", "candidate")):
            meta, = [m for m in stage3["outer"] if (m["arm"], m["fold"], m["side"]) == ("XGB", k, side)]
            raw, cal, cut, flag, margin = (a[ROLES[role][f]][at] for f in ("raw", "calibrated", "cut", "flag", "margin"))
            if not (np.all(cut == meta["cut"]) and np.array_equal(flag, raw >= cut) and np.array_equal(margin, raw - cut)
                    and np.isfinite(raw).all() and np.isfinite(cal).all() and ((cal >= 0) & (cal <= 1)).all()
                    and (meta["gate"] or np.array_equal(cal, raw))):
                raise ValueError(f"Fold {k} {role}: cut, flag, margin or probability semantics differ")
            weighting = "balanced" if side == "ref" else lock["weighting"]
            spaces[str(k)][role] = {
                "contract_sha256": contracts["baseline" if side == "ref" else "jed_alone"]["ordered_sha256"],
                "settings": "accepted PR 39 XGBoost parameters" if side == "ref" else f"finalist {lock['choice']}",
                "training_weights": {"balanced": "fitting-local balanced class weights",
                                     "unweighted": "unit weights"}[weighting],
                "calibration": "isotonic on the fitting pool's three-fold inner OOF scores" if meta["gate"]
                               else "identity: inner OOF ECE gate not triggered (calibrated equals raw)",
                "cut": meta["cut"], "cut_space": "raw; fold-local F2 cut on the fitting pool's inner OOF scores",
                "calibration_sha256": meta["calibration_sha"], "fit_ids": meta["fit_ids"], "eval_ids": meta["eval_ids"]}
    routes, labels = _router_streams(a["row_id"], y)
    populations = {"all_rows": _population(np.ones(len(y), bool), y), "common_frozen_deferral": {}, "actual_router_deferral": {}}
    for arm, key, router in (("blackbox", "XGB_deferred", "PR 35 RF"), ("glass", "EBM_deferred", "unrestricted GLASS")):
        actual = routes[arm] == "uncertain"
        populations["common_frozen_deferral"][arm] = {**_population(a[key], y), "router": f"{router}, PR 38/39 cross-fit (Step 2A)"}
        populations["actual_router_deferral"][arm] = {**_population(actual, y), "router": f"{router}, Step 5B.1 outer refit",
                                                      "equals_frozen": bool(np.array_equal(actual, a[key]))}
    return {
        "rows": {"row_ids_sha256": nested._array_digest(a["row_id"]), "labels_sha256": nested._array_digest(a["y"]),
                 "shared_folds_sha256": nested._array_digest(a["fold"]), "population": POPULATION},
        "stage3_streams": {"run_id": SOURCES["stage3"][0], "archive": "stage3_outer_oof.npz",
                           "archive_sha256": stage3["archives"]["stage3_outer_oof.npz"],
                           "roles": {role: {f: {"array": key, "sha256": stage3["streams"][key]} for f, key in fields.items()}
                                     for role, fields in ROLES.items()},
                           "companions": {key: stage3["streams"][key] for key in COMPANION_ARRAYS},
                           "coverage": "all 32,950 rows; finite probabilities in [0, 1] for every role",
                           "score_spaces": spaces},
        "stage1_companion": {"role": "stage1.mlp", "producer_folds": mlp["fold_fingerprint"], "threshold": mlp["threshold"],
                             "flag": "XGB_upstream = Step 2A stage1_proba >= threshold"},
        "routers": {"run_id": SOURCES["routers"][0], "labels_sha256": labels,
                    "routes_sha256": {arm: nested._array_digest(r.astype(str)) for arm, r in routes.items()}},
        "populations": populations,
        "stage4_controls": stage4_controls(_record("nested")),
        "transfer_control": transfer_control(),
    }


def _router_streams(row_id, y):
    rec, folder = _record("routers"), _folder("routers")
    if sha256_file(folder / "outer_labels.npz") != rec["labels"]:
        raise ValueError("Changed router label archive")
    with np.load(folder / "outer_labels.npz", allow_pickle=False) as z:
        if not (np.array_equal(z["row"], row_id) and np.array_equal(z["y"], y)):
            raise ValueError("Router labels differ from the Stage 3 rows")
    routes = {}
    for arm in ("glass", "blackbox"):
        parts = []
        for k in range(5):
            fit = records.read_run_record(SOURCES["routers"][0], f"outer_{arm}{k}_fit", root=SOURCES["routers"][3])
            path = folder / f"outer_{arm}{k}.npz"
            if sha256_file(path) != fit["streams"]:
                raise ValueError(f"Changed router stream: {path.name}")
            with np.load(path, allow_pickle=False) as z:
                parts.append(pd.Series(z["route"], index=z["row"]))
        s = pd.concat(parts)
        if not s.index.is_unique or set(s.index) != set(row_id):
            raise ValueError(f"{arm}: router streams do not cover each row once")
        routes[arm] = s.loc[row_id].to_numpy()
    return routes, rec["labels"]


def stage4_controls(nest):
    """Locked PR 43 nested controls on the black-box upstream (registered rule, shared outer folds)."""
    bb, arrays = nest["procedures"]["blackbox"], nest["predictions"]["arrays"]
    formula, meta = bb["glass_formula"], bb["meta_xgb"]
    rules = {name: proc["rules"]["registered"]["folds"] for name, proc in (("formula", formula), ("meta", meta))}
    if (nest["design"]["outer"]["fingerprint"] != POPULATION["shared_fold_fingerprint"]
            or not all(all(r["feasible"]) and len(r["cut"]) == 5 for r in rules.values())):
        raise ValueError("PR 43 locked controls are incomplete or use other outer folds")
    return {
        "rule": "registered (PR 43 policy v1 operating cut)",
        "outer_fingerprint": nest["design"]["outer"]["fingerprint"],
        "glass_formula": {"configuration": formula["configuration"], "deferral_cut": rules["formula"]["cut"],
                          "stored": {c: arrays[f"blackbox.glass_formula.outer.{c}"]["sha256"]
                                     for c in ("ranking", "decision", "confidence")}},
        "meta_xgb": {"candidates": meta["candidates"], "chosen": [c["candidate"] for c in meta["configuration"]],
                     "class_threshold": rules["meta"]["threshold"], "deferral_cut": rules["meta"]["cut"],
                     "stored": {"ranking": arrays["blackbox.meta_xgb.outer.ranking"]["sha256"]}},
    }


# ----------------------------------------------------------------------
# Windows-only compatibility checks (pinned Step 2A tables, local PR 43 scores)
# ----------------------------------------------------------------------
def reproduce_formula(table, outer, controls, stored):
    """Re-apply each stored fold configuration to frozen rows. Zero fits; must be exact."""
    arm, out = nested.Formula(), {c: np.full(len(table), np.nan) for c in ("ranking", "decision", "confidence")}
    for k, fitted in enumerate(controls["configuration"]):
        at = outer == k
        score = arm.score(fitted, table[at])
        for c in out:
            out[c][at] = score[c].to_numpy(dtype=float)
    diff = max(float(np.max(np.abs(out[c] - np.asarray(stored[c], dtype=float)))) for c in out)
    return {"exact": diff == 0.0, "max_abs_difference": diff, "fits": 0}


def meta_control(table, outer, controls, stored, proposals=None):
    """
    D1: re-create each locked fold model from its stored proposal on frozen inputs. Returns the summary
    and, only after exact reproduction, the fold models (Step 6A.2 scores substitutions with them).
    A Meta-specific failure makes Meta-XGBoost unavailable; the formula comparison proceeds.
    """
    fits, models, out = 0, [], np.full(len(table), np.nan)

    def unavailable(reason, diff=None):
        return {"available": False, "reason": reason, "max_abs_difference": diff, "fits": fits}, None
    try:
        proposals = proposals or nested.draw_proposals(nested.MetaXGBEstimator(random_state=42, n_jobs=1))[0]
        if records._canonical(proposals) != controls["candidates"]:
            return unavailable("PR 43 proposal sequence did not reproduce")
        arm = nested.MetaXGB(proposals)
        for k, i in enumerate(controls["chosen"]):
            at = outer == k
            fits += 1
            models.append(arm.fit(proposals[i], table[~at]))
            out[at] = arm.score(models[-1], table[at]).ranking.to_numpy()
    except Exception as exc:  # registered: a failed re-creation is recorded, never retried
        return unavailable(f"{type(exc).__name__}: {exc}")
    diff = float(np.max(np.abs(out - np.asarray(stored, dtype=float))))
    if diff != 0.0:
        return unavailable("stored outer scores did not reproduce exactly", diff)
    return {"available": True, "reason": None, "max_abs_difference": diff, "fits": fits}, models


def check_compatibility(train, inv, *, meta=True):
    """
    Authenticate the parents in full and prove the locked Stage 4 controls apply unchanged. Only
    registration re-creates Meta-XGBoost (``meta=True``); verification repeats the zero-fit checks.
    """
    s3.read(SOURCES["stage3"][0])            # frozen tables, deferrals, Stage 1 flags, locks, endpoints
    router_outer.read(SOURCES["routers"][0])  # router streams, obligations and accounting
    tables, _, _, _, reference, arrays, outer, _ = voters.verified_tables()  # digest-checked PR 43 scores
    if reference["content_sha256"] != SOURCES["nested"][2]:
        raise ValueError("Verified PR 43 scores belong to another nested record")
    table, y = tables["blackbox"], train.y_train
    stage3 = _record("stage3")
    a = _stage3_archive(stage3, y)
    routes, _ = _router_streams(a["row_id"], y)
    checks = {
        "row order": table.index.equals(y.index), "labels": table.y.equals(y),
        "Stage 1 ten-fold producers": fold_fingerprint(table.stage1_fold) == POPULATION["stage1_fold_fingerprint"],
        "Stage 2/3 five-fold producers": fold_fingerprint(table.stage2_fold) == fold_fingerprint(table.stage3_fold)
                                         == fold_fingerprint(outer) == POPULATION["shared_fold_fingerprint"],
        "frozen Stage 3 stream": np.array_equal(table.stage3_proba, a["XGB_historical_calibrated"])
                                 and np.array_equal(table.stage3_raw, a["XGB_historical_raw"]),
        "frozen deferral": np.array_equal(table.route.eq("uncertain"), a["XGB_deferred"]),
        "Stage 1 companion flag": np.array_equal(table.stage1_proba >= inv["stage1_companion"]["threshold"], a["XGB_upstream"]),
    }
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"F10 compatibility failed: {failed}")
    controls = inv["stage4_controls"]
    stored = {c: arrays[f"blackbox.glass_formula.outer.{c}"] for c in ("ranking", "decision", "confidence")}
    formula = reproduce_formula(table, outer, controls["glass_formula"], stored)
    if not formula["exact"]:
        raise ValueError("The locked PR 43 formula control did not reproduce; F10 cannot proceed")
    archives = baselines._inventory(y.index, reference)["pr43_archives"]["holdout_blackbox"]
    result = {
        "checks": sorted(checks),
        "router_states_equal_frozen": bool(np.array_equal(routes["blackbox"], table.route.to_numpy())),
        "router_values_equal_frozen": {c: bool(np.array_equal(_router_column(c, a["row_id"]), table[c].to_numpy()))
                                       for c in ("router_score", "router_confidence", "router_base_rate")},
        "glass_formula": formula,
        "simulated_split_archives": archives,
    }
    if meta:
        result["meta_xgb"] = meta_control(table, outer, controls["meta_xgb"], arrays["blackbox.meta_xgb.outer.ranking"])[0]
    return result


def _router_column(column, row_id):
    folder = _folder("routers")
    parts = []
    for k in range(5):
        with np.load(folder / f"outer_blackbox{k}.npz", allow_pickle=False) as z:
            parts.append(pd.Series(z[column], index=z["row"]))
    return pd.concat(parts).loc[row_id].to_numpy()


# ----------------------------------------------------------------------
# accounting and the registered protocol
# ----------------------------------------------------------------------
def accounting(meta_fits):
    """``meta_fits``: Meta-XGBoost re-creations performed by the registration execution (D1)."""
    stage3, plan, routers = (_record(n) for n in ("stage3", "plan", "routers"))
    budgets = registration.policy()["budgets"]
    stamp = lambda run: datetime.strptime(run[3:], "%Y%m%d_%H%M%S")  # noqa: E731
    stage3_bounds = {}
    for arm in ("EBM", "XGB"):
        per = plan["screening_fits"][arm] // 5
        completed = stage3["cost"][arm]["cumulative"]
        lower = completed + INTERRUPTED["completed_partitions"] * per
        stage3_bounds[arm] = {"completed_receipts": completed, "lower_bound": lower, "upper_bound": lower + per,
                              "per_partition_allocation": per, "cap": budgets[arm]["cap"],
                              "conservative_remaining": budgets[arm]["cap"] - lower - per,
                              "recorded_seconds": stage3["cost"][arm]["cumulative_seconds"],
                              "hours_max": budgets[arm]["hours_max"]}
    control = transfer_control()
    return {
        "stage3": stage3_bounds,
        "interrupted": {**INTERRUPTED, "elapsed_upper_bound_seconds":
                        (stamp(INTERRUPTED["rerun"]) - stamp(INTERRUPTED["run_id"])).total_seconds(),
                        "basis": "Audit S7. Bounds from the authenticated per-partition screening allocation; "
                                 "the partial partition's exact expenditure is unknown. Accepted records unchanged."},
        "routers": routers["cumulative"],
        "f10": {"producer_fits": 0,
                "stage4_reproduction": {
                    "this_execution": meta_fits, "cumulative": meta_fits, "verification": 0,
                    "step_6a2": "one meta_control execution re-creates the five fold models to score the substitutions "
                                "and must reproduce the stored scores again; its record adds those fits to this total",
                    "charged_to": "Stage 4 reproduction only; not producer fits and not the transfer allocation"},
                "formula_fits": 0},
        "transfer": {"cap": budgets["transfer"]["cap"], "hours_max": budgets["transfer"]["hours_max"], "used": 0,
                     "conditional_allocation": {**control["allocation"], "total": sum(control["allocation"].values())},
                     "estimated_seconds": control["matched_control"]["stage3_seconds"] * len(control["allocation"]),
                     "basis": "PR 43 Stage 3 producer ledger (five fold producers x 6 base fits + one full refit); "
                              "reference reproduction applies while the PR 43 producer code differs"},
    }


def transfer_control():
    """D3: the fixed-configuration simulated-split producer, its comparisons and its matched PR 43 control."""
    split, contracts = _record("split"), r5.contracts()
    settings, ledger = split["settings"], split["ledger"]["stage3"]
    fits = sum(e["base_fits"] for e in ledger)
    if split["arm"] != "blackbox" or settings["features"] != contracts["baseline"]["features"] or fits != 31:
        raise ValueError("PR 43 black-box Stage 3 control differs from the registered baseline producer")
    code = {f: split["code"]["files_sha256_lf"].get(f) == file_sha256_lf(records.BANK_ROOT / f) for f in PRODUCER_CODE}
    return {
        "identity": "Development diagnostic of the shared jed_alone contract under one fixed configuration. It does not "
                    "reproduce the fold-dependent PR 44 shortlist (fitting-local balanced weights, fold-4 unit weights, "
                    "fold-local calibration gates and cuts); its results are not shortlist results.",
        "configuration": {
            "features": contracts["jed_alone"]["ordered_sha256"], "parameters": settings["stage3"],
            "calibration": settings["calibration"],
            "weights": "BalancedWeights.balanced on all 26,360 fitting rows, sliced to each producer's rows "
                       "(Stage3Block.build), as in the PR 43 control",
            "selection": "none on the split: features, parameters, weights and calibration are fixed before fitting; "
                         "Stage 4 consumes stage3_proba, so no Stage 3 cut is chosen",
            "path": "holdout_producers.Producers.stage3 through stage4_holdout assembly: five fold producers (one model "
                    "and five calibration subfits each) and one full refit calibrated on the fold OOF scores"},
        "comparisons": {
            "T1_transfer": "registered: candidate full refit versus candidate fold average on the same 6,590 rows at "
                           "PR 43 locked actions, PR 43 Stage 1 and router producers unchanged",
            "T2_matched_control": "descriptive: candidate versus the baseline producer for the full and fold-average "
                                  "streams separately, and the difference between their transfer shifts"},
        "matched_control": {
            "run_id": SOURCES["split"][0], "features": contracts["baseline"]["ordered_sha256"],
            "parameters_calibration_weights": "identical to transfer_control.configuration", "stage3_base_fits": fits,
            "stage3_seconds": sum(e["seconds"] for e in ledger), "producer_code_matches_current": code,
            "requirement": "stored PR 43 baseline streams are the control" if all(code.values()) else
                           "PR 43 producer code differs from the current files and is not recoverable from Git. Before "
                           "any candidate fit, rerun the baseline producers on the current path. Exact reproduction of "
                           "the stored PR 43 scores keeps them as the control; otherwise the reproduced streams are the "
                           "control and the discrepancy is reported."},
        "allocation": {"reference_reproduction": 0 if all(code.values()) else fits, "candidate": fits},
    }


def protocol():
    pr44, pr43 = registration.policy(), stage4_policy.load_policy()
    contrasts = {c["id"]: c for c in pr44["contrasts"]}
    return {
        **PROTOCOL,
        "policy": {"pr44": registration.DIGEST, "pr43_stage4_v1": stage4_policy.POLICY_SHA256,
                   "contrasts": {k: contrasts[k] for k in ("F10", "transfer", "advanced")},
                   "system": pr44["system"], "diagnostic_rule": pr44["rules"]["diagnostic"]},
        "claim": "Descriptive development evidence at locked PR 43 actions on the 32,950 training rows. Conditional on "
                 "historical producer fits whose labels include other evaluation rows. Cannot confer adoption.",
        "roles": {"descriptive": "every F10 contrast, interval, classification, transition, vote and margin summary",
                  "registered_gates": ["D1 Meta-XGBoost availability (exact re-creation or unavailable)",
                                       "transfer trigger (crossing recorded; fitting needs a costed, approved decision)"],
                  "not_decided_here": "adoption of any stream, contract, calibration remedy or Stage 4 setting (PR 45)"},
        "scope": {
            "upstream": "blackbox",
            "substituted": "Stage 3 XGBoost calibrated probability (Step 2A stage3_proba), the only Stage 3 input of "
                           "both locked arbiters",
            "shortlist": "Stage 3 XGBoost candidate (stage3_optimization 'comparable', 'shortlist')",
            "individual_equals_combined": "Stage 1 and both routers retain their references and the EBM candidate is "
                                          "not shortlisted, so the combined eligible shortlist is the same single "
                                          "substitution; it is evaluated once and reported under both headings.",
            "excluded": {"glass": "no shortlisted stream; every GLASS-upstream F10 contrast is structurally zero",
                         "EBM candidate": "disposition retain reference (inconclusive)",
                         "normalized_margins": "GLASS upstream only (policy system)"},
            "shared_contract": "The candidate carries jed_alone while the shared revision is deferred. Conditional "
                               "research comparison only; it cannot authorize an asymmetric production contract or "
                               "override the shared-contract requirement.",
        },
        "comparisons": {
            "C1_producer_drift": {"reference": "frozen", "candidate": "matched_reference",
                               "purpose": "producer-refit drift on the accepted contract",
                               "residual": ["fitting-local balanced class weights versus PR 39 production weights",
                                            "outer isotonic maps on three-fold inner OOF versus PR 39 all-row OOF",
                                            "fold-local F2 cuts versus the PR 39 global 0.5 cut (Stage 3 flags only)"]},
            "C2_shortlisted_procedure": {"reference": "matched_reference", "candidate": "candidate",
                                         "purpose": "effect of the shortlisted procedure",
                                         "residual": ["jed_alone ordered contract replaces decay_x_density",
                                                      "fold-4 weighting lock unweighted with the calibration gate off; "
                                                      "audit S1c attributes that lock to one saturated row",
                                                      "accepted hyperparameters in every fold (no revision)"]},
            "C3_total": {"reference": "frozen", "candidate": "candidate",
                         "purpose": "total change relative to the historical baseline (policy F10 control)",
                         "residual": ["mean differences are additive (C3 = C1 + C2); flip counts are not"]},
            "orientation": "benefit = reference minus candidate (policy rules.diagnostic)",
            "companions": "Stage 1 flags and probabilities, router routes, scores, confidences and base rates stay "
                          "the frozen Step 2A columns in every comparison; only stage3_proba changes (substitute).",
        },
        "stage4": {
            "locked_actions": "Per shared outer fold k, the PR 43 nested fold-k registered-rule control applied "
                              "unchanged to the substituted fold-k rows. No refit of voter cuts, weights, class "
                              "thresholds, deferral cuts or Stage 4 models to any PR 44 stream.",
            "glass_formula": "original GLASS formula; stored voter cuts, hybrid weights and deferral cuts",
            "meta_xgb": "raw searched Meta-XGBoost (F2-at-0.5 proposal, class threshold 0.5, stored deferral cut). "
                        "D1 (meta_control): fold models are re-created from the stored proposals on frozen inputs and "
                        "used only if every stored outer score reproduces exactly. A changed proposal sequence, a "
                        "failed re-creation or an inexact score makes Meta unavailable without blocking the formula. "
                        "Verification never refits; Step 6A.2 re-creates and re-checks once, with its fits recorded.",
        },
        "populations": {
            "order": ["all_rows", "common_frozen_deferral", "actual_router_deferral"],
            "whole_system": "all_rows",
            "actual_router_deferral": "evaluated separately only if its mask differs from the common frozen mask; "
                                      "otherwise the common results are reused with the equality recorded",
            "report": ["rows", "positives", "negatives", "prevalence", "router", "Stage 3 producer", "mask SHA-256",
                       "prediction coverage"],
        },
        "metrics": {
            "policy": {"cost": pr43["cost"], "coverage": {k: pr43["coverage"][k] for k in
                                                          ("grid", "min_total", "min_each_class", "min_retained_each_class")},
                       "quantities": ["loss", "loss at defer 0.10 and 0.50 on the same actions", "coverage",
                                      "positive and negative retention", "effective recall", "retained prevalence",
                                      "retained F2 (descriptive)", "partial AURC (fold-weighted)",
                                      "exact matched risk at each grid level (unavailable with brackets when ties "
                                      "prevent the common count)", "per-fold class-floor compliance (descriptive)"],
                       "implementation": "stage4_nested._outcome, risk_curve, matched_risks, partial_aurc"},
            "transitions": ["gross class-decision flips by class", "gross retention flips by direction and class",
                            "net changes", "router transitions (zero by construction; verified)"],
            "voters": "voter_diagnostics.vote_counts on formula voter flags per stream: lr = stage1_proba >= fold lr cut, "
                      "stage3 = stage3_proba >= fold Stage 3 voter cut, router = 1 on Pass 2, 0 on Pass 1, absent when "
                      "deferred. Absent votes are excluded, never counted incorrect. Agreement and sole-correct counts "
                      "describe complementarity, not removal effects.",
            "margins": {"formula": "meta_arbiter signed voter contributions and confidence relative to the fold "
                                   "deferral cut (common calibrated scale)",
                        "meta_xgb": "p - 0.5 in Meta raw balanced-weight probability space",
                        "stage3_producer": "raw - cut per fold and per stream only; never pooled across folds or "
                                           "streams (weighting and calibration differ, e.g. fold-4 candidate)",
                        "companions": "router confidence and RF band scores are fixed inputs, not calibrated posteriors"},
            "stage3": {"populations": "common frozen deferral first, then actual router deferral if different",
                       "quantities": ["calibrated log-loss (registered machine-epsilon clipping)", "raw log-loss",
                                      "Brier", "ECE", "AP", "ROC-AUC", "Stage 3 producer flag transitions"],
                       "identity": "C2 on the common frozen deferral must reproduce the accepted stage3_optimization "
                                   "XGB benefit exactly"},
            "saturation": {"report": ["exact 0 and exact 1 counts separately per stream and population",
                                      "wrong-label exact 0 and 1 counts", "their summed contribution to each log-loss "
                                      "contrast under the registered convention", "top-ten per-row contributions and "
                                      "their share of each net log-loss and policy-loss contrast"],
                           "separation": "calibration-scale effects (log-loss, Brier, ECE) beside ranking (AP, ROC-AUC), "
                                         "flags, decisions and retention",
                           "rules": "Saturated rows stay in every registered evaluation. No new clipping constant or "
                                    "bounded calibrator. Any exclusion is a separately labelled exploratory sensitivity "
                                    "outside every disposition. A calibration remedy is a PR 45 decision."},
        },
        "uncertainty": {"intervals": "descriptive 95% (policy uncertainty: transfer and secondary)",
                        "method": "stage1_calibration.evidence.stratified_bootstrap_delta on per-row paired differences; "
                                  "strata: shared outer fold x true class",
                        "replicates": pr44["uncertainty"]["replicates"], "seed": pr44["uncertainty"]["seed"],
                        "level": 0.95, "fold_effects": "five paired fold effects and their SD",
                        "minimum": pr44["uncertainty"]["minimum"]},
        "decision": {"rule": pr44["decision"]["interval"], "margin": pr44["rules"]["diagnostic"]["margin"],
                     "classification": "upstream_registration.verdict on the descriptive 95% interval; labelled "
                                       "descriptive. Cannot confer adoption; PR 45 owns adoption."},
        "transfer": {
            "trigger": contrasts["transfer"]["trigger"],
            "evaluated_on": ["C2_shortlisted_procedure", "C3_total"],
            "thresholds": {"coverage": 0.05, "positive_retention": 0.05, "negative_retention": 0.05, "loss": 0.005},
            "implementation": "transfer_trigger (stage4_holdout.trigger: absolute delta >= threshold, inclusive)",
            "symbolic": "not applicable: no changed router or symbolic stream; Step 5B.2 found zero eligible transfers",
            "if_fired": "Record crossings with the C1/C2 attribution. Fit nothing until the unresolved PR 45 decision, "
                        "fit count and hours are stated and approved. A crossing in C3 that C1 explains does not "
                        "justify refitting the candidate.",
            "conditional_producer": {
                "binding": "inventory.transfer_control: fixed configuration, T1/T2 comparisons, matched PR 43 control "
                           "and allocation, all bound before any evaluation-row outcome",
                "split": "PR 43 seed 4305: 26,360 fitting and 6,590 evaluation rows",
                "companions": "PR 43 black-box Stage 1 and router producers, unchanged",
                "stage4": "PR 43 locked simulated-split actions; no new cuts or calibration from evaluation rows",
                "approval": "the request states the unresolved PR 45 decision and the full allocation, including "
                            "any reference reproduction, before any fit",
                "intervals": "descriptive 95%", "exposure": "development diagnostic; PR 43 already exposed this split"},
            "historical": "PR 43 expansion decision and black-box full-versus-fold-average shifts are reused as "
                          "baseline-producer evidence only; candidate-specific transfer is otherwise unavailable",
        },
        "advanced": "Not registered for execution. The policy requires a documented scoring-cost bottleneck "
                    "(>2x matched simpler model time), compatible fitting-local teacher predictions and spare "
                    "transfer allowance; none is established. Calibration saturation is not a distillation trigger.",
        "unavailable": ["GLASS-upstream contrasts (structurally zero)", "EBM candidate substitution (not shortlisted)",
                        "normalized GLASS margins on the black-box upstream", "Meta-XGBoost if D1 reproduction fails",
                        "candidate-specific simulated-split transfer unless triggered and approved",
                        "rule-removal effects and symbolic confidence transfer",
                        "any comparison needing predictions outside the retained streams"],
        "handoff": ["shared Stage 3 feature-contract decision", "calibration saturation and a prospectively specified remedy",
                    "conditional XGBoost shortlist", "retained Stage 1 and Stage 2 references",
                    "unsupported symbolic confidence transfer", "opt-in balanced SAGA correction and its activation conditions",
                    "rebuild versus reuse dependencies for one coordinated production regeneration"],
    }


# ----------------------------------------------------------------------
# registration and authenticated reading
# ----------------------------------------------------------------------
def register():
    if list(ROOT.glob(f"c6_*/{NAME}.json")):
        raise RuntimeError("F10 is already registered; an amendment needs a new version and receipt")
    train = draw_training_side(indices_only=True)
    proto, src, inv = protocol(), sources(), inventory(train)
    comp = check_compatibility(train, inv)
    cost = accounting(comp["meta_xgb"]["fits"])
    run = records.start_run(commit=6, seeds={"bootstrap": proto["uncertainty"]["seed"], "meta_xgb": 42},
                            notebook=NOTEBOOK, root=ROOT, code_files=FILES)
    return records.write_run_record(run, NAME, {
        "protocol": proto, "protocol_sha256": records.content_digest({"protocol": proto}),
        "sources": src, "inventory": inv, "compatibility": comp, "accounting": cost})


def read(run_id, *, compatibility=False):
    rec = records.read_run_record(run_id, NAME, root=ROOT)
    proto = protocol()
    if rec["protocol_sha256"] != records.content_digest({"protocol": proto}):
        raise ValueError("Registered F10 protocol differs from this implementation")
    train = draw_training_side(indices_only=True)
    require_same(rec["protocol"], proto, "protocol")
    require_same(rec["sources"], sources(), "sources")
    inv = inventory(train)
    require_same(rec["inventory"], inv, "inventory")
    require_same(rec["accounting"], accounting(rec["compatibility"]["meta_xgb"]["fits"]), "accounting")
    if compatibility:  # zero fits: the registered Meta-XGBoost outcome is authenticated, not refitted
        stored = {k: v for k, v in rec["compatibility"].items() if k != "meta_xgb"}
        require_same(stored, check_compatibility(train, inv, meta=False), "compatibility")
    return rec


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--register", action="store_true")
    group.add_argument("--verify", metavar="RUN_ID")
    parser.add_argument("--compatibility", action="store_true", help="repeat the zero-fit Windows-only checks")
    args = parser.parse_args()
    if args.register:
        print(register())
    else:
        rec = read(args.verify, compatibility=args.compatibility)
        print(rec["content_sha256"], rec["protocol_sha256"])
        print("Meta-XGBoost locked control:", rec["compatibility"]["meta_xgb"])
        print("Actual deferrals equal frozen:", {a: p["equals_frozen"] for a, p in
                                                 rec["inventory"]["populations"]["actual_router_deferral"].items()})
