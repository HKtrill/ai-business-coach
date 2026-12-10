"""
feature_research.pr47_asof_features
===================================
PR 47 Commit 2, Step 2A: the fit-free diagnostic of the executable as-of
feature contract (``shared.features``) on the Bank Marketing training rows,
governed by ``research_logs/pr47/asof_feature_contract_v1.json``.

From ``prototype/bank_pipeline``::

    python -m feature_research.pr47_asof_features --check          # authenticate; writes nothing
    python -m feature_research.pr47_asof_features --run            # one write-once c2_* run
    python -m feature_research.pr47_asof_features --verify RUN_ID  # recompute; content and array digests must match
    python -m feature_research.pr47_asof_features --summary RUN_ID # records only

The run fits no estimator. It builds the as-of reference of every context of
the roadmap's partition graph (full training, five 4-block outer contexts, ten
3-block contexts) and records availability, changes against the historical
construction, the historical Stage 2 copy discrepancy, verification against the
production engineers, label invariance and batch reproducibility. A failed
registered requirement stops the run before anything is written. The test split
is never loaded: rows come from ``draw_training_side(indices_only=True)``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from feature_research import research_records as records
from shared.features import asof as A
from shared.features import schemas as S

__all__ = ["ROOT", "REGISTRATION", "REGISTRATION_SHA256", "RECORD", "RUNTIME", "ARCHIVE", "CODE_FILES",
           "DiagnosticError", "canonical", "registration", "parents", "population", "contexts", "diagnose",
           "check", "run", "verify", "summary", "main"]

BANK = Path(__file__).resolve().parents[1]
ROOT = BANK / "research_logs" / "pr47"
REGISTRATION = ROOT / "asof_feature_contract_v1.json"
#: Canonical SHA-256 of the registration (``canonical``); a change needs a new registered version.
REGISTRATION_SHA256 = "c322ffd5e5c7727e96b1fbe4f1dfd4d54e10eda95ae3e0024c478aa4fe90d2ca"
RECORD, RUNTIME, ARCHIVE = "asof_features", "asof_runtime", "asof_availability.npz"
COMMIT = 2
SEEDS = {"verification_days": 0, "invariance_days": 0, "subset": 0, "singleton": 47, "permutation": 47,
         "mechanism": 47, "outer_folds": 42}
CODE_FILES = (
    "shared/features/__init__.py", "shared/features/asof.py", "shared/features/schemas.py",
    "feature_research/pr47_asof_features.py", "research_logs/pr47/asof_feature_contract_v1.json",
    "shared/stage2/feature_engineering.py", "shared/stage2/binning.py", "shared/stage1/feature_engineering.py",
    "shared/stage3/feature_engineering.py", "feature_research/feature_engineering/derivatives.py",
    "feature_research/feature_engineering/integrals.py", "feature_research/feature_engineering/temporal.py",
    "feature_research/encoding_audit.py", "feature_research/temporal_validity.py",
    "feature_research/stage3_simplification.py", "feature_research/feature_inventory.py",
    "feature_research/training_side.py",
)
STATUS_CODE = {"eligible": 0, "cold_start": 1, "insufficient_history": 2}
NOT_IN_CONTEXT = -1
FLAGS = ("euribor_fallback", "cell_unseen", "curvature_fallback_euribor3m", "curvature_fallback_nr.employed",
         "curvature_fallback_emp.var.rate", "nsd_low_support", "degenerate_bins")
OUTER = 5


class DiagnosticError(RuntimeError):
    """A registered input or requirement failed; nothing is written."""


def require(ok: bool, what: str) -> None:
    if not ok:
        raise DiagnosticError(what)


def canonical(path: Path = REGISTRATION) -> str:
    """The registration's canonical SHA-256 (the PR 46 convention)."""
    return records.content_digest(dict(registration=json.loads(Path(path).read_text(encoding="utf-8"))))


def _quiet(fn: Callable, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _array_digest(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}".encode("ascii"))
    h.update(a.tobytes())
    return h.hexdigest()


# ----------------------------------------------------------------------
# authentication
# ----------------------------------------------------------------------
def registration(path: Path = REGISTRATION) -> Dict[str, Any]:
    """The registration, after its pinned digest and its agreement with the code."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    require(canonical(path) == REGISTRATION_SHA256, "changed Step 2A registration: register a new version")
    require(value["construction"]["sha256"] == A.construction_digest(),
            "the as-of construction in shared.features differs from the registered one")
    code = S.schema_record()
    for key in ("stage1", "stage2_sources", "stage3"):
        r = value["schemas"][key]
        require((r["id"], r["version"], r["fingerprint"], r["features"]) ==
                (code[key]["id"], code[key]["version"], code[key]["fingerprint"], code[key]["features"]),
                f"schema {key} differs from the registration")
    bins = value["schemas"]["stage2_router_bins"]
    require(bins["ordered_bins_sha256"] == code["stage2_router_bins"]["ordered_bins_sha256"] and
            bins["binning_sha256"] == code["stage2_router_bins"]["binning"]["sha256"], "router-bin schema")
    return value


def _record_of(rel: str) -> Tuple[str, str]:
    p = Path(rel)
    return p.parent.name, p.stem


def parents(reg: Mapping[str, Any]) -> Dict[str, Any]:
    """Every parent record authenticated by sidecar and digest, and the facts this step uses from it."""
    p = reg["parents"]
    run, name = _record_of(p["temporal_protocol"]["record"])
    tv = records.read_run_record(run, name, root=records.RECORD_ROOT)
    require(tv["content_sha256"] == p["temporal_protocol"]["content_sha256"], "PR 42 temporal record digest")
    rr = tv["registration"]
    require(rr["sha256"] == p["temporal_protocol"]["registration_sha256"], "PR 42 Step 3B registration digest")
    require((rr["cold_start_days"], rr["min_state_rows"], rr["min_state_positives"]) ==
            (A.COLD_START_DAYS, A.MIN_HISTORY_ROWS, A.MIN_HISTORY_POSITIVES) and
            rr["rules"][A.RULE]["lag"] == A.LAG_CONTACT_DAYS, "the PR 42 rule constants")
    require(tv["contracts"]["candidate"]["fingerprint"] == S.STAGE1_CONTRACT["fingerprint"], "Stage 1 names")
    run, name = _record_of(p["stage3_simplification"]["record"])
    s5 = records.read_run_record(run, name, root=records.RECORD_ROOT)
    require(s5["content_sha256"] == p["stage3_simplification"]["content_sha256"], "PR 42 Step 5A record digest")
    require(s5["configurations"]["definitions"]["jed_alone"]["features"] == list(S.JED_ALONE_HISTORICAL),
            "jed_alone order")
    ck = BANK / p["numerical_evidence"]["record"]
    data = ck.read_bytes()
    side = ck.with_name(ck.name + ".sha256").read_text(encoding="ascii").strip()
    require(hashlib.sha256(data).hexdigest() == side == p["numerical_evidence"]["bytes_sha256"],
            "PR 46 checkpoint bytes")
    return {"temporal_protocol": tv["content_sha256"], "stage3_simplification": s5["content_sha256"],
            "numerical_evidence": side, "status": "authenticated"}


def population(reg: Mapping[str, Any]):
    """Training rows with their contact day, labels and outer folds; identities checked."""
    from feature_research.training_side import draw_training_side
    from glass_pipeline.glass_router.pipeline import make_folds

    side = draw_training_side(verbose=False, indices_only=True)
    pop, ids = reg["population"], side.identities
    require((ids["train_rows"], ids["train_positives"], ids["train_label_fingerprint"],
             ids["shared_fold_fingerprint"], ids["stage1_fold_fingerprint"]) ==
            (pop["rows"], pop["positives"], pop["train_label_fingerprint"], pop["shared_fold_fingerprint"],
             pop["stage1_fold_fingerprint"]), "training-side identities")
    X = A.attach_contact_day(side.X_train)
    y = side.y_train.astype(int)
    fold = np.full(len(y), -1, dtype=np.int64)
    for k, (_, va) in enumerate(make_folds(y, OUTER, SEEDS["outer_folds"])):
        fold[va] = k
    require((fold >= 0).all(), "outer folds")
    return X, y, fold, dict(ids)


def contexts(fold: np.ndarray) -> List[Tuple[str, np.ndarray, Optional[np.ndarray]]]:
    """(name, fitting rows, scored rows) of the roadmap's partition graph."""
    out = [("full", np.ones(len(fold), bool), None)]
    out += [(f"outer_{k}", fold != k, fold == k) for k in range(OUTER)]
    out += [(f"pair_{k}_{j}", ~np.isin(fold, [k, j]), np.isin(fold, [k, j]))
            for k in range(OUTER) for j in range(k + 1, OUTER)]
    return out


# ----------------------------------------------------------------------
# sections
# ----------------------------------------------------------------------
def _summary(enc: A.AsOfEncoding, y: np.ndarray) -> Dict[str, Any]:
    av = enc.availability
    out: Dict[str, Any] = {"rows": int(len(av)), "positives": int(y.sum())}
    for s in A.STATUS:
        m = (av["status"] == s).to_numpy()
        out[s] = {"rows": int(m.sum()), "positives": int(y[m].sum())}
    e = av[av["eligible"].to_numpy()]
    out["fallbacks"] = {f: int(e[f].sum()) for f in FLAGS}
    out["history_rows_min"] = int(e["history_rows"].min()) if len(e) else None
    out["history_positives_min"] = int(e["history_positives"].min()) if len(e) else None
    out["euribor_bins_min"] = int(e["euribor_bins"].min()) if len(e) else None
    mass = e["nsd_kernel_mass"].to_numpy()
    out["nsd_kernel_mass"] = ({"min": float(mass.min()), "q01": float(np.quantile(mass, 0.01)),
                               "median": float(np.median(mass))} if len(mass) else None)
    return out


def _codes(enc: A.AsOfEncoding) -> np.ndarray:
    return enc.availability["status"].map(STATUS_CODE).to_numpy(dtype=np.int8)


def availability(X, y, fold):
    """Every context: its reference, fitting-side and scored availability, and per-row status codes."""
    n, yv = len(X), y.to_numpy()
    arrays = {"row_id": np.asarray(X.index, dtype=np.int64), "contact_day": X[A.ASOF_KEY].to_numpy(np.int64),
              "outer_fold": fold.astype(np.int8)}
    names = [c[0] for c in contexts(fold)]
    fit_codes = np.full((len(names), n), NOT_IN_CONTEXT, dtype=np.int8)
    scored_codes = np.full((len(names), n), NOT_IN_CONTEXT, dtype=np.int8)
    section, kept = {}, {}
    for i, (name, fit, scored) in enumerate(contexts(fold)):
        ref = A.AsOfReference(X[fit], y[fit], label=name)
        require(not ref.contains(X.index[~fit]).any(), f"{name}: a row outside the context is in its reference")
        enc_fit = A.encode(ref, X[fit])
        fit_codes[i, fit] = _codes(enc_fit)
        entry = {"reference": ref.identity(), "fitting_side": _summary(enc_fit, yv[fit])}
        if scored is not None:
            enc_scored = A.encode(ref, X[scored])
            scored_codes[i, scored] = _codes(enc_scored)
            entry["scored"] = _summary(enc_scored, yv[scored])
        else:
            enc_scored = None
        section[name] = entry
        if name == "full" or name.startswith("outer_"):
            kept[name] = (ref, enc_fit, enc_scored)
    arrays.update(context_names=np.asarray(names), fit_status=fit_codes, scored_status=scored_codes)
    held = np.full(n, NOT_IN_CONTEXT, dtype=np.int8)
    for k in range(OUTER):
        held[fold == k] = scored_codes[names.index(f"outer_{k}"), fold == k]
    arrays["heldout_status"] = held
    totals = {"outer_heldout": {s: {"rows": int((held == c).sum()), "positives": int(yv[held == c].sum())}
                                for s, c in STATUS_CODE.items()},
              "contexts": len(names), "status_codes": STATUS_CODE, "not_in_context": NOT_IN_CONTEXT}
    return {"contexts": section, "totals": totals}, arrays, kept


def _compare(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.abs(a - b)
    differ = a != b
    return {"rows": int(len(a)), "rows_changed": int(differ.sum()),
            "max_abs_change": float(d.max()) if len(d) else None,
            "mean_abs_change": float(d.mean()) if len(d) else None}


def changes(X, y, fold, kept):
    """Corrected against the historical construction, feature by feature, and router-bin transitions."""
    from shared.stage1.feature_engineering import LRFeatureEngineer
    from shared.stage2.binning import _FEATURE_GROUPS
    from shared.stage2.feature_engineering import RFFeatureEngineer, _apply_binning_thresholds
    from shared.stage3.feature_engineering import EBMFeaturePipeline

    raw = X.drop(columns=A.ASOF_KEY)
    back = {v: k for k, v in S.RENAMES.items()}
    acc: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    moves: Dict[str, Dict[str, Dict[str, int]]] = {}

    def add(scope, stage, feature, cmp):
        r = acc.setdefault((scope, stage, feature), {"scope": scope, "stage": stage, "feature": feature,
                                                     "historical": back.get(feature, feature), "rows": 0,
                                                     "rows_changed": 0, "max_abs_change": 0.0, "sum_abs": 0.0})
        r["rows"] += cmp["rows"]
        r["rows_changed"] += cmp["rows_changed"]
        r["max_abs_change"] = max(r["max_abs_change"], cmp["max_abs_change"] or 0.0)
        r["sum_abs"] += (cmp["mean_abs_change"] or 0.0) * cmp["rows"]

    def compare(scope, fit, out, ref, enc):
        el = enc.eligible
        Xe, rows = X[out][el], raw[out][el]
        sub = enc.subset(el)
        corrected = {"stage1": S.Stage1AsOfEngineer().use_reference(ref).frame_from(Xe, sub),
                     "stage2": S.Stage2AsOfEngineer().use_reference(ref).frame_from(Xe, sub),
                     "stage3": S.Stage3AsOfPipeline().use_reference(ref).frame_from(Xe, sub)}
        hist = {"stage1": _quiet(lambda: LRFeatureEngineer().fit(raw[fit], y[fit]).transform(rows)),
                "stage2": RFFeatureEngineer().fit(raw[fit], y[fit]).transform(rows),
                "stage3": EBMFeaturePipeline(features=list(S.JED_ALONE_HISTORICAL)).fit(raw[fit], y[fit])
                .transform(rows)}
        for stage, frame in corrected.items():
            for f in frame.columns:
                add(scope, stage, f, _compare(frame[f].to_numpy(), hist[stage][back.get(f, f)].to_numpy()))
        new = S._bins(corrected["stage2"])
        old = _apply_binning_thresholds(hist["stage2"][list(S.RF_SOURCE_FEATURES)], list(S.STAGE2_BINS))
        for group, cols in _FEATURE_GROUPS.items():
            a = np.asarray(cols)[old[cols].to_numpy().argmax(axis=1)]
            b = np.asarray(cols)[new[cols].to_numpy().argmax(axis=1)]
            g = moves.setdefault(scope, {}).setdefault(group, {})
            for (u, v), c in pd.Series(list(zip(a, b))).value_counts().items():
                if u != v:
                    g[f"{u} -> {v}"] = g.get(f"{u} -> {v}", 0) + int(c)
            g["rows_changed"] = g.get("rows_changed", 0) + int((a != b).sum())
            g["rows"] = g.get("rows", 0) + int(len(a))

    ref, enc_fit, _ = kept["full"]
    compare("full training fit (in-sample)", np.ones(len(X), bool), np.ones(len(X), bool), ref, enc_fit)
    for k in range(OUTER):
        ref, _, enc_scored = kept[f"outer_{k}"]
        compare("outer held-out blocks", fold != k, fold == k, ref, enc_scored)
    rows = []
    for r in acc.values():
        r = dict(r)
        r["mean_abs_change"] = r.pop("sum_abs") / r["rows"] if r["rows"] else None
        r["label_free"] = r["feature"] not in A.ASOF_FEATURES
        rows.append(r)
    label_free_changed = sum(r["rows_changed"] for r in rows if r["label_free"])
    require(label_free_changed == 0, "a label-free column changed: the corrected builders must reuse production")
    return {"features": rows, "router_bins": moves, "label_free_rows_changed": label_free_changed,
            "replaced": {"decay_x_density": "joint_economic_decay (Stage 3; not a value change)"},
            "comparison": ("historical = the accepted look-ahead construction fitted on the same context "
                           "(LRFeatureEngineer, the Stage 2 copy RFFeatureEngineer, the research DAG for "
                           "jed_alone); eligible rows only")}


def discrepancy(X, y, kept):
    """The PR 42 duplicate parity (historical) and one implementation for the corrected columns."""
    from feature_research.feature_inventory import duplicate_parity
    raw = X.drop(columns=A.ASOF_KEY)
    table, binning = duplicate_parity(raw, y)
    differ = table[(table["rows_differ"] > 0) | (table["one_sided_missing"] > 0)]
    single = {}
    for name, (ref, enc_fit, enc_scored) in kept.items():
        for side, enc in (("fitting_side", enc_fit), ("scored", enc_scored)):
            if enc is None:
                continue
            rows = X.loc[enc.features.index][enc.eligible]
            sub = enc.subset(enc.eligible)
            s2 = S.Stage2AsOfEngineer().use_reference(ref).frame_from(rows, sub)
            s3 = S.Stage3AsOfPipeline().use_reference(ref).frame_from(rows, sub)
            s1 = S.Stage1AsOfEngineer().use_reference(ref).frame_from(rows, sub)
            same = (np.array_equal(s2[A.ECI].to_numpy(), s3[A.ECI].to_numpy()) and
                    np.array_equal(s2[A.DOW_MONTH].to_numpy(), s3[A.DOW_MONTH].to_numpy()) and
                    np.array_equal(s1[A.DOW_MONTH_RATE].to_numpy(), s3[A.DOW_MONTH].to_numpy()))
            single[f"{name}/{side}"] = {"rows": int(len(rows)), "identical": bool(same)}
    require(all(v["identical"] for v in single.values()), "corrected Stage 1-3 columns from one implementation")
    return {"historical_parity": {"rows_with_differences": differ.to_dict("records"),
                                  "compared": int(len(table)), "binning": binning},
            "corrected_single_implementation": single,
            "resolution": ("the corrected Stage 2 and Stage 3 builders read one as-of encoding with exact edges "
                           "and refuse non-finite values, so the copy's rounded interval labels and median "
                           "imputation cannot reach a corrected frame")}


def _sample_days(days: Sequence[int], k: int) -> List[int]:
    days = sorted(days)
    idx = np.unique(np.linspace(0, len(days) - 1, k).round().astype(int))
    return [int(days[i]) for i in idx]


def verification(X, y, ref, enc, samples):
    """Sampled states against the production engineers; the full context against the PR 42 constructions."""
    from feature_research import encoding_audit as EA
    from feature_research import stage3_simplification as SS
    from feature_research import temporal_validity as TV
    from feature_research.feature_engineering.derivatives import DerivativeFeatureEngineer
    from feature_research.feature_engineering.temporal import TemporalFeatureEngineer
    from shared.stage2.feature_engineering import _apply_kde
    from sklearn.preprocessing import StandardScaler

    raw = X.drop(columns=A.ASOF_KEY)
    day = X[A.ASOF_KEY].to_numpy()
    states = []
    for d in _sample_days(np.unique(day[enc.eligible]), samples["verification_days"]):
        n = int(ref.history_size(d))
        hist = raw.loc[ref.row_ids[:n]]                                   # the state's rows, canonical order
        yh = y.loc[hist.index]
        q = raw[day == d]
        mine = enc.features.loc[q.index]
        st = ref.state_of_size(n)
        try:
            der = DerivativeFeatureEngineer().fit(hist, yh).transform(q.assign(neighborhood_subscription_density=0.0))
        except Exception as exc:                          # the research port has no degenerate-cut convention
            require(bool(st.degenerate), f"day {d}: research engineer failed on a non-degenerate state: {exc}")
            states.append({"day": int(d), "history_rows": n, "query_rows": int(len(q)),
                           "degenerate": list(st.degenerate), "max_abs": None,
                           "research_engineer": f"{type(exc).__name__}: {exc}"})
            continue
        tem = TemporalFeatureEngineer().fit(hist, yh).transform(q)
        macro = list(A.KDE_FEATURES)
        sc = StandardScaler().fit(hist[macro])
        kde = _apply_kde(sc.transform(q[macro].iloc[:1]), sc.transform(hist[macro]), yh.to_numpy(float), A.KDE_BANDWIDTH)[0]
        nsd = mine[A.NSD].to_numpy()
        low = enc.availability.loc[q.index, "nsd_low_support"].to_numpy()
        states.append({"day": int(d), "history_rows": n, "query_rows": int(len(q)), "degenerate": list(st.degenerate),
                       "max_abs": {"euribor_rate": float(np.max(np.abs(mine[A.EURIBOR_RATE] - der["euribor3m_local_rate"]))),
                                   "curvature": float(np.max(np.abs(mine[A.ECI] - der["economic_curvature_intensity"]))),
                                   "weekday_month": float(np.max(np.abs(mine[A.DOW_MONTH] - tem["dow_month_encoded"]))),
                                   "density": (None if low.all() else float(np.max(np.abs(nsd[~low] - kde))))},
                       "nsd_low_support": bool(low.any())})
    ok = [s for s in states if not s["degenerate"]]
    require(all(v in (0.0, None) for s in ok for v in (s["max_abs"] or {}).values()),
            "a non-degenerate state differs from the production engineers")

    T = EA.build_time_index(raw)
    bank = TV.StateBank(raw, y, T["day"].to_numpy(), np.arange(len(y)))
    rs = TV.rule_states(bank, raw, T, TV.PRIMARY, np.arange(len(y)))
    both = rs["available"] & enc.eligible
    pr42 = {"available_equal": bool(np.array_equal(rs["available"], enc.eligible)),
            "rows_compared": int(both.sum()),
            "euribor_rate": _compare(enc.features[A.EURIBOR_RATE].to_numpy()[both],
                                     rs[TV.TARGET_FEATURES[0]][both]),
            "weekday_month_rate": _compare(enc.features[A.DOW_MONTH_RATE].to_numpy()[both],
                                           rs[TV.TARGET_FEATURES[1]][both]),
            "euribor_fallback_pr42": int(rs["euribor_fallback"][both].sum()),
            "euribor_fallback_corrected": int(enc.availability["euribor_fallback"].to_numpy()[both].sum()),
            "reason": ("PR 42 re-cut with pandas' interval labels, whose first interval starts below the lowest "
                       "history value; the corrected contract uses exact edges and counts such values as "
                       "fallbacks, so the flags can differ where the values agree")}
    macro = X[list(A.KDE_FEATURES)].to_numpy(float)
    past = SS.past_density(macro, y.to_numpy(), day, macro, day)["value"]
    low = enc.availability["nsd_low_support"].to_numpy()
    m = enc.eligible & ~low & np.isfinite(past)
    density = {"rows_compared": int(m.sum()), **_compare(enc.features[A.NSD].to_numpy()[m], past[m]),
               "low_support_rows": int((enc.eligible & low).sum()),
               "pr42_value_on_low_support_rows_max": (float(np.nanmax(past[enc.eligible & low]))
                                                      if (enc.eligible & low).any() else None),
               "reason": ("PR 42 fitted its scaler on a row-major array; values agree to the last bits. On "
                          "low-support rows PR 42 kept the regularized value; the contract takes the global rate")}
    return {"states": states, "pr42_stage1_candidate": pr42, "pr42_past_density": density}


def invariance(X, y, fold, samples):
    """Unavailable-label flips change nothing; earlier flips change encodings; outside flips leave the reference."""
    checks = []
    graph = {c[0]: c for c in contexts(fold)}
    yv = y.to_numpy()
    day = X[A.ASOF_KEY].to_numpy()
    for name in samples["invariance_contexts"]:
        _, fit, scored = graph[name]
        query = scored if scored is not None else fit
        ref = A.AsOfReference(X[fit], y[fit])
        outside = pd.Series(np.where(~fit, 1 - yv, yv), index=y.index)
        flipped_out = A.AsOfReference(X[fit], outside[fit])
        checks.append({"context": name, "flip": "every label outside the context", "day": None,
                       "passed": flipped_out.digest() == ref.digest()})
        enc = A.encode(ref, X[query])
        days = _sample_days(np.unique(day[query][enc.eligible]), samples["invariance_days"])
        for d in days:
            q = X[query & (day == d)]
            base = A.encode(ref, q).features.to_numpy()
            for label, mask, expect_same in (("same-day and later context labels", day >= d, True),
                                             ("earlier context labels (control)", day < d, False)):
                yy = pd.Series(np.where(mask, 1 - yv, yv), index=y.index)
                got = A.encode(A.AsOfReference(X[fit], yy[fit]), q).features.to_numpy()
                same = np.array_equal(got, base, equal_nan=True)
                checks.append({"context": name, "flip": label, "day": int(d), "rows": int(len(q)),
                               "passed": same if expect_same else not same})
    require(all(c["passed"] for c in checks), "an invariance check failed")
    return {"checks": checks, "passed": len(checks)}


def batch(X, y, ref, enc, samples):
    """Full, subset, singleton and reordered batches of the eligible full-context rows; the historical kernel."""
    from shared.stage2.feature_engineering import _apply_kde

    rows = X[enc.eligible]
    s1, s2, s3 = (S.Stage1AsOfEngineer().use_reference(ref), S.Stage2AsOfEngineer().use_reference(ref),
                  S.Stage3AsOfPipeline().use_reference(ref))

    def outputs(r):
        e = A.encode(ref, r)
        return {"asof": e.features.to_numpy(), "stage1": s1.frame_from(r, e).to_numpy(float),
                "stage2_sources": s2.frame_from(r, e).to_numpy(float), "stage2_bins": s2.bins_from(r, e).to_numpy(),
                "stage3": s3.frame_from(r, e).to_numpy(float)}

    full = outputs(rows)
    pos = pd.Series(np.arange(len(rows)), index=rows.index)
    comparisons = []

    def compare(label, r):
        part, at = outputs(r), pos.loc[r.index].to_numpy()
        diff = {k: int((v != full[k][at]).sum()) for k, v in part.items()}
        comparisons.append({"batch": label, "rows": int(len(r)), "values_differing": diff})

    size = int(round(samples["subset_fraction"] * len(rows)))
    for seed in samples["subset_seeds"]:
        compare(f"subset seed {seed}", rows.iloc[np.random.default_rng(seed).choice(len(rows), size, replace=False)])
    compare(f"reordered seed {samples['permutation_seed']}",
            rows.iloc[np.random.default_rng(samples["permutation_seed"]).permutation(len(rows))])
    single = np.random.default_rng(samples["singleton_seed"]).choice(len(rows), samples["singletons"], replace=False)
    agg = {k: 0 for k in full}
    for i in single:
        part, at = outputs(rows.iloc[[i]]), pos.iloc[[i]].to_numpy()
        for k, v in part.items():
            agg[k] += int((v != full[k][at]).sum())
    comparisons.append({"batch": f"{len(single)} singletons seed {samples['singleton_seed']}",
                        "rows": int(len(single)), "values_differing": agg})
    require(all(v == 0 for c in comparisons for v in c["values_differing"].values()),
            "a batch comparison differs")

    st = ref.state_of_size(ref.n_rows)
    ref_z = st.scaler.transform(ref.macro)
    pick = np.random.default_rng(samples["mechanism_seed"]).choice(len(rows), samples["mechanism_rows"], replace=False)
    Z = st.scaler.transform(rows[list(A.KDE_FEATURES)].to_numpy(float)[pick])
    vectorized = _apply_kde(Z, ref_z, ref.y, A.KDE_BANDWIDTH)
    per_row = np.array([_apply_kde(Z[i:i + 1], ref_z, ref.y, A.KDE_BANDWIDTH)[0] for i in range(len(Z))])
    per_key = np.array([A._kernel_average(Z[i], ref_z, ref.y)[0] for i in range(len(Z))])
    mechanism = {"rows": int(len(Z)), "history_rows": int(ref.n_rows), "macro_keys": int(len(np.unique(Z, axis=0))),
                 "vectorized_vs_one_row": _compare(vectorized, per_row),
                 "contract_vs_one_row": _compare(per_key, per_row),
                 "reading": ("the production kernel evaluated on a multi-row batch against one row at a time, at "
                             "the full-history state; the contract's per-key evaluation is the one-row form")}
    require(mechanism["contract_vs_one_row"]["rows_changed"] == 0, "the contract kernel is not the one-row form")
    return {"comparisons": comparisons, "historical_kernel": mechanism}


DEFERRED = [
    "EBM bin identities, term contributions, raw and calibrated scores, cuts and actions across batches on the "
    "corrected producers (Commit 4B artifact replay; fixture-fitted models only here: "
    "tests/features/test_asof_contract.py)",
    "eligibility-aware Stage 1, router and Stage 3 fitting with history separated from encoded rows (Step 2B)",
    "the producer partition graph and cache keys (Commit 3)",
    "chronological generalization, lag and monthly sensitivities, past_density (PR 53)",
]


def diagnose(X, y, fold, reg, *, timer: Optional[Dict[str, float]] = None) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Every content section and the per-row arrays. Fits no estimator."""
    timer = {} if timer is None else timer
    samples = reg["diagnostic"]["samples"]
    cap = float(reg["diagnostic"]["wall_time_cap_seconds"])
    start = time.perf_counter()

    def step(name, fn, *args):
        t = time.perf_counter()
        out = fn(*args)
        timer[name] = round(time.perf_counter() - t, 2)
        require(time.perf_counter() - start <= cap, f"wall-time cap of {cap:g} s exceeded at {name}")
        return out

    raw = X.drop(columns=A.ASOF_KEY)
    from feature_research import encoding_audit as EA
    T = EA.build_time_index(raw)
    timeline = {**A.timeline_identity(X), "periods": int(T["period"].nunique()),
                "equals_pr42_builder": bool(np.array_equal(T["day"].to_numpy(), X[A.ASOF_KEY].to_numpy()))}
    require(timeline["equals_pr42_builder"], "the production time index differs from the PR 42 builder")
    avail, arrays, kept = step("availability", availability, X, y, fold)
    ref, enc, _ = kept["full"]
    sections = {
        "scope": {"population": "training rows only (draw_training_side(indices_only=True)); the test split is "
                                "never loaded", "estimator_fits": 0, "claims": reg["claims"]},
        "timeline": timeline,
        "availability": avail,
        "changes": step("changes", changes, X, y, fold, kept),
        "discrepancy": step("discrepancy", discrepancy, X, y, kept),
        "verification": step("verification", verification, X, y, ref, enc, samples),
        "invariance": step("invariance", invariance, X, y, fold, samples),
        "batch": step("batch", batch, X, y, ref, enc, samples),
        "deferred": DEFERRED,
    }
    sections["arrays"] = {k: _array_digest(v) for k, v in arrays.items()}
    return sections, arrays


# ----------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------
def _binding(reg, auth, ids) -> Dict[str, Any]:
    return {"registration": {"id": reg["id"], "version": reg["version"], "canonical_sha256": REGISTRATION_SHA256},
            "construction": dict(reg["construction"]), "schemas": S.schema_record(), "parents": auth,
            "population": {k: ids[k] for k in ("train_rows", "train_positives", "train_label_fingerprint",
                                               "shared_fold_fingerprint", "stage1_fold_fingerprint")}}


def check() -> Dict[str, Any]:
    """Authenticate the registration, its parents, the code and the training rows. Writes nothing."""
    reg = registration()
    auth = parents(reg)
    X, y, fold, ids = population(reg)
    from feature_research import encoding_audit as EA
    T = EA.build_time_index(X.drop(columns=A.ASOF_KEY))
    require(np.array_equal(T["day"].to_numpy(), X[A.ASOF_KEY].to_numpy()), "time index")
    code = records.code_identity(code_files=CODE_FILES)
    missing = [f for f, v in code["files_sha256_lf"].items() if v is None]
    require(not missing, f"missing code files {missing}")
    return {"registration": REGISTRATION_SHA256, "construction": A.construction_digest(),
            "schemas": {k: S.CONTRACTS[k]["fingerprint"] for k in S.CONTRACTS},
            "router_bins": S.STAGE2_ROUTER_SCHEMA["binning"]["fingerprint"], "parents": auth,
            "population": {k: ids[k] for k in ("train_rows", "train_positives", "train_label_fingerprint",
                                               "shared_fold_fingerprint")},
            "timeline": A.timeline_identity(X), "outer_block_rows": np.bincount(fold).tolist(),
            "head": code["head"], "uncommitted_tracked_changes": code["uncommitted_tracked_changes"],
            "estimator_fits": 0}


def run(root: Path = ROOT, *, X=None, y=None, fold=None, ids=None) -> str:
    """One write-once run. Every requirement is checked before the first file is written."""
    started = time.perf_counter()
    reg = registration()
    auth = parents(reg)
    if X is None:
        X, y, fold, ids = population(reg)
    timer: Dict[str, float] = {}
    sections, arrays = diagnose(X, y, fold, reg, timer=timer)
    sections["binding"] = _binding(reg, auth, ids)
    rn = records.start_run(commit=COMMIT, seeds=SEEDS, notebook="feature_research/pr47_asof_features.py",
                           root=Path(root), code_files=CODE_FILES)
    records.write_run_record(rn, RECORD, sections)
    np.savez(rn.folder / ARCHIVE, **arrays)
    records.write_run_record(rn, RUNTIME, {"seconds": round(time.perf_counter() - started, 1), "sections": timer})
    verified = records.read_run_record(rn.run_id, RECORD, root=Path(root))
    require(verified["content_sha256"] == records.content_digest(sections), "written record")
    return rn.run_id


def _load_arrays(run_id: str, root: Path) -> Optional[Dict[str, np.ndarray]]:
    path = Path(root) / records.check_run_id(run_id) / ARCHIVE
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def verify(run_id: str, root: Path = ROOT, *, X=None, y=None, fold=None, ids=None) -> Dict[str, Any]:
    """Recompute every section; the content digest and every array digest must match."""
    rec = records.read_run_record(run_id, RECORD, root=Path(root))
    reg = registration()
    auth = parents(reg)
    if X is None:
        X, y, fold, ids = population(reg)
    sections, arrays = diagnose(X, y, fold, reg)
    sections["binding"] = _binding(reg, auth, ids)
    digest = records.content_digest(sections)
    stored = _load_arrays(run_id, root)
    archive = ("absent (Git-ignored; recomputed digests compared with the record)" if stored is None else
               all(_array_digest(stored[k]) == rec["arrays"][k] for k in rec["arrays"]))
    out = {"run": run_id, "content_sha256": rec["content_sha256"], "recomputed": digest,
           "reproduced": digest == rec["content_sha256"], "archive_matches": archive,
           "arrays_reproduced": all(_array_digest(arrays[k]) == rec["arrays"][k] for k in rec["arrays"])}
    require(out["reproduced"] and out["arrays_reproduced"] and archive is not False, f"{run_id} did not reproduce")
    return out


def summary(run_id: str, root: Path = ROOT) -> Dict[str, Any]:
    """The receipts of a run, from its authenticated records only."""
    rec = records.read_run_record(run_id, RECORD, root=Path(root))
    try:
        rt = records.read_run_record(run_id, RUNTIME, root=Path(root))
    except FileNotFoundError:
        rt = None
    av = rec["availability"]
    full = av["contexts"]["full"]["fitting_side"]
    changed = {f"{r['stage']}:{r['feature']}": r["rows_changed"] for r in rec["changes"]["features"]
               if r["scope"].startswith("full") and not r["label_free"]}
    return {"run": run_id, "content_sha256": rec["content_sha256"],
            "registration": rec["binding"]["registration"]["canonical_sha256"],
            "construction": rec["binding"]["construction"]["sha256"],
            "timeline": rec["timeline"], "full_context": {s: full[s] for s in A.STATUS},
            "full_fallbacks": full["fallbacks"], "outer_heldout": av["totals"]["outer_heldout"],
            "changed_rows_full_fit": changed,
            "router_bin_rows_changed_full_fit": {g: v["rows_changed"] for g, v in
                                                 rec["changes"]["router_bins"]["full training fit (in-sample)"].items()},
            "historical_parity_rows": [(r["scope"], r["column"], r["rows_differ"]) for r in
                                       rec["discrepancy"]["historical_parity"]["rows_with_differences"]],
            "invariance_checks": rec["invariance"]["passed"],
            "batch": [(c["batch"], sum(c["values_differing"].values())) for c in rec["batch"]["comparisons"]],
            "historical_kernel": rec["batch"]["historical_kernel"]["vectorized_vs_one_row"],
            "runtime_seconds": None if rt is None else rt["seconds"]}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m feature_research.pr47_asof_features")
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--verify", metavar="RUN_ID")
    g.add_argument("--summary", metavar="RUN_ID")
    args = parser.parse_args(argv)
    if args.check:
        print(json.dumps(check(), indent=2, default=str))
    elif args.run:
        run_id = run()
        print(f"{run_id} written to {ROOT / run_id}")
        print(json.dumps(summary(run_id), indent=2, default=str))
    elif args.verify:
        print(json.dumps(verify(args.verify), indent=2, default=str))
    else:
        print(json.dumps(summary(args.summary), indent=2, default=str))
    return 0


if __name__ == "__main__":                                   # pragma: no cover
    sys.exit(main())
