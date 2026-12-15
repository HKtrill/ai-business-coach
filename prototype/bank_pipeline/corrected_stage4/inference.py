"""PR 47 corrected research inference. No fit, label, historical artifact or test-set reader."""
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit

from corrected_cascade import execution as ex, streams, stage3
from shared.stage3.estimator import _apply_calibrator
from . import step4a as a
from .step4a import require

FORMAT = "pr47.corrected.four_stage.v1"


def compare(name, expected, actual, tol=0):
    """Absolute errors only. Preserve the first divergent position even on failure."""
    x, y = np.asarray(expected), np.asarray(actual)
    require(x.shape == y.shape, f"{name}: {x.shape} vs {y.shape}")
    if x.dtype.kind == "f":
        delta = np.abs(x - y)
        delta[np.isnan(x) & np.isnan(y)] = 0
        bad = ~np.isfinite(delta) | (delta > tol)
        peak = float(delta.max(initial=0))
    else:
        bad = x != y
        peak = 0
    if np.any(bad):
        at = tuple(np.argwhere(bad)[0])
        raise ValueError(f"{name}: {bad.sum()} differences, first {at}: {x[at]} vs {y[at]}, max {peak}")
    return peak


def features(bundle, X, training=False):
    s, r, p = bundle["upstream"]
    if training:
        f, bins = s.transform_rows(X), r.bins_for_rows(X)
        raw = p.engineer.transform(X)
        g = p.serving.cleaner.transform(raw[p.serving.features])
    else:
        f, bins, g = s.transform_new_rows(X), r.bins_for_new_rows(X), p.serving.engineer(X)
    frames = (f, bins, g)
    require(all(t.index.equals(X.index) for t in frames), "feature order")
    require("decay_x_density" not in g and list(g) == list(p.serving.features), "Stage 3 schema")
    return frames


def infer(bundle, X):
    """Public raw-row path. Return native actions, separate B and research review outputs."""
    arm = bundle["arm"]
    require(bundle["format"] == FORMAT and arm in a.ARMS and bundle["policy"] == "full_coverage",
            "unknown cascade or operating policy")
    require(X.index.is_unique and len(X) and list(X) == bundle["schema"], "raw schema or row identity")
    s, r, p = bundle["upstream"]
    with ex._quiet():
        prob = s.predict_proba_new_rows(X)
        if isinstance(prob, (pd.Series, pd.DataFrame)):
            require(prob.index.equals(X.index), "Stage 1 order")
        prob = np.asarray(prob, float)
        prob = prob[:, 1] if prob.ndim == 2 else prob
        pred, conf, route = ex._route_arrays(arm, r.route_new_rows(X))
        third = p.scores_new_rows(X)
    require(third.index.equals(X.index), "Stage 3 order")
    base = float(r.router.training_base_rate)
    out = dict(rows=X.index.to_numpy(dtype=np.int64), stage1_proba=prob,
               stage1_flag=prob >= s.optimal_threshold, stage2_pred=np.asarray(pred, np.int64),
               stage2_confidence=np.asarray(conf, float), stage2_decision=np.asarray(route, str),
               router_base_rate=np.full(len(X), base), router_score=streams.route_transform(route, conf, base))
    out.update({"stage3_" + c: third[c].to_numpy() for c in third})
    E = pd.DataFrame({k: out[v] for k, v in streams.HISTORICAL.items()}, index=X.index)
    m = bundle["models"]
    ref = m["reference"]
    if arm == "glass":
        formula = a.pred.formula(ref["model"], E, False)
        score, decision, u, integrity = a.formula_margin(formula)
        require(not integrity["vote_differs_from_margin"], "formula vote")
        out["formula_terms"] = formula["terms"]
    else:
        u = score = a.n.MetaXGB([]).score(ref["model"], E).ranking.to_numpy(float)
        decision = (score >= ref["cut"]).astype(np.int8)
        out["meta"] = a.n.meta_features(E).to_numpy(float)
        out.update({"rf_" + k: np.asarray(v) for k, v in r.router.last_scores_.items()})
    out.update({"R.score": score, "R.u": u, "R.decision": decision, "R.cut": np.full(len(X), float(ref["cut"])),
                "R.confidence": np.abs(u - ref["cut"]), "action": decision.copy(), "B.score": out["stage3_raw"]})
    require(np.isfinite(score).all() and np.array_equal(u >= ref["cut"], decision), "native cut")
    b = bundle["B"]["matching"]
    if b["status"] == "attained":
        out["B.decision"] = a.V.apply_cut(out["B.score"], b)
        if b["cut"] is not None:
            out["B.confidence"] = np.abs(out["B.score"] - b["cut"])
    for name, lock in (m.get("policies") or {}).items():
        trace = a.RR.trace(lock, u, out["stage2_decision"])
        fields = trace["fields"]
        compare(name, decision, fields["decision"])
        for col in ("q", "eta", "review"):
            out[f"policy.{name}.{col}"] = np.asarray(fields[col])
    return out


def rules(router, bins, out):
    """Replay first matching rule in pass order. The rule number indexes the recorded catalogue."""
    fired = np.full(len(bins), -1, dtype=int)
    conf = np.zeros(len(bins))
    route = np.full(len(bins), "uncertain", dtype="U9")
    catalogue = []
    for tag, group in (("pass1", router.pass1_rules), ("pass2", router.pass2_rules)):
        for rule in group:
            mask = fired < 0
            for col, value in rule.segment:
                mask &= (bins[col] == value).to_numpy()
            precision = float(router._get_rule_precision(rule))
            fired[mask], route[mask], conf[mask] = len(catalogue), tag, precision
            catalogue.append(dict(route=tag, rule_id=getattr(rule, "rule_id", None),
                                  segment=list(rule.segment), confidence=precision))
    compare("first matching pass", out["stage2_decision"], route)
    compare("rule precision", out["stage2_confidence"], conf)
    out["rule"] = fired
    return catalogue, route, streams.route_transform(route, conf, router.training_base_rate)


def trace(bundle, X, out, *, training=False):
    """Audit separately so explanation work is excluded from inference timings."""
    s, r, p = bundle["upstream"]
    router, serving = r.router, p.serving
    start = perf_counter()
    frames = features(bundle, X)
    seconds = perf_counter() - start
    if training:
        for left, right in zip(features(bundle, X, True), frames):
            pd.testing.assert_frame_equal(left, right, check_exact=True)
    info = dict(fallback_columns=None, feature_seconds=seconds, columns=[list(f) for f in frames],
                cuts=[float(s.optimal_threshold), float(p.cut), float(out["R.cut"][0])],
                tied_rows=int(X.contact_day.duplicated(keep=False).sum()), references=[])
    for i, (builder, frame) in enumerate(zip((s.feature_state_.serving_builder, r.engineer, serving.pipeline), frames)):
        enc = builder.encode(X).require_eligible()
        av = enc.availability
        n = builder.reference_.history_size(av.as_of_day.to_numpy())
        compare("prior history", n, av.history_rows)
        require(np.all(n == np.searchsorted(builder.reference_.day, av.as_of_day, side="left")), "same-day history")
        info["references"].append(dict(identity=builder.identity(), counts=enc.counts(),
                                       flags={c: int(av[c].sum()) for c in av if av[c].dtype == bool}))
        out[f"features{i+1}"] = frame.to_numpy(float)
        out[f"history{i+1}"] = n
        flags = av.select_dtypes(include="bool")
        info["fallback_columns"] = list(flags)
        out[f"fallback{i+1}"] = flags.to_numpy()
    _, bins, g = frames
    if bundle["arm"] == "opaque":
        from blackbox_pipeline.models.rf_router.router.base import apply_cuts
        t = router.thresholds_
        pred, route = apply_cuts(out["rf_p1"], out["rf_p2"], t.t1, t.t2)
        compare("RF remainder", out["rf_p1"] < t.t1, np.isnan(out["rf_p2"]))
        compare("RF calls", pred, out["stage2_pred"])
        compare("RF passes", route, out["stage2_decision"])
        compare("band confidence", router.bands_.assign(route), out["stage2_confidence"])
        meta = pd.DataFrame(out["meta"], columns=a.n.STAGE4_FEATURES, index=X.index)
        score = a.n.MetaXGB([]).estimator.positive_proba(bundle["models"]["reference"]["model"], meta)
        compare("Meta vector", out["R.score"], score)
        info.update(rf_cuts=[float(t.t1), float(t.t2)], meta_columns=list(meta), bands=router.fit_report_.bands)
    else:
        catalogue, route, evidence = rules(router, bins, out)
        model = serving.model
        terms = np.asarray(model.eval_terms(g), float)
        intercept = float(np.asarray(model.intercept_).item())
        total = terms.sum(axis=1) + intercept
        err = compare("EBM additive", model.decision_function(g), total, stage3.TRACE_TOLERANCE)
        raw = expit(total)
        compare("EBM probability", out["stage3_raw"], raw, streams.TOLERANCE)
        cal = _apply_calibrator(serving.calibrator, raw)
        compare("EBM mapped", out["stage3_calibrated"], cal, streams.TOLERANCE)
        E = pd.DataFrame(dict(stage1_proba=out["stage1_proba"], stage3_proba=cal,
                              route=route, router_score=evidence, router_base_rate=router.training_base_rate), index=X.index)
        config = a._formula_config(bundle["models"]["reference"]["model"])
        rebuilt = a.pred.formula(config, E, False)
        margin, decision, _, _ = a.formula_margin(rebuilt)
        compare("formula terms", out["formula_terms"], rebuilt["terms"], streams.TOLERANCE)
        compare("formula margin", out["R.score"], margin, streams.TOLERANCE)
        compare("reconstructed action", out["action"], decision)
        out["ebm_terms"] = terms
        info.update(rules=catalogue, intercept=intercept, terms=list(model.term_names_), additive_error=err,
                    formula=config, margin_ties=int((margin == 0).sum()))
    return info
