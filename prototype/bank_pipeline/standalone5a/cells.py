"""PR 47 compact controls. One inner OOF vector per site, shared by every lock."""
import math
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from blackbox_pipeline.models.mlp.estimator import Stage1MLPClassifier
from blackbox_pipeline.models.mlp.tuning import params_to_kwargs
from blackbox_pipeline.models.xgb.shared_protocol import XGBEstimator
from corrected_cascade import execution, stage1, stage3
from corrected_stage4.step4a import require
from corrected_stage4.inference import compare
from feature_research import arbiter_operating as op, review_reliability as review
from glass_pipeline.ebm.estimator import EBMFactory
from glass_pipeline.lr.penalty import penalty_kwargs
from shared.features import schemas
from shared.features.fitting import rows_sha256
from shared.stage1.oof_calibration import base_scores, make_calibrator
from shared.stage3.calibration import calculate_ece
from shared.stage3.data import BalancedWeights, FeatureCleaner, FoldPlan
from shared.thresholds import optimize_threshold_cv
from upstream_regeneration.records import canonical

RAW = ("age job marital education default housing loan contact month day_of_week campaign previous "
       "emp.var.rate cons.price.idx cons.conf.idx euribor3m nr.employed").split()
FIRST = ("lr", "mlp")
LEARNERS = (*FIRST, "ebm", "xgb")
CELLS = tuple(f"{m}_{view}" for m in LEARNERS for view in ("original", "engineered"))


def specifications():
    settings = execution.registered_settings()
    result = {}
    for cell in CELLS:
        name, view = cell.split("_")
        source = getattr(settings, name)
        features = schemas.STAGE1_FEATURES if name in FIRST else schemas.STAGE3_FEATURES
        if name == "lr":
            p = source["params"]
            params = dict(C=p["C"], solver="saga", random_state=42, max_iter=5000, class_weight="balanced",
                          **penalty_kwargs(p["penalty"], p["l1_ratio"]))
        elif name == "mlp":
            params = params_to_kwargs(source["params"], **source["fixed"])
            params.update(imbalance="oversample", split_seed=42)
        else:
            params = source["params"]
        result[cell] = dict(learner=name, view=view, columns=RAW if view == "original" else list(features),
                            params=params, weighting="oversample" if name == "mlp" else "balanced",
                            transform="standardize" if name in FIRST else "FeatureCleaner",
                            score="decision_function" if name == "lr" else "positive_proba",
                            cut_scale="calibrated" if name in FIRST else "raw",
                            config=(dict(method="sigmoid", beta=2, grid=source["threshold_grid"])
                                    if name in FIRST else source["config"]))
    return canonical(result)


def partition(y):
    return np.asarray(FoldPlan.build(y, n_splits=3, random_state=42).fold_id, dtype=int)


def design(spec, pool, tr, va, cache, key):
    """Cache only within one outer pool, sharing the identical EBM/XGB representation."""
    name = spec["learner"]
    X, y = pool.X_fit.iloc[tr], pool.y_fit.iloc[tr]
    require(not X.index.intersection(va.index).size, "fit/query overlap")
    stopping = stage1.stopping_split({"fixed": spec["params"]}) if name == "mlp" else None
    gradient, stop = stopping.split(y.to_numpy()) if stopping else (np.arange(len(y)), None)
    info = dict(train=rows_sha256(X.index), query=rows_sha256(va.index), rows=len(y), positives=int(y.sum()),
                gradient=rows_sha256(X.index[gradient]), stopping=None if stop is None else rows_sha256(X.index[stop]))
    if spec["view"] == "original":
        A, B = X[RAW], va[RAW]
    else:
        token = (name if name in FIRST else "stage3", key, info["train"], info["query"])
        if token not in cache:
            make = pool.stage1_engineer(stopping=stopping) if name in FIRST else pool.stage3_pipeline()
            engineer = make().fit(X, y)
            if stopping:
                compare("MLP excluded stopping rows", stop, engineer.stopping_rows_)
            ref = engineer.serving_builder.reference_
            expected = pool.X_history.index.append(X.index[gradient])
            compare("history + fitting parents", np.sort(expected), np.sort(ref.row_ids))
            cache[token] = (engineer.transform(X), engineer.transform(va), ref.digest())
        A, B, info["reference"] = cache[token]
    for frame, rows in ((A, X.index), (B, va.index)):
        require(list(frame) == spec["columns"] and frame.index.equals(rows) and
                np.isfinite(frame.to_numpy(float)).all(), f"{name}/{key}: design")
    transform = StandardScaler().fit(A.iloc[gradient]) if name in FIRST else FeatureCleaner().fit(A)
    return transform.transform(A), y, transform.transform(B), stop, info


def predict(spec, pool, tr, va, cache, key, charge):
    A, y, B, stop, info = design(spec, pool, tr, va, cache, key)
    name, params = spec["learner"], spec["params"]
    if name in FIRST:
        model = LogisticRegression(**params) if name == "lr" else Stage1MLPClassifier(**params)
        charge(key)
        model.fit(A, y)
        if name == "mlp":
            compare("MLP stopping positions", stop, model.stopping_rows_)
            info.update(epoch=model.best_epoch_, epochs=len(model.history_), validation_auc=model.best_val_roc_auc_,
                        rows_per_epoch=model.rows_per_epoch_)
        else:
            info["iterations"] = int(model.n_iter_[0])
            require(info["iterations"] < model.max_iter, "SAGA cap reached, no extra fits authorized")
        raw = base_scores(model, B)
    else:
        factory = EBMFactory(interactions=[], n_jobs=1) if name == "ebm" else XGBEstimator(n_jobs=1)
        weights = BalancedWeights.balanced(y)
        info.update(weights=weights.to_dict())
        charge(key)
        model = factory.fit(params, A, y, weights.vector)
        raw = factory.positive_proba(model, B)
    require(raw.shape == (len(va),) and np.isfinite(raw).all(), f"{key}: raw score")
    return raw, info


def gate(spec, raw, y):
    cfg = spec["config"]
    if spec["learner"] in FIRST:
        return "sigmoid"
    return "isotonic" if calculate_ece(y, raw, cfg["ece_bins"]) > cfg["ece_threshold"] else "identity"


def calibrate(spec, raw, y, charge):
    method = gate(spec, raw, y)
    if method != "identity":
        charge("map")
    if method == "sigmoid":
        m = make_calibrator(method).fit(raw, y)
        return dict(method=method, a=float(m.a_), b=float(m.b_))
    m, active = stage3.calibration_gate(spec["config"], raw, y)
    require(active == (method == "isotonic"), "stage 3 gate")
    if active:
        return dict(method=method, x=m.X_thresholds_.tolist(), y=m.y_thresholds_.tolist())
    return dict(method=method)


def mapped(mapping, raw):
    if mapping["method"] == "sigmoid":
        m = make_calibrator("sigmoid")
        m.a_, m.b_ = mapping["a"], mapping["b"]
        p = m.predict(raw)
    elif mapping["method"] == "isotonic":
        p = np.interp(raw, mapping["x"], mapping["y"])
    else:
        require(mapping["method"] == "identity", "unknown map")
        p = raw.copy()
    require(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(), "probability")
    return p


def lock(spec, inner, y, mapping):
    raw = inner["raw"]
    require(mapping["method"] == gate(spec, raw, y), "map gate mismatch")
    cfg = spec["config"]
    p = mapped(mapping, raw)
    if spec["learner"] in FIRST:
        cut = optimize_threshold_cv(y, p, beta=cfg["beta"], grid_spec=cfg["grid"])[0]
        score = p
    else:
        cut = stage3.raw_cut(cfg, raw, y)
        score = raw
    # The control ranks by proximity to its own native cut. No learned risk model.
    policy = review.select(y, (score >= cut).astype(int), -np.abs(score - cut), inner["inner"])
    return canonical(dict(mapping=mapping, cut=cut, policy=policy))


def issue(spec, frozen, raw):
    p = mapped(frozen["mapping"], raw)
    score = p if spec["cut_scale"] == "calibrated" else raw
    cut = frozen["cut"]
    full = (score >= cut).astype(np.int8)
    confidence = np.abs(score - cut)
    tau = [math.inf if x is None else x for x in frozen["policy"]["tau"]]
    defer = review.review_mask(-confidence, full, tau)
    return dict(raw=raw, probability=p, score=score, confidence=confidence, full=full,
                review=defer, action=np.where(defer, -1, full).astype(np.int8))


def fit_site(spec, pool, query, cache, charge, seal):
    X, y = pool.X_fit, pool.y_fit
    fold = partition(y)
    raw = np.full(len(y), np.nan)
    fits = {}
    for j in range(3):
        tr, va = np.flatnonzero(fold != j), np.flatnonzero(fold == j)
        key = f"inner{j}"
        raw[va], fits[key] = predict(spec, pool, tr, X.iloc[va], cache, key, charge)
    require(np.isfinite(raw).all(), "incomplete OOF")
    inner = dict(rows=X.index.to_numpy(), raw=raw, inner=fold)
    frozen = lock(spec, inner, y.to_numpy(), calibrate(spec, raw, y.to_numpy(), charge))
    seal(inner, frozen, fits)
    outer, fit = predict(spec, pool, np.arange(len(y)), query, cache, "outer", charge)
    return dict(rows=query.index.to_numpy(), **issue(spec, frozen, outer)), fit


def evaluate(y, out):
    full, review_mask = out["full"], out["review"]
    return dict(full=op.summary(y, full, np.ones(len(y), bool)), selective=op.summary(y, full, ~review_mask),
                safeguards=review.evaluate(y, full, review_mask, review.CAPS["primary"]))
