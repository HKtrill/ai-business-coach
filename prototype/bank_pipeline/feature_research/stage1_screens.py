"""PR 44 Step 3A. Fixed-setting descriptive screens inside outer training partitions."""
from hashlib import sha256
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from threadpoolctl import threadpool_limits

from blackbox_pipeline.models.mlp.estimator import Stage1MLPClassifier
from feature_research import encoding_audit as audit, temporal_validity as tv
from feature_research import research_records as rr, upstream_registration as reg
from glass_pipeline.glass_router.pipeline import fold_fingerprint
from shared.metrics import binary_metrics
from shared.pinned_artifacts import sha256_file
from shared.stage1.feature_engineering import LRFeatureEngineer
from shared.stage1.oof_calibration import base_scores, make_calibrator
from shared.stage3.data import FoldPlan
from stage1_calibration.evidence import stratified_row_weights

REGISTRATION = "c2_20261128_103601"
NAME = "stage1_screens"
METRICS = ["log_loss", "brier", "ece", "pr_auc", "roc_auc"]
# R1 shares exactly the same supported model-fitting, stopping and scoring rows.
# R2 uses the full accepted feature population, including the initial contact days.
PAIRS = {"lr": ["R1"], "mlp": ["R1", "R2"]}


def _cohort(day, y, fit):
    """Reserve only fitting history needed to support the earliest scored state."""
    for first in np.unique(day[fit]):
        if first < tv.COLD_START_DAYS:
            continue
        warm = fit[day[fit] < first]
        if (len(warm) >= tv.MIN_STATE_ROWS and y[warm].sum() >= tv.MIN_STATE_POSITIVES
                and np.unique(day[warm]).size >= 2):
            return first, warm
    raise ValueError("Insufficient fitting history for the registered candidate")


def _design(X, y, T, cellular, fit, query, arm, contrast, candidate, settings):
    day = T.day.to_numpy()
    warm = fit[:0]
    if contrast == "R1":
        first, warm = _cohort(day, y, fit)
        fit = fit[day[fit] >= first]
        query = query[day[query] >= first]
    split = arm == "mlp"
    split_settings = settings
    if split and settings["mlp_kwargs"].get("split_seed") is not None:
        split_settings = {**settings, "mlp_kwargs": {**settings["mlp_kwargs"],
                          "random_state": settings["mlp_kwargs"]["split_seed"]}}
    grad, stop = tv._es_split(y[fit], split_settings) if split else (np.arange(len(fit)), fit[:0])
    isolated = split and (contrast == "R1" or candidate)
    encoder_rows = np.r_[warm, fit[grad if isolated else np.arange(len(fit))]]
    rows = np.r_[fit, query]
    fallback = None
    if contrast == "R1" and candidate:
        bank = tv.StateBank(X, y, day, encoder_rows)
        enc = tv.rule_states(bank, X, T, tv.PRIMARY, rows)
        if (not enc["available"].all() or enc["history_rows"].min() < tv.MIN_STATE_ROWS
                or enc["history_positives"].min() < tv.MIN_STATE_POSITIVES):
            raise ValueError("Unsupported past-only state")
        fallback = int(enc["euribor_fallback"][len(fit):].sum())
    else:
        enc, = tv._accepted_encode(X, y, encoder_rows, rows)
    matrix = tv._matrix(cellular, enc, rows)
    a, b = tv._scaled(matrix[:len(fit)], matrix[len(fit):],
                      fit_on=matrix[grad] if isolated else None)
    return a, b, fit, query, grad, stop, fallback


def _folds(y, rows, n):
    ids = FoldPlan.build(y[rows], n, 42).fold_id
    return [(rows[ids != k], rows[ids == k]) for k in range(n)]


def _scores(X, y, T, cellular, fit, query, arm, contrast, candidate, settings, ledger, budget, label):
    """One fitting-local three-subfold sigmoid map and one independently preprocessed base refit."""
    inner_scores, inner_rows = [], []
    start_count = len(ledger)
    start_seconds = sum(e["seconds"] for e in ledger)
    tick = perf_counter()
    for k, (tr, ev) in enumerate([*_folds(y, fit, 3), (fit, query)]):
        if len(ledger) >= budget["cap"] or start_seconds + perf_counter()-tick >= 3600*budget["hours_max"]:
            raise RuntimeError(f"{arm}: registered fit/time budget exhausted")
        t = perf_counter()
        a, b, rows, evaluated, grad, stop, fallback = _design(
            X, y, T, cellular, tr, ev, arm, contrast, candidate, settings)
        prep = perf_counter()-t
        model = (LogisticRegression(**settings["lr_kwargs"]) if arm == "lr"
                 else Stage1MLPClassifier(**settings["mlp_kwargs"]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(a, y[rows])
        for w in caught:
            warnings.warn(f"{label}/{arm}/{contrast}/{candidate}/{k}: {w.message}", w.category)
        score = base_scores(model, b)
        info = dict(context=label, contrast=contrast, candidate=candidate, calibration_fold=k,
                    fitting_rows=len(rows), fitting_positive=int(y[rows].sum()), gradient_rows=len(grad),
                    fit_ids=sha256(X.index[rows].to_numpy(dtype="<i8").tobytes()).hexdigest(),
                    stopping_ids=sha256(X.index[rows[stop]].to_numpy(dtype="<i8").tobytes()).hexdigest(),
                    evaluation_ids=sha256(X.index[evaluated].to_numpy(dtype="<i8").tobytes()).hexdigest(),
                    stopping_rows=len(stop), evaluation_rows=len(evaluated), euribor_fallback=fallback,
                    preprocess_seconds=prep, seconds=perf_counter()-t, warnings=[str(w.message) for w in caught])
        if arm == "mlp":
            info.update(rows_per_epoch=model.rows_per_epoch_,
                        steps_per_epoch=int(np.ceil(model.rows_per_epoch_/settings["mlp_kwargs"]["batch_size"])),
                        best_epoch=model.best_epoch_, epochs=len(model.history_),
                        train_loss_first=model.history_.train_loss.iloc[0],
                        train_loss_best=model.history_.train_loss.iloc[model.best_epoch_-1],
                        stopping_log_loss=log_loss(y[rows[stop]], model.predict_proba(a[stop])[:, 1]),
                        best_val_auc=model.best_val_roc_auc_)
        else:
            info["iterations"] = model.n_iter_.tolist()
            info["coefficients"] = model.coef_[0].tolist()
            info["intercept"] = float(model.intercept_[0])
        ledger.append(info)
        if k < 3:
            inner_rows.extend(evaluated)
            inner_scores.extend(score)
    if len(set(inner_rows)) != len(inner_rows) or not set(inner_rows) <= set(fit) or set(fit) & set(query):
        raise ValueError("Calibration boundary mismatch")
    calibrator = make_calibrator("sigmoid").fit(inner_scores, y[inner_rows])
    ledger[-1]["seconds"] = perf_counter()-t
    assert len(ledger) == start_count+4
    return pd.DataFrame(dict(y=y[evaluated], raw=model.predict_proba(b)[:, 1],
                             calibrated=calibrator.predict(score)), index=X.index[evaluated])


def _metrics(frame, column):
    m = binary_metrics(frame.y, frame[column])
    return dict(log_loss=log_loss(frame.y, frame[column]), **{k: m[k] for k in METRICS[1:]})


def _summary(frame):
    out = dict(rows=len(frame), positive=int(frame.y.sum()), prevalence=frame.y.mean())
    for space in ("raw", "calibrated"):
        a, b = [_metrics(frame, f"{space}_{v}") for v in ("ref", "new")]
        out[space] = {"reference": a, "candidate": b, "delta": {k: b[k]-a[k] for k in METRICS}}
    return out


def _screen(summary, unstable, enough):
    d = summary["calibrated"]["delta"]
    if not enough:
        return "inconclusive"
    if (unstable or d["pr_auc"] < -.010 or d["roc_auc"] < -.005 or d["brier"] > .002
            or summary["calibrated"]["candidate"]["ece"] > .05 or d["log_loss"] > .002):
        return "retain reference"
    return "eligible for Step 3B"


def _gate(windows, design):
    """Bootstrap mean within-window AP change, keeping ties and window/class counts intact."""
    if len(windows) != 5 or any(min(f.y.sum(), len(f)-f.y.sum()) < 20 for f in windows):
        return {"status": "inconclusive"}
    u = design["uncertainty"]
    changes = np.zeros(u["replicates"])
    plans = []
    for frame in windows:
        y = frame.y.to_numpy()
        pairs = []
        for v in ("ref", "new"):
            score = frame["calibrated_"+v].to_numpy()
            order = np.argsort(-score, kind="stable")
            ends = np.r_[np.flatnonzero(np.diff(score[order])), len(y)-1]
            pairs.append((order, ends))
        plans.append((y, pairs))
    all_y = np.concatenate([y for y, _ in plans])
    win = np.repeat(np.arange(len(plans)), [len(y) for y, _ in plans])
    for i, draw in enumerate(stratified_row_weights(all_y, win, len(changes), u["seed"])):
        start = 0
        for y, pairs in plans:
            weights = draw[start:start+len(y)]
            start += len(y)
            ap = []
            for order, ends in pairs:
                n = np.cumsum(weights[order])[ends]
                tp = np.cumsum((weights*y)[order])[ends]
                ap.append(np.dot(np.diff(np.r_[0, tp]), tp/np.maximum(n, 1))/tp[-1])
            changes[i] += (ap[1]-ap[0])/5
    lo, hi = np.quantile(changes, [.025, .975])
    point = np.mean([average_precision_score(f.y, f.calibrated_new) -
                     average_precision_score(f.y, f.calibrated_ref) for f in windows])
    return dict(mean_window_ap_delta=point, lower=lo, upper=hi, status="pass" if lo >= -.010 else "veto")


def run(train):
    start = perf_counter()
    design = reg.policy()
    parent = rr.read_run_record(REGISTRATION, "upstream_registration", root=reg.ROOT)
    if (parent["content_sha256"] != rr.content_digest(reg._receipt(reg.ROOT))
            or parent["content_sha256"] != "cbff3028a7a89e22778ccc61de1d1641670665502556a15c07ef3736731f58c1"):
        raise ValueError("Registration receipt mismatch")
    baseline = rr.read_run_record(design["baseline_run"], "upstream_baselines", root=reg.ROOT)
    X, labels = train.X_train, train.y_train
    if (not X.index.equals(labels.index) or not X.index.is_unique
            or dict(train.identities) != baseline["population"]):
        raise ValueError("Training identities differ from Step 2A")
    y = labels.to_numpy(dtype=int)
    required = ["month", "day_of_week", "euribor3m", "contact", "emp.var.rate", "nr.employed"]
    if not np.isfinite(X[required].to_numpy(dtype=float)).all():
        raise ValueError("Missing temporal or Stage 1 input")
    T = audit.build_time_index(X)
    audit.require(audit.time_index_checks(X, T), "contact-day index")
    settings = tv.accepted_settings()
    cellular = tv._quiet(LRFeatureEngineer()._add_cellular_downturn, X.copy()).cellular_downturn.to_numpy()
    outer = FoldPlan.build(y, 5, 42).fold_id
    if fold_fingerprint(outer) != baseline["population"]["shared_fold_fingerprint"]:
        raise ValueError("Research outer fold mismatch")
    run_id = rr.start_run(commit=3, root=reg.ROOT, seeds={"split":42, "bootstrap":4402},
                          notebook=reg.NOTEBOOK, code_files=(reg.NOTEBOOK, "feature_research/stage1_screens.py",
                          "feature_research/temporal_validity.py", "feature_research/encoding_audit.py",
                          "blackbox_pipeline/models/mlp/estimator.py", "shared/stage1/oof_calibration.py"))
    ledger = {arm: [] for arm in PAIRS}
    predictions, random, locks, chronological, gates = {}, {}, {}, {}, {}

    def pair(fit, query, arm, contrast, label):
        frames = [_scores(X, y, T, cellular, fit, query, arm, contrast, c, settings, ledger[arm],
                          design["budgets"][arm.upper()], label) for c in (False, True)]
        a, b = frames
        if not a.y.equals(b.y) or not a.index.is_unique:
            raise ValueError("Paired row identities differ")
        result = a.join(b.drop(columns="y"), lsuffix="_ref", rsuffix="_new")
        result.index.name = "row_id"
        return result

    with threadpool_limits(limits=1):
        for k in range(5):
            pool, untouched = np.flatnonzero(outer != k), np.flatnonzero(outer == k)
            splits = _folds(y, pool, 3)
            print(f"Step 3A: research outer training partition {k+1}/5", flush=True)
            for arm, contrasts in PAIRS.items():
                for contrast in contrasts:
                    key = f"{arm}_{contrast}_outer{k}"
                    chunks, supported = [], True
                    first_fit = len(ledger[arm])
                    for j, (fit, query) in enumerate(splits):
                        reg.check_partition(pool, untouched, fit, query)
                        frame = pair(fit, query, arm, contrast, f"{key}_inner{j}")
                        supported &= min(frame.y.sum(), len(frame)-frame.y.sum()) >= 20
                        chunks.append(frame.assign(inner=j))
                    frame = pd.concat(chunks)
                    predictions[key] = frame
                    random[key] = _summary(frame)
                    unstable = any(e["warnings"] for e in ledger[arm][first_fit:] if e["candidate"])
                    locks[key] = _screen(random[key], unstable, supported)
        lock = rr.write_run_record(run_id, "stage1_random_locks",
                                   dict(parent=parent["content_sha256"], policy=reg.DIGEST, decisions=locks,
                                        paired=random))
        print("Random choices locked:", lock, flush=True)
        for arm in PAIRS:
            frames = []
            for window in tv.chronological_windows(T):
                key = arm+"_"+window["window"]
                fit = np.flatnonzero(T.day.to_numpy() < window["first_day"])
                query = np.flatnonzero(T.period_index.isin(window["period_indices"]))
                frame = pair(fit, query, arm, "R1", key)
                frames.append(frame)
                predictions[key] = frame
                chronological[key] = dict(fit_rows=len(fit), fit_positive=int(y[fit].sum()),
                                          fit_prevalence=y[fit].mean(), **_summary(frame))
            chronological[arm+"_pooled"] = _summary(pd.concat(frames))
            gates[arm] = _gate(frames, design)

    archive = run_id.folder/"stage1_screen_predictions.npz"
    # Each named frame has the same column order, with a split column only for random screens.
    with archive.open("xb") as f:
        np.savez_compressed(f, **{key+"__"+col: values for key, frame in predictions.items()
                                  for col, values in frame.reset_index().to_dict("series").items()})
    cost = {a: dict(base_fits=len(items), calibration_maps=len(items)//4,
                    fit_seconds=sum(i["seconds"] for i in items),
                    fits_left=design["budgets"][a.upper()]["cap"]-len(items)) for a, items in ledger.items()}
    evidence = dict(parent_run=REGISTRATION, parent=parent["content_sha256"], policy=reg.DIGEST,
                    baseline=parent["baseline"], contract=tv.candidate_contract(), settings=settings,
                    population=dict(train.identities), locks_sha256=sha256_file(lock), random=locks,
                    chronological=chronological, gates=gates, fits=ledger, cost=cost,
                    archive=dict(file=archive.name, sha256=sha256_file(archive)),
                    elapsed_seconds=perf_counter()-start,
                    handoff="Use fold-local locks only. A failed or unsupported chronological gate blocks R1. "
                            "R2 concerns stopping isolation alone. Historical shared stopping is reference-only. "
                            "All individual screens are descriptive; only combined LR/MLP receive primary outer evaluation.")
    return rr.write_run_record(run_id, NAME, evidence)


def read_screen(run_id):
    """Verify both records and the aligned prediction archive before notebook readback."""
    data = rr.read_run_record(run_id, NAME, root=reg.ROOT)
    locks = rr.read_run_record(run_id, "stage1_random_locks", root=reg.ROOT)
    folder = reg.ROOT/run_id
    if (data["parent_run"] != REGISTRATION or data["policy"] != reg.DIGEST
            or locks["policy"] != data["policy"] or locks["parent"] != data["parent"]
            or locks["decisions"] != data["random"]
            or sha256_file(folder/"stage1_random_locks.json") != data["locks_sha256"]
            or data["archive"]["file"] != "stage1_screen_predictions.npz"
            or sha256_file(folder/data["archive"]["file"]) != data["archive"]["sha256"]):
        raise ValueError("Stage 1 screening evidence mismatch")
    return data, locks


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", metavar="RUN_ID")
    args = parser.parse_args()
    from feature_research.training_side import draw_training_side
    if args.verify:
        print(read_screen(args.verify)[0]["content_sha256"])
    else:
        print(run(draw_training_side(indices_only=True)))
