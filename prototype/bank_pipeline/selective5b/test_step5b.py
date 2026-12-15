"""Targeted Step 5B tests: thresholds, abstention actions, ties, denominators, the label guard, one synthetic
end-to-end pass (locks, release, evaluation, figures) and the runner's continuation. Synthetic data only; no archive,
model or outer outcome is read."""
import json
from fractions import Fraction
from math import ceil

import numpy as np
import pytest
from scipy.special import expit

from feature_research import research_records as records
from feature_research import stage_value as S
from feature_research import stage_value_inputs as V
from upstream_regeneration.records import canonical
from selective5b import analysis as an
from selective5b import selective as sel
from selective5b import sources as src


# --------------------------------------------------------------------------- thresholds and ties
def test_shared_lock_keeps_whole_ties():
    c = np.array([.9, .8, .8, .8, .5, .5, .2, .1, .1, 0.])
    locks = sel.shared_lock(c, (Fraction(2, 10), Fraction(5, 10), Fraction(1)))
    assert [lk["threshold"] for lk in locks] == [.8, .5, 0.]
    assert [lk["fitting_kept"] for lk in locks] == [4, 6, 10]          # ties retained together, never split
    assert [lk["exact"] for lk in locks] == [False, False, True]
    a = sel.apply_threshold(np.ones(10, int), c, .8)
    assert (a == sel.ABSTAIN).sum() == 6 and set(np.unique(a)) == {sel.ABSTAIN, 1}


def test_class_lock_and_independent_application():
    c = np.array([.9, .7, .7, .1, .6, .4, .4, .2])
    d = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    lk = sel.class_lock(c, d, (Fraction(1, 2), Fraction(1)))
    assert lk["positive"][0]["threshold"] == .7 and lk["positive"][0]["fitting_kept"] == 3
    assert lk["negative"][0]["threshold"] == .4 and lk["negative"][0]["fitting_kept"] == 3
    a = sel.apply_class(d, c, .7, .4)
    assert a.tolist() == [1, 1, 1, -1, 0, 0, 0, -1]
    assert sel.apply_class(d, c, None, None).tolist() == [-1] * 8
    empty = sel.class_lock(c, np.ones(8, int), (Fraction(1, 2),))
    assert empty["negative"][0]["status"].startswith("infeasible")


def _groups(c):
    vals = np.unique(c)[::-1]
    return [np.inf] + list(vals)


def test_split_lock_matches_exhaustive_search():
    rng = np.random.default_rng(3)
    for trial in range(25):
        n = 40
        y = (rng.random(n) < .35).astype(int)
        d = (rng.random(n) < .5).astype(int)
        c = np.round(rng.random(n), 1)                     # many ties
        for g in (Fraction(3, 10), Fraction(7, 10), Fraction(1)):
            for w in ((1., 1.), (1., 2.)):
                got = sel.split_lock(y, d, c, g, w)
                best = None
                for tp_cut in _groups(c[d == 1]):
                    for tn_cut in _groups(c[d == 0]):
                        keep = np.where(d == 1, c >= tp_cut, c >= tn_cut)
                        if keep.sum() < ceil(g * n):
                            continue
                        fp = int(np.sum(keep & (d == 1) & (y == 0)))
                        fn = int(np.sum(keep & (d == 0) & (y == 1)))
                        tp = int(np.sum(keep & (d == 1) & (y == 1)))
                        key = (w[0] * fp + w[1] * fn, -int(keep.sum()), -tp, int(np.sum(keep & (d == 1))))
                        best = key if best is None or key < best else best
                a = sel.apply_class(d, c, got["t_pos"], got["t_neg"])
                keep = a != sel.ABSTAIN
                fp, fn = int(np.sum((a == 1) & (y == 0))), int(np.sum((a == 0) & (y == 1)))
                tp = int(np.sum((a == 1) & (y == 1)))
                assert (w[0] * fp + w[1] * fn, -int(keep.sum()), -tp, int(np.sum(a == 1))) == best, (trial, g, w)
                assert got["fitting_kept"] == keep.sum() and np.array_equal(a[keep], d[keep])


def test_joint_lock_matches_exhaustive_search_and_replays():
    rng = np.random.default_rng(5)
    for trial in range(25):
        n = 36
        y = (rng.random(n) < .4).astype(int)
        s = np.round(rng.normal(size=n) + y, 1)
        vals = np.unique(s)
        G = len(vals)
        for g in (Fraction(2, 10), Fraction(6, 10), Fraction(1)):
            for (w, floor) in (((1., 1.), 0), ((1., 2.), 0), ((1., 1.), int(.6 * y.sum()))):
                got = sel.joint_lock(s, y, g, w, floor)
                best = None
                for acc in range(G + 1):
                    for rej in range(G + 1 - acc):
                        hi = s >= vals[G - acc] if acc else np.zeros(n, bool)
                        lo = s <= vals[rej - 1] if rej else np.zeros(n, bool)
                        keep = hi | lo
                        tp = int(np.sum(hi & (y == 1)))
                        if keep.sum() < ceil(g * n) or tp < floor:
                            continue
                        fp, fn = int(np.sum(hi & (y == 0))), int(np.sum(lo & (y == 1)))
                        key = (w[0] * fp + w[1] * fn, -int(keep.sum()), -tp, acc)
                        best = key if best is None or key < best else best
                if best is None:
                    assert got["status"].startswith("infeasible")
                    continue
                a = sel.apply_joint(s, got["policy"])
                fp, fn = int(np.sum((a == 1) & (y == 0))), int(np.sum((a == 0) & (y == 1)))
                tp, kept = int(np.sum((a == 1) & (y == 1))), int(np.sum(a != sel.ABSTAIN))
                assert (w[0] * fp + w[1] * fn, -kept, -tp) == best[:3], (trial, g, w, floor)
                assert (got["fitting_kept"], got["fitting_tp"], got["fitting_fp"], got["fitting_fn"]) == (kept, tp, fp, fn)


def test_precision_recut_matches_exhaustive_search():
    rng = np.random.default_rng(9)
    for _ in range(30):
        n = 50
        y = (rng.random(n) < .3).astype(int)
        s = np.round(rng.random(n) + .4 * y, 2)
        target = float(rng.uniform(.2, .8))
        got = sel.recut_precision(s, y, target)
        cands = []
        for v in np.unique(s):
            dd = s >= v
            prec = (dd & (y == 1)).sum() / dd.sum()
            if prec >= target:
                cands.append(((dd & (y == 1)).sum(), v))
        if not cands:
            assert got["status"] == "infeasible"
            continue
        tp = max(t for t, _ in cands)
        assert got["status"] == "attained" and got["cut"] == max(v for t, v in cands if t == tp)
        d = sel.apply_recut(s, got)
        assert sel.precision_of(d, y) >= target


# --------------------------------------------------------------------------- denominators
def test_point_denominators_and_undefined_ratios():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    native = np.array([1, 1, 0, 0, 1, 1, 0, 0, 0, 0])
    a = np.array([1, -1, 0, -1, 1, -1, 0, 0, -1, 0])
    p = sel.point(y, a, native)
    assert (p["tp"], p["fp"], p["fn"], p["tn"]) == (1, 1, 1, 3)
    assert p["coverage"] == .6 and p["abstained"] == 4
    assert p["effective_recall"] == .25                    # over all 4 positives
    assert p["retained_recall"] == .5                      # over the 2 retained positives
    assert p["precision"] == .5 and p["npv"] == .75 and p["selective_accuracy"] == 4 / 6
    assert p["selective_risk"] == (1 + 2) / 6 and p["effective_f2"] == 5 / (1 + 1 + 16)
    assert (p["abstained_native_tp"], p["abstained_native_fp"], p["abstained_native_fn"],
            p["abstained_native_tn"]) == (1, 1, 1, 1)
    assert p["removed_incorrect"] == 2 and p["removed_correct"] == 2
    assert p["enrichment"]["deferred_error_rate"] == .5 and p["enrichment"]["retained_error_rate"] == 2 / 6
    none = sel.point(y, np.full(10, -1), native)
    assert none["precision"] is None and none["selective_accuracy"] is None and none["coverage"] == 0
    assert none["supported"] is False


def test_curve_points_match_direct_counts():
    rng = np.random.default_rng(1)
    y = (rng.random(300) < .2).astype(int)
    d = (rng.random(300) < .4).astype(int)
    c = np.round(rng.random(300), 2)
    cuts, cnt = sel.fixed_curve(y, d, c)
    for i in (1, 50, len(cuts) - 1):
        keep = c >= cuts[i]
        a = sel.actions(d, keep)
        direct = sel.point(y, a)
        via = an.curve_point(cnt[i], int(y.sum()), len(y))
        for key in ("coverage", "precision", "npv", "effective_recall", "selective_accuracy", "abstained_positive"):
            assert direct[key] == via[key]


# --------------------------------------------------------------------------- label guard and alignment
def test_label_guard():
    rows = np.arange(100, 110)
    lab = src.Labels(rows, np.arange(10) % 2, np.repeat(np.arange(5), 2))
    assert lab.fitting(0, rows[2:]).tolist() == [0, 1, 0, 1, 0, 1, 0, 1]
    with pytest.raises(Exception):
        lab.fitting(0, rows[:3])
    with pytest.raises(Exception):
        lab.outer(rows)
    lab.release("a" * 64)
    assert lab.outer(rows[::-1]).tolist() == (np.arange(10) % 2)[::-1].tolist()


def test_pooled_actions_need_every_fold():
    fold = np.repeat(np.arange(5), 3)
    parts = {k: np.full(3, k % 2, np.int8) for k in range(5)}
    assert an._pooled(fold, parts).tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    parts[3] = None
    assert an._pooled(fold, parts) is None                 # never dropped or imputed


# --------------------------------------------------------------------------- synthetic end to end
def _arm_rows(rng, y, kind):
    """Channels of one synthetic arm for rows with labels y (scores carry signal; calls at the native rule)."""
    n = len(y)
    z = rng.normal(size=n) + 1.2 * y
    if kind == "glass":
        m = np.tanh(z / 2 - .35)
        d = (m > 0).astype(np.int8)
        u0 = .5 + .5 * m
        u = np.where(d == 1, np.maximum(u0, np.nextafter(.5, 1.)), np.minimum(u0, .5))
        cut, score = float(np.nextafter(.5, 1.)), m
    else:
        score = np.round(expit(z - 1.1), 3)
        cut = .5
        d = (score >= cut).astype(np.int8)
        u = score
    conf = np.abs(u - cut)
    eta = -1. - 6 * conf + .2 * rng.normal(size=n)
    route = np.where(z < -.5, "pass1", np.where(z > 1.6, "pass2", "uncertain"))
    p1 = np.clip(expit(z - 1.5 + .5 * rng.normal(size=n)), 1e-4, 1 - 1e-4)
    r3 = expit(z - 1.4 + .4 * rng.normal(size=n))
    p3 = np.round(r3, 2)
    return dict(score=score, u=u, cut=cut, d=d, confidence=conf, eta=dict(primary=eta, control=eta + .05),
                route=route.astype(str), p1=p1, p3=p3, r3=r3, s1flag=(p1 >= .2).astype(np.int8),
                s3flag=(r3 >= .3).astype(np.int8))


def synthetic(seed=0, per_block=300, refused=6):
    rng = np.random.default_rng(seed)
    M = 5 * per_block
    rows_all = np.arange(1000, 1000 + M, dtype=np.int64)
    block = np.repeat(np.arange(5), per_block).astype(np.int8)
    y_all = (rng.random(M) < .15).astype(np.int8)
    eligible = np.ones(M, bool)
    for k in range(5):
        eligible[np.flatnonzero(block == k)[:refused]] = False
    rows, fold, y = rows_all[eligible], block[eligible], y_all[eligible]
    labels = src.Labels(rows_all, y_all, block)
    inp = dict(rows=rows, fold=fold, arms={}, identities=src.IDENTITIES)
    for arm in ("glass", "opaque"):
        o = _arm_rows(rng, y, arm)
        o["cut"] = np.full(len(y), o["cut"])
        o["B"] = dict(score=o["r3"], d=(o["r3"] >= .35).astype(np.int8))
        fit, info = {}, {}
        for k in range(5):
            m = eligible & (block != k)
            yf = y_all[m]
            F = _arm_rows(rng, yf, arm)
            F["rows"] = rows_all[m]
            T = float(np.sum((F["d"] == 1) & (yf == 1)) / yf.sum())
            info[k] = dict(T=T, P3P4=dict(chosen="stage3_raw", matching=canonical(V.matched_cut(F["r3"], yf, T))),
                           B=None, branch="synthetic", primary="control", policies={})
            fit[k] = F
        inp["arms"][arm] = dict(o, fit=fit, step4a=info)
    h = dict(rows=rows_all, fold=block.astype(int), y=y_all, native={}, common={}, columns={}, inner_rows={},
             inner_labels={})
    for k in range(5):
        h["inner_rows"][k] = rows_all[block != k]
        h["inner_labels"][k] = y_all[block != k]
    pos = np.searchsorted(rows_all, rows)
    for col, kind in (("pr45.glass", "glass"), ("pr45.opaque", "opaque"),
                      ("pr45.crossover.glass_upstream_meta", "opaque"),
                      ("pr45.crossover.opaque_upstream_formula", "glass"), ("pr46.glass_B", "opaque")):
        c = _arm_rows(rng, y_all, kind)
        inner = {k: _arm_rows(rng, y_all[block != k], kind)["d"] for k in range(5)}
        h["common"][col] = dict(role=col, score=c["score"][pos], d=c["d"][pos], probability=None, inner=inner,
                                configuration=col, population="synthetic", feature_access="synthetic",
                                denominator="synthetic", score_type="synthetic", design="synthetic")
        if col in ("pr45.glass", "pr45.opaque"):
            h["columns"][col] = dict(inner=inner)
    h["historical"] = dict(glass=["pr45.glass", "pr45.crossover.glass_upstream_meta", "pr46.glass_B"],
                           opaque=["pr45.opaque", "pr45.crossover.opaque_upstream_formula"])
    inp["pr45"] = h
    inp["recorded"] = dict(pr39=dict(cells={}), external=[dict(citation="synthetic")])
    return inp, labels, y


def test_synthetic_end_to_end(monkeypatch, tmp_path):
    monkeypatch.setattr(S, "REPLICATES", 120)
    inp, labels, y = synthetic()
    with pytest.raises(Exception):
        labels.outer(inp["rows"])
    locks = an.lock_phase(inp, labels)
    digest = records.content_digest(dict(locks=locks))
    assert canonical(locks) == locks                       # JSON-ready, deterministic
    assert an.lock_phase(inp, labels) == locks
    for arm in ("glass", "opaque"):
        for k in range(5):
            L = locks["arms"][arm][str(k)]
            assert L["control"]["replayed"] and len(L["F.shared.reliability"]) == len(sel.GRID)
            assert L["F.shared.margin"][-1]["threshold"] == 0.        # g = 1 keeps every row
    labels.release(digest)
    body, arrays = an.evaluate_phase(inp, labels, locks)
    assert canonical(body)                                  # JSON-safe (no NaN, no numpy types)
    N, P = len(y), int(y.sum())
    for arm in ("glass", "opaque"):
        pol = body["arms"][arm]["policies"]
        nat = pol["native"]["pooled"]
        full = pol["F.shared.reliability@1.00"]["pooled"]
        assert full["coverage"] == 1. and full["tp"] == nat["tp"] and full["fp"] == nat["fp"]
        for name, e in pol.items():
            if e["status"] == "locked" and e.get("pooled") and "tp" in e["pooled"]:
                p = e["pooled"]
                assert p["tp"] + p["fp"] + p["fn"] + p["tn"] + p["abstained"] == N
                if p["effective_recall"] is not None:
                    assert p["effective_recall"] == p["tp"] / P
        a = arrays[f"{arm}.actions.F.shared.reliability@0.80"]
        assert set(np.unique(a)) <= {-1, 0, 1}
        fixed = a != -1
        assert np.array_equal(a[fixed], arrays[f"{arm}.native"][fixed])   # F never changes a call
        j = arrays[f"{arm}.actions.J.errors@1.00"]
        assert (j != -1).all()                              # joint at g = 1 is a full-coverage re-cut
        grid = pol["F.grid.reliability@1.00x0.50"]["pooled"]
        assert grid["precision"] == nat["precision"] and grid["npv"] is not None   # positives all kept
        counts = arrays[f"{arm}.counts.F.shared.reliability"]
        assert counts.shape == (len(sel.GRID), 6, len(sel.COUNT_FIELDS))
        assert np.array_equal(counts[:, :5].sum(axis=1), counts[:, 5])    # folds add up to the pool
    fam = body["family"]["members"]
    assert sorted(fam) == ["P1.ap", "P1.loss", "P2.ap", "P2.loss", "P3.ap", "P3.loss", "P4.ap", "P4.loss"]
    for slot in fam.values():
        assert slot["available"] and slot["family"]["verdict"] and slot["secondary"]["interval"]
    assert set(body["ap_intervals"]) >= {"corrected.glass", "corrected.opaque", "pr45.glass", "pr45.opaque"}
    from selective5b import figures
    files = figures.render(body, arrays, tmp_path / "figs")
    assert sorted(files) == sorted(figures.FILES)


def test_registration_pins_this_code():
    """The registration's canonical digest equals the pin and pins every Step 5B file (LF SHA-256)."""
    from selective5b.pin import SHA256
    from upstream_regeneration.records import file_sha256_lf
    reg = json.loads((src.ROOT / "step5b_execution_v1.json").read_text(encoding="utf8"))
    assert records.content_digest({"registration": reg}) == SHA256
    for rel, digest in reg["files"].items():
        assert file_sha256_lf(src.BANK / rel) == digest, rel
    assert "selective5b/pin.py" not in reg["files"]


def test_runner_runs_once_and_continues_identically(monkeypatch, tmp_path):
    """A run, its refusal to run again, and the continuation of an interrupted run: sealed records must recompute
    identically (field paths reported otherwise). Synthetic inputs in a temporary record root."""
    from corrected_stage4 import step4b as b4
    from selective5b import __main__ as M
    monkeypatch.setattr(S, "REPLICATES", 60)
    monkeypatch.setattr(M, "ROOT", tmp_path)
    monkeypatch.setattr(M, "CLAIM", tmp_path / "step5b_claim.json")
    monkeypatch.setattr(b4, "ROOT", tmp_path)
    inp, labels, y = synthetic(seed=7, per_block=160)
    state = dict(inp=inp)
    monkeypatch.setattr(M.src, "load", lambda reg: (state["inp"], src.Labels(labels._index.to_numpy(), labels._y,
                                                                              labels._block)))
    monkeypatch.setattr(M, "plan_body", lambda reg, inp: dict(registration=M.SHA256, synthetic=True))
    reg = json.loads((src.ROOT / "step5b_execution_v1.json").read_text(encoding="utf8"))
    out = M.execute(reg)
    assert out["complete"] and out["handoff"] and not out["continued"]
    folder = tmp_path / out["run_id"]
    assert (folder / M.ARCHIVE).is_file() and len(list((folder / M.FIGURES).glob("*.png"))) == 7
    with pytest.raises(Exception, match="already complete"):
        M.execute(reg)
    for name in ("step5b_handoff.json", "step5b_handoff.json.sha256", "step5b_evaluation.json",
                 "step5b_evaluation.json.sha256"):
        if (folder / name).exists():
            (folder / name).unlink()
    again = M.execute(reg)                                   # continuation: identical recomputation
    assert again["continued"] and again["handoff"] == out["handoff"]
    for name in ("step5b_handoff.json", "step5b_handoff.json.sha256"):
        if (folder / name).exists():
            (folder / name).unlink()
    changed = dict(inp, arms=dict(inp["arms"], glass=dict(inp["arms"]["glass"], fit=dict(inp["arms"]["glass"]["fit"]))))
    f0 = dict(changed["arms"]["glass"]["fit"][0])
    f0["eta"] = dict(primary=f0["eta"]["primary"] + np.linspace(0, 1, len(f0["rows"])), control=f0["eta"]["control"])
    changed["arms"]["glass"]["fit"][0] = f0
    state["inp"] = changed
    with pytest.raises(Exception, match=r"locks\.locks\.arms\.glass\.0\.F\."):
        M.execute(reg)
