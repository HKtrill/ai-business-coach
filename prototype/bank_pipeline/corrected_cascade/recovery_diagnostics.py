"""
corrected_cascade.recovery_diagnostics
======================================
Diagnostic only (``pr47-step3b-recovery 1.0.0``, section ``diagnosis``): reproduce one failing GLASS
cross-fit fold of the registered run up to its failing Pass 1 selection, exactly as the cross-fit node runs
it (``execution._glass_refit_fold``: the fold's corrected bins, fold ranker, nested inner rankers and inner
features), with the revision 4 feasibility recorder (``feasibility.Recorder``: every selection's population,
constraints, candidate counts, CBC states and the single registered relaxations of an infeasible one) and a
candidate-level analysis of the failing selection: per-rule rows, positives and NPV against the union
floors, the leakage cap and support floor, and how far the NPV floor is from feasibility (the same
selection re-solved with lower NPV floors, diagnostic only). Nothing is relaxed in the run, nothing is
scored outside the pool and nothing is written to the run.
"""

from __future__ import annotations

import copy
import time
from fractions import Fraction
from typing import Any, Dict

import numpy as np

#: Lower NPV floors probed on the failing selection (diagnostic only).
NPV_PROBES = ("0.945", "0.94", "0.93", "0.92", "0.90")


def diagnose(context: str, fold: int) -> Dict[str, Any]:
    from . import execution as EX, feasibility as F, graph as G, stage2
    from glass_pipeline.glass_router.ilp_rule_selector import ilp_rule_selector as S
    from glass_pipeline.glass_router.ilp_rule_selector.utils import get_covered_array
    from shared.features.fitting import FittingPool
    from shared.stage_io import label_fingerprint
    t0 = time.time()
    captured = []
    real_opt = S.ILPRuleSelector._optimize_pass

    def opt(self, candidates, min_rules, max_rules, pass_name, scoring_mode, y_val=None, **kw):
        rec = {"pass": pass_name, "candidates": list(candidates), "y": np.asarray(y_val).astype(int),
               "kw": dict(kw), "min_rules": min_rules, "max_rules": max_rules, "selector": self}
        captured.append(rec)
        try:
            out = real_opt(self, candidates, min_rules, max_rules, pass_name, scoring_mode, y_val=y_val, **kw)
            rec["outcome"] = "feasible"
            return out
        except S.SelectorInfeasibleError as exc:
            rec.update(outcome="infeasible", proven=exc.proven,
                       report=dict(self.selection_report_.get(pass_name) or {}))
            raise
    with EX.worker_environment():
        s = EX.registered_settings()
        pop = EX.training_population()
        m = G.contexts_for(context).mask(pop.fold)
        pool = FittingPool(pop.X.loc[m], pop.y.loc[m], timeline=pop.timeline, label=context)
        plan = stage2.folds(pool)
        tr, _ = plan[fold]
        y_tr = pool.y_fit.iloc[tr]
        S.ILPRuleSelector._optimize_pass = opt
        recorder = F.Recorder(diagnose=True).install()
        error = None
        try:
            EX._glass_refit_fold(pool, s, plan, fold)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
        finally:
            recorder.uninstall()
            S.ILPRuleSelector._optimize_pass = real_opt
        out: Dict[str, Any] = {
            "context": context, "fold": fold, "error": error, "population": dict(pop.identity),
            "pool": {"fitting_rows": int(len(pool.X_fit)), "fitting_positives": int(pool.y_fit.sum())},
            "fold_train": {"rows": int(len(tr)), "positives": int(y_tr.sum()),
                           "label_fingerprint": label_fingerprint(pool.X_fit.index[tr], y_tr)},
            "selections": [{k: v for k, v in r.items() if k != "message"} for r in recorder.selections]}
        fail = [c for c in captured if c.get("outcome") == "infeasible"]
        pass1 = [r for r in recorder.selections if r.get("passes") == ["pass1"]]
        if fail:
            c = fail[0]                 # the registered selection (relaxed copies follow it)
            out["failing_selection"] = _analyse(c, real_opt, get_covered_array, S)
            # which selection failed: 0 = the fold's Pass 1, 1..5 = inner folds 0..4
            idx = len(pass1) - 1
            out["failing_selection"]["location"] = ("fold Pass 1 on the fold's fitting rows" if idx == 0
                                                    else f"inner Pass 1 of inner fold {idx - 1} (the OOF remainder)")
            out["failing_selection"]["inner_fold"] = None if idx == 0 else idx - 1
    out["seconds"] = round(time.time() - t0, 1)
    out["reproduced"] = bool(fail)
    fs = out.get("failing_selection") or {}
    out["summary"] = {k: fs.get(k) for k in ("location", "rows", "positives", "candidates",
                                             "rules_meeting_npv_floor", "single_rules_meeting_every_union_floor",
                                             "best_single_npv_at_support_floor", "binding")}
    return out


def _analyse(c, real_opt, get_covered_array, S) -> Dict[str, Any]:
    sel, y = c["selector"], c["y"]
    n = len(y)
    pos = y == 1
    cands = c["candidates"]
    valid, rejected = sel.quality_filter.apply_quality_gates_pass1(cands, y)
    dedup = sel.deduplicator.deduplicate_by_segment(valid, "precision_first")
    arrays = {r.rule_id: get_covered_array(r, n) for r in dedup}
    merged = sel._merge_equivalent_rules(dedup, arrays, "precision_first") if dedup else []
    cap = int(np.floor(sel.max_union_leakage_rate_pass1 * int(pos.sum()) + 1e-9))
    floor_npv = Fraction(str(sel.min_union_npv_pass1))
    support = int(sel.min_union_support_pass1)
    rows = []
    for r in merged:
        a = arrays[r.rule_id]
        nr, npos = int(len(a)), int(pos[a].sum())
        rows.append({"rule_id": r.rule_id, "rows": nr, "positives": npos, "npv": (nr - npos) / nr if nr else None,
                     "meets_npv": nr > 0 and Fraction(nr - npos, nr) >= floor_npv, "meets_support": nr >= support,
                     "within_leakage": npos <= cap, "segment": [list(x) for x in r.segment]})
    rows.sort(key=lambda d: (-(d["npv"] or 0), -d["rows"]))
    union = np.zeros(n, dtype=bool)
    for r in merged:
        union[arrays[r.rule_id]] = True
    qualifying = [d for d in rows if d["meets_npv"] and d["meets_support"] and d["within_leakage"]]
    probes = {}
    for f in NPV_PROBES:
        trial = copy.deepcopy(sel)
        trial.min_union_npv_pass1 = float(f)
        kw = {**c["kw"], "min_union_ratio": float(f)}       # the floor the pass is optimised under
        try:
            got = real_opt(trial, cands, c["min_rules"], c["max_rules"], c["pass"], "precision_first", y_val=y, **kw)
            rep = trial.selection_report_.get(c["pass"]) or {}
            probes[f] = {"feasible": True, "n_selected": len(got), "union_rows": rep.get("union_rows"),
                         "union_good": rep.get("union_good")}
        except S.SelectorInfeasibleError:
            probes[f] = {"feasible": False}
    best_npv = max([d["npv"] for d in rows if d["rows"] >= support], default=None)
    at_npv = [d["rows"] for d in rows if d["meets_npv"]]
    binding = []
    if not any(d["meets_npv"] and d["meets_support"] for d in rows):
        binding.append("no single rule reaches union NPV >= 19/20 with >= 125 rows")
    if not at_npv:
        binding.append("no candidate reaches the NPV floor at any support")
    elif max(at_npv) < support:
        binding.append(f"rules meeting the NPV floor cover at most {max(at_npv)} rows (< {support})")
    return {"pass": c["pass"], "proven": c.get("proven"), "rows": n, "positives": int(pos.sum()),
            "report": {k: v for k, v in (c.get("report") or {}).items() if k not in ("phase1", "phase2")},
            "phase1": (c.get("report") or {}).get("phase1"),
            "constraints": {"min_rules": c["min_rules"], "max_rules": c["max_rules"], "union_npv_floor": str(floor_npv),
                            "union_support_floor": support, "union_leakage_cap": cap,
                            "novelty_floor": [sel.min_novelty_ratio_pass1, 1],
                            "per_rule_gates": {k: v for k, v in vars(sel.quality_filter).items()
                                               if isinstance(v, (int, float)) or v is None}},
            "candidates": {"generated": len(cands), "after_gates": len(valid), "after_dedup": len(dedup),
                           "after_merge": len(merged), "gate_rejected": len(rejected)},
            "candidate_union": {"rows": int(union.sum()), "positives": int(pos[union].sum()),
                                "npv": float(1 - pos[union].sum() / union.sum()) if union.any() else None},
            "best_single_npv_at_support_floor": best_npv,
            "largest_rule_meeting_npv_floor_rows": max(at_npv) if at_npv else 0,
            "single_rules_meeting_every_union_floor": len(qualifying),
            "rules_meeting_npv_floor": sum(d["meets_npv"] for d in rows),
            "rules_meeting_support_floor": sum(d["meets_support"] for d in rows),
            "binding": binding, "top_candidates_by_npv": rows[:12], "npv_floor_probes": probes}
