"""
PR 47 Step 3A fixtures: the Step 2B corrected world (``corrected_world``) as a
graph population, bounded settings for every node, and the scripted GLASS rule
search of the PR 38 fixtures, installed in whatever process runs a node (the
inline reference or a spawned worker).

population()
    The dated fixture population with its five stratified blocks.
perturbed_population()
    The same rows and blocks with the labels of blocks 0 and 1 flipped: the
    evaluation labels of every bundle that excludes both (``pair_0_1``).
fixture_settings()
    ``execution.Settings`` for the fixtures. Environment switches (inherited
    by spawned workers): ``PR47_GRAPH_SCRIPT`` (JSON: selection call number
    -> "unproven" / "infeasible" / ..., per GLASS instance),
    ``PR47_GRAPH_FAIL`` (a node kind whose runner raises) and
    ``PR47_GRAPH_SLOW`` (JSON ``{"seconds": s, "children": dir}``: every LR fit
    first optionally starts a long-lived child process -- a CBC stand-in whose
    pid it writes to ``dir`` -- then runs, then sleeps ``s`` seconds; synthetic
    deadlines only).
``PR47_GRAPH_PREDICTOR`` (read by ``population``)
    JSON ``{"block": b, "column": c, "delta": d}``: the first row of block b
    gets ``d`` added to raw predictor ``c`` (rows, labels, days and blocks
    unchanged).
installed() / restore()
    The process-level patches, so inline tests can undo them.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from corrected_cascade import execution as EX
from tests.support import corrected_world as CW

PROVIDER = "tests.support.graph_world:fixture_settings"
SOURCE = "tests.support.graph_world:population"
PERTURBED = "tests.support.graph_world:perturbed_population"
SCRIPT_ENV, FAIL_ENV, SLOW_ENV, PREDICTOR_ENV = ("PR47_GRAPH_SCRIPT", "PR47_GRAPH_FAIL", "PR47_GRAPH_SLOW",
                                                 "PR47_GRAPH_PREDICTOR")
_SAVED: dict = {}


def population() -> EX.Population:
    X, y, T = CW.population()
    change = json.loads(os.environ.get(PREDICTOR_ENV) or "null")
    if change:
        fold = EX.make_population(X, y, T).fold
        row = X.index[np.flatnonzero(fold == int(change["block"]))[0]]
        X = X.copy()
        X.loc[row, change["column"]] = X.loc[row, change["column"]] + change["delta"]
    return EX.make_population(X, y, T)


def perturbed_population(blocks=(0, 1)) -> EX.Population:
    """Labels of ``blocks`` flipped; rows, contact days and the registered blocks unchanged."""
    X, y, T = CW.population()
    pop = EX.make_population(X, y, T)
    flip = np.isin(pop.fold, list(blocks))
    y2 = pd.Series(np.where(flip, 1 - y.to_numpy(), y.to_numpy()), index=y.index).astype(int)
    return EX.Population(X, y2, pop.fold, T, EX.population_identity(X, y2, pop.fold))


def _patch(module, name, value) -> None:
    key = (module.__name__, name)
    if key not in _SAVED:
        _SAVED[key] = (module, getattr(module, name))
    setattr(module, name, value)


def _slow(seconds: float, children=None) -> None:
    """Every LR fit optionally starts a CBC stand-in child (its pid recorded), runs, then sleeps."""
    import subprocess
    import sys
    import time
    from corrected_cascade import stage1
    real = stage1.fit_lr

    def slow_fit_lr(pool, settings):
        if children:
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            with open(os.path.join(children, f"{os.getpid()}.pid"), "w", encoding="ascii") as fh:
                fh.write(str(child.pid))
        out = real(pool, settings)
        time.sleep(seconds)
        return out
    _patch(stage1, "fit_lr", slow_fit_lr)


def installed(script=None, fail=None, slow=None) -> None:
    """Scripted GLASS search (corrected bin names) and the optional injected failure, in this process."""
    import glass_pipeline.glass_router.pipeline.crossfit as crossfit_mod
    import stage2_crossfit.runner as runner_mod
    from tests.support import stage2_crossfit_world as W
    _patch(W, "PASS1_SEGMENT", [("nsd_warm", 1)])
    _patch(W, "PASS2_SEGMENT", [("behav_hot", 1)])
    script = dict(script or {})
    cls = W.wired_glass_class({int(k): v for k, v in script.items() if k.isdigit()})
    if script.get("pass2") == "time_limited":
        cls = _time_limited(cls)
    # Importable by name, so a fitted fixture router can be stored and reloaded by another node.
    cls.__module__, cls.__name__, cls.__qualname__ = __name__, "ScriptedGlass", "ScriptedGlass"
    globals()["ScriptedGlass"] = cls
    _patch(crossfit_mod, "GlassRouterPipeline", cls)
    _patch(runner_mod, "GlassRouterPipeline", cls)
    if slow:
        _slow(float(slow["seconds"]), slow.get("children"))
    if fail:
        def failing(job):
            raise RuntimeError(f"injected failure in {job.name}")
        runners = dict(EX.RUNNERS)
        runners[fail] = failing
        _patch(EX, "RUNNERS", runners)


#: A CBC time-limited Pass 2 incumbent with its log gap (the PR 38 M3 fixture, test_pr38_m3_reproduction).
GAP = {"status": "Optimal", "sol_status": 2, "state": "feasible_unproven",
       "solver_log": {"bound": 81.0, "gap_abs": 21.0, "gap_rel": 0.35, "objective": 60.0,
                      "result": "Stopped on time limit", "source": "cbc_log"}}


def _time_limited(base):
    """Pass 2 ends as a reproducible time-limited incumbent with its recorded gap."""
    from tests.support import stage2_crossfit_world as W

    class Sel(W._Sel):
        def _pass(self, scope, X, y):
            rule = super()._pass(scope, X, y)
            if scope == "pass2":
                rep = self.selection_report_[W.P2]
                rep.update(lexicographic_guarantee="UNPROVEN", selected_rule_ids=[rule.rule_id])
                rep["phase1"] = json.loads(json.dumps(GAP))
            return rule
    Sel.__module__, Sel.__name__, Sel.__qualname__ = __name__, "TimeLimitedSelector", "TimeLimitedSelector"
    globals()["TimeLimitedSelector"] = Sel

    class TimeLimited(base):
        def _new_selector(self):
            return Sel(self)
    return TimeLimited


def restore() -> None:
    for (_, name), (module, value) in list(_SAVED.items()):
        setattr(module, name, value)
    _SAVED.clear()


def router_settings():
    from tests.stage2.test_stage2_operating_contract_v2 import _v2
    from tests.support import stage2_crossfit_world as W
    return W.make_settings(_v2(min_pass1_npv=0.78, max_pass1_leakage_rate=0.5, min_pass2_precision=0.20,
                               min_pass1_support=20, min_pass2_support=10))


def fixture_describe(script=None, fail=None):
    """The fixture settings' contract sections (no process-level patch is installed)."""
    from feature_research.research_records import content_digest
    common = {"provider": PROVIDER, "fixture": "PR 47 Step 3A graph world", "script": dict(script or {}),
              "inject_failure": fail}
    return EX.describe(common, lr=CW.LR, mlp=CW.MLP,
                       stage2={"settings": "stage2_crossfit_world.make_settings(loose v2, min_pass1_npv 0.78)",
                               "glass": "scripted rule search (nsd_warm / behav_hot)"},
                       ebm=CW.EBM, xgb=CW.XGB, block={"n_tune_folds": 3, "random_state": 42},
                       policy_sha256=content_digest({"policy": CW.policy()}), margin=0.002)


def fixture_settings() -> EX.Settings:
    script = json.loads(os.environ.get(SCRIPT_ENV) or "{}")
    fail = os.environ.get(FAIL_ENV) or None
    installed(script, fail, json.loads(os.environ.get(SLOW_ENV) or "null"))
    return EX.Settings(PROVIDER, fixture_describe(script, fail), CW.LR, CW.MLP, router_settings(), CW.EBM, CW.XGB,
                       CW.policy(), 0.002)
