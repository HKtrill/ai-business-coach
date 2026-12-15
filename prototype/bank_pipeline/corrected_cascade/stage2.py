"""
corrected_cascade.stage2
========================
Both two-pass routers on the corrected ordered bins (``stage2-router-bins``
2.0.0), through their ordinary fitting procedures.

Settings are the PR 38 primary (``stage2_crossfit.runner.primary_settings``):
GLASS ``pass2_population="oof_remainder"`` with five Pass 1 inner folds and
nested fold rankers; RF ``eligibility="nested_t1"``. The registered Step 2B
GLASS amendment (``corrected_cascade.amendment``, Step 3A revision 4) sets
``min_pass1_rules`` 2 -> 1 for every corrected GLASS fit; every other setting,
union obligation and the solver are the primary's. Only two things change
in the fitting itself:

* the bins: ``FittingPool.router_engineer()`` builds them from the context
  ``H ∪ fitting rows`` (``Stage2AsOfEngineer``) instead of ``engineer_features``;
* the inner-fold features: ``AsOfFoldLabelExcludedBins`` (the as-of analogue
  of the G13 provider) gives each inner fold's eligibility steps bins built
  without that fold's labels.

Pass 1 remainders are built from honest out-of-fit Pass 1 decisions by the
routers' own procedures (GLASS ``_fit_oof_remainder``, RF OOF Pass 1 with
``nested_t1``); Pass 2 is selected on that fitting-local remainder only. No
candidate rule, bin, warm-ECI filter or confidence transfer is activated.
Fit evidence and the frozen contract's fit status (union counts recounted on
the first-issued rows, RF bands recounted from inner-OOF scores, isolation
checks) come from ``stage2_crossfit.evidence`` unchanged.
"""

from __future__ import annotations

import contextlib
import io
from dataclasses import dataclass
from typing import Any, Dict

import numpy as np
import pandas as pd

from shared.features.asof import check_contact_days
from shared.features.fitting import FittingPool, check_known_contact_days, rows_sha256


def _quiet(verbose: bool):
    return contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())


def settings(verbose: bool = False):
    """
    The PR 38 primary router settings with the registered GLASS amendment applied (``amendment.amended``); the
    inner provider is replaced. The PR 38 primary itself (``runner.primary_settings``) is unchanged.
    """
    from stage2_crossfit import runner
    from . import amendment
    with _quiet(verbose):
        return amendment.amended(runner.primary_settings())


def split_fingerprint(pool: FittingPool) -> str:
    """The router split fingerprint of a pool's fitting rows (row ids only)."""
    return rows_sha256(np.sort(np.asarray(pool.X_fit.index)))[:16]


def folds(pool: FittingPool, n_splits: int = 5, random_state: int = 42):
    """The routers' own default plan over the pool's fitting rows (``make_folds``)."""
    from glass_pipeline.glass_router.pipeline.crossfit import make_folds
    return make_folds(pool.y_fit, n_splits, random_state)


# ---------------------------------------------------------------------------------------------------
# Cross-fits: honest OOF router states for every fitting row of the pool
# ---------------------------------------------------------------------------------------------------
def crossfit_glass(pool: FittingPool, arm_settings=None, *, plan=None, verbose: bool = False,
                   fold_callback=None):
    """``crossfit_stage2`` over the pool's fitting rows with corrected bins and provider."""
    from glass_pipeline.glass_router.pipeline import crossfit_stage2
    s = arm_settings or settings()
    engineer = pool.router_engineer()
    with _quiet(verbose):
        return crossfit_stage2(pool.X_fit, pool.y_fit, s.glass_config, s.rf_params,
                               folds=plan if plan is not None else folds(pool),
                               glass_rf_model=s.ranker["glass_rf_model"], verbose=verbose,
                               fold_callback=fold_callback, report_outer=False,
                               inner_features=pool.router_inner_features(engineer), engineer=engineer)


def crossfit_rf(pool: FittingPool, arm_settings=None, *, plan=None, verbose: bool = False, fold_callback=None):
    """``crossfit_rf_router`` over the pool's fitting rows with corrected bins and provider."""
    from blackbox_pipeline.models.rf_router import crossfit_rf_router
    from glass_pipeline.glass_router.pipeline.crossfit import fold_fingerprint
    s = arm_settings or settings()
    plan = list(plan if plan is not None else folds(pool))
    fold_id = np.full(len(pool.y_fit), -1)
    for k, (_, va) in enumerate(plan):
        fold_id[va] = k
    engineer = pool.router_engineer()
    with _quiet(verbose):
        return crossfit_rf_router(pool.X_fit, pool.y_fit, plan, engineer=engineer,
                                  make_config=s.rf_config_factory, split_fp=split_fingerprint(pool),
                                  fold_fp=fold_fingerprint(fold_id), random_state=s.glass_config.random_state,
                                  hyperparameter_note="pr37-rf-router-primary profile (frozen)", verbose=False,
                                  fold_callback=fold_callback, report_outer=False,
                                  inner_features=pool.router_inner_features(engineer))


# ---------------------------------------------------------------------------------------------------
# Full-pool fits (the outer-scoring or full-training router of a bundle)
# ---------------------------------------------------------------------------------------------------
def _route(arm: str, router, bins: pd.DataFrame):
    """The ordinary scoring call of each router on its ordered bins."""
    if arm == "glass":
        from glass_pipeline.glass_router.core.rule import ABSTAIN
        from glass_pipeline.glass_router.model_outputs import build_glass_output
        return build_glass_output(router, bins, abstain_value=ABSTAIN)
    return router.predict_with_proba(bins)


@dataclass
class RouterFit:
    """
    A router fitted on a pool, the feature state that serves it, and its fit
    evidence. Training-population rows go through ``*_rows`` (canonical
    contact days authenticated); new rows through ``*_new_rows`` (the fitted
    serving builder, ``shared.features.fitting`` scoring boundary).
    ``artifact()`` holds what serves new rows after reload.
    """

    arm: str
    router: Any
    engineer: Any                    # the fitted Stage2AsOfEngineer (context H ∪ fitting rows)
    provider: Any                    # the inner-fold provider used in the fit (never persisted)
    bins: pd.DataFrame               # the fitting rows' bins
    evidence: Dict[str, Any]
    status: Dict[str, Any]
    timeline: Any = None             # the canonical training timeline (never persisted)

    def bins_for_rows(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Ordered bins of training-population rows (canonical contact days authenticated)."""
        check_contact_days(X_raw, self.timeline)
        return self.engineer.transform(X_raw)

    def bins_for_new_rows(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Ordered bins of new rows from the fitted serving builder (ineligible rows refused)."""
        check_known_contact_days(X_raw, self.timeline)
        return self.engineer.transform(X_raw)

    def route_rows(self, X_raw: pd.DataFrame):
        return _route(self.arm, self.router, self.bins_for_rows(X_raw))

    def route_new_rows(self, X_raw: pd.DataFrame):
        return _route(self.arm, self.router, self.bins_for_new_rows(X_raw))

    def artifact(self) -> Dict[str, Any]:
        """The router and its serving builder (no timeline, no provider, no training frames)."""
        return {"arm": self.arm, "router": self.router, "engineer": self.engineer,
                "reference_sha256": self.engineer.reference_.digest()}


def artifact_route(artifact: Dict[str, Any], X_raw: pd.DataFrame):
    """New-row routing from a reloaded router artifact."""
    return _route(artifact["arm"], artifact["router"], artifact["engineer"].transform(X_raw))


def fit_glass(pool: FittingPool, arm_settings=None, *, verbose: bool = False) -> RouterFit:
    """The GLASS Router on every fitting row (the runner's full-train recipe, corrected inputs)."""
    from glass_pipeline.glass_router.pipeline import crossfit as crossfit_mod
    from glass_pipeline.glass_router.pipeline.crossfit import _nested_ranker
    from glass_pipeline.glass_router.rf.feature_ranker import make_rf_feature_ranker_factory
    from glass_pipeline.glass_router.rule_generator.rule_logger import RuleLogger
    from stage2_crossfit import evidence as E
    from stage2_crossfit import runner

    s = arm_settings or settings()
    rf_params, rs = s.rf_params, s.glass_config.random_state
    router = pool.router_engineer()
    engineer = router.fit(pool.X_fit, pool.y_fit)
    bins = engineer.transform(pool.X_fit)
    with _quiet(verbose):
        ordering_rf = (make_rf_feature_ranker_factory(rf_params, rs)(bins, pool.y_fit)
                       if s.ranker["glass_rf_model"] == "fold_rf" else None)
        kwargs = ({"feature_ranker_factory": make_rf_feature_ranker_factory(rf_params, rs)}
                  if _nested_ranker(s.glass_config, s.ranker["glass_rf_model"]) else {})
        # The same class the cross-fit constructs (``crossfit.GlassRouterPipeline``).
        glass = crossfit_mod.GlassRouterPipeline(s.glass_config, rf_model=ordering_rf,
                                                 rule_logger=RuleLogger(enabled=False), **kwargs)
        provider = (pool.router_inner_features(router)(pool.X_fit, pool.y_fit)
                    if s.glass_config.pass2_population == "oof_remainder" else None)
        if provider is None:
            glass.fit(bins, pool.y_fit)
        else:
            glass.fit(bins, pool.y_fit, inner_features=provider)
    ev = E.glass_fold_evidence(glass, bins, pool.y_fit, fold="pool", inner_features=provider)
    return RouterFit("glass", glass, engineer, provider, bins, ev, runner.fit_status(ev, s), pool.timeline)


def fit_rf(pool: FittingPool, arm_settings=None, *, verbose: bool = False) -> RouterFit:
    """The RF Router on every fitting row (``RFRouter.fit`` with the corrected provider)."""
    from blackbox_pipeline.models.rf_router import RFRouter
    from stage2_crossfit import evidence as E

    s = arm_settings or settings()
    router = pool.router_engineer()
    engineer = router.fit(pool.X_fit, pool.y_fit)
    bins = engineer.transform(pool.X_fit)
    provider = pool.router_inner_features(router)(pool.X_fit, pool.y_fit)
    with _quiet(verbose):
        router = RFRouter(s.rf_config_factory()).fit(bins, pool.y_fit, split_fingerprint(pool),
                                                     inner_features=provider)
    ev = E.rf_fold_evidence(router, bins, pool.y_fit, fold="pool", inner_features=provider)
    return RouterFit("rf", router, engineer, provider, bins, ev, E.fold_status(ev, s.contract, s.protocol),
                     pool.timeline)


def deferred(result, arm: str, index: pd.Index) -> pd.Series:
    """
    Fitting-local Stage 2 abstentions (``uncertain``) of the pool's fitting rows,
    from a cross-fit result (every row routed by a router that never saw it).
    """
    decisions = result.glass_decisions if arm == "glass" else result.oof["decisions"]
    if arm == "glass" and not result.index.equals(index):
        raise ValueError("the GLASS cross-fit is not indexed like the pool's fitting rows")
    return pd.Series(np.asarray(decisions) == "uncertain", index=index, name="deferred")
