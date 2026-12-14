"""
corrected_stage4.step4a
=======================
PR 47 Commit 4, Step 4A: train the corrected decision stages on the sealed Step 3B streams and lock their
policies (``pr47-step4a-decision-stages`` 1.0.0, ``research_logs/pr47/step4a_execution_v1.json``; its canonical
SHA-256 is pinned in ``corrected_stage4/pin.py``).

Every procedure is a registered PR 45/46 implementation, called unchanged: the PR 45 interpretable formula and
native Meta-XGBoost (``stage4_nested``, ``arbiter_predictors``), the PR 46 anchored fusion and its score-only
ablation (``anchored_fusion``, ``predictive_arbitration``), the issued-class control, router-state regions, call
lineage and review selection (``review_reliability``, ``reliability_execution``), the H3 band screen
(``stage_value``) and the matched cut (``stage_value_inputs``). This module only sequences them on the corrected
streams, keeps the ledger and writes the records.

Sites: the five outer folds of each arm (``glass.fold<k>``, ``opaque.fold<k>``). The final site (five outer
streams) is Step 4B's full-training procedure and is not fitted here.

Phases of one run (write-once research records; a later phase starts only from authenticated earlier ones):

``plan``        before any fit: bindings, populations, the registered tree, caps and earlier Step 4A expenditure.
``locks``       fitting rows only. Every classifier, cut, control, challenger, reliability model and review
                policy of every site is fitted and locked; the models archive (Git-ignored) is bound by SHA-256.
                No outer row is scored and no outer label exists in the process.
``scores``      the locked models applied unchanged to the outer rows (Git-ignored archive, per-array digests).
                Still label-free.
``evaluation``  outer labels are released (bound to the locks and scores digests), then the registered families,
                safeguards and dispositions are computed.
``handoff``     what Step 4B consumes.

A run whose locks phase stopped (time or fit cap) keeps its journal and runtime record as evidence; its
expenditure is charged to every later Step 4A run. A run whose locks (or scores) are sealed continues with
``--resume`` from that boundary; nothing is refitted or overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import warnings
from math import inf
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score

from feature_research import anchored_fusion as A, arbiter_landscape as land, arbiter_predictors as pred
from feature_research import predictive_arbitration as PA, reliability_execution as RE
from feature_research import review_reliability as RR, stage4_nested as n, stage_value as S
from feature_research import stage_value_inputs as V
from feature_research import research_records as records
from feature_research.arbiter_refinement import verdict

from .pin import SHA256

ID, VERSION = "pr47-step4a-decision-stages", "1.0.0"
PIN_FILE = "corrected_stage4/pin.py"
REGISTRATION_FILE = "research_logs/pr47/step4a_execution_v1.json"
#: The accepted Step 3B execution and its stream seal (the only upstream input of Step 4A).
SEAL = dict(run_id="c3_20261211_013655", content_sha256="6680f4f32bb6a3b16121aeafc725e7a006578fa456be79b5fb89f95d"
            "02623fa5", npz_sha256="c953b3c559b06b02eed34d302714999dddba3ef0488c24ff1df65f47b9866354")
#: The PR 43 record holding the twelve registered Meta-XGBoost proposals (``stage4_nested.draw_proposals``).
PR43_PROPOSALS = dict(run_id="c2_20261125_142638", record="nested_references")
ARMS = ("glass", "opaque")
HIST = dict(glass="glass", opaque="blackbox")          # the PR 43-46 name of each arm (anchors, procedures)
FOLDS = tuple(range(5))
INNER = RR.FOLDS                                        # (0, 1, 2)
RECORDS = ("step4a_plan", "step4a_locks", "step4a_scores", "step4a_evaluation", "step4a_handoff")
RUNTIME = dict(locks="step4a_runtime_locks", scores="step4a_runtime_scores", evaluation="step4a_runtime_evaluation")
MODELS, INNER_ARCHIVE, OUTER_ARCHIVE = "step4a_models.joblib", "step4a_inner.npz", "step4a_outer.npz"
JOURNAL, PROGRESS = "step4a_journal.jsonl", "step4a_progress.json"
#: The formula's native class rule is the weighted vote conf1 > conf0, i.e. margin m > 0. Its reliability score is
#: u = (1 + m) / 2 in [0, 1]; the vote boundary on u is u > 1/2, written u >= CUT_U (the next float above 1/2), with
#: an issued positive's u held at or above CUT_U and an issued negative's at or below 1/2 under float64 rounding.
CUT_U = float(np.nextafter(0.5, 1.0))
#: Commit 1 P3/P4 control candidates (development_comparisons_v1 control.candidates), in the listed tie order.
CONTROL_CANDIDATES = ("stage3_raw", "stage3_proba", "stage1_proba")
#: Review policies (PR 46 reliability_execution.POLICIES): (estimate, capacity).
POLICIES = dict(primary=("primary", "primary"), control=("control", "primary"), sensitivity=("primary", "sensitivity"))
KAPPAS = tuple(k for k in RR.KAPPAS if k != inf)        # (100.0, 10.0): fitted; inf is the control itself
FAMILY_R = 0.05 / 4                                     # reliability and review family (m = 4)
LEVELS_R = dict(family=(FAMILY_R / 2, 1 - FAMILY_R / 2), secondary=(.025, .975))
SLOTS_R = {arm: (f"{arm}.review", f"{arm}.reliability") for arm in ARMS}
#: After each reliability slot: the ordering at the candidate's realized review burden (matched operating point),
#: then the independently optimized policies (PR 46 operational companion). Fixed sequence, no bypass.
CHAINS_R = {arm: {f"{arm}.review": [], f"{arm}.reliability": [f"{arm}.reliability_matched",
                                                             f"{arm}.reliability_operational"]} for arm in ARMS}
#: What "honest out-of-fit" means for each arm's reliability targets: no row's error target comes from an estimator
#: fitted on that row. It is not independence: the selections below see the row's label (registration lineage).
DEPENDENCE = dict(
    glass=("Each call comes from a formula fit (inner fold or single-fold subfit) that excluded the row; the formula "
           "has no hyperparameter search and its class rule (the vote) is fixed, so no pooled selection reaches a "
           "call. Indirect: the excluded-block stacking dependence of the upstream streams (Step 3A) and, downstream, "
           "kappa and review thresholds selected on pooled inner OOF rows that include the row."),
    opaque=("Each call comes from a Meta fit (inner fold or single-fold subfit) that excluded the row, but the "
            "configuration is selected with the row's label: the proposal by the mean inner F2 over all three inner "
            "folds and the class cut by full_cut on the pooled inner OOF ranking of every fitting row; the inner-"
            "training subfits use that locked configuration. So a call and its error depend on the row's label "
            "through one of 12 proposals and one of 4 cuts. This is the accepted PR 45/46 procedure (PR 46 used the "
            "sealed PR 45 inner calls, F2-selected at the pooled cut, as outer-training calls); it is disclosed, not "
            "removed. Plus the stacking and pooled kappa/threshold selections as for GLASS."))
#: The fit-free reliability baseline: the four-stage ranking score folded at the calls as if it were a probability.
#: GLASS u and the Meta ranking make no probability claim, so it is a diagnostic surrogate only.
SURROGATE = ("diagnostic surrogate: the four-stage ranking score (GLASS u = (1 + m) / 2, OPAQUE raw Meta ranking) "
             "folded at the calls as if it were a probability; no probability claim, never a policy input")
#: Predictive family (m = 8, PR 46 predictive_arbitration family, with B = the registered Step 4A control and
#: without A0): chains per endpoint after each Route A slot.
CHAINS_P = {f"{arm}.A.{e}": ["C vs F", "C vs B"] for arm in ARMS for e in ("ap", "loss")}
SEEDS = dict(inner_folds=n.INNER_SEED, meta=42, bootstrap=S.SEED)
CODE = ("corrected_stage4/__init__.py", "corrected_stage4/__main__.py", "corrected_stage4/step4a.py",
        "corrected_stage4/pin.py", "corrected_cascade/streams.py", "feature_research/anchored_fusion.py",
        "feature_research/predictive_arbitration.py", "feature_research/review_reliability.py",
        "feature_research/reliability_execution.py", "feature_research/stage_value.py",
        "feature_research/stage_value_inputs.py", "feature_research/stage4_nested.py",
        "feature_research/arbiter_predictors.py", "feature_research/arbiter_refinement.py")


class Step4AError(RuntimeError):
    """Step 4A cannot be planned, run, resumed or authenticated as registered; the reason is stated."""


class LabelIsolation(Step4AError):
    """An outer label was requested before the locks and the outer scores were sealed."""


class Stopped(Step4AError):
    """A registered fit or time cap was reached: nothing more is launched; the scope is recorded."""


def require(ok: Any, message: str) -> None:
    if not ok:
        raise Step4AError(message)


def bank_root() -> Path:
    from upstream_regeneration.records import BANK_ROOT
    return Path(BANK_ROOT)


def default_root() -> Path:
    return bank_root() / "research_logs" / "pr47"


def _f(x):
    return None if x is None else float(x)


# ---------------------------------------------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------------------------------------------
def pin_text(digest: str) -> str:
    """The only admissible content of ``pin.py`` for ``digest`` (LF line ends)."""
    return ('"""\n'
            "PR 47 Step 4A: the canonical SHA-256 of ``research_logs/pr47/step4a_execution_v1.json``.\n\n"
            "Kept apart so that the registration can pin the LF SHA-256 of every other Step 4A file without a\n"
            "circular hash. Its content is fixed by the digest it holds: it must equal\n"
            "``corrected_stage4.step4a.pin_text(SHA256)``.\n"
            '"""\n'
            f'SHA256 = "{digest}"\n')


def registration(path: Optional[Path] = None) -> Dict[str, Any]:
    """The Step 4A registration after its pinned canonical digest and identity are checked."""
    p = Path(path or bank_root() / REGISTRATION_FILE)
    reg = json.loads(p.read_text(encoding="utf-8"))
    digest = records.content_digest({"registration": reg})
    require(digest == SHA256, f"{p.name}: canonical SHA-256 {digest} is not the pinned {SHA256}")
    require((reg.get("id"), reg.get("version")) == (ID, VERSION), "unexpected Step 4A registration identity")
    return reg


def registration_pin() -> Dict[str, str]:
    return dict(id=ID, version=VERSION, canonical_sha256=SHA256)


def code_check(reg: Mapping[str, Any], root: Optional[Path] = None) -> Dict[str, Any]:
    """Every Step 4A file and every reused procedure file has its registered LF SHA-256; the pin is canonical."""
    from upstream_regeneration.records import file_sha256_lf
    root = Path(root or bank_root())
    failures: List[str] = []
    files = {**reg["identities"]["files"], **reg["identities"]["reused"]}
    for rel, want in sorted(files.items()):
        path = root / rel
        got = file_sha256_lf(path) if path.is_file() else None
        if got != want:
            failures.append(f"{rel}: {got} is not the registered {want}")
    pin = root / PIN_FILE
    text = pin.read_bytes().replace(b"\r\n", b"\n").decode("utf-8") if pin.is_file() else None
    if text != pin_text(SHA256):
        failures.append(f"{PIN_FILE} is not the canonical text of the pinned registration digest")
    return dict(authenticated=not failures, failures=failures, files=len(files))


def historical_pins(reg: Mapping[str, Any], root: Optional[Path] = None) -> Dict[str, Any]:
    """The parent registrations and records at their registered LF SHA-256 (fit-free; read, never rewritten)."""
    from upstream_regeneration.records import file_sha256_lf
    root = Path(root or bank_root())
    out, failures = {}, []
    for rel, want in sorted(reg["parents"]["files"].items()):
        path = root / rel
        got = file_sha256_lf(path) if path.is_file() else None
        out[rel] = got
        if got != want:
            failures.append(f"{rel}: {got} is not the registered {want}")
    return dict(authenticated=not failures, failures=failures, files=len(out))


# ---------------------------------------------------------------------------------------------------------------
# inputs: the authenticated seal, the label guard and the Meta proposals
# ---------------------------------------------------------------------------------------------------------------
class Labels:
    """Training labels behind one guard. Fitting labels of a site come through the seal's authenticated accessor
    (rows and blocks checked against the population); outer labels only after ``release``, which binds them to the
    sealed locks and outer scores. No phase before the evaluation can read an outer label."""

    def __init__(self, fitting: Callable[[str, int], np.ndarray], population_y: pd.Series):
        self._fitting, self._y, self._release = fitting, population_y, None

    def fitting(self, arm: str, k: int) -> np.ndarray:
        y = np.asarray(self._fitting(arm, k)).astype(np.int8)
        require(set(np.unique(y)) <= {0, 1}, "fitting labels must be 0/1")
        return y

    @property
    def released(self) -> Optional[Dict[str, str]]:
        return None if self._release is None else dict(self._release)

    def release(self, binding: Mapping[str, str]) -> None:
        require(binding.get(RECORDS[1]) and binding.get(RECORDS[2]),
                "outer labels are released only against sealed locks and scores records")
        self._release = dict(binding)

    def outer(self, index) -> np.ndarray:
        if self._release is None:
            raise LabelIsolation("outer labels are released only after the locks and the outer scores are sealed")
        pos = pd.Index(self._y.index).get_indexer(pd.Index(index))
        require((pos >= 0).all(), "outer rows are not training-population rows")
        return np.asarray(self._y.to_numpy())[pos].astype(np.int8)


def _table(st, raw: pd.DataFrame) -> pd.DataFrame:
    """The PR 43-46 column names of a sealed site table, plus the row's outer block and the upstream flags."""
    t = st.historical_view(raw)
    for c in ("block", "stage1_flag", "stage3_flag"):
        t[c] = raw[c].to_numpy()
    return t


def inner_folds(y: np.ndarray, k: int) -> np.ndarray:
    """The PR 45 inner plan on fold k's Stage 4 fitting rows (3 stratified folds, seed 42; shared by both arms)."""
    from shared.stage3.data import FoldPlan
    return np.asarray(FoldPlan.build(y, n.INNER_FOLDS, n.INNER_SEED,
                                     purpose=f"PR 47 Step 4A inner folds of fold {k}").fold_id).astype(np.int8)


def proposals(root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """The twelve registered Meta-XGBoost proposals: the PR 43 record (authenticated), required equal to
    ``stage4_nested.draw_proposals`` (the registered sampler)."""
    from blackbox_pipeline.models.meta_xgb.estimator import MetaXGBEstimator
    logs = Path(root or bank_root() / "research_logs" / "pr43")
    rec = records.read_run_record(PR43_PROPOSALS["run_id"], PR43_PROPOSALS["record"], root=logs)
    recorded = rec["procedures"]["blackbox"]["meta_xgb"]["candidates"]
    drawn, _ = n.draw_proposals(MetaXGBEstimator(random_state=42, n_jobs=1))
    require(len(recorded) == 12 and drawn == recorded, "the Meta proposals differ from the PR 43 record")
    return [dict(p) for p in recorded]


def load(root: Optional[Path] = None, reg: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The authenticated Step 4A inputs: seal (record and every archive array), population, site tables (labels
    kept behind the guard), inner folds and Meta proposals, with the fit-free input checks."""
    from corrected_cascade import execution as EX
    from corrected_cascade.streams import Streams
    root = Path(root or default_root())
    reg = reg or registration()
    st = Streams(root, SEAL["run_id"])
    rec = st.record
    require(rec["content_sha256"] == SEAL["content_sha256"], "the stream seal is not the accepted one")
    require(rec["archive"]["sha256"] == SEAL["npz_sha256"], "the stream archive is not the accepted one")
    pop = EX.training_population()
    data = assemble(st, pop, reg)
    data["seal"] = dict(run_id=SEAL["run_id"], content_sha256=rec["content_sha256"],
                        npz_sha256=rec["archive"]["sha256"], disposition=rec["disposition"],
                        acceptance=rec["acceptance"])
    data["proposals"] = proposals()
    return data


def assemble(st, pop, reg: Mapping[str, Any]) -> Dict[str, Any]:
    """Site tables of both arms with the fit-free checks: usable sites, identical rows across arms, the registered
    fitting and outer row counts, the label-free Stage 4 contract, disjoint fitting and outer rows, and the
    registered common outer population. Fitting labels are read (authenticated); outer labels are not."""
    rec, checks = st.record, []

    def need(name, ok, detail=None):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))
    need("seal disposition complete and every acceptance item true",
         rec.get("disposition") == "complete" and all(bool(v) for v in rec.get("acceptance", {}).values()),
         rec.get("disposition"))
    need("population identity equals the seal plan's", getattr(pop, "identity", None) == rec["plan"]["population"])
    labels = Labels(lambda arm, k: st.fitting_labels(arm, f"fold{k}", pop), pd.Series(np.asarray(pop.y),
                                                                                     index=pop.X.index))
    expected = reg["populations"]["folds"]
    tables: Dict[str, Dict[int, Dict[str, pd.DataFrame]]] = {a: {} for a in ARMS}
    fitting_y: Dict[int, np.ndarray] = {}
    for arm in ARMS:
        for k in FOLDS:
            site = f"fold{k}"
            need(f"{arm}.{site} usable", st.usable(f"{arm}.{site}"))
            raw = st.site(arm, site)
            fit, outer = _table(st, raw["fit"]), _table(st, raw["outer"])
            tables[arm][k] = dict(fit=fit, outer=outer)
            _, chk = st.stage4_streams(arm, site)
            need(f"{arm}.{site}: label-free Stage 4 contract", not chk.failing, chk.failing)
            need(f"{arm}.{site}: fitting and outer rows disjoint", not set(fit.index) & set(outer.index))
            need(f"{arm}.{site}: outer rows are block {k}", np.all(outer.block.to_numpy() == k))
            want = expected[str(k)]
            need(f"{arm}.{site}: registered row counts", (len(fit), len(outer)) == (want["fit_rows"], want["outer"]),
                 [len(fit), len(outer)])
            y = labels.fitting(arm, k)
            if arm == ARMS[0]:
                fitting_y[k] = y
            else:
                need(f"fold{k}: both arms' fitting rows and labels identical",
                     fit.index.equals(tables[ARMS[0]][k]["fit"].index) and np.array_equal(y, fitting_y[k]))
                need(f"fold{k}: both arms' outer rows identical", outer.index.equals(tables[ARMS[0]][k]["outer"].index))
            need(f"{arm}.{site}: registered fitting positives", int(y.sum()) == want["fit_positives"], int(y.sum()))
    rows = np.concatenate([tables[ARMS[0]][k]["outer"].index.to_numpy() for k in FOLDS])
    need("common outer rows: registered count and unique", len(rows) == reg["populations"]["outer_rows"]
         and len(np.unique(rows)) == len(rows), len(rows))
    failing = [c["check"] for c in checks if not c["passed"]]
    require(not failing, f"Step 4A input checks failed: {failing}")
    inner = {k: inner_folds(fitting_y[k], k) for k in FOLDS}
    return dict(tables=tables, labels=labels, y=fitting_y, inner=inner, checks=checks)


# ---------------------------------------------------------------------------------------------------------------
# ledger: every estimator call charged per arm, site and component against the registered tree, caps and time
# ---------------------------------------------------------------------------------------------------------------
class Ledger:
    """Charged estimator calls per (arm, site, component) against the registered per-site tree and caps, with the
    Step 4A time cap counted across every Step 4A session; exact reuse by fit identity within a site (registered
    reuse only: F's inner fits are C's lam = inf fits). A failed call is charged, journaled and never retried."""

    def __init__(self, tree: Mapping[str, Mapping[str, int]], caps: Mapping[str, int], seconds: float, prior: float,
                 journal: Optional[Path] = None, session: str = "", start: Optional[float] = None):
        self.tree, self.caps, self.seconds, self.prior = tree, dict(caps), float(seconds), float(prior)
        self.start = perf_counter() if start is None else float(start)
        self.journal, self.session = journal, session
        self.counts: Dict[tuple, int] = {}
        self.cache: Dict[tuple, Any] = {}
        self.events: List[Dict[str, Any]] = []

    def elapsed(self) -> float:
        return perf_counter() - self.start

    def check(self) -> None:
        if self.prior + self.elapsed() > self.seconds:
            raise Stopped(f"Step 4A time cap {self.seconds:.0f} s (earlier sessions {self.prior:.1f} s)")

    def _log(self, event: Dict[str, Any]) -> None:
        if self.journal is not None:
            with open(self.journal, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(dict(event, session=self.session, elapsed=round(self.elapsed(), 3)),
                                    sort_keys=True, default=str) + "\n")

    def call(self, arm: str, k: int, component: str, key: str, fn: Callable[[], Any], identity: Optional[str] = None):
        if identity is not None and (arm, k, identity) in self.cache:
            source, out = self.cache[arm, k, identity]
            event = dict(arm=arm, site=k, component=component, key=key, status="cache hit", source=source,
                         charged=False, identity=identity)
            self.events.append(event)
            self._log(event)
            return out
        self.check()
        c = self.counts.get((arm, k, component), 0)
        require(c < self.tree[arm][component], f"{arm}.fold{k}.{component}: a call beyond the registered tree")
        if c >= self.caps[component]:
            raise Stopped(f"{arm}.fold{k}.{component}: per-site cap {self.caps[component]}")
        self.counts[arm, k, component] = c + 1
        event = dict(arm=arm, site=k, component=component, key=key, status="started", charged=True)
        if identity is not None:
            event["identity"] = identity
        self.events.append(event)
        t0 = perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                out = fn()
                event["status"] = "completed"
            except (Stopped, KeyboardInterrupt):
                raise
            except Exception as exc:                    # the registered failure: recorded, charged, never retried
                out = None
                event.update(status="failed", reason=f"{type(exc).__name__}: {exc}"[:500])
        event["seconds"] = perf_counter() - t0
        event["warnings"] = sorted({f"{w.category.__name__}: {w.message}"[:300] for w in caught})
        if identity is not None:
            self.cache[arm, k, identity] = (key, out)
        self._log(event)
        return out

    def mark(self, key: str) -> None:
        """A journal marker (session start and end, phase boundaries): never charged, not an estimator call."""
        self._log(dict(arm="-", site=-1, component="session", key=key, status="marker", charged=False))

    def reason(self) -> Optional[str]:
        return self.events[-1].get("reason") if self.events else None

    def summary(self) -> Dict[str, Any]:
        """Deterministic counts from the journal (seconds go to the runtime records)."""
        out: Dict[str, Any] = dict(charged={}, cache_hits={}, failed={}, sites={})
        for arm in ARMS:
            mine = [e for e in self.events if e["arm"] == arm]
            out["charged"][arm] = sum(e["charged"] for e in mine)
            out["cache_hits"][arm] = sum(not e["charged"] for e in mine)
            out["failed"][arm] = sum(e["status"] == "failed" for e in mine)
            out["sites"][arm] = {str(k): {c: sum(1 for e in mine if e["site"] == k and e["component"] == c
                                                 and e["charged"]) for c in self.tree[arm]} for k in FOLDS}
        return out

    def events_record(self) -> List[Dict[str, Any]]:
        return [{k: v for k, v in e.items() if k not in ("seconds",)} for e in self.events]

    def timings(self) -> List[Dict[str, Any]]:
        return [dict(arm=e["arm"], site=e["site"], key=e["key"], status=e["status"], seconds=e.get("seconds"),
                     warnings=e.get("warnings", [])) for e in self.events]


# ---------------------------------------------------------------------------------------------------------------
# the corrected four-stage classifiers (the mandatory references R)
# ---------------------------------------------------------------------------------------------------------------
def formula_margin(out: Mapping[str, Any]):
    """The formula's decision margin m = conf1 - conf0 rebuilt exactly from its signed contribution terms (each
    |term| is the voter's weight x confidence; conf1 and conf0 summed in voter order as ``meta_arbiter`` does), its
    native calls, the reliability score u and the integrity counts. A call is the formula's own vote."""
    t = np.asarray(out["terms"], float)
    pos, neg = np.where(t > 0, t, 0.), np.where(t < 0, -t, 0.)
    m = ((pos[:, 0] + pos[:, 1]) + pos[:, 2]) - ((neg[:, 0] + neg[:, 1]) + neg[:, 2])
    d = np.asarray(out["decision"]).astype(np.int8)
    u0 = 0.5 + 0.5 * m
    u = np.where(d == 1, np.maximum(u0, CUT_U), np.minimum(u0, 0.5))
    return m, d, u, dict(vote_differs_from_margin=int(np.sum(d != (m > 0))), u_held_at_boundary=int(np.sum(u != u0)))


def fit_formula(arm, k, F, y, inner, ledger):
    """PR 45 interpretable formula (``stage4_nested.Formula`` at FORMULA, ``arbiter_predictors.formula``): three
    inner fits on the inner training folds (inner OOF calls and margins) and one refit on all fitting rows."""
    Fy = F.assign(y=y)
    n_rows = len(F)
    d_in, m_in, u_in = np.full(n_rows, -1, np.int8), np.full(n_rows, np.nan), np.full(n_rows, np.nan)
    configs, integrity = [], []
    for j in INNER:
        model = ledger.call(arm, k, "classifier_selection", f"R.formula.inner{j}",
                            lambda j=j: pred.comp.FORMULA.fit(n.FORMULA, Fy[inner != j]))
        if model is None:
            return dict(available=False, reason=f"inner fit {j} failed: {ledger.reason()}"), None
        m, d, u, ok = formula_margin(pred.formula(model, F[inner == j], False))
        m_in[inner == j], d_in[inner == j], u_in[inner == j] = m, d, u
        configs.append(_formula_config(model))
        integrity.append(ok)
    outer = ledger.call(arm, k, "classifier_selection", "R.formula.outer", lambda: pred.comp.FORMULA.fit(n.FORMULA, Fy))
    if outer is None:
        return dict(available=False, reason=f"outer fit failed: {ledger.reason()}"), None
    entry = dict(available=True, procedure="PR 45 interpretable formula: stage4_nested.Formula at FORMULA "
                 f"{dict(n.FORMULA)}, scored by arbiter_predictors.formula (normalized=False)",
                 inner=configs, outer=_formula_config(outer), integrity=integrity,
                 cut=dict(rule="native weighted vote conf1 > conf0 (margin m > 0); reliability score "
                          "u = (1 + m) / 2, call u >= CUT_U", u_cut=CUT_U),
                 score_semantics="ranking: signed weighted-vote margin m in [-1, 1] (ranking-only, no probability "
                                 "claim); reliability input: u = (1 + m) / 2")
    return entry, dict(model=outer, score=m_in, u=u_in, d=d_in, cut=CUT_U, params=None)


def _formula_config(model) -> Dict[str, Any]:
    return dict(lr=float(model["lr"]), ebm=float(model["ebm"]),
                weights={k: float(v) for k, v in sorted(model["weights"].items())})


def fit_meta(arm, k, F, y, inner, ledger, candidates):
    """Native Meta-XGBoost (PR 45: ``stage4_nested.MetaXGB``, MetaXGBEstimator(random_state=42, n_jobs=1),
    balanced weights): the twelve registered proposals on the three inner folds, the proposal with the best mean
    inner F2 at 0.5 (ties keep proposal order), its class cut ``arbiter_predictors.full_cut`` on the inner OOF
    ranking, and one refit on all fitting rows. An incomplete twelve-proposal search makes the lock unavailable
    (PR 45: no rescue)."""
    Fy = F.assign(y=y)
    est = n.MetaXGB(candidates)
    scores = []
    for i, params in enumerate(candidates):
        raw = np.full(len(F), np.nan)
        for j in INNER:
            model = ledger.call(arm, k, "classifier_selection", f"R.meta.p{i}.inner{j}",
                                lambda p=params, j=j: est.fit(p, Fy[inner != j]))
            if model is None:
                return dict(available=False, reason=f"proposal {i} inner fit {j} failed: {ledger.reason()}"), None
            raw[inner == j] = est.score(model, F[inner == j]).ranking.to_numpy(dtype=float)
        require(np.isfinite(raw).all(), "non-finite inner Meta predictions")
        scores.append(pd.DataFrame(dict(ranking=raw), index=F.index))
    winner, objective = est.select(scores, y, inner)
    r_in = scores[winner].ranking.to_numpy(dtype=float)
    cut = float(pred.full_cut(y, r_in))
    params = dict(candidates[winner])
    outer = ledger.call(arm, k, "classifier_selection", "R.meta.outer", lambda: est.fit(params, Fy))
    if outer is None:
        return dict(available=False, reason=f"outer refit failed: {ledger.reason()}"), None
    d_in = (r_in >= cut).astype(np.int8)
    entry = dict(available=True, procedure="PR 45 native Meta-XGBoost: stage4_nested.MetaXGB over the twelve "
                 "registered proposals (mean inner F2 at 0.5), class cut arbiter_predictors.full_cut "
                 f"(min FP + 2 FN over {list(n.CLASS_THRESHOLDS)}) on the inner OOF ranking",
                 winner=int(winner), params=params, objective=_jsonable(objective), cut=cut,
                 score_semantics="ranking: raw class-balanced Meta-XGBoost score (ranking-only, no probability "
                                 "claim); call ranking >= cut")
    return entry, dict(model=outer, score=r_in, u=r_in, d=d_in, cut=cut, params=params)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# ---------------------------------------------------------------------------------------------------------------
# fit-free controls and the anchored fusion challenger
# ---------------------------------------------------------------------------------------------------------------
def controls(F, y, target):
    """B (GLASS: raw EBM simplification control; OPAQUE: Stage 3 XGBoost ranking control) = stage3_raw at a newly
    fitted matched cut to T_k; and the Commit 1 P3/P4 control lock (largest fitting-row AP among the registered
    candidates, ties within 1e-12 in listed order, matched to T_k). Fit-free."""
    def matched(score):
        return dict(V.matched_cut(F[score].to_numpy(float), y, target)) if target is not None else \
            dict(status="infeasible", reason="T_k undefined", cut=None, boundary=None, target=None)
    b = dict(score="stage3_raw", matching=_jsonable(matched("stage3_raw")),
             semantics="raw Stage 3 model score (ranking-only; no probability claim)")
    aps = {c: float(average_precision_score(y, F[c].to_numpy(float))) for c in CONTROL_CANDIDATES}
    best = max(aps.values())
    chosen = next(c for c in CONTROL_CANDIDATES if aps[c] >= best - 1e-12)
    p = dict(candidates=list(CONTROL_CANDIDATES), fitting_ap=aps, chosen=chosen, matching=_jsonable(matched(chosen)),
             role="Commit 1 P3/P4 control lock (development_comparisons_v1 control.selection); evaluated in Commit 5B")
    return dict(B=b, P3P4=p)


def fit_fusion(arm, k, F, y, inner, target, ledger):
    """The registered PR 46 anchored challenger C (lam screened over A.LAMBDAS by pooled inner OOF AP, ties to the
    larger lam; ``predictive_arbitration.choose``) and its score-only ablation F (lam = inf, inner fits reused by fit
    identity), each with the matched cut to T_k and the native full-coverage cut on its pooled inner OOF, then one
    refit on all fitting rows. Locks only: outer rows are scored in the scores phase."""
    anchor = A.ANCHORS[HIST[arm]]

    def fit(key, rows, yy, lam):
        return ledger.call(arm, k, "fusion", key, lambda: A.fit(rows, yy, anchor, lam),
                           identity=A.fit_identity(rows, yy, anchor, lam))
    screen = {}
    for lam in A.LAMBDAS:
        name = PA.lam_name(lam)
        models = [fit(f"C.{name}.inner{j}", F[inner != j], y[inner != j], lam) for j in INNER]
        ok = all(m is not None for m in models)
        eta = PA._inner_eta(models, F, inner)
        screen[name] = dict(available=ok, models=models, ap=float(average_precision_score(y, eta)) if ok else None)
    selected = PA.choose(screen)
    entry: Dict[str, Any] = dict(anchor=anchor, selected=selected, screen={
        name: dict(available=s["available"], ap=s["ap"], failed=[j for j, m in enumerate(s["models"]) if m is None],
                   models=[None if m is None else m.to_dict() for m in s["models"]])
        for name, s in screen.items()})
    kept: Dict[str, Any] = {}
    for comp, name in (("C", selected), ("F", "inf")):
        if name is None or not screen[name]["available"]:
            entry[comp] = dict(available=False, reason="every lam failed in an inner fold" if name is None else
                               "an inner lam = inf fit failed")
            continue
        lam = PA.lam_value(name)
        models = screen[name]["models"] if comp == "C" else [fit(f"F.inner{j}", F[inner != j], y[inner != j], inf)
                                                             for j in INNER]
        eta = PA._inner_eta(models, F, inner)
        matched, native = PA._cuts(eta, y, target)
        model = fit(f"{comp}.{name}.outer", F, y, lam)
        if model is None:
            entry[comp] = dict(available=False, reason=f"the outer refit failed: {ledger.reason()}")
            continue
        locks = dict(native=A.Lock(model, native))
        if matched["status"] == "attained":
            locks["matched"] = A.Lock.matched(model, matched)
        lock = locks.get("matched", locks["native"])
        entry[comp] = dict(available=True, lam=name, kind=A.kind_of(lam), matching=_jsonable(matched),
                           native_cut=float(native), model=model.to_dict(),
                           locks={nm: dict(cut=lk.cut, digest=lk.digest) for nm, lk in locks.items()},
                           complexity=A.complexity(lock),
                           inner_ap=float(average_precision_score(y, eta)),
                           semantics="log-odds eta (ranking score); expit(eta) is the probability claim")
        kept[comp] = dict(model=model, locks=locks)
    return entry, kept


# ---------------------------------------------------------------------------------------------------------------
# reliability lineage, the H3 screen, the reliability models and the review policies
# ---------------------------------------------------------------------------------------------------------------
def _charged(ledger, arm, k, subfit, inner):
    """A registered classifier subfit charged to the ledger; a failure is re-raised as the registered subfit failure
    so ``review_reliability._Subfits`` journals it."""
    def fit(train):
        x = int(np.unique(inner[np.asarray(train)])[0])
        out = ledger.call(arm, k, "classifier_subfits", f"subfit.single.{x}", lambda: subfit(train))
        if out is None:
            raise RR.FitFailure(ledger.reason() or "subfit failed")
        return out
    return fit


def lineage(arm, k, F, y, inner, ref, ledger):
    """Training-side calls of the four-stage classifier on fold k's fitting rows (PR 46 lineage). Outer-training
    and inner-validation calls: the reference's inner OOF calls and scores (fits that never saw the row). Inner
    training calls for the inner fit validated on v: rows of fold a called and scored by the single-fold subfit
    fitted on fold b only (b the third fold). OPAQUE: ``review_reliability.blackbox_calls`` with ``meta_subfit`` at
    the locked configuration; GLASS: the same construction with ``formula_subfit`` (the vote and its u)."""
    Fy = F.assign(y=y)
    index = F.index.to_numpy()
    if arm == "opaque":
        sub = _charged(ledger, arm, k, RR.meta_subfit(Fy, dict(params=ref["params"], cut=ref["cut"])), inner)
        out = RR.blackbox_calls(ref["u"], ref["d"], inner, sub, ref["cut"], index)
        return dict(outer=out["outer"], score=out["scores"]["outer"], inner=out["inner"],
                    inner_score=out["scores"]["inner"], subfits=out["subfits"])
    sub = _charged(ledger, arm, k, RR.formula_subfit(Fy), inner)

    def check(out, scored):
        try:
            _, d, u, _ = formula_margin(out)
        except Exception as exc:                        # an invalid output is a registered subfit failure
            raise RR.FitFailure(f"invalid formula output: {exc}") from exc
        return dict(decision=d, ranking=u)
    fits = RR._Subfits(sub, {f"single.{x}": (inner == x, inner != x) for x in INNER}, check)
    levels, scores = {}, {}
    for v in INNER:
        calls, score = np.full(len(F), -1, np.int8), np.full(len(F), np.nan)
        for a in INNER:
            if a == v:
                continue
            o = fits.output(f"single.{3 - a - v}", inner == a)
            if o is None:
                calls = score = None
                break
            calls[inner == a], score[inner == a] = o["decision"], o["ranking"]
        levels[v], scores[v] = calls, score
    return dict(outer=ref["d"].copy(), score=ref["u"].copy(), inner=levels, inner_score=scores, subfits=fits.journal)


def h3_screen(k, F, y, d, s):
    """PR 46 H3 within-score-band error screen (``stage_value.band_screen``, unchanged criteria: >= 3 strong
    supported cells and >= 4 folds of the same sign) on fold k's outer-training calls and scores. Folds: the
    upstream blocks of the fitting rows (four present); E5 groups: the producing block. The registered challenger
    is activated iff E3_router_support (routed vs deferred within score band x issued class) is positive."""
    route = F.route.to_numpy().astype(str)
    routed = route != "uncertain"
    data = dict(y=np.asarray(y).astype(int), fold=F.block.to_numpy().astype(int),
                p1=F.stage1_proba.to_numpy(float), p3=F.stage3_proba.to_numpy(float),
                lr=F.stage1_flag.to_numpy().astype(int), ebm=F.stage3_flag.to_numpy().astype(int),
                router=np.where(routed, (route == "pass2").astype(float), np.nan), routed=routed,
                r3=F.stage3_raw.to_numpy(float))
    screen, _ = S.band_screen(data, f"opaque.fold{k}.four_stage", np.asarray(d).astype(int), np.asarray(s, float),
                              F.block.to_numpy().astype(int))
    e3 = screen["items"]["E3_router_support"]
    return dict(screen=_jsonable(screen), activated=e3["screen"] == "positive", item="E3_router_support",
                result=e3["screen"], strong_cells=e3["strong_cells"], folds_same_sign=e3["folds_same_sign"],
                supported_cells=e3["supported_cells"], weighted_delta=_f(e3["weighted_delta"]))


def fit_reliability(arm, k, F, y, inner, lin, ledger, regions_open: bool):
    """The issued-class control (three inner fits on inner-training calls, predicted at the inner-validation calls,
    and one outer fit on the outer-training calls) and, when open, the router-state regions over the registered
    kappas on the control anchor, kappa selected on pooled inner OOF log loss (ties to the larger kappa; inf is the
    control). Returns the record entry, the pooled inner OOF estimates and the locked models."""
    ids = F.index.to_numpy()
    route = F.route.to_numpy().astype(str)
    s_tr, d_tr = np.asarray(lin["score"], float), np.asarray(lin["outer"]).astype(np.int8)
    e_tr = (y != d_tr).astype(np.int8)
    if any(lin["inner"][v] is None for v in INNER):
        return dict(available=False, reason="an inner-training level is unavailable (a subfit failed)"), None, None
    inner_ctrl, eta_c = {}, np.full(len(F), np.nan)
    for v in INNER:
        rows, at = inner != v, inner == v
        s_v, d_v = lin["inner_score"][v][rows], lin["inner"][v][rows]
        e_v = (y[rows] != d_v).astype(np.int8)
        ctrl = ledger.call(arm, k, "reliability", f"control.inner{v}",
                           lambda s_v=s_v, d_v=d_v, e_v=e_v, rows=rows: RR.fit_control(s_v, d_v, e_v, ids[rows]))
        if ctrl is None:
            return dict(available=False, reason=f"control inner fit {v} failed: {ledger.reason()}"), None, None
        inner_ctrl[v] = ctrl
        eta_c[at] = RR.predict(ctrl, s_tr[at], d_tr[at])["eta"]
    ctrl_outer = ledger.call(arm, k, "reliability", "control.outer", lambda: RR.fit_control(s_tr, d_tr, e_tr, ids))
    if ctrl_outer is None:
        return dict(available=False, reason=f"control outer fit failed: {ledger.reason()}"), None, None
    entry: Dict[str, Any] = dict(available=True, control=dict(inner=[inner_ctrl[v].to_dict() for v in INNER],
                                                              outer=ctrl_outer.to_dict()),
                                 errors=dict(outer_training=int(e_tr.sum()), rows=int(len(e_tr))))
    etas = {inf: eta_c}
    regions_outer = None
    if regions_open:
        failed = {}
        for kappa in KAPPAS:
            eta_k = np.full(len(F), np.nan)
            for v in INNER:
                rows, at = inner != v, inner == v
                s_v, d_v = lin["inner_score"][v][rows], lin["inner"][v][rows]
                e_v = (y[rows] != d_v).astype(np.int8)
                reg = ledger.call(arm, k, "reliability", f"regions.{kappa:g}.inner{v}",
                                  lambda s_v=s_v, d_v=d_v, e_v=e_v, rows=rows, v=v, kappa=kappa: RR.fit_regions(
                                      inner_ctrl[v], s_v, d_v, e_v, route[rows], kappa, ids[rows]))
                if reg is None:
                    failed[f"{kappa:g}"] = ledger.reason()
                    eta_k = None
                    break
                eta_k[at] = RR.predict(inner_ctrl[v], s_tr[at], d_tr[at], route[at], reg)["eta"]
            if eta_k is not None:
                etas[kappa] = eta_k
        kappa, losses = RR.select_kappa(e_tr, etas)
        if kappa == inf:
            regions_outer = RR.fit_regions(ctrl_outer, s_tr, d_tr, e_tr, route, inf, ids)      # no offsets, no fit
        else:
            regions_outer = ledger.call(arm, k, "reliability", "regions.outer", lambda: RR.fit_regions(
                ctrl_outer, s_tr, d_tr, e_tr, route, kappa, ids))
            if regions_outer is None:
                entry["regions"] = dict(available=False, kappa="inf" if kappa == inf else kappa, losses=losses,
                                        failed=failed, reason=f"regions outer fit failed: {ledger.reason()}")
                return entry, None, None
        entry["regions"] = dict(available=True, kappa="inf" if kappa == inf else kappa,
                                losses={("inf" if kk == inf else f"{kk:g}"): v for kk, v in losses.items()},
                                failed=failed, outer=regions_outer.to_dict())
        primary_eta = etas[kappa]
        entry["primary"] = "regions" if kappa != inf else "regions at kappa = inf (the control)"
    else:
        primary_eta = eta_c
        entry["primary"] = "control (fallback branch: the registered challenger is not activated)"
    oof = dict(control=dict(q=expit(eta_c), eta=eta_c), primary=dict(q=expit(primary_eta), eta=primary_eta))
    models = dict(control=ctrl_outer, regions=regions_outer if regions_outer is not None and
                  regions_outer.kappa != inf else None)
    return entry, oof, models


def lock_policies(arm, k, F, y, inner, lin, oof, models, cut):
    """The registered review policies on pooled inner OOF rows (``reliability_execution.select``: the PR 46 grid,
    per-true-class capacity, recall tolerance, floors, objective, ties and full-coverage fallback), each locked
    with the classifier cut, the outer reliability model and its thresholds (``review_reliability.Lock``)."""
    d_tr = np.asarray(lin["outer"]).astype(np.int8)
    out, locks = {}, {}
    for name, (estimate, capacity) in POLICIES.items():
        sel = RE.select(y, d_tr, oof[estimate]["q"], inner, capacity)
        summary = {key: _jsonable(sel[key]) for key in ("status", "tau", "fallback", "gain", "selected", "pool",
                                                        "inner", "no_review", "budget", "evaluated", "feasible",
                                                        "capacity")}
        if sel["status"] == "infeasible":
            out[name] = dict(available=False, selection=summary, reason="infeasible: not even no review meets the "
                             "floors; no review is locked (PR 46 review.selection)")
            continue
        regions = models["regions"] if estimate == "primary" else None
        lock = RR.Lock(stream=f"{arm}.fold{k}.four_stage", cut=float(cut), control=models["control"],
                       regions=regions, tau=tuple(float(t) for t in sel["tau"]))
        locks[name] = lock
        out[name] = dict(available=True, estimate=estimate, capacity=capacity, selection=summary,
                         tau=["inf" if t == inf else t for t in lock.tau], digest=lock.digest,
                         regions=regions is not None)
    return out, locks


def matched_burden(q, d, fold, target) -> np.ndarray:
    """The reference ordering's review set at the candidate's realized burden: per outer fold and issued class, exactly
    as many rows as ``target`` reviews, taken in descending ``q`` (ties by row order, as ``reliability_execution.band``
    breaks them). Label-free; no fit."""
    q, d, fold, target = np.asarray(q, float), np.asarray(d), np.asarray(fold), np.asarray(target, bool)
    out = np.zeros(len(q), bool)
    for k in np.unique(fold):
        for c in RR.ISSUED:
            at = np.flatnonzero((fold == k) & (d == c))
            m = int(target[at].sum())
            if m:
                out[at[np.argsort(-q[at], kind="stable")[:m]]] = True
    return out


def burden_match(d, fold, a, b) -> Dict[str, Any]:
    """Reviewed rows of two review sets per outer fold and issued class (label-free) and whether they are equal."""
    rows = {f"{k}.{c}": [int(np.sum(a & (fold == k) & (d == c))), int(np.sum(b & (fold == k) & (d == c)))]
            for k in FOLDS for c in RR.ISSUED}
    return dict(per_fold_and_issued_class=rows, equal=all(x == y for x, y in rows.values()),
                total=[int(a.sum()), int(b.sum())])


# ---------------------------------------------------------------------------------------------------------------
# phase 1: locks (fitting rows only)
# ---------------------------------------------------------------------------------------------------------------
def lock_site(arm, k, data, ledger) -> tuple:
    """One site, fitting rows only: the four-stage classifier, T_k, the fit-free controls, the fusion challenger and
    its ablation, the call lineage, the OPAQUE H3 screen and branch, the reliability models and the review locks.
    Returns the record entry, the locked models and the fitting-side arrays."""
    F = data["tables"][arm][k]["fit"]
    y = data["y"][k]
    inner = data["inner"][k]
    part: Dict[str, Any] = dict(site=f"{arm}.fold{k}", rows=dict(fitting=int(len(F)), fitting_positives=int(y.sum()),
                                                                 outer=int(len(data["tables"][arm][k]["outer"])),
                                                                 blocks=sorted(int(b) for b in np.unique(F.block))),
                                inner=dict(counts=[int(np.sum(inner == j)) for j in INNER],
                                           digest=hashlib.sha256(np.ascontiguousarray(inner).tobytes()).hexdigest()))
    models: Dict[str, Any] = {}
    arrays: Dict[str, np.ndarray] = {}
    entry, ref = (fit_formula(arm, k, F, y, inner, ledger) if arm == "glass" else
                  fit_meta(arm, k, F, y, inner, ledger, data["proposals"]))
    part["reference"] = entry
    if ref is None:
        part["status"] = "unavailable: the four-stage classifier"
        return part, models, arrays
    target = RR.recall_target(ref["d"], y, np.ones(len(y), bool))
    part["target"] = dict(T=target, rule="effective recall of the four-stage classifier's inner OOF native calls on "
                                         "the fitting rows (review_reliability.recall_target)")
    part["reference"]["fitting_local"] = dict(ap=float(average_precision_score(y, ref["score"])),
                                              effective_recall=target, issued_positive=int(ref["d"].sum()))
    models["reference"] = dict(model=ref["model"], cut=ref["cut"], params=ref["params"])
    arrays.update({f"{arm}.{k}.R.inner.score": ref["score"], f"{arm}.{k}.R.inner.u": ref["u"],
                   f"{arm}.{k}.R.inner.decision": ref["d"]})
    part["controls"] = controls(F, y, target)
    fus, kept = fit_fusion(arm, k, F, y, inner, target, ledger)
    part["fusion"] = fus
    models["fusion"] = kept
    lin = lineage(arm, k, F, y, inner, ref, ledger)
    part["lineage"] = dict(subfits=_jsonable(lin["subfits"]),
                           levels={str(v): lin["inner"][v] is not None for v in INNER},
                           rule="outer-training = inner-validation calls: the reference's inner OOF calls; inner-"
                                "training calls of the fit validated on v: rows of fold a by the subfit fitted on "
                                "fold b only (b the third fold)",
                           dependence=DEPENDENCE[arm])
    for v in INNER:
        if lin["inner"][v] is not None:
            arrays[f"{arm}.{k}.lineage.inner{v}.decision"] = lin["inner"][v]
            arrays[f"{arm}.{k}.lineage.inner{v}.score"] = lin["inner_score"][v]
    if arm == "opaque":
        h3 = h3_screen(k, F, y, lin["outer"], lin["score"])
        part["h3"] = h3
        regions_open = h3["activated"]
        part["branch"] = "activated" if regions_open else "fallback"
    else:
        regions_open = True
        part["branch"] = "regions (the registered GLASS router-state model)"
    rel, oof, rmodels = fit_reliability(arm, k, F, y, inner, lin, ledger, regions_open)
    part["reliability"] = rel
    if oof is None:
        part["status"] = "unavailable: reliability"
        return part, models, arrays
    for name, est in oof.items():
        arrays[f"{arm}.{k}.oof.{name}.eta"] = est["eta"]
    pol, locks = lock_policies(arm, k, F, y, inner, lin, oof, rmodels, ref["cut"])
    part["policies"] = pol
    models["reliability"] = rmodels
    models["policies"] = locks
    part["native"] = dict(rule="full coverage at the four-stage classifier's native cut (the comparator of every "
                               "review policy and the operating fallback)", cut=ref["cut"])
    part["status"] = "locked"
    return part, models, arrays


def lock_phase(data, reg, ledger, progress: Optional[Callable[[str], None]] = None):
    """Every site of both arms, fitting rows only. Returns the locks record body (without file digests), the models
    and the fitting-side arrays. Never reads an outer label or scores an outer row."""
    sites, models, arrays = {a: {} for a in ARMS}, {a: {} for a in ARMS}, {}
    stop = None
    for arm in ARMS:
        for k in FOLDS:
            try:
                part, m, arr = lock_site(arm, k, data, ledger)
            except Stopped as exc:
                stop = f"{arm}.fold{k}: {exc}"
                break
            sites[arm][str(k)] = part
            models[arm][k] = m
            arrays.update(arr)
            if progress:
                progress(f"{arm}.fold{k} {part['status']}")
        if stop:
            break
    body = dict(registration=registration_pin(), seal=data.get("seal"), sites=sites, ledger=ledger.summary(),
                events=ledger.events_record(), stop=stop, complete=stop is None,
                mandatory=mandatory(sites), optional_failures=optional_failures(sites),
                labels=dict(outer="not read: the guard releases outer labels only after the locks and the outer "
                                  "scores are sealed", released=data["labels"].released))
    return body, models, arrays


def mandatory(sites) -> Dict[str, Any]:
    """The mandatory corrected four-stage classifier of every site (both arms, five folds): locked or not. A missing
    one makes the run incomplete and not ready for Step 4B, whatever else succeeded."""
    missing = [f"{arm}.fold{k}" for arm in ARMS for k in FOLDS
               if not (sites.get(arm, {}).get(str(k), {}).get("reference") or {}).get("available")]
    return dict(ok=not missing, unavailable=missing,
                rule="every site's four-stage classifier locked (and, after scoring, scored)")


def optional_failures(sites) -> List[str]:
    """Unavailable optional components (challenger, ablation, reliability, review policies): recorded; their
    comparisons are inconclusive and the arm keeps full coverage; they never block the four-stage cascade."""
    out = []
    for arm in ARMS:
        for k, part in sites.get(arm, {}).items():
            if not (part.get("reference") or {}).get("available"):
                continue
            for comp in ("C", "F"):
                if not (part.get("fusion", {}).get(comp) or {}).get("available"):
                    out.append(f"{arm}.fold{k}.fusion.{comp}")
            if not (part.get("reliability") or {}).get("available"):
                out.append(f"{arm}.fold{k}.reliability")
            for name, pol in (part.get("policies") or {}).items():
                if not pol.get("available"):
                    out.append(f"{arm}.fold{k}.policy.{name}")
    return out


# ---------------------------------------------------------------------------------------------------------------
# phase 2: outer scores (locked models applied unchanged; label-free)
# ---------------------------------------------------------------------------------------------------------------
def score_site(arm, k, E, m):
    """The locked models of one site applied to its outer rows. Returns arrays and integrity counts."""
    out: Dict[str, np.ndarray] = {}
    info: Dict[str, Any] = {}
    ref = m["reference"]
    if arm == "glass":
        mg, d, u, ok = formula_margin(pred.formula(ref["model"], E, False))
        score, rel_score, info["formula_integrity"] = mg, u, ok
    else:
        r = n.MetaXGB([]).score(ref["model"], E).ranking.to_numpy(dtype=float)
        d, score, rel_score = (r >= ref["cut"]).astype(np.int8), r, r
    out.update({"R.score": score, "R.u": rel_score, "R.decision": d, "R.confidence": np.abs(rel_score - ref["cut"])})
    for comp in ("C", "F"):
        kept = m["fusion"].get(comp)
        if kept is None:
            continue
        sc = A.score(kept["model"], E)
        locks = kept["locks"]
        out[f"{comp}.eta"] = sc["logit"]
        out[f"{comp}.native"] = (sc["probability"] >= locks["native"].threshold).astype(np.int8)
        if "matched" in locks:
            th = locks["matched"].threshold
            out[f"{comp}.matched"] = (sc["probability"] >= th).astype(np.int8)
            out[f"{comp}.confidence"] = np.abs(sc["probability"] - th)
        lock = locks.get("matched", locks["native"])
        replay = A.reconstruct(lock, A.trace(lock, E), E)
        info[f"{comp}.trace"] = dict(exact=bool(replay["exact"]), mismatched=_jsonable(replay["mismatched"]))
    route = E.route.to_numpy().astype(str)
    for name, lock in (m.get("policies") or {}).items():
        tr = RR.trace(lock, rel_score, route)
        rec = RR.reconstruct(lock, tr, rel_score, route)
        f = tr["fields"]
        require(np.array_equal(f["decision"], d), f"{arm}.fold{k}.{name}: the lock's calls differ from the "
                                                  "four-stage classifier's")
        out[f"policy.{name}.review"] = np.asarray(f["review"]).astype(np.int8)
        out[f"policy.{name}.q"] = np.asarray(f["q"], float)
        out[f"policy.{name}.eta"] = np.asarray(f["eta"], float)
        info[f"policy.{name}.trace"] = dict(exact=bool(rec["exact"]), mismatched=rec["mismatched"],
                                            clipped=int(np.sum(f["clipped"])),
                                            region_fallback=int(np.sum(f["region_fallback"])))
    sur = RE.folded(np.clip(rel_score, 0., 1.), d)              # diagnostic surrogate (SURROGATE)
    out["est.surrogate.q"], out["est.surrogate.eta"] = sur["q"], sur["eta"]
    info["surrogate_clipped"] = sur["clipped"]
    return out, info


ARRAY_SPEC = {  # pooled outer arrays: name -> (sentinel, dtype)
    "R.score": (np.nan, "f8"), "R.u": (np.nan, "f8"), "R.decision": (-1, "i1"), "R.confidence": (np.nan, "f8"),
    "B.score": (np.nan, "f8"), "B.decision": (-1, "i1"), "B.confidence": (np.nan, "f8"),
    "C.eta": (np.nan, "f8"), "C.native": (-1, "i1"), "C.matched": (-1, "i1"), "C.confidence": (np.nan, "f8"),
    "F.eta": (np.nan, "f8"), "F.native": (-1, "i1"), "F.matched": (-1, "i1"), "F.confidence": (np.nan, "f8"),
    "est.surrogate.q": (np.nan, "f8"), "est.surrogate.eta": (np.nan, "f8"),
    **{f"policy.{p}.{c}": ((-1, "i1") if c == "review" else (np.nan, "f8")) for p in POLICIES
       for c in ("review", "q", "eta")},
}


def score_phase(data, locks_body, models):
    """Outer scoring of every locked site; pooled per arm in fold order. No label is read."""
    arrays: Dict[str, np.ndarray] = {}
    info: Dict[str, Any] = {a: {} for a in ARMS}
    for arm in ARMS:
        E_all = [data["tables"][arm][k]["outer"] for k in FOLDS]
        rows = np.concatenate([E.index.to_numpy() for E in E_all])
        fold = np.concatenate([np.full(len(E), k, np.int8) for k, E in zip(FOLDS, E_all)])
        pooled = {name: np.full(len(rows), s, dtype=dt) for name, (s, dt) in ARRAY_SPEC.items()}
        cut = np.full(len(rows), np.nan)
        for k, E in zip(FOLDS, E_all):
            at = fold == k
            part = locks_body["sites"][arm].get(str(k), {})
            m = models.get(arm, {}).get(k, {})
            b = (part.get("controls") or {}).get("B", {}).get("matching", {})
            s3 = E.stage3_raw.to_numpy(float)
            pooled["B.score"][at] = s3
            if b.get("status") == "attained":
                pooled["B.decision"][at] = V.apply_cut(s3, b)
                pooled["B.confidence"][at] = np.abs(s3 - (inf if b["cut"] is None else b["cut"]))
            if "reference" not in m:
                info[arm][str(k)] = dict(status="not scored: no locked four-stage classifier")
                continue
            out, extra = score_site(arm, k, E, m)
            for name, v in out.items():
                pooled[name][at] = v
            cut[at] = m["reference"]["cut"]
            info[arm][str(k)] = dict(status="scored", rows=int(at.sum()), **extra)
        pooled["R.cut"] = cut
        for name, v in pooled.items():
            arrays[f"{arm}.{name}"] = v
        arrays[f"{arm}.rows"] = rows.astype(np.int64)
        arrays[f"{arm}.fold"] = fold
        arrays[f"{arm}.route"] = np.concatenate([E.route.to_numpy().astype("U9") for E in E_all])
        arrays[f"{arm}.p1"] = np.concatenate([E.stage1_proba.to_numpy(float) for E in E_all])
    require(np.array_equal(arrays["glass.rows"], arrays["opaque.rows"]), "the two arms' outer rows differ")
    return dict(registration=registration_pin(), sites=_jsonable(info),
                labels="none read: outer scores are computed from the locked models and outer inputs only"), arrays


# ---------------------------------------------------------------------------------------------------------------
# phase 3: label release and evaluation
# ---------------------------------------------------------------------------------------------------------------
def _complete(v, decision=False):
    return PA._complete(v, decision)


def bootstrap_identity(rows, fold, y) -> Dict[str, Any]:
    """Commit 1 uncertainty.identity: SHA-256 of the common row ids in source order, their folds and classes, the
    seed and the replicate count (recorded at label release, before any outcome is computed)."""
    h = hashlib.sha256()
    for a in (np.asarray(rows, np.int64), np.asarray(fold, np.int8), np.asarray(y, np.int8)):
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(f"seed={S.SEED};replicates={S.REPLICATES};chunk={S.CHUNK}".encode())
    return dict(sha256=h.hexdigest(), rows=int(len(rows)), positives=int(np.sum(y)), seed=S.SEED,
                replicates=S.REPLICATES, chunk=S.CHUNK)


def predictive_streams(arm, a):
    """R (native calls), B (matched), C and F (matched calls, native cut, probability claim), stage1 (probability
    reference of the safeguards)."""
    st = dict(R=dict(score=_complete(a[f"{arm}.R.score"]), d=_complete(a[f"{arm}.R.decision"], True),
                     native=_complete(a[f"{arm}.R.decision"], True), confidence=_complete(a[f"{arm}.R.confidence"]),
                     calls="native", kind="corrected four-stage classifier, native full-coverage calls",
                     type="formula margin m (ranking-only)" if arm == "glass" else "Meta-XGBoost score (ranking-only)"))
    d = _complete(a[f"{arm}.B.decision"], True)
    st["B"] = dict(score=_complete(a[f"{arm}.B.score"]), d=d, confidence=_complete(a[f"{arm}.B.confidence"])
                   if d is not None else None, mixed=False,
                   kind=("raw EBM B simplification control" if arm == "glass" else
                         "Stage 3 XGBoost ranking control") + ": stage3_raw at matched cuts, no probability claim",
                   type="raw Stage 3 score")
    for comp in ("C", "F"):
        eta = _complete(a[f"{arm}.{comp}.eta"])
        d = _complete(a[f"{arm}.{comp}.matched"], True) if eta is not None else None
        st[comp] = dict(score=eta, d=d, native=_complete(a[f"{arm}.{comp}.native"], True),
                        probability=None if eta is None else expit(eta), claim=True,
                        confidence=_complete(a[f"{arm}.{comp}.confidence"]) if d is not None else None,
                        kind="anchored fusion" + (" (score-only ablation, lam = inf)" if comp == "F" else "") +
                        ", matched-recall calls", type="log-odds eta; expit(eta) is the probability claim")
    p1 = a[f"{arm}.p1"]
    st["stage1.b"] = dict(score=p1, d=None, probability=p1, claim=True, kind="Stage 1 probability (safeguard "
                          "reference only)", type="calibrated Stage 1 probability")
    for s in st.values():
        s["available"] = s.get("d") is not None or s.get("score") is not None
    return st


SPECS_P = [("A.ap", "C", "R", "ap", "family"), ("A.loss", "C", "R", "loss", "family"),
           ("B.ap", "B", "R", "ap", "family"), ("B.loss", "B", "R", "loss", "family"),
           ("C vs F (ap)", "C", "F", "ap", "companion"), ("C vs F (loss)", "C", "F", "loss", "companion"),
           ("C vs B (ap)", "C", "B", "ap", "companion"), ("C vs B (loss)", "C", "B", "loss", "companion"),
           ("F vs R (ap)", "F", "R", "ap", "secondary"), ("F vs R (loss)", "F", "R", "loss", "secondary"),
           ("F vs B (ap)", "F", "B", "ap", "secondary"), ("F vs B (loss)", "F", "B", "loss", "secondary")]


def predictive_labels(chain) -> Dict[str, bool]:
    def formal(step, endpoint):
        return any(s["test"] == step and s["tested"] and s["passed"] for s in chain[endpoint])
    voters = formal("C vs F", "ap") and formal("C vs F", "loss")
    return dict(complementary_voter_value=voters,
                added_stage4_value=voters and formal("C vs B", "ap") and formal("C vs B", "loss"))


def carry_rule(route_a, route_b, lab, chain) -> Dict[str, Any]:
    """The PR 46 carry order (predictive_arbitration registration ``carry``) with the corrected four-stage classifier
    in the reference's place. Carrying names the one challenger or simplification taken to Commit 5 beside the
    four-stage classifier; it never replaces it (the four-stage classifier is always retained)."""
    failed = [s["test"] for e in chain.values() for s in e if s["tested"] and not s["passed"]]
    if route_a["qualifies"] and lab["added_stage4_value"]:
        return dict(step=1, classifier="C", labels=[k for k, v in lab.items() if v])
    if route_b["qualifies"]:
        return dict(step=2, classifier="B", labels=["simplification: noninferior to the corrected four-stage "
                                                    "classifier with a traceability gain"])
    if route_a["qualifies"]:
        return dict(step=3, classifier="C", labels=["improves on the corrected four-stage classifier; added Stage 4 "
                                                    "value not demonstrated"], failed_companions=failed,
                    note="a failed C vs F leaves recalibration and re-cutting of Stage 3 as a possible source")
    return dict(step=4, classifier=None, labels=["no new classifier: the corrected four-stage classifier and its "
                                                 "native calls remain the arm's baseline"])


def traceability_gain(arm, locks_body) -> Dict[str, Any]:
    """Route B's traceability condition (PR 46 routes.B): B has strictly fewer fitted Stage 4 quantities and row-trace
    values than R. B: one class cut and one score. R: GLASS two voter cuts and three weights with three voter values
    per row; OPAQUE a fitted tree ensemble and a class cut with six Meta inputs per row."""
    if arm == "glass":
        r = dict(fitted=5, row_trace=3, detail="formula: voter cuts lr, ebm and weights lr, ebm, glass; votes of "
                                               "Stage 1, EBM and router per row")
    else:
        trees = [(p.get("reference", {}).get("params") or {}).get("n_estimators")
                 for p in locks_body["sites"][arm].values()]
        r = dict(fitted=None if None in trees else min(2 * t + 1 for t in trees), row_trace=6,
                 detail="Meta-XGBoost: at least one split value and one leaf value per tree, plus the class cut; six "
                        "Meta features per row")
    b = dict(fitted=1, row_trace=1, detail="one class cut on one score (stage3_raw)")
    return dict(R=r, B=b, gain=bool(r["fitted"] is not None and b["fitted"] < r["fitted"] and
                                    b["row_trace"] < r["row_trace"]))


def finish_r(c, values):
    """Intervals and verdicts of the reliability and review family (m = 4: 1 - 0.05/4) and at 95%."""
    levels = ("secondary",) if c["role"] == "secondary" else tuple(LEVELS_R)
    if not c["available"]:
        c.update({lv: dict(interval=None, verdict="inconclusive: unavailable") for lv in levels})
        return c
    for lv in levels:
        if values is None:
            c[lv] = dict(interval=None, verdict="inconclusive: bootstrap stopped")
            continue
        v = np.asarray(values, float)
        v = v[np.isfinite(v)]
        lo, hi = (float(q) for q in np.quantile(v, LEVELS_R[lv]))
        c[lv] = dict(interval=[lo, hi], verdict=verdict(lo, hi, c["benefit"], c["sd"], c["matched"], c["gap"]))
    return c


def chains_r(arm, cs):
    out = {}
    for slot in SLOTS_R[arm]:
        c = cs[slot]
        alive = c["family"]["verdict"] == "improved"
        steps = [dict(test=slot, tested=True, passed=alive, verdict=c["family"]["verdict"])]
        for step in CHAINS_R[arm][slot]:
            s = cs[step]
            if alive:
                alive = s["family"]["verdict"] == "improved"
                steps.append(dict(test=step, tested=True, passed=alive, verdict=s["family"]["verdict"]))
            else:
                steps.append(dict(test=step, tested=False, passed=False, secondary=s["secondary"]["verdict"],
                                  reason="its predecessor did not pass: secondary (95%) only, no label"))
        out[slot] = steps
    return out


def _passed(chain, test):
    return any(s["test"] == test and s["tested"] and s["passed"] for steps in chain.values() for s in steps)


def evaluate_phase(data, locks_body, scores_body, arrays, deadline=None):
    """Label release, then: the predictive family (m = 8) with chains, labels, safeguards, routes and the PR 46
    carry rule; the reliability and review family (m = 4) with estimates, policies, safeguards and promotion; the
    four improvement sources kept apart; the research and operating dispositions per arm."""
    rows, fold = arrays["glass.rows"], arrays["glass.fold"]
    y = data["labels"].outer(rows)
    release = data["labels"].released
    ident = bootstrap_identity(rows, fold, y)
    draws = RE.Draws(y, fold)
    per: Dict[str, Any] = {}
    for arm in ARMS:
        st = predictive_streams(arm, arrays)
        metrics = {name: PA.stream_metrics(y, fold, s) for name, s in st.items()}
        cs = PA.register_contrasts(arm, y, fold, st, SPECS_P, draws.boot)
        per[arm] = dict(st=st, metrics=metrics, cs=cs)
        d = _complete(arrays[f"{arm}.R.decision"], True)
        rel: Dict[str, Any] = dict(d=d)
        if d is not None:
            e = (y != d).astype(int)
            for label, values in (("issued.fn", (d == 0) & (y == 1)), ("issued.fp", (d == 1) & (y == 0)),
                                  ("count.positive", y == 1), ("count.negative", y == 0)):
                draws.add(f"{arm}.{label}", values)
            est = {"surrogate": dict(q=arrays[f"{arm}.est.surrogate.q"], eta=arrays[f"{arm}.est.surrogate.eta"],
                                     clipped=0)}
            for name, pol in (("control", "control"), ("primary", "primary")):
                q = _complete(arrays[f"{arm}.policy.{pol}.q"])
                est[name] = None if q is None else dict(q=q, eta=arrays[f"{arm}.policy.{pol}.eta"], clipped=0)
            if not np.isfinite(est["surrogate"]["q"]).all():
                est["surrogate"] = None
            rel["est"] = est
            rel["metrics"] = {name: None if v is None else RE.estimate_metrics(name, arm, y, d, fold, v, draws)
                              for name, v in est.items()}
            if rel["metrics"]["surrogate"] is not None:
                rel["metrics"]["surrogate"]["role"] = SURROGATE
            score, cutv = arrays[f"{arm}.R.u"], arrays[f"{arm}.R.cut"]
            pols = {name: _complete(arrays[f"{arm}.policy.{name}.review"], True) for name in POLICIES}
            pols = {k_: None if v is None else v.astype(bool) for k_, v in pols.items()}
            if pols["primary"] is not None and est["control"] is not None:
                pols["control_matched"] = matched_burden(est["control"]["q"], d, fold, pols["primary"])
                rel["burden"] = burden_match(d, fold, pols["primary"], pols["control_matched"])
            else:
                pols["control_matched"] = None
            rel["pols"] = pols
            rel["policies"] = {name: None if r is None else RE.policy_metrics(arm, name, y, d, fold, r, score, cutv,
                                                                               draws) for name, r in pols.items()}
            none = np.zeros(len(y), bool)
            cs_r: Dict[str, Any] = {}

            def ll(name):
                return np.logaddexp(0., est[name]["eta"]) - e * est[name]["eta"]
            if pols["primary"] is not None:
                benefit = RR.row_loss(y, d, none) - RR.row_loss(y, d, pols["primary"])
                gap = RR.effective_recall(y, d, pols["primary"]) - RR.effective_recall(y, d, none)
                cs_r[f"{arm}.review"] = RE.contrast(f"{arm}.review", "slot", benefit, fold, gap)
                draws.add(f"{arm}.contrast.review", benefit)
            else:
                cs_r[f"{arm}.review"] = RE.unavailable(f"{arm}.review", "slot", "primary policy unavailable in a fold")
            open_folds = [k for k in FOLDS if locks_body["sites"][arm].get(str(k), {}).get("branch") != "fallback"]
            if arm == "opaque" and not open_folds:
                cs_r[f"{arm}.reliability"] = RE.unavailable(f"{arm}.reliability", "slot", "not activated: the H3 "
                                                            "screen opened the challenger in no fold")
            elif est["primary"] is not None and est["control"] is not None:
                cs_r[f"{arm}.reliability"] = RE.contrast(f"{arm}.reliability", "slot", ll("control") - ll("primary"),
                                                         fold, 0.)
                draws.add(f"{arm}.contrast.reliability", ll("control") - ll("primary"))
            else:
                cs_r[f"{arm}.reliability"] = RE.unavailable(f"{arm}.reliability", "slot", "an estimate is unavailable")
            if cs_r[f"{arm}.reliability"]["available"] and pols["control_matched"] is not None:
                benefit = RR.row_loss(y, d, pols["control_matched"]) - RR.row_loss(y, d, pols["primary"])
                gap = RR.effective_recall(y, d, pols["primary"]) - RR.effective_recall(y, d, pols["control_matched"])
                cs_r[f"{arm}.reliability_matched"] = RE.contrast(f"{arm}.reliability_matched", "companion", benefit,
                                                                 fold, gap)
                cs_r[f"{arm}.reliability_matched"]["comparison"] = (
                    "matched operating point: the score-only control's ordering reviews exactly the primary policy's "
                    "realized number of rows per outer fold and issued class (equal burden); effective-recall gap "
                    "gated by the verdict (0.01)")
                draws.add(f"{arm}.contrast.reliability_matched", benefit)
            else:
                cs_r[f"{arm}.reliability_matched"] = RE.unavailable(
                    f"{arm}.reliability_matched", "companion", "the slot, the primary policy or the control is "
                    "unavailable")
            if cs_r[f"{arm}.reliability"]["available"] and pols["primary"] is not None and pols["control"] is not None:
                benefit = RR.row_loss(y, d, pols["control"]) - RR.row_loss(y, d, pols["primary"])
                gap = RR.effective_recall(y, d, pols["primary"]) - RR.effective_recall(y, d, pols["control"])
                cs_r[f"{arm}.reliability_operational"] = RE.contrast(f"{arm}.reliability_operational", "companion",
                                                                     benefit, fold, gap)
                cs_r[f"{arm}.reliability_operational"]["comparison"] = (
                    "independently optimized policies: each estimate's own policy selected under the same capacity; "
                    "realized burdens may differ (not a matched operating point)")
                draws.add(f"{arm}.contrast.reliability_operational", benefit)
            else:
                cs_r[f"{arm}.reliability_operational"] = RE.unavailable(
                    f"{arm}.reliability_operational", "companion", "the slot or a policy is unavailable")
            ladder = {}
            if est["surrogate"] is not None and est["control"] is not None:
                ladder["control vs surrogate"] = RE.contrast("control vs surrogate", "secondary",
                                                             ll("surrogate") - ll("control"), fold, 0.)
                ladder["control vs surrogate"]["role"] = "diagnostic: " + SURROGATE
                draws.add(f"{arm}.ladder.control vs surrogate", ll("surrogate") - ll("control"))
            rel.update(contrasts=cs_r, ladder=ladder, open_folds=open_folds)
        per[arm]["rel"] = rel
    reps, stops = None, []
    try:
        reps = draws.run(deadline)
    except S.Stopped as exc:
        stops.append(f"bootstrap: {exc}")
    out, handoff = {}, {}
    for arm in ARMS:
        a = per[arm]
        st, metrics, cs = a["st"], a["metrics"], PA.finish_contrasts(a["cs"], reps)
        chain = PA.chains(arm, dict(family=dict(chains=CHAINS_P)), cs)
        lab = predictive_labels(chain)
        guards = {name: PA.safeguards(name, st, metrics, y, fold) for name in ("C", "B", "F")}
        sites = scores_body["sites"][arm]
        trace_ok = len(sites) == len(FOLDS) and all(sites[str(k)].get("C.trace", {}).get("exact", False)
                                                    for k in FOLDS)
        route_a = dict(slots={e: cs[f"A.{e}"]["family"]["verdict"] for e in ("ap", "loss")},
                       safeguards=guards["C"]["passed"], traceability=trace_ok if arm == "glass" else None)
        gain = traceability_gain(arm, locks_body)
        route_b = dict(slots={e: cs[f"B.{e}"]["family"]["verdict"] for e in ("ap", "loss")},
                       safeguards=guards["B"]["passed"], traceability_gain=gain)
        route_b["qualifies"] = bool(all(PA.meets(v, "noninferior") for v in route_b["slots"].values()) and
                                    route_b["safeguards"] and gain["gain"])
        route_a["qualifies"] = bool(all(PA.meets(v, "improved") for v in route_a["slots"].values()) and
                                    route_a["safeguards"] and (trace_ok if arm == "glass" else True))
        carry = carry_rule(route_a, route_b, lab, chain)
        rel = a["rel"]
        rel_out: Dict[str, Any] = dict(available=rel.get("d") is not None)
        operating = dict(policy="full_coverage", classifier="the corrected four-stage classifier at its native cut",
                         reason="no review promotion")
        if rel.get("d") is not None:
            d = rel["d"]
            for name, m in (rel["metrics"] or {}).items():
                if m is not None and reps is not None:
                    list(RE.finish_estimate(name, arm, m, reps))
            for name, m in rel["policies"].items():
                if m is not None and reps is not None:
                    RE.finish_policy(arm, name, m, reps)
            for key, c in rel["contrasts"].items():
                values = None if reps is None or not c["available"] else \
                    reps[f"{arm}.contrast.{key.split('.', 1)[1]}"] / reps["__rows__"]
                finish_r(c, values)
            for label, c in rel["ladder"].items():
                finish_r(c, None if reps is None else reps[f"{arm}.ladder.{label}"] / reps["__rows__"])
            ch = chains_r(arm, rel["contrasts"])
            guard = None
            primary = rel["pols"]["primary"]
            if primary is not None and rel["est"]["primary"] is not None:
                q = rel["est"]["primary"]["q"]
                own = RE.partial(y, d, RE.confidence(q, d))
                ref = RE.partial(y, d, arrays[f"{arm}.R.confidence"])
                paurc = dict(review=dict(primary=own, reference=ref, increase=own - ref,
                                         reference_ordering="own native |score - cut| of the same calls"))
                A_ = dict(p1=arrays[f"{arm}.p1"], R_ref=RR.effective_recall(y, d, np.zeros(len(y), bool)))
                pm = rel["policies"]["primary"]
                guard = RE.safeguards(arm, A_, y, fold, d, primary, rel["est"]["primary"], paurc,
                                      pm["loss"][RE.PRIMARY_SCENARIO], pm["counterfactuals"]["auto_reject"]["loss"])
            labels = dict(review_value=_passed(ch, f"{arm}.review"),
                          reliability_incremental_value=_passed(ch, f"{arm}.reliability"),
                          ordering_value_at_matched_burden=_passed(ch, f"{arm}.reliability") and
                          _passed(ch, f"{arm}.reliability_matched"),
                          operational_reliability_value=_passed(ch, f"{arm}.reliability") and
                          _passed(ch, f"{arm}.reliability_matched") and
                          _passed(ch, f"{arm}.reliability_operational"))
            promoted = bool(labels["review_value"] and guard is not None and guard["passed"])
            if promoted:
                operating = dict(policy="review", classifier="the corrected four-stage classifier at its native cut",
                                 review="the primary policy locked per fold", reason="review slot improved and every "
                                 "safeguard met")
            else:
                operating["reason"] = ("review slot not improved" if not labels["review_value"] else
                                       "a safeguard failed" if guard is not None else "primary policy unavailable")
            rel_out.update(estimates=rel["metrics"], policies=rel["policies"], contrasts=rel["contrasts"],
                           burden=rel.get("burden"),
                           ladder=rel["ladder"], chains=ch, labels=labels, safeguards=guard,
                           open_folds=rel["open_folds"], promoted=promoted)
        branches = {str(k): locks_body["sites"][arm].get(str(k), {}).get("branch") for k in FOLDS}
        research = dict(four_stage="retained: the corrected four-stage classifier and its native full-coverage "
                                   "policy are carried to Step 4B independently of every result below",
                        challenger=dict(route_a=route_a, labels=lab, advances=bool(route_a["qualifies"])),
                        simplification=dict(route_b=route_b, qualifies=bool(route_b["qualifies"])),
                        carry=carry, branches=branches)
        out[arm] = dict(metrics=_jsonable(metrics), contrasts=cs, chains=chain, safeguards=guards,
                        reliability=_jsonable(rel_out), research=_jsonable(research), operating=operating,
                        sources=dict(classifier="predictive family: C, B and F against R (and C vs F, C vs B)",
                                     recalibration="ladder 'control vs surrogate' (diagnostic): the issued-class "
                                                   "control against the ranking score folded as if it were a "
                                                   "probability (same calls); the surrogate makes no claim",
                                     ordering="<arm>.reliability (log loss, identical calls), then "
                                              "<arm>.reliability_matched (the two orderings at the primary policy's "
                                              "realized burden per fold and issued class); "
                                              "<arm>.reliability_operational compares independently optimized "
                                              "policies",
                                     review="<arm>.review: the primary policy against no review on the same calls"))
        handoff[arm] = dict(research=out[arm]["research"]["carry"], operating=operating)
    body = dict(registration=registration_pin(), release=release, bootstrap=ident,
                families=dict(predictive=dict(m=8, level=1 - PA.FAMILY, slots=[f"{a}.{s}" for a in ARMS for s in
                                                                              ("A.ap", "A.loss", "B.ap", "B.loss")]),
                              reliability=dict(m=4, level=1 - FAMILY_R, slots=[s for a in ARMS for s in SLOTS_R[a]])),
                draws=dict(seed=S.SEED, replicates=S.REPLICATES, chunk=S.CHUNK, complete=reps is not None),
                arms=_jsonable(out), stops=stops, complete=reps is not None)
    return body, handoff


# ---------------------------------------------------------------------------------------------------------------
# runs: plan, expenditure across sessions, phases, continuation and authentication
# ---------------------------------------------------------------------------------------------------------------
def _now() -> str:
    from feature_research.research_records import _now as now
    return now()


def runs(root: Optional[Path] = None) -> List[str]:
    """Every Step 4A run under ``root`` (a run folder holding a ``step4a_plan`` record)."""
    root = Path(root or default_root())
    return sorted(p.parent.name for p in root.glob(f"c4_*/{RECORDS[0]}.json"))


def expenditure(root: Optional[Path] = None) -> Dict[str, Any]:
    """Seconds already spent by Step 4A sessions, charged against the Step 4A time cap: per session the larger of its
    runtime records' session seconds and the last elapsed time in its journal. A session with its ``session.end``
    marker is fully accounted; one without it (interrupted) is charged a LOWER BOUND: work after its last journal
    line (an estimator call in progress, scoring or evaluation) was not recorded and is not charged."""
    root = Path(root or default_root())
    total, sessions, torn = 0., [], 0
    for run_id in runs(root):
        folder = root / run_id
        charged: Dict[str, float] = {}
        for phase, name in RUNTIME.items():
            path = folder / f"{name}.json"
            if path.is_file():
                rec = records.read_run_record(run_id, name, root=root)
                s = rec["session"]
                charged[s["id"]] = max(charged.get(s["id"], 0.), float(s["seconds"]))
        journal = folder / JOURNAL
        ended = set()
        if journal.is_file():
            for e in _journal(journal):
                if "torn" in e:
                    torn += 1
                    continue
                charged[e["session"]] = max(charged.get(e["session"], 0.), float(e.get("elapsed", 0.)))
                if e.get("key") == "session.end":
                    ended.add(e["session"])
        for sid, sec in sorted(charged.items()):
            sessions.append(dict(run_id=run_id, session=sid, seconds=sec,
                                 accounting="complete" if sid in ended else
                                 "lower bound: interrupted; work after the last journal line is not recorded"))
            total += sec
    lower = any(x["accounting"] != "complete" for x in sessions)
    return dict(seconds=total, sessions=sessions, torn_journal_lines=torn, lower_bound=lower)


def _journal(path: Path) -> List[Dict[str, Any]]:
    """The journal's complete events, and ``dict(torn=...)`` for a line torn by an interrupted write (power loss),
    which callers count and report; every session starts on a new line."""
    out = []
    for line in path.read_bytes().decode("utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError:
            out.append(dict(torn=line[:200]))
            continue
        if isinstance(e, dict) and "session" in e:
            out.append(e)
    return out


def plan_body(data, reg) -> Dict[str, Any]:
    """Everything fixed before any fit (no outer label, no outcome)."""
    sites = {arm: {str(k): dict(fitting=int(len(data["tables"][arm][k]["fit"])),
                                fitting_positives=int(data["y"][k].sum()),
                                outer=int(len(data["tables"][arm][k]["outer"])),
                                inner_counts=[int(np.sum(data["inner"][k] == j)) for j in INNER],
                                inner_digest=hashlib.sha256(np.ascontiguousarray(data["inner"][k]).tobytes()
                                                            ).hexdigest())
                   for k in FOLDS} for arm in ARMS}
    return dict(registration=registration_pin(), seal=data["seal"], parents=reg["parents"],
                populations=reg["populations"], sites=sites, tree=reg["ledger"]["tree"], caps=reg["ledger"]["caps"],
                seconds=reg["ledger"]["seconds"],
                proposals=hashlib.sha256(json.dumps(data["proposals"], sort_keys=True).encode()).hexdigest(),
                input_checks=[c["check"] for c in data["checks"]],
                labels="fitting labels read through the seal's authenticated accessor; no outer label read")


def _write(run, name, body, root) -> str:
    records.write_run_record(run, name, body)
    saved = records.read_run_record(run.run_id, name, root=root)
    require(saved["content_sha256"] == records.content_digest(body), f"{name}: write mismatch")
    return saved["content_sha256"]


def reopen(run_id: str, root: Path):
    """The handle of an authenticated run, rebuilt from its plan: code and environment equal to the recorded ones."""
    from upstream_regeneration.records import environment
    saved = records.read_run_record(run_id, RECORDS[0], root=root)
    r = saved["run"]
    require(records.code_identity(code_files=CODE) == saved["code"], "code differs from the run being resumed")
    require(environment() == saved["environment"], "environment differs from the run being resumed")
    written = [nm for nm in (*RECORDS, *RUNTIME.values()) if (Path(root) / run_id / f"{nm}.json").exists()]
    return records.Run(run_id=run_id, commit=r["commit"], notebook=r["notebook"], seeds=saved["seeds"],
                       started_utc=r["started_utc"], code=saved["code"], environment=saved["environment"],
                       root=Path(root), written=written)


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _models_write(folder: Path, models) -> str:
    """Written to a partial file, hashed, then renamed: a session that ends before its locks record leaves no bound
    file (an interrupted locks phase restarts from scratch, its seconds charged)."""
    import joblib
    tmp = folder / (MODELS + ".partial")
    with open(tmp, "wb") as fh:
        joblib.dump(models, fh)
    sha = _file_sha(tmp)
    tmp.replace(folder / MODELS)
    return sha


def _models_read(folder: Path, sha: str):
    import joblib
    path = folder / MODELS
    require(path.is_file() and _file_sha(path) == sha, f"{MODELS} does not match its recorded SHA-256")
    return joblib.load(path)


def _arrays_read(folder: Path, name: str, manifest) -> Dict[str, np.ndarray]:
    land._archive(folder, name, None, manifest, write=False)
    with np.load(folder / name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _arrays_write(folder: Path, name: str, arrays) -> Dict[str, Any]:
    """Write a local archive once beside its record (partial file, then rename) and check it array by array. An
    archive left by a session that ended before its record is accepted only if it holds exactly these arrays."""
    manifest = land._manifest(arrays)
    path = folder / name
    if not path.exists():
        tmp = folder / (name + ".partial")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        tmp.replace(path)
    land._archive(folder, name, None, manifest, write=False)
    return manifest


def _runtime(run, phase, session, seconds, ledger, caught, extra=None) -> None:
    body = dict(session=dict(id=session, seconds=float(seconds)), phase=phase,
                events=ledger.timings() if ledger is not None else [],
                warnings=dict(count=len(caught), distinct=sorted({f"{w.category.__name__}: {w.message}"[:300]
                                                                   for w in caught})[:100]), **(extra or {}))
    records.write_run_record(run, RUNTIME[phase], body)


def _progress(folder: Path, state: Mapping[str, Any]) -> None:
    """Best-effort heartbeat (Git-ignored, not evidence): a reader holding the file open (Windows) never stops a run."""
    tmp = folder / (PROGRESS + ".tmp")
    try:
        tmp.write_text(json.dumps(dict(state, updated=_now()), indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(folder / PROGRESS)
    except OSError:
        pass


def run(root: Optional[Path] = None, resume: Optional[str] = None, data=None, reg=None,
        log: Callable[[str], None] = print) -> Dict[str, Any]:
    """One Step 4A session: a new run (plan, locks, scores, evaluation, handoff) or the continuation of a run from
    its last sealed boundary (``resume``). Returns the run id, the records written and the status."""
    root = Path(root or default_root())
    reg = reg or registration()
    if data is None:
        code = code_check(reg)
        require(code["authenticated"], f"Step 4A code is not the registered code: {code['failures']}")
        hist = historical_pins(reg)
        require(hist["authenticated"], f"parent registrations differ: {hist['failures']}")
        data = load(root, reg)
    session = _now()
    spent = expenditure(root)
    seconds = reg["ledger"]["seconds"]
    start = perf_counter()
    if resume:
        run_obj = reopen(resume, root)
        saved = records.read_run_record(resume, RECORDS[0], root=root)
        require(saved["content_sha256"] == records.content_digest(plan_body(data, reg)),
                "the run was planned on other inputs")
    else:
        prior_runs = runs(root)
        run_obj = records.start_run(commit=4, seeds=SEEDS, notebook="corrected_stage4/step4a.py", root=root,
                                    code_files=CODE)
        _write(run_obj, RECORDS[0], plan_body(data, reg), root)
        log(f"planned {run_obj.run_id} (earlier Step 4A runs: {prior_runs}; spent {spent['seconds']:.1f} s)")
    folder = run_obj.folder
    log(f"RUN_ID {run_obj.run_id}")
    journal = folder / JOURNAL
    if journal.is_file() and not journal.read_bytes().endswith(b"\n"):
        with open(journal, "ab") as fh:                 # a line torn by an interrupted session stays apart
            fh.write(b"\n")
    ledger = Ledger(reg["ledger"]["tree"], reg["ledger"]["caps"], seconds["step4a_total"], spent["seconds"],
                    journal=journal, session=session, start=start)
    ledger.mark("session.start")
    status = dict(run_id=run_obj.run_id, session=session, resumed=bool(resume), written=[],
                  earlier_sessions=spent)

    def end(**kw):
        ledger.mark("session.end")
        status.update(kw)
        return status
    have = set(run_obj.written)
    # --- locks
    if RECORDS[1] not in have:
        require(RUNTIME["locks"] not in have, "this run's locks phase stopped: a new run is required (its "
                                              "expenditure is charged)")
        ledger.mark("locks.start")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t0 = perf_counter()
            body, models, inner_arrays = lock_phase(
                data, reg, ledger, progress=lambda msg: (_progress(folder, dict(run_id=run_obj.run_id, phase="locks",
                                                                                  last=msg)), log(msg)))
            if not body["complete"]:
                _runtime(run_obj, "locks", session, perf_counter() - start, ledger, caught,
                         dict(status="stopped", stop=body["stop"], ledger=ledger.summary(),
                              events_record=body["events"]))
                return end(status="stopped", stop=body["stop"])
            body["archives"] = dict(models=dict(file=MODELS, sha256=_models_write(folder, models)),
                                    inner=dict(file=INNER_ARCHIVE, arrays=_arrays_write(folder, INNER_ARCHIVE,
                                                                                          inner_arrays)))
            _write(run_obj, RECORDS[1], body, root)
            _runtime(run_obj, "locks", session, perf_counter() - start, ledger, caught,
                     dict(status="sealed", fit_seconds=perf_counter() - t0))
        status["written"] += [RECORDS[1], RUNTIME["locks"]]
        ledger.mark("locks.sealed")
        log(f"locks sealed: {ledger.summary()['charged']} charged calls; mandatory {body['mandatory']}")
    locks = records.read_run_record(run_obj.run_id, RECORDS[1], root=root)
    models = _models_read(folder, locks["archives"]["models"]["sha256"])
    # --- scores
    if RECORDS[2] not in have:
        ledger.mark("scores.start")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            body, arrays = score_phase(data, locks, models)
            body["locks"] = locks["content_sha256"]
            body["archive"] = dict(file=OUTER_ARCHIVE, arrays=_arrays_write(folder, OUTER_ARCHIVE, arrays))
            _write(run_obj, RECORDS[2], body, root)
            _runtime(run_obj, "scores", session, perf_counter() - start, None, caught, dict(status="sealed"))
        status["written"] += [RECORDS[2], RUNTIME["scores"]]
        ledger.mark("scores.sealed")
        log("outer scores sealed")
    scores = records.read_run_record(run_obj.run_id, RECORDS[2], root=root)
    require(scores["locks"] == locks["content_sha256"], "the scores are bound to other locks")
    arrays = _arrays_read(folder, OUTER_ARCHIVE, scores["archive"]["arrays"])
    # --- evaluation
    if RECORDS[3] in have:
        ev = records.read_run_record(run_obj.run_id, RECORDS[3], root=root)
        ready = readiness(locks, scores, ev)
        return end(status="complete" if ready["ready"] else "incomplete", readiness=ready,
                   note="already evaluated (nothing rewritten)")
    data["labels"].release({RECORDS[1]: locks["content_sha256"], RECORDS[2]: scores["content_sha256"]})
    ledger.mark("evaluation.start")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = perf_counter()
        left = seconds["step4a_total"] - spent["seconds"] - (t0 - start)
        deadline = S.Deadline(t0, max(0., min(seconds["evaluation"], left)))
        body, handoff = evaluate_phase(data, locks, scores, arrays, deadline)
        eval_digest = _write(run_obj, RECORDS[3], body, root)
        _write(run_obj, RECORDS[4], handoff_body(reg, locks, scores, eval_digest, body, handoff), root)
        _runtime(run_obj, "evaluation", session, perf_counter() - start, None, caught,
                 dict(status="complete" if body["complete"] else "stopped", evaluation_seconds=perf_counter() - t0))
    status["written"] += [RECORDS[3], RECORDS[4], RUNTIME["evaluation"]]
    ready = readiness(locks, scores, body)
    _progress(folder, dict(run_id=run_obj.run_id, phase="done", ready=ready))
    return end(status="complete" if ready["ready"] else "incomplete", readiness=ready, stops=body["stops"])


def readiness(locks, scores, evaluation) -> Dict[str, Any]:
    """Step 4A is complete and ready for Step 4B only if every site's mandatory four-stage classifier is locked and
    scored and the evaluation is complete (bootstrap not stopped). Optional failures are listed, never blocking."""
    mand = locks.get("mandatory") or mandatory(locks["sites"])
    unscored = [f"{arm}.fold{k}" for arm in ARMS for k in FOLDS
                if (scores["sites"].get(arm, {}).get(str(k)) or {}).get("status") != "scored"]
    reasons = []
    if not mand["ok"]:
        reasons.append(f"mandatory four-stage classifier unavailable: {mand['unavailable']}")
    if unscored:
        reasons.append(f"sites not scored: {unscored}")
    if not evaluation.get("complete"):
        reasons.append(f"evaluation incomplete: {evaluation.get('stops')}")
    return dict(ready=not reasons, reasons=reasons, optional_failures=locks.get("optional_failures", []))


def handoff_body(reg, locks, scores, eval_digest, body, handoff) -> Dict[str, Any]:
    """What Step 4B consumes: the locked sites, the archives and the dispositions, bound by digest."""
    sites = {}
    for arm in ARMS:
        sites[arm] = {}
        for k, part in locks["sites"][arm].items():
            ref = part.get("reference", {})
            sites[arm][k] = dict(status=part.get("status"), four_stage=dict(cut=ref.get("cut"),
                                                                             winner=ref.get("winner"),
                                                                             params=ref.get("params"),
                                                                             outer=ref.get("outer")),
                                 target=part.get("target", {}).get("T"),
                                 B=part.get("controls", {}).get("B", {}).get("matching"),
                                 P3P4=part.get("controls", {}).get("P3P4"),
                                 fusion={c: (part.get("fusion", {}).get(c) or {}).get("locks")
                                         for c in ("C", "F")},
                                 branch=part.get("branch"),
                                 policies={nm: dict(available=p.get("available"), digest=p.get("digest"),
                                                    tau=p.get("tau")) for nm, p in part.get("policies", {}).items()})
    return dict(registration=registration_pin(), seal=SEAL, locks=locks["content_sha256"],
                readiness=readiness(locks, scores, body),
                scores=scores["content_sha256"], evaluation=eval_digest,
                archives=dict(models=locks["archives"]["models"], inner=dict(file=INNER_ARCHIVE),
                              outer=dict(file=OUTER_ARCHIVE)),
                sites=_jsonable(sites), dispositions=_jsonable(handoff), complete=body["complete"],
                step4b=reg["handoff"]["step4b"])


def status_of(run_id: str, root: Optional[Path] = None) -> Dict[str, Any]:
    root = Path(root or default_root())
    folder = root / run_id
    present = {nm: (folder / f"{nm}.json").is_file() for nm in (*RECORDS, *RUNTIME.values())}
    out = dict(run_id=run_id, records=present, files={f: (folder / f).is_file() for f in
                                                      (MODELS, INNER_ARCHIVE, OUTER_ARCHIVE, JOURNAL)})
    if (folder / PROGRESS).is_file():
        try:
            out["progress"] = json.loads((folder / PROGRESS).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out["progress"] = "being rewritten"
    if (folder / JOURNAL).is_file():
        counts: Dict[str, int] = {}
        for e in _journal(folder / JOURNAL):
            key = "torn line" if "torn" in e else f"{e['arm']}.{e['status']}"
            counts[key] = counts.get(key, 0) + 1
        out["journal"] = counts
    if present[RECORDS[3]]:
        recs = {nm: records.read_run_record(run_id, nm, root=root) for nm in RECORDS[1:4]}
        ready = readiness(*(recs[nm] for nm in RECORDS[1:4]))
        if not present[RECORDS[4]]:
            ready = dict(ready, ready=False, reasons=ready["reasons"] + ["handoff record missing"])
        out["readiness"] = ready
        out["next"] = ("complete" if ready["ready"] else
                       "incomplete: not ready for Step 4B (evidence kept; a new run is required): "
                       + "; ".join(ready["reasons"]))
    else:
        out["next"] = ("stopped: a new run is required" if present[RUNTIME["locks"]] and not present[RECORDS[1]] else
                       "resume (from the sealed locks)" if present[RECORDS[1]] else
                       "resume (the interrupted locks phase restarts; the interrupted session is charged a lower "
                       "bound)" if present[RECORDS[0]] else "absent")
    return out


def authenticate(run_id: str, root: Optional[Path] = None, data=None, replay: bool = True) -> Dict[str, Any]:
    """Records (sidecars and content digests), registration pins, archives, bindings and order; with ``replay`` the
    outer scores recomputed from the models archive and the sealed outer inputs and required identical (fit-free).
    Never refits, never writes."""
    root = Path(root or default_root())
    folder = root / run_id
    checks: List[Dict[str, Any]] = []

    def need(name, ok, detail=None):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))
    recs = {}
    for nm in (*RECORDS, *RUNTIME.values()):
        if (folder / f"{nm}.json").is_file():
            try:
                recs[nm] = records.read_run_record(run_id, nm, root=root)
                need(f"{nm}: sidecar and content digest", True)
            except Exception as exc:
                need(f"{nm}: sidecar and content digest", False, str(exc)[:300])
    for nm in RECORDS:
        if nm in recs:
            need(f"{nm}: registration pin", recs[nm].get("registration", registration_pin()) == registration_pin()
                 if nm != RECORDS[4] else recs[nm]["registration"] == registration_pin())
    locks, scores, ev = recs.get(RECORDS[1]), recs.get(RECORDS[2]), recs.get(RECORDS[3])
    models = None
    if locks:
        try:
            models = _models_read(folder, locks["archives"]["models"]["sha256"])
            need("models archive SHA-256", True)
        except Exception as exc:
            need("models archive SHA-256", False, str(exc)[:300])
        try:
            _arrays_read(folder, INNER_ARCHIVE, locks["archives"]["inner"]["arrays"])
            need("fitting-side archive per-array digests", True)
        except Exception as exc:
            need("fitting-side archive per-array digests", False, str(exc)[:300])
        need("locks: complete and no outer label released", locks["complete"] and locks["labels"]["released"] is None)
    arrays = None
    if scores:
        need("scores bound to the locks", locks is not None and scores["locks"] == locks["content_sha256"])
        try:
            arrays = _arrays_read(folder, OUTER_ARCHIVE, scores["archive"]["arrays"])
            need("outer archive per-array digests", True)
        except Exception as exc:
            need("outer archive per-array digests", False, str(exc)[:300])
        need("scores written after the locks", scores["run"]["finished_utc"] >= locks["run"]["finished_utc"])
    if ev:
        need("labels released against the sealed locks and scores", ev["release"] == {
            RECORDS[1]: locks["content_sha256"], RECORDS[2]: scores["content_sha256"]})
        need("evaluation written after the scores", ev["run"]["finished_utc"] >= scores["run"]["finished_utc"])
        h = recs.get(RECORDS[4])
        need("handoff bound to locks, scores and evaluation", h is not None and h["locks"] == locks["content_sha256"]
             and h["scores"] == scores["content_sha256"] and h["evaluation"] == ev["content_sha256"])
    for nm in (*RECORDS, *RUNTIME.values()):
        need(f"{nm}: present", nm in recs)
    if locks and scores and ev:
        ready = readiness(locks, scores, ev)
        need("evaluation complete (bootstrap not stopped)", ev.get("complete"), ev.get("stops"))
        need("mandatory four-stage classifiers locked and scored in all ten sites",
             not [r for r in ready["reasons"] if not r.startswith("evaluation")], ready["reasons"])
        h = recs.get(RECORDS[4])
        need("handoff records the run ready for Step 4B", h is not None and (h.get("readiness") or {}).get("ready")
             and ready["ready"], (h or {}).get("readiness"))
    if replay and models is not None and arrays is not None:
        data = data or load(root)
        _, rearr = score_phase(data, locks, models)
        same = sorted(k for k in arrays if not np.array_equal(arrays[k], rearr.get(k), equal_nan=arrays[k].dtype.kind
                                                               == "f"))
        need("outer scores replayed from the models archive", not same and set(arrays) == set(rearr), same[:20])
    failing = [c["check"] for c in checks if not c["passed"]]
    integrity = [c["check"] for c in checks if not c["passed"] and not c["check"].endswith(": present") and
                 c["check"] not in ("evaluation complete (bootstrap not stopped)",
                                    "mandatory four-stage classifiers locked and scored in all ten sites",
                                    "handoff records the run ready for Step 4B")]
    return dict(run_id=run_id, checks=checks, failing=failing, authentic=not integrity and RECORDS[0] in recs,
                complete=not failing and RECORDS[0] in recs, passed=not failing and RECORDS[0] in recs,
                replayed=bool(replay and models is not None and arrays is not None),
                rule="passed = every present record and archive authentic AND the run complete and ready for "
                     "Step 4B; 'authentic' alone describes partial evidence")


# ---------------------------------------------------------------------------------------------------------------
# fit-free check and preflight, CLI
# ---------------------------------------------------------------------------------------------------------------
def check(root: Optional[Path] = None) -> Dict[str, Any]:
    """No data, no fit: the registration and its pin, every Step 4A and reused file at its registered digest, the
    parent registrations, the seal record (JSON only) and the ignore rules of the generated files."""
    checks: List[Dict[str, Any]] = []

    def need(name, ok, detail=None):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))
    try:
        reg = registration()
        need("registration: pinned canonical digest and identity", True, SHA256)
    except Exception as exc:
        need("registration: pinned canonical digest and identity", False, str(exc)[:300])
        return dict(checks=checks, failing=[c["check"] for c in checks if not c["passed"]], passed=False)
    code = code_check(reg)
    need("code: every Step 4A and reused file at its registered LF SHA-256; pin canonical", code["authenticated"],
         code["failures"][:20])
    hist = historical_pins(reg)
    need("parent registrations and records at their registered LF SHA-256 (byte-for-byte unchanged)",
         hist["authenticated"], hist["failures"])
    root = Path(root or default_root())
    try:
        rec = records.read_run_record(SEAL["run_id"], "step3b_streams", root=root)
        need("Step 3B stream seal record (sidecar, content digest, the accepted content and archive SHA-256)",
             rec["content_sha256"] == SEAL["content_sha256"] and rec["archive"]["sha256"] == SEAL["npz_sha256"]
             and rec["disposition"] == "complete")
    except Exception as exc:
        need("Step 3B stream seal record", False, str(exc)[:300])
    need("Step 3B stream archive present (authenticated by --preflight)",
         (root / SEAL["run_id"] / "step3b_streams.npz").is_file())
    ignored = _ignored(root)
    need("generated Step 4A files are Git-ignored", ignored["passed"], ignored)
    from corrected_cascade import design
    rc = design.code_reconciliation()
    need("the accepted Step 3B code reconciliation still holds (Step 4A adds nothing under corrected_cascade or "
         "feature_research)", rc["reconciled"], rc.get("executed", {}).get("failures"))
    failing = [c["check"] for c in checks if not c["passed"]]
    return dict(registration=registration_pin(), checks=checks, failing=failing, passed=not failing)


def _ignored(root: Path) -> Dict[str, Any]:
    import subprocess
    probe = [f"{root.name}/c4_00000000_000000/{f}" for f in (MODELS, INNER_ARCHIVE, OUTER_ARCHIVE, JOURNAL, PROGRESS,
                                                              MODELS + ".partial", INNER_ARCHIVE + ".partial",
                                                              OUTER_ARCHIVE + ".partial")]
    tracked = [f"{root.name}/c4_00000000_000000/{nm}.json" for nm in RECORDS]
    try:
        out = subprocess.run(["git", "check-ignore", "--no-index", *probe, *tracked], cwd=root.parent,
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return dict(passed=False, reason=str(exc))
    hit = {line.strip().replace("\\", "/") for line in out.stdout.splitlines() if line.strip()}
    return dict(passed=all(p in hit for p in probe) and not any(t in hit for t in tracked),
                ignored=sorted(hit))


def preflight(root: Optional[Path] = None) -> Dict[str, Any]:
    """Fit-free: ``check`` plus the authenticated seal archive, population, site tables, label-free Stage 4
    contract, registered row counts, inner folds, Meta proposals, the projected tree within the caps and the
    time already spent. Reads fitting labels through the seal's accessor; reads no outer label; fits nothing."""
    t0 = perf_counter()
    out = check(root)
    if not out["passed"]:
        return dict(out, seconds=perf_counter() - t0, estimator_fits=0)
    reg = registration()
    root = Path(root or default_root())
    checks = out["checks"]

    def need(name, ok, detail=None):
        checks.append(dict(check=name, passed=bool(ok), detail=detail))
    try:
        data = load(root, reg)
        checks += data["checks"]
        need("Meta proposals: the PR 43 record equals stage4_nested.draw_proposals", len(data["proposals"]) == 12)
        need("outer labels not released", data["labels"].released is None)
        try:
            data["labels"].outer(data["tables"]["glass"][0]["outer"].index[:1])
            need("outer labels refused before release", False)
        except LabelIsolation:
            need("outer labels refused before release", True)
    except Exception as exc:
        need("inputs authenticated", False, f"{type(exc).__name__}: {exc}"[:500])
    tree, caps = reg["ledger"]["tree"], reg["ledger"]["caps"]
    need("registered tree within the per-site caps", all(tree[a][c] <= caps[c] for a in ARMS for c in caps))
    spent = expenditure(root)
    seconds = reg["ledger"]["seconds"]
    need("Step 4A time left", spent["seconds"] < seconds["step4a_total"], spent)
    failing = [c["check"] for c in checks if not c["passed"]]
    return dict(registration=registration_pin(), checks=checks, failing=failing, passed=not failing,
                runs=runs(root), spent=spent, projection=reg["ledger"]["projection"],
                seconds=perf_counter() - t0, estimator_fits=0)


def _print(obj, out: Optional[str]) -> None:
    text = json.dumps(_jsonable(obj), indent=1, sort_keys=True, default=str)
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    checks = obj.get("checks") if isinstance(obj, dict) else None
    if checks is not None:
        print(f"COUNT {len(checks)}")
        for c in checks:
            print(f"CHECK {'PASS' if c['passed'] else 'FAIL'} {c['check']}")
    print(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m corrected_stage4", description=__doc__.split("\n\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="registration, code, parents and seal record; no data")
    g.add_argument("--preflight", action="store_true", help="fit-free: authenticated inputs, tree and allocation")
    g.add_argument("--run", action="store_true", help="a new Step 4A run (plan, locks, scores, evaluation, handoff)")
    g.add_argument("--resume", metavar="RUN_ID", help="continue a run from its last sealed boundary")
    g.add_argument("--status", metavar="RUN_ID", help="records, files and journal of a run (read-only)")
    g.add_argument("--authenticate", metavar="RUN_ID", help="records, archives, bindings; replays the outer scores")
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--no-replay", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root) if a.root else None
    try:
        if a.check:
            res = check(root)
        elif a.preflight:
            res = preflight(root)
        elif a.run or a.resume:
            res = run(root, resume=a.resume, log=lambda m: print(f"STEP4A {m}", flush=True))
            res["passed"] = res.get("status") == "complete"           # incomplete or not ready: exit 1
        elif a.status:
            res = status_of(a.status, root)
            res["passed"] = True
        else:
            res = authenticate(a.authenticate, root, replay=not a.no_replay)
    except Stopped as exc:
        _print(dict(passed=False, stopped=str(exc)), a.out)
        return 2
    except Step4AError as exc:
        _print(dict(passed=False, error=str(exc)), a.out)
        return 1
    except Exception as exc:                            # reported, never swallowed: the traceback goes to stderr
        import traceback
        traceback.print_exc()
        _print(dict(passed=False, error=f"{type(exc).__name__}: {exc}"[:2000]), a.out)
        return 1
    _print(res, a.out)
    if res.get("status") == "stopped":
        return 2
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
