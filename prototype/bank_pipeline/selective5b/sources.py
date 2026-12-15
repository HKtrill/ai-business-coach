"""PR 47 Step 5B inputs, read through the existing authenticated readers; nothing is written back. Sources: the
Step 4A records and archives, the Step 3B stream seal, the training population (labels), the PR 45 predictive seal
and full-coverage record, the PR 46 arbitration handoff, the PR 39 crossover record (recorded values only) and the
published-study table of the Step 5A registration (descriptive context)."""
import json

import numpy as np
import pandas as pd

from corrected_stage4 import step4a as a, step4b as b
from corrected_stage4.step4a import require
from feature_research import research_records as records
from upstream_regeneration.records import file_sha256_lf

ROOT = b.ROOT
BANK = a.bank_root()
C3, C4 = a.SEAL["run_id"], b.C4
ARMS = ("glass", "opaque")
HIST = dict(glass="glass", opaque="blackbox")
FOLDS = tuple(range(5))
STEP4A_RECORDS = ("step4a_locks", "step4a_scores", "step4a_evaluation", "step4a_handoff")
PR45_CANDIDATES = (("glass", "formula"), ("blackbox", "meta"), ("glass", "meta"), ("blackbox", "formula"))
PR39 = "research_logs/pr39/c5_20261116_153459/crossover_baseline.json"
PR46_RUN = "c3_20261207_001604"

POPULATION = ("corrected-eligible outer rows of the five training blocks: 32,033 rows, 3,697 positives (block k rows on "
              "or after outer_k's first eligible day); 917 refused rows (15 positives) never scored")
DESIGN = "nested five-block training-side OOF; every threshold locked on fitting-local predictions of its partition"
IDENTITIES = {
    "glass": dict(role="corrected GLASS four-stage cascade (Commit 1 roles.corrected_glass), native full-coverage calls",
                  configuration="LR -> two-pass ILP router -> EBM -> PR 45 interpretable formula refitted on corrected "
                                "parents (Step 4A R)", population=POPULATION,
                  feature_access="PR 47 as-of corrected features (Stage 1 engineered, Stage 3 engineered)",
                  denominator="32,033 common outer rows; effective recall over 3,697 positives",
                  score_type="formula margin m in [-1, 1] (signed weighted vote; ranking-only, no probability claim)",
                  design=DESIGN),
    "opaque": dict(role="corrected OPAQUE four-stage cascade (Commit 1 roles.corrected_opaque), native full-coverage calls",
                   configuration="MLP -> two-pass RF router -> XGBoost -> native Meta-XGBoost refitted on corrected "
                                 "parents (Step 4A R)", population=POPULATION,
                   feature_access="PR 47 as-of corrected features (Stage 1 engineered, Stage 3 engineered)",
                   denominator="32,033 common outer rows; effective recall over 3,697 positives",
                   score_type="raw class-balanced Meta-XGBoost score (ranking-only, no probability claim)",
                   design=DESIGN)}
for _arm, _s3 in (("glass", "EBM"), ("opaque", "XGBoost")):
    _base = {k: v for k, v in IDENTITIES[_arm].items() if k not in ("role", "configuration", "score_type")}
    IDENTITIES[f"{_arm}.B"] = dict(_base, role=f"Step 4A B control of corrected {_arm.upper()}: stage3_raw at "
                                                "fitting-local matched cuts (OPAQUE research carry)",
                                   configuration=f"corrected Stage 3 {_s3} raw score", score_type="raw Stage 3 score")
    IDENTITIES[f"{_arm}.stage1"] = dict(_base, role="eligible upstream control: corrected Stage 1",
                                        configuration="LR" if _arm == "glass" else "MLP",
                                        score_type="calibrated Stage 1 probability (sigmoid map); native call at the "
                                                   "Stage 1 F2 cut")
    IDENTITIES[f"{_arm}.stage3_raw"] = dict(_base, role="eligible upstream control: corrected Stage 3 raw",
                                            configuration=_s3, score_type="raw Stage 3 score; native call at the raw "
                                                                           "F2 cut")
    IDENTITIES[f"{_arm}.stage3_calibrated"] = dict(_base, role="eligible upstream control: corrected Stage 3 "
                                                               "calibrated", configuration=_s3,
                                                   score_type="calibrated Stage 3 probability (pool gate's isotonic "
                                                              "map or identity)")
PR45_IDENTITY = {
    "pr45.glass": ("selected_pr45 GLASS (1.0.0 roles.selected_pr45): PR 39 GLASS upstream, PR 45 nested formula; "
                   "the training-side representation of the PR 39 GLASS cascade", "formula margin (pos - neg)"),
    "pr45.opaque": ("selected_pr45 OPAQUE (1.0.0 roles.selected_pr45): PR 39 black-box upstream, PR 45 nested Meta-"
                    "XGBoost; also the PR 46 OPAQUE full-coverage reference (identical calls)", "Meta-XGBoost ranking"),
    "pr45.crossover.glass_upstream_meta": ("controlled crossover (1.0.0 roles.controlled_crossover): Meta-XGBoost on "
                                           "the PR 39 GLASS upstream", "Meta-XGBoost ranking"),
    "pr45.crossover.opaque_upstream_formula": ("controlled crossover (1.0.0 roles.controlled_crossover): the formula "
                                               "on the PR 39 black-box upstream", "formula margin (pos - neg)"),
    "pr46.glass_B": ("PR 46 GLASS full-coverage research reference (1.1.0 roles.pr46): raw EBM stage3_raw of the PR 39 "
                     "GLASS upstream at PR 46's fitting-local matched cuts", "raw Stage 3 EBM score")}


def sha_lf(rel: str) -> str:
    path = BANK / rel
    require(path.is_file(), f"missing parent {rel}")
    return file_sha256_lf(path)


# --------------------------------------------------------------------------- the label guard
class Labels:
    """Training labels behind one guard (the training population; the test split is never loaded). A fold's fitting
    labels are served only for rows outside its block; outer labels only after ``release`` binds them to the sealed
    Step 5B locks record."""

    def __init__(self, rows, y, block):
        self._index = pd.Index(np.asarray(rows))
        require(not self._index.has_duplicates, "duplicate population rows")
        self._y, self._block = np.asarray(y).astype(np.int8), np.asarray(block).astype(np.int8)
        self.released = None

    def _pos(self, rows):
        pos = self._index.get_indexer(pd.Index(np.asarray(rows)))
        require((pos >= 0).all(), "rows outside the training population")
        return pos

    def fitting(self, k, rows) -> np.ndarray:
        pos = self._pos(rows)
        require(np.all(self._block[pos] != k), f"fold {k}: a fitting request includes outer-block rows")
        return self._y[pos].copy()

    def release(self, locks_digest: str) -> None:
        require(isinstance(locks_digest, str) and len(locks_digest) == 64, "outer labels need the sealed locks digest")
        self.released = locks_digest

    def outer(self, rows) -> np.ndarray:
        require(self.released is not None, "outer labels are released only after the Step 5B locks are sealed")
        return self._y[self._pos(rows)].copy()


# --------------------------------------------------------------------------- Step 4A and Step 3B
def step4a(pins) -> dict:
    recs = {}
    for name in STEP4A_RECORDS:
        rec = b.read(C4, name)
        require(rec["content_sha256"] == pins[name], f"{C4}/{name}: content {rec['content_sha256']} is not pinned")
        recs[name] = rec
    require(recs["step4a_evaluation"]["complete"] and recs["step4a_handoff"]["complete"], "Step 4A incomplete")
    folder = ROOT / C4
    outer = a._arrays_read(folder, "step4a_outer.npz", recs["step4a_scores"]["archive"]["arrays"])
    inner = a._arrays_read(folder, "step4a_inner.npz", recs["step4a_locks"]["archives"]["inner"]["arrays"])
    return dict(records=recs, outer=outer, inner=inner)


def upstream_tables() -> dict:
    """Fitting and outer tables of every corrected site from the accepted Step 3B stream seal (authenticated on
    open, every array against its digest), in the PR 43-46 column names plus block and native flags."""
    from corrected_cascade.streams import Streams
    st = Streams(ROOT, C3)
    require(st.record["content_sha256"] == a.SEAL["content_sha256"] and
            st.record["archive"]["sha256"] == a.SEAL["npz_sha256"], "the stream seal is not the accepted one")
    return {arm: {k: {part: a._table(st, raw) for part, raw in st.site(arm, f"fold{k}").items()} for k in FOLDS}
            for arm in ARMS}


def _channels(t: pd.DataFrame) -> dict:
    return dict(p1=t.stage1_proba.to_numpy(float), p3=t.stage3_proba.to_numpy(float), r3=t.stage3_raw.to_numpy(float),
                route=t.route.to_numpy().astype(str), s1flag=t.stage1_flag.to_numpy().astype(np.int8),
                s3flag=t.stage3_flag.to_numpy().astype(np.int8))


def corrected(s4: dict, tables: dict) -> dict:
    """Both corrected arms: outer channels (Step 4A outer archive and the seal's outer tables, checked equal) and,
    per fold, the fitting-local channels (Step 4A inner archive and the seal's fitting tables)."""
    outer, inner, locks = s4["outer"], s4["inner"], s4["records"]["step4a_locks"]
    rows, fold = outer["glass.rows"], outer["glass.fold"].astype(np.int8)
    require(np.array_equal(rows, outer["opaque.rows"]) and np.array_equal(fold, outer["opaque.fold"]),
            "the arms' outer rows differ")
    arms = {}
    for arm in ARMS:
        o = pd.concat([tables[arm][k]["outer"] for k in FOLDS])
        require(np.array_equal(o.index.to_numpy(), rows), f"{arm}: outer rows differ from the Step 4A archive")
        ch = _channels(o)
        require(np.array_equal(ch["route"], outer[f"{arm}.route"].astype(str)) and
                np.array_equal(ch["p1"], outer[f"{arm}.p1"]) and np.array_equal(ch["r3"], outer[f"{arm}.B.score"]),
                f"{arm}: the seal's outer channels differ from the Step 4A archive")
        A = dict(score=outer[f"{arm}.R.score"], u=outer[f"{arm}.R.u"], cut=outer[f"{arm}.R.cut"],
                 d=outer[f"{arm}.R.decision"].astype(np.int8), confidence=outer[f"{arm}.R.confidence"],
                 eta=dict(primary=outer[f"{arm}.policy.primary.eta"], control=outer[f"{arm}.policy.control.eta"]),
                 B=dict(score=outer[f"{arm}.B.score"], d=outer[f"{arm}.B.decision"].astype(np.int8)), **ch)
        for key in ("score", "u", "cut", "confidence"):
            require(np.isfinite(A[key]).all(), f"{arm}.R.{key} incomplete")
        for key in ("primary", "control"):
            require(np.isfinite(A["eta"][key]).all(), f"{arm}: the Step 4A {key} reliability estimate is incomplete")
        require(np.isin(A["d"], (0, 1)).all() and np.isin(A["B"]["d"], (0, 1)).all(), f"{arm}: incomplete calls")
        fit, info = {}, {}
        for k in FOLDS:
            site = locks["sites"][arm][str(k)]
            require(site["status"] == "locked", f"{arm}.fold{k}: Step 4A site not locked")
            F = tables[arm][k]["fit"]
            n = len(F)
            require(n == site["rows"]["fitting"], f"{arm}.fold{k}: fitting rows {n}")
            cut = site["native"]["cut"]
            require(np.all(A["cut"][fold == k] == cut), f"{arm}.fold{k}: outer cut differs from the lock")
            p = f"{arm}.{k}."
            entry = dict(rows=F.index.to_numpy(), score=inner[p + "R.inner.score"], u=inner[p + "R.inner.u"],
                         d=inner[p + "R.inner.decision"].astype(np.int8), cut=float(cut),
                         eta=dict(primary=inner[p + "oof.primary.eta"], control=inner[p + "oof.control.eta"]),
                         **_channels(F))
            for key in ("score", "u", "d", "p1"):
                require(len(entry[key]) == n, f"{arm}.fold{k}.{key}: length")
            require(np.isfinite(entry["eta"]["primary"]).all() and np.isfinite(entry["score"]).all(),
                    f"{arm}.fold{k}: incomplete fitting-local arrays")
            fit[k] = entry
            info[k] = dict(T=site["target"]["T"], P3P4=site["controls"]["P3P4"], B=site["controls"]["B"],
                           branch=site.get("branch"), primary=site["reliability"].get("primary"),
                           policies={name: (v.get("selection") or {}).get("status") for name, v in
                                     site["policies"].items()})
        arms[arm] = dict(A, fit=fit, step4a=info)
    return dict(rows=rows, fold=fold, arms=arms)


# --------------------------------------------------------------------------- PR 45, PR 46 and PR 39
def pr45(rows_common: np.ndarray) -> dict:
    """The PR 45 predictive seal (its own authenticated reader), pooled per candidate and restricted to the common
    rows for paired use; PR 46 GLASS B from the seal's stage3_raw at PR 46's fitting-local cuts."""
    from feature_research import arbiter_operating as op
    from feature_research import arbiter_predictive_report as apr
    rec, arr = apr.load(op.RUN)
    require(rec["content_sha256"] == op.SEAL, "PR 45 seal identity")
    full = records.read_run_record(op.RUN, "full_coverage", root=apr.reg.ROOT)
    require(full["content_sha256"] == op.FULL and full["seal"] == op.SEAL, "PR 45 full-coverage identity")
    row_id, fold = np.asarray(arr["row_id"]), np.asarray(arr["outer_fold"]).astype(int)
    native = {}
    for arm45, name in PR45_CANDIDATES:
        ranking, decision = np.empty(len(row_id)), np.empty(len(row_id), np.int8)
        terms = np.empty((len(row_id), 3)) if name == "formula" else None
        confidence = np.empty(len(row_id)) if name == "formula" else None
        inner = {}
        for k in FOLDS:
            at = fold == k
            tag = f"{arm45}.{k}.{name}.outer."
            ranking[at], decision[at] = arr[tag + "ranking"], arr[tag + "decision"]
            if terms is not None:
                terms[at], confidence[at] = arr[tag + "terms"], arr[tag + "confidence"]
            lock = rec["folds"][f"{arm45}.{k}"]["locks"][name]
            inner[k] = np.asarray(arr[f"{arm45}.{k}.{lock['inner_key']}.decision"]).astype(np.int8)
        if name == "formula":
            from feature_research import arbiter_landscape as land
            score = land.decision_score("formula", dict(terms=terms, decision=decision, confidence=confidence))["s"]
        else:
            score = ranking
        native[f"{arm45}.{name}"] = dict(ranking=ranking, decision=decision, score=score, inner=inner)
    index = pd.Index(row_id)
    pos = index.get_indexer(pd.Index(rows_common))
    require((pos >= 0).all(), "common rows outside the PR 45 seal")
    handoff = records.read_run_record(PR46_RUN, "arbitration_handoff", root=BANK / "research_logs" / "pr46")
    cuts = handoff["arms"]["glass"]["cuts"]
    require(handoff["arms"]["glass"]["carried"] == "B" and len(cuts) == 5 and
            set(handoff["arms"]["glass"]["members"]) == {"stage3_raw"}, "PR 46 GLASS reference")
    s3 = np.asarray(arr["glass.stage3_raw"], float)
    d46 = np.empty(len(row_id), np.int8)
    for k in FOLDS:
        d46[fold == k] = (s3[fold == k] >= cuts[k]).astype(np.int8)
    names = {"pr45.glass": "glass.formula", "pr45.opaque": "blackbox.meta",
             "pr45.crossover.glass_upstream_meta": "glass.meta",
             "pr45.crossover.opaque_upstream_formula": "blackbox.formula"}
    common = {}
    for col, key in names.items():
        role, score_type = PR45_IDENTITY[col]
        common[col] = dict(role=role, score=native[key]["score"][pos], d=native[key]["decision"][pos],
                           probability=None, inner=native[key]["inner"],
                           configuration=key, population="restricted to the 32,033 common outer rows for paired use; "
                                                         "native population 32,950 rows (PR 45 sealed streams)",
                           feature_access="PR 39 frozen Stage 1-3 producers (pre-correction features)",
                           denominator="32,033 common rows (paired; native population 32,950 rows)",
                           score_type=score_type, design="PR 45 nested five-block training-side OOF")
    role, score_type = PR45_IDENTITY["pr46.glass_B"]
    common["pr46.glass_B"] = dict(role=role, score=s3[pos], d=d46[pos], probability=None, configuration="glass.B",
                                  population=common["pr45.glass"]["population"],
                                  feature_access="PR 39 frozen GLASS Stage 3 (pre-correction features)",
                                  denominator=common["pr45.glass"]["denominator"], score_type=score_type,
                                  design="PR 46 fitting-local matched cuts on the PR 45 seal")
    for col in common.values():
        if "inner" not in col:
            col["inner"] = None
    return dict(record=rec, full=full, rows=row_id, fold=fold, y=np.asarray(arr["y"]).astype(np.int8), common=common,
                inner_rows={k: np.asarray(arr[f"inner_row.{k}"]) for k in FOLDS},
                inner_labels={k: np.asarray(arr[f"inner_label.{k}"]).astype(np.int8) for k in FOLDS},
                pr46=dict(handoff=handoff["content_sha256"], cuts=cuts),
                columns={"pr45.glass": dict(inner=native["glass.formula"]["inner"]),
                         "pr45.opaque": dict(inner=native["blackbox.meta"]["inner"])},
                historical=dict(glass=["pr45.glass", "pr45.crossover.glass_upstream_meta", "pr46.glass_B"],
                                opaque=["pr45.opaque", "pr45.crossover.opaque_upstream_formula"]))


def pr39(pin: str) -> dict:
    """PR 39 recorded values only (previously exposed 8,238-row test split): no row is read, nothing recomputed."""
    require(sha_lf(PR39) == pin, "PR 39 crossover record")
    rec = json.loads((BANK / PR39).read_text(encoding="utf-8"))
    out = dict(run_id=rec["run_id"], population=rec["results"]["population"], status=rec["status"],
               limitations=rec["limitations"][:2], cells={})
    for name, c in rec["results"]["cells"].items():
        out["cells"][name] = dict(combination=c["combination"], crossover=c["crossover"],
                                  no_abstention=c["no_abstention"], retained_only=c["retained_only"],
                                  whole_system=c["whole_system"], abstention=c["configuration"].get("abstention"))
    return out


# --------------------------------------------------------------------------- the bundle
def external() -> list:
    """The published-study table registered with Step 5A, unchanged (descriptive context only)."""
    reg5 = json.loads((ROOT / "step5a_execution_v1.json").read_text(encoding="utf-8"))
    return reg5["external"]


def load(reg) -> tuple:
    """All inputs and the label guard (labels of the 32,950 training rows; the test split is never loaded)."""
    from corrected_cascade import execution as EX
    pins = reg["parents"]
    for rel, digest in pins["files"].items():
        require(sha_lf(rel) == digest, f"parent {rel}: LF SHA-256 is not the registered {digest}")
    inp = corrected(step4a(pins["step4a"]), upstream_tables())
    pop = EX.training_population()
    require(pop.identity["rows_sha256"] == pins["population"]["rows_sha256"] and
            pop.identity["labels_sha256"] == pins["population"]["labels_sha256"], "training population identity")
    labels = Labels(pop.y.index.to_numpy(), pop.y.to_numpy(), pop.fold)
    p45 = pr45(inp["rows"])
    require(p45["pr46"]["handoff"] == pins["pr46"]["handoff"] and
            p45["record"]["content_sha256"] == pins["pr45"]["seal"] and
            p45["full"]["content_sha256"] == pins["pr45"]["full_coverage"], "PR 45 or PR 46 record identity")
    pos = pd.Index(pop.y.index).get_indexer(pd.Index(p45["rows"]))
    require((pos >= 0).all() and np.array_equal(pop.fold[pos], p45["fold"]) and
            np.array_equal(pop.y.to_numpy()[pos], p45["y"]), "PR 45 rows, blocks or labels differ from the population")
    inp.update(pr45=p45, identities=IDENTITIES,
               recorded=dict(pr39=pr39(pins["pr39"]), external=external()))
    return inp, labels
