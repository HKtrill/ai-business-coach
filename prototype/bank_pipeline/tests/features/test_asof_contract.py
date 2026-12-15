"""
PR 47 Commit 2, Step 2A: the executable as-of feature contract (``shared.features``).

On a small dated population (``tests.support.asof_timeline``): no own,
same-day, later, evaluation or excluded-partition label reaches an encoding
(and each check can fail); fitting rows are encoded by the rule held-out and
new rows are; cold start and minimum history refuse rather than impute; every
fallback is the registered one; states equal the production and research
engineers fitted on exactly the state's rows; the reference is order-free,
read-only and reloads exactly; the schemas are versioned, ordered and never
confused with the historical ones; the ordinary serving path scores eligible
rows and the per-fold hooks refuse the builders; full, subset, singleton and
reordered batches agree bit for bit from raw input to actions.
"""

from __future__ import annotations

import ast
import inspect
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shared.features import asof as A
from shared.features import schemas as S
from tests.support.asof_timeline import dated_frame, split

KEY = A.ASOF_KEY
BANK = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def data():
    return split(dated_frame())


@pytest.fixture(scope="module")
def ref(data):
    X, y = data
    return A.AsOfReference(X, y, label="all rows")


@pytest.fixture(scope="module")
def enc(ref, data):
    return A.encode(ref, data[0])


def _encode(X, y, rows=None):
    return A.encode(A.AsOfReference(X, y), X if rows is None else X.loc[rows])


def _flip(y, mask):
    return y.where(~np.asarray(mask), 1 - y)


def _eligible_days(enc, X):
    return sorted(X.loc[enc.eligible, KEY].unique())


def _new_row(X, like, **changes):
    row = X.loc[[like]].copy()
    row.index = pd.Index([-1], dtype="int64")
    for c, v in changes.items():
        row[c] = np.asarray([v]).astype(row[c].dtype)
    return row


# ----------------------------------------------------------------------
# the registered rule and the time index
# ----------------------------------------------------------------------
def test_the_constants_are_the_registered_pr42_rule_and_the_production_kernel():
    from feature_research import stage3_simplification as SS
    from feature_research import temporal_validity as TV
    from shared.stage2 import feature_engineering as F2

    assert A.RULE == TV.PRIMARY and A.LAG_CONTACT_DAYS == TV.RULES[TV.PRIMARY]["lag"] == 0
    assert A.COLD_START_DAYS == TV.COLD_START_DAYS == SS.COLD_START_DAYS
    assert (A.MIN_HISTORY_ROWS, A.MIN_HISTORY_POSITIVES) == (TV.MIN_STATE_ROWS, TV.MIN_STATE_POSITIVES) \
        == (SS.MIN_HISTORY_ROWS, SS.MIN_HISTORY_POSITIVES)
    assert A.KDE_FEATURES == SS.MACRO == F2._KDE_KEY_FEATURES and A.KDE_BANDWIDTH == F2._KDE_BANDWIDTH
    assert A.CURVATURE_FEATURES == F2._CURVATURE_FEATS and A.N_BINS == F2._N_BINS == 20
    assert A.SMOOTHING == F2._LAPLACE_SMOOTHING == 100
    assert A.construction_digest() == A.construction_digest()
    changed = dict(A._plain(A.CONSTRUCTION), version="9.9.9")
    assert A._sha256_json(changed) != A.construction_digest()


def test_the_contact_day_index_is_the_pr42_time_index(data):
    from feature_research import encoding_audit as EA
    X, _ = data
    raw = X.drop(columns=KEY)
    research, port = EA.build_time_index(raw), A.contact_day_index(raw)
    cols = ["position", "year", "month", "period", "period_index", "day", "day_of_week"]
    assert research[cols].equals(port[cols])
    assert A.timeline_identity(X) == A.timeline_identity(X.sample(frac=1.0, random_state=3))


def test_inputs_without_a_valid_key_or_with_non_finite_values_are_refused(ref, data):
    X, _ = data
    with pytest.raises(A.AsOfError, match="contact_day"):
        A.encode(ref, X.drop(columns=KEY))
    with pytest.raises(A.AsOfError, match="integer"):
        A.encode(ref, X.assign(**{KEY: X[KEY].astype(float)}))
    bad = X.head(3).copy()
    bad.loc[bad.index[0], "euribor3m"] = np.nan
    with pytest.raises(A.AsOfError, match="non-finite"):
        A.encode(ref, bad)
    with pytest.raises(A.AsOfError, match="0/1"):
        A.AsOfReference(X, pd.Series(2, index=X.index))


# ----------------------------------------------------------------------
# which labels reach an encoding
# ----------------------------------------------------------------------
def test_own_same_day_and_later_labels_never_reach_an_encoding(data, enc):
    X, y = data
    base = enc.features.to_numpy()
    for d in _eligible_days(enc, X)[::4]:
        on_day = (X[KEY] == d).to_numpy()
        later = _encode(X, _flip(y, X[KEY] >= d)).features.to_numpy()        # own, same day and later
        assert np.array_equal(later[on_day], base[on_day]), d
        control = _encode(X, _flip(y, X[KEY] < d)).features.to_numpy()
        assert not np.array_equal(control[on_day], base[on_day]), d          # the check can fail


def test_a_rows_own_label_is_excluded_and_reaches_only_later_rows(data, enc):
    X, y = data
    d = _eligible_days(enc, X)[2]
    me = X.index[(X[KEY] == d).to_numpy()][0]
    flipped = _encode(X, _flip(y, X.index == me))
    assert np.array_equal(flipped.features.loc[[me]].to_numpy(), enc.features.loc[[me]].to_numpy())
    later = X.index[(X[KEY] > d).to_numpy() & enc.eligible]
    assert not np.array_equal(flipped.features.loc[later].to_numpy(), enc.features.loc[later].to_numpy())


def test_same_day_contacts_are_ties_with_identical_encodings(data, enc):
    X, _ = data
    for d, rows in X[enc.eligible].groupby(KEY).groups.items():
        values = enc.features.loc[rows].to_numpy()
        assert (values == values[0]).all(), d


def test_evaluation_and_excluded_partition_labels_never_reach_a_context(data):
    X, y = data
    block = np.random.default_rng(0).permutation(len(X)) % 5
    for excluded in ({0}, {0, 1}):                                 # outer scoring; three-block context
        out = np.isin(block, list(excluded))
        ctx = A.AsOfReference(X[~out], y[~out])
        flipped = A.AsOfReference(X[~out], _flip(y, out)[~out])
        assert not ctx.contains(X.index[out]).any()
        assert flipped.digest() == ctx.digest()
        a, b = A.encode(ctx, X[out]), A.encode(flipped, X[out])
        assert np.array_equal(a.features.to_numpy(), b.features.to_numpy(), equal_nan=True)
        everything = A.encode(A.AsOfReference(X, y), X[out])            # contrast: a context with them differs
        ok = a.eligible & everything.eligible
        assert not np.array_equal(a.features[ok].to_numpy(), everything.features[ok].to_numpy())


# ----------------------------------------------------------------------
# fitting rows and the production engineers
# ----------------------------------------------------------------------
def test_a_fitting_row_is_encoded_from_the_context_rows_before_its_day(data, ref, enc):
    X, y = data
    for d in _eligible_days(enc, X)[::5]:
        before = (X[KEY] < d).to_numpy()
        rows = (X[KEY] == d).to_numpy()
        alone = A.encode(A.AsOfReference(X[before], y[before]), X[rows])
        assert np.array_equal(alone.features.to_numpy(), enc.features[rows].to_numpy()), d
        assert ref.state(d).rows == before.sum()


def test_every_state_equals_the_production_engineers_on_exactly_its_rows(data, ref, enc):
    from feature_research import stage3_simplification as SS
    from feature_research.feature_engineering.derivatives import DerivativeFeatureEngineer
    from feature_research.feature_engineering.integrals import IntegralFeatureEngineer
    from feature_research.feature_engineering.temporal import TemporalFeatureEngineer
    from shared.stage2.feature_engineering import _apply_kde
    from sklearn.preprocessing import StandardScaler

    X, y = data
    raw = X.drop(columns=KEY)
    for d in _eligible_days(enc, X):
        hist = raw[(X[KEY] < d).to_numpy()]
        hist = hist.loc[sorted(hist.index, key=lambda i: (X.at[i, KEY], i))]          # canonical order
        yh, q = y.loc[hist.index], raw[(X[KEY] == d).to_numpy()]
        mine = enc.features.loc[q.index]
        der = DerivativeFeatureEngineer().fit(hist, yh).transform(q.assign(neighborhood_subscription_density=0.0))
        assert np.array_equal(mine[A.EURIBOR_RATE], der["euribor3m_local_rate"]), d
        assert np.array_equal(mine[A.ECI], der["economic_curvature_intensity"]), d
        tem = TemporalFeatureEngineer().fit(hist, yh).transform(q)
        assert np.array_equal(mine[A.DOW_MONTH], tem["dow_month_encoded"]), d
        assert np.array_equal(mine[A.DOW_MONTH_RATE], tem["dow_month_encoded"]), d
        sc = StandardScaler().fit(hist[list(A.KDE_FEATURES)])
        kde = _apply_kde(sc.transform(q[list(A.KDE_FEATURES)].iloc[:1]), sc.transform(hist[list(A.KDE_FEATURES)]),
                         yh.to_numpy(dtype=float), A.KDE_BANDWIDTH)
        assert (mine[A.NSD].to_numpy() == kde[0]).all(), d
        integral = IntegralFeatureEngineer(n_ref=len(hist)).fit(hist, yh).transform(q.iloc[:1])
        assert len(hist) > 10_000 or integral["neighborhood_subscription_density"].iloc[0] == kde[0]
        research = SS.past_density(hist[list(A.KDE_FEATURES)].to_numpy(), yh.to_numpy(),
                                   X.loc[hist.index, KEY].to_numpy(), q[list(A.KDE_FEATURES)].to_numpy(),
                                   X.loc[q.index, KEY].to_numpy())["value"]
        assert np.allclose(research, mine[A.NSD].to_numpy(), rtol=0, atol=1e-15), d


def test_the_weekday_month_rate_is_one_function_for_every_stage(enc, data):
    from shared.stage1.feature_engineering import LRFeatureEngineer
    X, y = data
    assert np.array_equal(enc.features[A.DOW_MONTH], enc.features[A.DOW_MONTH_RATE], equal_nan=True)
    d = _eligible_days(enc, X)[3]
    hist, q = X[X[KEY] < d], X[X[KEY] == d]
    lr = LRFeatureEngineer().fit(hist, y.loc[hist.index]).transform(q)
    assert np.array_equal(lr["subscribe_rate_by_dow_month"], enc.features.loc[q.index, A.DOW_MONTH_RATE])


# ----------------------------------------------------------------------
# eligibility and fallbacks
# ----------------------------------------------------------------------
def test_cold_start_and_short_history_rows_are_refused_never_imputed(data, ref, enc):
    X, y = data
    av = enc.availability
    assert (av.loc[X[KEY] < A.COLD_START_DAYS, "status"] == "cold_start").all()
    short = av["status"] == "insufficient_history"
    assert short.any() and (av.loc[short, "history_rows"] < A.MIN_HISTORY_ROWS).all()
    assert (av.loc[av["eligible"], "history_rows"] >= A.MIN_HISTORY_ROWS).all()
    assert enc.features[~enc.eligible].isna().all().all()
    assert not av.loc[~enc.eligible, ["euribor_fallback", "cell_unseen", "nsd_low_support"]].any().any()
    with pytest.raises(A.IneligibleRowsError) as err:
        S.Stage3AsOfPipeline().use_reference(ref).transform(X)
    assert err.value.counts == {"cold_start": int((av.status == "cold_start").sum()),
                                "insufficient_history": int(short.sum())}


def test_the_positive_floor_is_part_of_eligibility(data, monkeypatch):
    X, y = data
    monkeypatch.setattr(A, "MIN_HISTORY_POSITIVES", int(y.sum()) + 1)
    assert (A.encode(A.AsOfReference(X, y), X).availability["status"] != "eligible").all()


def test_every_fallback_is_the_registered_one(data, ref, enc):
    X, y = data
    d = _eligible_days(enc, X)[-1]
    like = X.index[(X[KEY] == d).to_numpy()][0]
    st = ref.state(d)
    low = A.encode(ref, _new_row(X, like, euribor3m=0.001))           # below every history value
    assert low.availability["euribor_fallback"].iloc[0]
    assert low.features[A.EURIBOR_RATE].iloc[0] == st.euribor_median == np.nanmedian(st.euribor_rates)
    unseen = A.encode(ref, _new_row(X, like, month=12))
    assert unseen.availability["cell_unseen"].iloc[0]
    assert unseen.features[A.DOW_MONTH].iloc[0] == st.global_rate == y[(X[KEY] < d).to_numpy()].mean()
    far = A.encode(ref, _new_row(X, like, **{"euribor3m": 90.0, "nr.employed": 1.0, "emp.var.rate": 50.0}))
    av = far.availability.iloc[0]
    assert av["nsd_low_support"] and av["nsd_kernel_mass"] < A.NSD_MIN_KERNEL_MASS
    assert far.features[A.NSD].iloc[0] == st.global_rate
    assert all(av[f"curvature_fallback_{v}"] for v in A.CURVATURE_FEATURES) and far.features[A.ECI].iloc[0] == 0.0


def test_a_constant_history_variable_takes_the_equal_width_cut(data):
    X, y = data
    flat = X.assign(**{"nr.employed": 5191.0, "euribor3m": 4.857})
    r = A.AsOfReference(flat, y)
    e = A.encode(r, flat)
    st = r.state(_eligible_days(e, flat)[0])
    assert {"euribor3m_rate", "nr.employed_curvature"} <= set(st.degenerate)
    ok = e.eligible
    assert e.availability.loc[ok, "degenerate_bins"].all()
    days = flat.loc[ok, KEY].to_numpy()
    g = np.array([r.state(t).global_rate for t in days])
    assert np.array_equal(e.features.loc[ok, A.EURIBOR_RATE].to_numpy(), g)


# ----------------------------------------------------------------------
# the reference: order, persistence, immutability, inference
# ----------------------------------------------------------------------
def test_the_context_order_never_changes_a_reference(data, ref, enc):
    X, y = data
    shuffled = X.sample(frac=1.0, random_state=9)
    other = A.AsOfReference(shuffled, y.loc[shuffled.index])
    assert other.digest() == ref.digest()
    assert np.array_equal(A.encode(other, X).features.to_numpy(), enc.features.to_numpy(), equal_nan=True)


def test_a_reloaded_reference_reproduces_every_value_and_scoring_never_changes_it(data, ref, enc):
    X, _ = data
    before = ref.digest()
    again = pickle.loads(pickle.dumps(ref))
    assert again.digest() == before and again._states == {}
    assert np.array_equal(A.encode(again, X).features.to_numpy(), enc.features.to_numpy(), equal_nan=True)
    assert ref.digest() == before
    for name in again._ARRAYS:
        assert not getattr(again, name).flags.writeable
    assert list(inspect.signature(A.encode).parameters) == ["reference", "X"]
    assert list(inspect.signature(S.Stage3AsOfPipeline.transform).parameters) == ["self", "X"]


def test_training_side_and_new_row_construction_agree(data, ref, enc):
    X, y = data
    pipe = S.Stage3AsOfPipeline().fit(X, y)
    ok = X.index[enc.eligible]
    fit_side = pipe.transform(X.loc[ok])
    row = ok[7]
    new = pipe.transform(_new_row(X, row))
    assert np.array_equal(new.to_numpy(), fit_side.loc[[row]].to_numpy())
    beyond = A.encode(ref, _new_row(X, row, contact_day=int(X[KEY].max()) + 30))
    assert beyond.availability["history_rows"].iloc[0] == len(X)


# ----------------------------------------------------------------------
# schemas
# ----------------------------------------------------------------------
def test_the_schemas_are_versioned_ordered_and_distinct_from_the_historical_ones():
    from feature_research import research_records as R
    from feature_research import temporal_validity as TV
    from shared.stage1.feature_engineering import LR_FEATURES, STAGE1_FEATURE_CONTRACT, stage1_feature_contract
    from shared.stage2.binning import RF_FEATURES_BINARY, binning_identity
    from shared.stage2.feature_engineering import RF_SOURCE_FEATURES
    from shared.stage3.feature_engineering import EBM_FEATURES

    assert S.STAGE1_CONTRACT["fingerprint"] == TV.candidate_contract()["fingerprint"] == "1d48dea8b294ff74"
    jed = R.read_run_record("c5_20261124_002645", "stage3_simplification", root=R.RECORD_ROOT)
    assert list(S.JED_ALONE_HISTORICAL) == jed["configurations"]["definitions"]["jed_alone"]["features"]
    assert S.STAGE3_FEATURES[0] == "joint_economic_decay" and len(S.STAGE3_FEATURES) == 13
    assert "decay_x_density" not in S.STAGE3_FEATURES and not any("density" in f for f in S.STAGE3_FEATURES)
    assert S.STAGE2_BINS == tuple(RF_FEATURES_BINARY)
    assert S.STAGE2_ROUTER_SCHEMA["binning"]["sha256"].startswith("9cdd79aff9d61101") == \
        binning_identity()["sha256"].startswith("9cdd79aff9d61101")
    for historical in (LR_FEATURES, RF_SOURCE_FEATURES, EBM_FEATURES, S.JED_ALONE_HISTORICAL):
        assert S.corrected_contract(historical) is None
    assert stage1_feature_contract(S.STAGE1_FEATURES) is None
    assert STAGE1_FEATURE_CONTRACT["fingerprint"] == "d0d8b07f2ca5e81d"
    assert S.names_sha256(EBM_FEATURES)[:16] == "8f1df13bf14ca472"
    for c in S.CONTRACTS.values():
        assert S.corrected_contract(c["features"]) is c
        assert c["construction"]["sha256"] == A.construction_digest()
    record = S.schema_record()
    assert record["stage2_router_bins"]["sources"]["fingerprint"] == S.STAGE2_SOURCE_CONTRACT["fingerprint"]


def test_frames_are_checked_against_their_contract(data, ref, enc):
    from shared.stage3.data import Stage3FeatureContract
    from shared.stage3.feature_engineering import EBM_FEATURES

    X, _ = data
    ok = X[enc.eligible]
    frame = S.Stage3AsOfPipeline().use_reference(ref).transform(ok)
    assert tuple(frame.columns) == S.STAGE3_FEATURES
    assert frame.attrs["feature_contract"]["reference_sha256"] == ref.digest()
    with pytest.raises(A.AsOfError):
        S.check_frame(frame[list(reversed(frame.columns))], S.STAGE3_CONTRACT)
    with pytest.raises(Exception):
        Stage3FeatureContract(list(EBM_FEATURES)).validate(frame, frame)
    s1 = S.Stage1AsOfEngineer().use_reference(ref).transform(ok)
    assert tuple(s1.columns) == S.STAGE1_FEATURES
    sources = S.Stage2AsOfEngineer().use_reference(ref).transform_sources(ok)
    assert tuple(sources.columns) == S.STAGE2_SOURCES


def test_label_free_columns_are_the_production_dag(data):
    from shared.stage1.feature_engineering import LRFeatureEngineer
    from shared.stage3.feature_engineering import EBMFeaturePipeline

    X, y = data
    raw = X.drop(columns=KEY)
    free = [f for f in S.STAGE3_FEATURES if f not in A.ASOF_FEATURES]
    research = EBMFeaturePipeline(features=free).fit_transform(raw, y)
    mine = S.label_free_frame(X)
    for f in free:
        assert np.array_equal(research[f].to_numpy(), mine[f].to_numpy()), f
    lr = LRFeatureEngineer().fit(raw, y).transform(raw)
    assert np.array_equal(lr["cellular_downturn"].to_numpy(), mine["cellular_downturn"].to_numpy())


def test_the_router_bins_are_the_locked_bins_of_the_corrected_sources(data, ref, enc):
    from shared.stage2.binning import BINNING_STRATEGY
    from shared.stage2.feature_engineering import _apply_binning_thresholds

    X, _ = data
    ok = X[enc.eligible]
    eng = S.Stage2AsOfEngineer().use_reference(ref)
    bins, sources = eng.transform(ok), eng.transform_sources(ok)
    assert tuple(bins.columns) == S.STAGE2_BINS and (bins.dtypes == "int8").all()
    renamed = sources.rename(columns={v: k for k, v in S.RENAMES.items()})
    assert bins.equals(_apply_binning_thresholds(renamed, list(S.STAGE2_BINS)))
    groups = {g["source"] for g in BINNING_STRATEGY.values()}
    assert {S.RENAMES.get(g, g) for g in groups} == set(S.STAGE2_SOURCES)
    assert bins.attrs["router_schema"]["id"] == "stage2-router-bins"


# ----------------------------------------------------------------------
# ordinary execution paths
# ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def served(data, ref, enc):
    """A small EBM and XGBoost on corrected Stage 3 rows, behind the ordinary Stage 3 serving model."""
    from interpret.glassbox import ExplainableBoostingClassifier
    from sklearn.isotonic import IsotonicRegression
    from xgboost import XGBClassifier
    from shared.stage3.data import FeatureCleaner
    from shared.stage3.estimator import Stage3ServingModel

    X, y = data
    ok = X[enc.eligible]
    pipe = S.Stage3AsOfPipeline().use_reference(ref)
    F = pipe.transform(ok)
    cleaner = FeatureCleaner().fit(F)
    ebm = ExplainableBoostingClassifier(interactions=[("campaign", "emp_var_rate_sigmoid_slope")], outer_bags=2,
                                        max_rounds=150, random_state=0, n_jobs=1).fit(F, y.loc[ok.index])
    cal = IsotonicRegression(out_of_bounds="clip").fit(ebm.predict_proba(F)[:, 1], y.loc[ok.index])
    xgb = XGBClassifier(n_estimators=25, max_depth=3, nthread=1, random_state=0).fit(F.to_numpy(float),
                                                                                     y.loc[ok.index])
    serving = Stage3ServingModel(pipe, cleaner, ebm, cal, as_array=False, features=list(F.columns))
    xserving = Stage3ServingModel(pipe, cleaner, xgb, None, as_array=True, features=list(F.columns))
    return dict(ok=ok, F=F, ebm=ebm, serving=serving, xserving=xserving)


def test_the_ordinary_serving_path_scores_eligible_rows_and_refuses_the_rest(served, data):
    from shared.stage3.estimator import Stage3ServingModel
    X, _ = data
    ok, serving = served["ok"], served["serving"]
    p = serving.predict_proba_raw(ok)
    assert np.array_equal(p, served["ebm"].predict_proba(served["F"])[:, 1])
    reloaded = pickle.loads(pickle.dumps(serving))
    assert isinstance(reloaded, Stage3ServingModel)
    assert np.array_equal(reloaded.predict_proba_calibrated(ok), serving.predict_proba_calibrated(ok))
    with pytest.raises(A.IneligibleRowsError):
        serving.predict_proba_raw(X[X[KEY] == 0])
    with pytest.raises(A.AsOfError, match="contact_day"):
        serving.predict_proba_raw(ok.drop(columns=KEY))


def test_the_per_fold_hooks_refuse_the_builders_instead_of_imputing(data):
    from shared.stage1.crossfit import build_fold_designs
    from shared.stage3.data import Stage3Block

    X, y = data
    with pytest.raises(A.IneligibleRowsError):
        Stage3Block.build(X, y, X.iloc[:1], y.iloc[:1], S.Stage3AsOfPipeline, verbose=False)
    zeros = pd.DataFrame(0.0, index=X.index, columns=list(S.STAGE1_FEATURES))
    with pytest.raises(A.IneligibleRowsError):
        build_fold_designs(zeros, y, cv_folds=3, random_state=0, X_raw=X, make_engineer=S.Stage1AsOfEngineer)


# ----------------------------------------------------------------------
# batch reproducibility, raw input to actions
# ----------------------------------------------------------------------
def _ebm_bins(ebm, F):
    ids = []
    for j, levels in enumerate(ebm.bins_):
        cuts = levels[0]
        x = F.iloc[:, j]
        ids.append(x.map(cuts).fillna(-1).to_numpy() if isinstance(cuts, dict)
                   else np.searchsorted(np.asarray(cuts), x.to_numpy(float), side="left"))
    return np.column_stack(ids)


def _trace(served, ref, rows):
    from scipy.special import logit
    serving, ebm = served["serving"], served["ebm"]
    F = serving.engineer(rows)
    raw = serving.predict_proba_raw(rows)
    terms = np.asarray(ebm.eval_terms(F), dtype=float)
    additive = float(np.ravel(ebm.intercept_)[0]) + terms.sum(axis=1)
    assert np.max(np.abs(logit(np.clip(raw, 1e-15, 1 - 1e-15)) - additive)) <= 1e-9     # same-input trace
    cal = serving.predict_proba_calibrated(rows)
    return dict(asof=A.encode(ref, rows).features.to_numpy(), s1=S.Stage1AsOfEngineer().use_reference(ref)
                .transform(rows).to_numpy(float), bins=S.Stage2AsOfEngineer().use_reference(ref).transform(rows)
                .to_numpy(), s3=F.to_numpy(float), ebm_bins=_ebm_bins(ebm, F), terms=terms, raw=raw, cal=cal,
                action=(cal >= 0.5).astype(int), xgb=served["xserving"].predict_proba_raw(rows))


def test_full_subset_singleton_and_reordered_batches_agree_bit_for_bit(served, ref):
    ok = served["ok"]
    full = _trace(served, ref, ok)
    pos = pd.Series(np.arange(len(ok)), index=ok.index)
    rng = np.random.default_rng(47)
    batches = [ok.iloc[rng.choice(len(ok), size=k, replace=False)] for k in (400, 97)]
    batches.append(ok.iloc[rng.permutation(len(ok))])
    batches += [ok.iloc[[i]] for i in rng.choice(len(ok), size=24, replace=False)]
    for rows in batches:
        part = _trace(served, ref, rows)
        at = pos.loc[rows.index].to_numpy()
        for key, value in part.items():
            assert np.array_equal(value, full[key][at]), (key, len(rows))


# ----------------------------------------------------------------------
# preservation
# ----------------------------------------------------------------------
def test_production_feature_code_never_imports_the_research_package():
    for path in (BANK / "shared" / "features").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not any(n.startswith("feature_research") for n in names), (path.name, names)


# ----------------------------------------------------------------------
# review corrections: provenance, contact-day authority, non-finite values
# ----------------------------------------------------------------------
def test_a_precomputed_encoding_is_bound_to_its_reference_and_rows(data, ref):
    X, y = data
    block = np.random.default_rng(1).permutation(len(X)) % 5
    ctx = block != 0
    ref_a = A.AsOfReference(X[ctx], y[ctx])
    q = X[~ctx]
    enc_a = A.encode(ref_a, q)
    ok = q[enc_a.eligible]
    enc_ok = enc_a.subset(enc_a.eligible)
    with pytest.raises(A.AsOfError, match="another reference"):            # cross-context substitution
        S.Stage3AsOfPipeline().use_reference(ref).frame_from(ok, enc_ok)
    same = S.Stage3AsOfPipeline().use_reference(A.AsOfReference(X[ctx], y[ctx]))   # identical parent by digest
    frame = same.frame_from(ok, enc_ok)
    assert frame.equals(same.transform(ok))
    assert frame.attrs["feature_contract"]["reference_sha256"] == ref_a.digest()
    assert frame.attrs["feature_contract"]["query_sha256"] == enc_ok.query_sha256() != enc_a.query_sha256()
    stale = ok.copy()
    stale.loc[stale.index[0], "euribor3m"] += 0.25
    with pytest.raises(A.AsOfError, match="stale encoding"):
        same.frame_from(stale, enc_ok)
    moved = ok.assign(**{KEY: ok[KEY] + 1})
    with pytest.raises(A.AsOfError, match="stale encoding"):
        same.frame_from(moved, enc_ok)
    with pytest.raises(A.AsOfError, match="other rows"):
        same.frame_from(ok.iloc[::-1], enc_ok)
    labels = ok.index[::3]
    by_label = enc_ok.subset(labels)
    assert by_label.reference_sha256 == enc_ok.reference_sha256
    assert same.frame_from(ok.loc[labels], by_label).equals(same.transform(ok.loc[labels]))
    with pytest.raises(A.AsOfError, match="share one row index"):
        A.AsOfEncoding(enc_ok.features, enc_ok.availability.iloc[1:], enc_ok.reference_sha256, enc_ok.inputs)


def test_a_context_row_is_never_encoded_at_another_day(data, ref, enc):
    X, y = data
    days = _eligible_days(enc, X)
    d = days[len(days) // 2]
    row = X.index[(X[KEY] == d).to_numpy()][0]
    later = int(X[KEY].max())
    assert A.encode(ref, X.loc[[row]]).eligible.all()                     # its own day: accepted
    for wrong in (later, d - 1):                                            # the reproduced failure and its mirror
        with pytest.raises(A.AsOfError, match="contact day other than the reference's"):
            A.encode(ref, X.loc[[row]].assign(**{KEY: wrong}))
        with pytest.raises(A.AsOfError, match="contact day other than the reference's"):
            S.Stage3AsOfPipeline().use_reference(ref).transform(X.loc[[row]].assign(**{KEY: wrong}))
    flipped = A.AsOfReference(X, _flip(y, X.index == row))                  # its label could reach it only if moved
    for r in (ref, flipped):
        with pytest.raises(A.AsOfError):
            A.encode(r, X.loc[[row]].assign(**{KEY: later}))
    assert A.encode(ref, _new_row(X, row, contact_day=later)).eligible.all()   # a new row keeps its contract
    T = A.contact_day_index(X.drop(columns=KEY))
    A.check_contact_days(X, T)
    with pytest.raises(A.AsOfError, match="canonical timeline's"):
        A.check_contact_days(X.loc[[row]].assign(**{KEY: later}), T)
    with pytest.raises(A.AsOfError, match="not on the canonical timeline"):
        A.check_contact_days(_new_row(X, row), T)


def test_non_finite_label_free_inputs_are_refused(data, ref, enc, served):
    X, _ = data
    ok = X[enc.eligible]
    for column, value in (("cons.conf.idx", np.nan), ("cons.price.idx", np.inf), ("age", np.nan)):
        bad = ok.copy()
        bad[column] = bad[column].astype(float)
        bad.loc[bad.index[0], column] = value
        assert A.encode(ref, bad).eligible.all()                            # not an as-of input
        for builder in (S.Stage1AsOfEngineer, S.Stage2AsOfEngineer, S.Stage3AsOfPipeline):
            with pytest.raises(A.AsOfError, match="non-finite"):
                builder().use_reference(ref).transform(bad)
        with pytest.raises(A.AsOfError, match="non-finite"):
            served["serving"].predict_proba_raw(bad)                        # before FeatureCleaner


def test_assembled_frames_with_non_finite_values_are_refused(data, ref, enc, monkeypatch):
    X, _ = data
    ok = X[enc.eligible]
    real = S.label_free_frame

    def broken(rows):
        df = real(rows)
        for c in ("cellular_downturn", "behavioral_favorability", "prior_x_stress"):
            df[c] = df[c].astype(float)
            df.loc[df.index[0], c] = np.inf
        return df

    monkeypatch.setattr(S, "label_free_frame", broken)
    for builder, contract in ((S.Stage1AsOfEngineer, S.STAGE1_CONTRACT), (S.Stage2AsOfEngineer, S.STAGE2_SOURCE_CONTRACT),
                              (S.Stage3AsOfPipeline, S.STAGE3_CONTRACT)):
        with pytest.raises(A.AsOfError, match=f"{contract['id']}.*non-finite"):
            builder().use_reference(ref).transform(ok)                     # Stage 2: before the router bins
    frame = pd.DataFrame({c: [0.0] for c in S.STAGE3_FEATURES})
    frame.iloc[0, 3] = np.nan
    with pytest.raises(A.AsOfError, match="non-finite"):
        S.check_frame(frame, S.STAGE3_CONTRACT)
