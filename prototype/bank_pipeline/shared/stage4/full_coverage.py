"""Score the two PR 46 frozen full-coverage policies on caller-aligned upstream outputs."""
import hashlib
import json
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from shared.stage4.contract import Stage4InputError

INPUTS = ('stage1_proba', 'stage3_proba', 'route', 'router_score', 'router_base_rate')


def load(path, expected_sha256, bank_root):
    """Open the policy and its referenced model through their exact bytes before deserialization."""
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected_sha256:
        raise Stage4InputError('Frozen policy digest mismatch')
    policy = json.loads(blob)
    if policy.get('schema') != 'pr46_full_coverage/1':
        raise Stage4InputError('Unsupported frozen policy')
    producer = policy['model']
    root = Path(bank_root).resolve()
    model_path = (root / producer['path']).resolve()
    if not model_path.is_relative_to(root):
        raise Stage4InputError('Model path outside pipeline')
    model = model_path.read_bytes()
    if len(model) != producer['bytes'] or hashlib.sha256(model).hexdigest() != producer['sha256']:
        raise Stage4InputError('Frozen model digest mismatch')
    return policy, joblib.load(BytesIO(model))


def score(policy, rows, meta_artifact=None):
    """Return the raw ranking, issued decision and retention; new rows use the stored router rate."""
    arm = policy['architecture']
    columns = INPUTS + (('stage3_raw',) if arm == 'glass.B' else ())
    if arm not in ('glass.B', 'blackbox.meta') or policy['inputs'] != list(columns) or policy['review'] is not None:
        raise Stage4InputError('Unknown full-coverage policy or input contract')
    if (not isinstance(rows, pd.DataFrame) or rows.empty or not rows.index.is_unique
            or list(rows.columns) != list(columns)):
        raise Stage4InputError('Expected nonempty, uniquely indexed upstream rows in contract order')
    numeric = rows.drop(columns='route').to_numpy(dtype=float)
    rate = policy['router_base_rate']
    if (not np.isfinite(numeric).all() or np.any((numeric < 0) | (numeric > 1))
            or not rows.route.isin(('pass1', 'pass2', 'uncertain')).all()
            or not np.allclose(rows.router_base_rate, rate, rtol=0, atol=1e-12)
            or not np.allclose(rows.loc[rows.route == 'uncertain', 'router_score'], rate, rtol=0, atol=1e-12)):
        raise Stage4InputError('Invalid score, route or new-row router base rate')
    cut = policy['cut']
    if cut is not None and not 0 <= cut <= 1:
        raise Stage4InputError('Invalid classification cut')
    if arm == 'glass.B':
        values = rows.stage3_raw.to_numpy(dtype=float)
    else:
        # The authenticated legacy bundle owns its feature order, fitted predictor and scoring convention.
        from feature_research import arbiter_freeze
        if (meta_artifact is None or meta_artifact['arm'] != 'blackbox' or
                meta_artifact['adopted_policy'] != 'native' or meta_artifact['locks']['native']['cut'] != cut):
            raise Stage4InputError('Incompatible native Meta artifact')
        values = arbiter_freeze.score(meta_artifact, rows, new_rows=True)['ranking']
    if not np.isfinite(values).all():
        raise Stage4InputError('Nonfinite Stage 4 ranking')
    decisions = np.zeros(len(rows), 'i1') if cut is None else (values >= cut).astype('i1')
    return pd.DataFrame(dict(score=values, decision=decisions, retained=True), index=rows.index)
