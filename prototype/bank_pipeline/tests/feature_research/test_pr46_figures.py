"""PR 46 Commit 6, Step 6B: Training Research tables and figures read from the authenticated checkpoint.

A checkpoint is sealed here under simulated Windows availability (as in test_pr46_checkpoint), so the figures read
the real accepted records; the accepted checkpoint itself is read by default where its record is present."""
import json
import re

import matplotlib
import pytest

from feature_research import pr46_checkpoint as C
from feature_research import pr46_figures as P
from tests.support.notebooks import BANK_ROOT

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

NOTEBOOK = BANK_ROOT / 'feature_research' / 'training_research.ipynb'
SIMULATED = dict(state='passed', detail='simulated')


def _seal(root, runner=lambda command: 0):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(C, 'authenticators', lambda recs: dict.fromkeys(('step2b', 'step3b', 'step4a', 'step4b'), SIMULATED))
        mp.setattr(C, 'artifacts', lambda recs: {a: SIMULATED for a in C.ARMS})
        run_id, saved = C.run(root=root, runner=runner)
    return run_id, dict(content_sha256=saved['content_sha256'],
                        record_sha256=C.sha256_file(root / run_id / (C.NAME + '.json')))


@pytest.fixture(scope='module')
def sealed(tmp_path_factory):
    root = tmp_path_factory.mktemp('checkpoint')
    run_id, expected = _seal(root)
    return root, run_id, expected, P.read(run_id, root=root, expected=expected)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close('all')


def test_read_refuses_anything_but_a_verified_checkpoint_bound_to_its_records(sealed, tmp_path, monkeypatch):
    root, run_id, expected, ev = sealed
    assert ev['run'] == run_id and set(ev['records']) == set(C.RUNS)
    with pytest.raises(ValueError, match='is not the accepted Step 6A checkpoint'):
        P.read(run_id, root=root)                                     # the accepted pins, another record
    blocked_id, blocked = _seal(tmp_path, runner=lambda command: 3 if command[2] == C.REPLAYS['step4b'][0] else 0)
    with pytest.raises(ValueError, match='not a replayed checkpoint that verified both arms'):
        P.read(blocked_id, root=tmp_path, expected=blocked)
    recs, inventory = C.load_records()
    inventory['step3a']['records'] = {name: '0' * 64 for name in inventory['step3a']['records']}
    monkeypatch.setattr(C, 'load_records', lambda: (recs, inventory))
    with pytest.raises(ValueError, match='differ from those the checkpoint bound'):
        P.read(run_id, root=root, expected=expected)


def test_the_accepted_checkpoint_is_read_by_default():
    if not (C.ROOT / P.CHECKPOINT['run'] / (C.NAME + '.json')).is_file():
        pytest.skip('the accepted Step 6A checkpoint record is not in this checkout')
    ev = P.read()
    assert ev['checkpoint']['content_sha256'] == P.CHECKPOINT['content_sha256']
    assert all(h['status'] == P.VERIFIED for h in ev['checkpoint']['handoff'].values())


def test_the_tables_keep_the_cascades_apart_from_the_research_selections(sealed):
    ev = sealed[3]
    tables = P.tables(ev)
    matrix = tables['Selection and limitation matrix']
    assert matrix.loc['existing four-stage cascade', 'GLASS'] == (
        'logistic regression -> two-pass symbolic ILP router -> explainable boosting machine -> '
        'weighted-confidence numerical arbiter')
    assert matrix.loc['existing four-stage cascade', 'OPAQUE'] == (
        'MLP -> two-pass random-forest router -> XGBoost -> Meta-XGBoost arbiter')
    assert all(matrix.loc['role'] == C.ROLE) and all(matrix.loc['cascade status'].str.startswith('unchanged by PR 46'))
    assert list(matrix.loc['selected procedure']) == ['glass.B', 'blackbox.meta']
    assert list(matrix.loc['review policy']) == ['none', 'none']
    assert list(matrix.loc['cut']) == [0.40572009452268815, 0.5]
    assert list(matrix.loc['transfer sensitivity']) == ['failed', 'inconclusive']
    assert list(matrix.loc['exact frozen-policy transfer']) == ['inconclusive', 'inconclusive']
    assert list(matrix.loc['deployment validated']) == [False, False]
    findings = tables['Commit 6 findings (each evaluated against its record)']
    assert len(findings) == 25 and findings['holds'].all()
    assert tables['Step 6A checkpoint']['integrity'] == 'passed'
    policies = P.policies(ev)
    assert policies.loc[('GLASS', 'primary'), ['reviewed', 'sent FP', 'sent TP', 'sent FN']].tolist() == [
        126, 112, 14, 0]
    assert policies.loc[('GLASS', 'primary'), 'capacity'] == '1/50' and \
        policies.loc[('GLASS', 'sensitivity'), 'capacity'] == '1/20'
    assert policies.xs('OPAQUE')['reviewed'].tolist() == [0, 0]


def test_the_stability_table_labels_every_magnitude_with_its_unit(sealed):
    table = P.stability(sealed[3])
    units = table['unit']
    assert units.iloc[0].startswith('log-odds') and units.iloc[1].startswith('log-odds')
    assert units.loc['raw EBM probability'].startswith('probability') and 'uncalibrated' in units.iloc[2]
    assert table.loc['calibrated probability', 'unit'] == 'not measured'
    assert table['max |difference|'].iloc[0] == pytest.approx(0.002331785, abs=1e-9)
    assert table.loc['raw EBM probability', 'max |difference|'] == pytest.approx(0.000576138, abs=1e-9)
    rows = table['rows differing']
    assert rows.iloc[[0, 2, 3]].tolist() == [2, 2, 7] and rows.isna().iloc[[1, 4]].all()
    assert 'not a contract check' in table.attrs['status']


def _points(ax):
    return [(tuple(line.get_xdata()), tuple(line.get_ydata())) for line in ax.get_lines()]


def test_each_figure_plots_the_recorded_values_and_states_its_scope(sealed):
    ev = sealed[3]
    recs = ev['records']
    figures = dict(P.all_figures(ev))
    assert list(figures) == [f.__name__ for f in P.FIGURES]
    for fig in figures.values():
        assert any(P.SCOPE in t.get_text() for t in fig.texts)
    gate = recs['step5a']['outer_selection']['arms']['glass']['stage_value_gate']
    stage3 = recs['step2b']['stage_value']['arms']['glass']['contrasts']['ap.stage3']
    ax = figures['stage_value'].axes[0]
    assert ((stage3['benefit'],), (2,)) in _points(ax) and 'gate not supported (S5)' in ax.get_title(loc='left')
    assert 'Stage 4 vs strongest member * (Stage 3): worse' in ax.get_title(loc='left')
    assert ax.get_xlabel().startswith('AP benefit = AP(Stage 4) - AP(member)')
    assert figures['stage_value'].axes[1].get_xlabel().startswith('loss benefit = loss(member) - loss(Stage 4)')
    assert gate['strongest_ap_member'] == 'stage3' and 'Stage 3 *' in [t.get_text() for t in ax.get_yticklabels()]
    safeguard = recs['step3b']['arbitration_evaluation']['arms']['blackbox']['safeguards']['C']['partial_aurc']
    labels = [figures['predictive'].axes[i].get_xlabel() for i in (0, 1)]
    assert labels[0] == 'AP benefit = AP(candidate) - AP(R)' and labels[1].startswith('loss benefit = loss(R) - loss(')
    ax = figures['predictive'].axes[5]
    assert ((safeguard['increase'],), (1,)) in _points(ax) and not safeguard['passed']
    control = recs['step4b']['reliability_evaluation']['arms']['blackbox']['estimates']['control']['pooled']
    assert ((control['log_loss'],), (1,)) in _points(figures['reliability'].axes[3])
    policy = recs['step4b']['reliability_evaluation']['arms']['glass']['policies']['primary']
    assert ((policy['coverage'],), (policy['retained_risk'],)) in _points(figures['risk_coverage'].axes[1])
    ax = figures['review'].axes[0]
    widths = [p.get_width() for p in ax.patches]
    assert widths[4:8] == [112, 14, 0, 0]                                    # GLASS primary: FP, TP, FN, TN
    losses = [y for _, (y,) in _points(figures['review'].axes[1])]
    assert losses == [policy['counterfactuals']['disabled']['loss'], policy['loss']['c0.25.perfect'],
                      policy['counterfactuals']['auto_reject']['loss']]
    glass = recs['step5b']['exact_freeze']['arms']['glass']
    ax = figures['cut_transfer'].axes[0]
    assert ((glass['transfer']['pool']['cut'],), (2,)) in _points(ax)
    assert ((glass['freeze']['cut'],), (3,)) in _points(ax)
    title = ax.get_title(loc='left')
    assert 'transfer sensitivity failed' in title and 'frozen-policy transfer inconclusive' in title


def test_the_notebook_sections_read_only_through_the_checkpoint_and_carry_no_output():
    cells = json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']
    ids = [c['id'] for c in cells]
    section = cells[ids.index('pr46-checkpoint-design'):ids.index('pr46-freeze') + 1]
    assert [c['id'] for c in section] == [f'pr46-{name}{suffix}' for name in (
        'checkpoint', 'predictive', 'reliability', 'review', 'freeze') for suffix in ('-design', '')]
    code = [''.join(c['source']) for c in section if c['cell_type'] == 'code']
    assert all(c['outputs'] == [] and c['execution_count'] is None for c in section if c['cell_type'] == 'code')
    assert [src.splitlines()[0] for src in code] == [
        '# CELL 34: PR 46 COMMIT 6: AUTHENTICATED CHECKPOINT AND SELECTION MATRIX',
        '# CELL 35: PR 46 STEPS 2B AND 3B: STAGE VALUE AND PREDICTIVE ARBITRATION',
        '# CELL 36: PR 46 STEP 4B: RELIABILITY ESTIMATION AND OPERATING LANDSCAPE',
        '# CELL 37: PR 46 STEP 4B: REVIEW POLICIES',
        '# CELL 38: PR 46 STEP 5B: FREEZE, TRANSFER AND NUMERICAL STABILITY']
    assert 'pr46.read(checkpoint_id)' in code[0] and 'os.environ.get("PR46_CHECKPOINT_RUN")' in code[0]
    assert all(src.splitlines()[1] == 'if PR46:' for src in code[1:])
    assert sum(src.count(f'pr46.{f.__name__}(PR46)') for src in code for f in P.FIGURES) == len(P.FIGURES)
    design = ''.join(''.join(c['source']) for c in section if c['cell_type'] == 'markdown')
    assert P.CHECKPOINT['run'] in design and 'Neither replaces a cascade' in design


def test_the_record_pdf_is_six_pages_from_the_accepted_checkpoint_only(sealed, tmp_path, monkeypatch):
    root, run_id, expected, ev = sealed
    assert ev['record_sha256'] == expected['record_sha256']
    with pytest.raises(ValueError, match='Only the accepted Step 6A checkpoint'):
        P.pdf(ev, tmp_path / P.PDF)                               # a stand-in checkpoint is never rendered as record
    assert not (tmp_path / P.PDF).exists()
    monkeypatch.setattr(P, 'CHECKPOINT', dict(run=run_id, **expected))
    first = P.pdf(ev, tmp_path / P.PDF)
    data = (tmp_path / P.PDF).read_bytes()
    assert first['pages'] == 6 and first['figures'] == [f.__name__ for f in P.FIGURES]
    assert len(re.findall(rb'/Type\s*/Page[^s]', data)) == 6 and b'/CreationDate' not in data
    assert b'/Creator (feature_research.pr46_figures)' in data and run_id.encode() in data
    assert P.pdf(ev, tmp_path / 'again.pdf')['sha256'] == first['sha256']   # the same bytes on every render
