"""PR 46 Commit 6, Step 6B: Training Research tables and figures, read fit-free from the accepted checkpoint.

``read`` authenticates the sealed Step 6A checkpoint against its accepted identity, requires it to be replayed and
verified for both arms, then loads every accepted record it binds through ``pr46_checkpoint.load_records`` (sidecars,
content digests and the record inventory) and requires those records to be the ones the checkpoint recorded. Every
table and figure plots recorded values only: nothing is fitted, replayed or recomputed, and no test row is read.

Scope of every figure: training-side nested out-of-fold evidence, conditional on the frozen Stage 1-3 producers
(inherited F39 dependence); not independent generalization. The selections are experimental research references
under the PR 46 registrations, not cascade architectures: both four-stage cascades stay unchanged.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from feature_research import pr46_checkpoint as C
from feature_research.operating_figures import INK, MUTED, _figure, _style

CHECKPOINT = dict(run='c6_20261208_153446',                       # Step 6A, accepted after Windows execution
                  content_sha256='90bdf02635bc3fc5e371696925e7abbddfd13b605363d25bc46f886f33a84dd9',
                  record_sha256='1dba9b6ad3198be25b4d1550a5b4a49d3e59d912a4a31c3a42275967ce94ce8b')
VERIFIED = 'verified research reference'
SCOPE = ('Training-side nested OOF evidence, conditional on the frozen Stage 1-3 producers (F39); '
         'not independent generalization')
ARM = dict(glass='GLASS', blackbox='OPAQUE')
VERDICT = dict(improved='#00a37a', noninferior='#257de0', comparable='#8a8f98', inconclusive='#b8bcc4',
               worse='#d63031', unavailable='#d0d0d0')
VERDICT['not recall-matched'] = '#b8bcc4'
MEMBERS = dict(stage1='Stage 1', stage2='Stage 2 router score', stage3='Stage 3', c_mean='C_mean (p1 + p3) / 2',
               c_logit='C_logit', c_gate='C_gate (router-gated)')
CANDIDATES = dict(B='B: strongest single member', C='C: anchored fusion', F='F: anchor-only control',
                  A0='A0: fusion without the new evidence')
ESTIMATES = dict(raw='raw score (fit-free)', frozen='frozen Stage 3 probability', pooled='pooled (Step 3B F)',
                 control='control (issued-class calibration)', primary='regions (primary)')
COLORS = dict(native=INK, raw='#9aa0a6', frozen='#6a4ce2', pooled='#00b894', control='#257de0', primary='#f47230')
PDF = 'pr46_c6_figures.pdf'                            # research_logs/pr46/, from the accepted checkpoint only
MARGIN = 0.005                                         # protocol 1.0.1 margin of every registered verdict
SAFEGUARD_PAURC = 0.005                                # Step 3B partial-AURC safeguard: candidate minus R at most


def read(run_id=CHECKPOINT['run'], root=C.ROOT, expected=CHECKPOINT):
    """The authenticated checkpoint and the accepted records it binds; refuses anything else."""
    saved = C.authenticate(run_id, root)
    raw = C.sha256_file(Path(root) / run_id / (C.NAME + '.json'))
    C.require(saved['content_sha256'] == expected['content_sha256'] and raw == expected['record_sha256'],
              f'{run_id} is not the accepted Step 6A checkpoint')
    status = saved['status']
    C.require(status['replayed'] and status['integrity'] == 'passed' and status['findings'] == 'authenticated'
              and not status['unavailable'] and all(h['status'] == VERIFIED for h in saved['handoff'].values()),
              f'{run_id} is not a replayed checkpoint that verified both arms')
    recs, inventory = C.load_records()
    C.require({k: v['records'] for k, v in inventory.items()} == {k: v['records'] for k, v in saved['runs'].items()}
              and {k: v['unbound'] for k, v in inventory.items() if v['unbound']} == saved['pins']['unbound'],
              'The accepted records differ from those the checkpoint bound')
    return dict(run=run_id, record_sha256=raw, checkpoint=saved, records=recs)


# --------------------------------------------------------------------------- tables
def tables(ev):
    """Checkpoint status, the per-arm selection and limitation matrix, the findings and the fit accounting."""
    cp, matrix = ev['checkpoint'], ev['checkpoint']['matrix']
    status = pd.Series(dict(run=ev['run'], content_sha256=cp['content_sha256'], **{k: v for k, v in cp['status'].items()
                       if k != 'unavailable'}, **{f'replay {k}': v['exit'] for k, v in cp['replays'].items()}),
                       name='Step 6A checkpoint')

    def row(arm):
        m = matrix[arm]
        gate, op, tr = m['incremental_value']['stage_value_gate'], m['operating_policy'], m['transfer']
        return {'handoff': cp['handoff'][arm]['status'],
                'existing four-stage cascade': ' -> '.join(s.split(': ', 1)[1]
                                                           for s in m['existing_architecture']['stages']),
                'cascade status': m['existing_architecture']['status'],
                'selected procedure': m['selected_procedure']['architecture'],
                'selection pathway': '; '.join(m['selected_procedure']['pathway']['labels']),
                'role': m['selected_procedure']['role'],
                'operating policy': op['policy'], 'review policy': op['review'] or 'none', 'cut': op['cut'],
                'stage-value gate': f"{gate['status']} ({gate['rule']}; AP {gate['ap_classification']}, "
                                    f"loss {gate['loss_classification']})",
                'transfer sensitivity': tr['sensitivity'], 'exact frozen-policy transfer': tr['exact_frozen_policy'],
                'deployment validated': tr['deployment_validated'],
                'scoring scope': m['scoring_scope']['scope']}
    findings = pd.DataFrame([dict(id=f['id'], holds=f['holds'], statement=f['statement']) for f in cp['findings']])
    fits = pd.DataFrame({ARM[arm]: {step: v if not isinstance(v, dict) else ', '.join(f'{k}={x}' for k, x in v.items())
                                    for step, v in matrix[arm]['accounting']['fits'].items()} for arm in C.ARMS})
    return {'Step 6A checkpoint': status,
            'Selection and limitation matrix': pd.DataFrame({ARM[a]: row(a) for a in C.ARMS}),
            'Commit 6 findings (each evaluated against its record)': findings.set_index('id'),
            'Fit accounting (charged fits; upstream fits are zero)': fits}


def policies(ev):
    """The registered Step 4B review policies: capacity, estimate and what each sent to review."""
    plan = ev['records']['step4b']['reliability_plan']['policies']
    arms = ev['records']['step4b']['reliability_evaluation']['arms']
    out = {}
    for arm in C.ARMS:
        for name, spec in plan[arm].items():
            p = arms[arm]['policies'][name]
            out[(ARM[arm], name)] = dict(capacity=spec['capacity'], estimate=spec['estimate'], reviewed=p['reviewed'],
                                         **{f'sent {k.upper()}': p['sent'][k] for k in ('fp', 'tp', 'fn', 'tn')},
                                         coverage=p['coverage'], effective_recall=p['effective_recall'],
                                         loss=p['loss']['c0.25.perfect'])
    return pd.DataFrame(out).T


def stability(ev):
    """The Step 4A batch-sensitivity trace with the unit of every magnitude (recorded, not a contract check)."""
    s = ev['checkpoint']['numerical_stability']
    rows = [('EBM term contribution', s['terms']['max_abs_difference_log_odds'], s['units']['terms'],
             s['terms']['rows_differing']),
            ('logit(raw probability, full batch) - additive raw score (sample batch)',
             s['cross_batch_max_abs_difference_log_odds'], s['units']['cross_batch'], None),
            ('raw EBM probability', s['probability']['max_abs_difference_raw_probability'], s['units']['probability'],
             s['probability']['rows_differing']),
            *((f'engineered feature {name} ({e["max_ulps"]} ULPs)', e['max_abs_difference'], s['units']['engineered'],
               e['rows']) for name, e in s['engineered']['features'].items()),
            ('calibrated probability', None, s['calibrated_scale'], None)]
    table = pd.DataFrame(rows, columns=['quantity', 'max |difference|', 'unit', 'rows differing']).set_index('quantity')
    table['rows differing'] = table['rows differing'].astype('Int64')
    table.attrs['status'] = f"{s['status']} ({s['rows']} rows; deferred: {s['deferred']})"
    return table


# --------------------------------------------------------------------------- figure helpers
def _interval(ax, y, value, lo, hi, color, width=2.5, marker='o', size=5):
    ax.plot([lo, hi], [y, y], color=color, linewidth=width, solid_capstyle='butt')
    ax.plot([value], [y], marker=marker, color=color, markersize=size, linestyle='none')


def _margins(ax, margin=MARGIN):
    ax.axvline(0, color=INK, linewidth=.8)
    for x in (-margin, margin):
        ax.axvline(x, color=MUTED, linewidth=.7, linestyle=':')


def _labels(ax, labels):
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - .5, -.5)
    ax.grid(False, axis='y')


def _note(fig, text):
    fig.text(0.01, -0.01, text, color=MUTED, fontsize=7.5, ha='left', va='top', wrap=True)


# --------------------------------------------------------------------------- figures
def stage_value(ev):
    """Step 2B: the Stage 4 reference against every upstream member, with the registered gate per arm."""
    sv, gates = ev['records']['step2b']['stage_value']['arms'], ev['records']['step5a']['outer_selection']['arms']
    fig, axes = _figure(2, 2, 'Step 2B stage value: the Stage 4 reference against each upstream member '
                        '(benefit > 0 favours Stage 4; 95% bootstrap intervals; verdicts are Stage 4 vs the member)',
                        width=5.2, height=3.1)
    for r, arm in enumerate(C.ARMS):
        gate, contrasts = gates[arm]['stage_value_gate'], sv[arm]['contrasts']
        strongest = dict(ap=gate['strongest_ap_member'], loss=gate['strongest_loss_member'])
        for c, endpoint in enumerate(('ap', 'loss')):
            ax, labels = axes[r][c], []
            keys = sorted((k for k in contrasts if k.startswith(endpoint + '.')),
                          key=lambda k: list(MEMBERS).index(k.split('.')[1]))
            for y, key in enumerate(keys):
                item, member = contrasts[key], key.split('.', 1)[1]
                base = member.split('.')[0]
                labels.append(MEMBERS[base] + (' *' if member == strongest[endpoint] else ''))
                if 'benefit' not in item:
                    ax.text(0, y, 'unavailable', color=MUTED, fontsize=7.5, ha='center', va='center')
                    continue
                _interval(ax, y, item['benefit'], *item['ci95'], VERDICT[item['classification']],
                          marker='*' if member == strongest[endpoint] else 'o', size=8 if
                          member == strongest[endpoint] else 5)
                ax.annotate(item['classification'], (item['ci95'][1], y), xytext=(4, 0), textcoords='offset points',
                            color=MUTED, fontsize=7, va='center')
            _margins(ax)
            _labels(ax, labels)
            xlabel = ('AP benefit = AP(Stage 4) - AP(member), whole population' if endpoint == 'ap' else
                      'loss benefit = loss(member) - loss(Stage 4), recall-matched cut, c = 0.25')
            title = (f"{ARM[arm]} {endpoint.upper() if endpoint == 'ap' else 'loss'}: gate {gate['status']} "
                     f"({gate['rule']})\nStage 4 vs strongest member * "
                     f"({MEMBERS[strongest[endpoint].split('.')[0]]}): {gate[endpoint + '_classification']}")
            _style(ax, xlabel, None, title)
    reason = sv['glass']['contrasts']['loss.stage2']['reason'].removeprefix('unavailable: ')
    _note(fig, 'Reference: the sealed PR 45 Stage 4 stream (GLASS formula, OPAQUE native Meta). Dotted lines: the '
          f'protocol 1.0.1 margin 0.005. Stage 2 loss is unavailable: {reason}. ' + SCOPE + '.')
    return fig


def predictive(ev):
    """Step 3B: paired family contrasts of the two routes and the partial-AURC safeguard per candidate."""
    arms, family = ev['records']['step3b']['arbitration_evaluation']['arms'], \
        ev['records']['step3b']['arbitration_evaluation']['family']
    fig, axes = _figure(2, 3, f"Step 3B predictive arbitration: each candidate against the PR 45 reference R "
                        f"(family {family['level']:.3%} intervals, m = {family['m']}; both benefits > 0 favour the "
                        f"candidate)", width=4.1, height=2.9)
    for r, arm in enumerate(C.ARMS):
        a = arms[arm]
        for c, endpoint in enumerate(('ap', 'loss')):
            ax, labels = axes[r][c], []
            for y, route in enumerate(('A', 'B')):
                item = a['contrasts'][f'{route}.{endpoint}']
                labels.append(f"route {route}: {item['candidate']} vs R\n"
                              f"({'qualifies' if a['routes'][route]['qualifies'] else 'does not qualify'})")
                _interval(ax, y, item['benefit'], *item['family']['interval'], VERDICT[item['family']['verdict']])
                ax.annotate(item['family']['verdict'], (item['family']['interval'][1], y), xytext=(4, 0),
                            textcoords='offset points', color=MUTED, fontsize=7, va='center')
            _margins(ax)
            _labels(ax, labels)
            _style(ax, 'AP benefit = AP(candidate) - AP(R)' if endpoint == 'ap' else
                   'loss benefit = loss(R) - loss(candidate)\nrecall-matched, c = 0.25', None,
                   f"{ARM[arm]} {endpoint.upper() if endpoint == 'ap' else 'loss'} (> 0 favours the candidate)")
        ax, names = axes[r][2], list(a['safeguards'])
        for y, name in enumerate(names):
            p = a['safeguards'][name]['partial_aurc']
            color = VERDICT['improved'] if p['passed'] else VERDICT['worse']
            ax.plot(p['fold'], [y] * len(p['fold']), 'o', color=color, alpha=.35, markersize=3.5)
            ax.plot([p['increase']], [y], 'D', color=color, markersize=6)
            ax.annotate('passed' if p['passed'] else 'failed', (max(p['fold'] + [p['increase']]), y), xytext=(4, 0),
                        textcoords='offset points', color=MUTED, fontsize=7, va='center')
        ax.axvline(SAFEGUARD_PAURC, color=VERDICT['worse'], linewidth=.8, linestyle='--')
        ax.axvline(0, color=INK, linewidth=.8)
        _labels(ax, [CANDIDATES[n] for n in names])
        _style(ax, 'partial AURC(candidate) - partial AURC(R)\n(pooled; dots: folds; > 0 is worse)', None,
               f'{ARM[arm]} partial-AURC safeguard (limit +{SAFEGUARD_PAURC}, dashed)')
    _note(fig, 'Verdicts (protocol 1.0.1): improved needs a lower bound above +0.005 and a pooled benefit above the '
          'fold SD; noninferior needs a lower bound of at least -0.005 (dotted lines). A failed safeguard bars a '
          'candidate whatever its contrasts. ' + SCOPE + '.')
    return fig


def reliability(ev):
    """Step 4B: quality of each estimate of a decision's error probability q (estimation, not review)."""
    arms = ev['records']['step4b']['reliability_evaluation']['arms']
    fig, axes = _figure(2, 3, 'Step 4B reliability estimation: pooled outer quality of each estimate of the '
                        'probability q that an issued decision is wrong (estimation, not operational review)',
                        width=4.0, height=2.8)
    for r, arm in enumerate(C.ARMS):
        estimates = arms[arm]['estimates']
        names = list(ESTIMATES)
        names = [n for n in names if n in estimates]
        for c, measure in enumerate(('log_loss', 'ece')):
            ax = axes[r][c]
            for y, name in enumerate(names):
                p = estimates[name]['pooled']
                _interval(ax, y, p[measure], *p['intervals'][measure], COLORS[name])
                ax.annotate(f'{p[measure]:.4f}', (p['intervals'][measure][1], y), xytext=(4, 0),
                            textcoords='offset points', color=MUTED, fontsize=7, va='center')
            _labels(ax, [ESTIMATES[n] for n in names])
            ax.set_xlim(left=0)
            _style(ax, 'log loss of q (lower is better)' if measure == 'log_loss' else
                   'ECE of q, 10 bins (lower is better)', None,
                   f"{ARM[arm]} {'log loss' if measure == 'log_loss' else 'ECE'}")
        ax = axes[r][2]
        for name in ('raw', 'control', 'primary'):
            if name not in estimates:
                continue
            bins = [b for b in estimates[name]['pooled']['reliability'] if b['rows']]
            ax.plot([b['predicted'] for b in bins], [b['observed'] for b in bins], 'o-', color=COLORS[name],
                    markersize=3.5, linewidth=1, label=ESTIMATES[name])
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=.8, linestyle=':')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7, frameon=False)
        _style(ax, 'mean predicted q', 'observed error rate', f'{ARM[arm]} reliability diagram (pooled bins)')
    _note(fig, 'Intervals: 95% bootstrap. Better estimation of q does not by itself make deferral valuable: see the '
          'review composition figure. ' + SCOPE + '.')
    return fig


def risk_coverage(ev):
    """Step 4B: risk-coverage of the native and estimate orderings with the locked review-policy points."""
    arms = ev['records']['step4b']['reliability_evaluation']['arms']
    fig, axes = _figure(2, 2, 'Step 4B operating landscape: retained risk (FP + 2 FN) / retained rows of each '
                        'ordering at locked fitting-local coverage prescriptions', width=5.0, height=3.0)
    for r, arm in enumerate(C.ARMS):
        a = arms[arm]
        land, n = a['landscape'], a['landscape']['grids']['historical']
        for c, (lo, hi) in enumerate(((0, n), (n, len(land['grid'])))):
            ax = axes[r][c]
            for name in (n for n in ('native', 'raw', 'control', 'primary') if n in land['orderings']):
                o = land['orderings'][name]
                x = np.asarray(o['coverage']['evaluation']['pooled'][lo:hi], float)
                y = np.asarray([np.nan if v is None else v for v in o['risk'][lo:hi]], float)
                diagnostic = np.asarray(land['diagnostic'][lo:hi], bool)
                label = 'native |score - cut| (same calls)' if name == 'native' else ESTIMATES[name]
                ax.plot(np.where(diagnostic, np.nan, x), y, color=COLORS[name], linewidth=1.2, label=label,
                        linestyle='--' if name == 'native' else '-')
                if diagnostic.any():
                    ax.plot(np.where(diagnostic, x, np.nan), y, color=COLORS[name], linewidth=.8, linestyle=':')
            if c == 1:
                for name, p in a['policies'].items():
                    ax.plot([p['coverage']], [p['retained_risk']], marker=dict(primary='D', sensitivity='s',
                            control='^')[name], color=INK, markerfacecolor='white' if name == 'sensitivity' else INK,
                            linestyle='none', markersize=6, label=f"locked {name} policy ({p['reviewed']} reviewed)")
            ax.legend(fontsize=6.5, frameon=False)
            span = 'coverage 0.10-1 (dotted: g < 0.5, diagnostic only)' if c == 0 else 'high coverage 0.97-1'
            _style(ax, 'achieved coverage (pooled outer)', 'retained risk', f'{ARM[arm]}: {span}')
    _note(fig, 'Every curve point is a fitting-local tie-preserving lock applied unchanged to outer rows (no point '
          'is selected on outer rows). Lower is better. The estimate orderings rank calls by q; the native ordering '
          'by distance from the cut. ' + SCOPE + '.')
    return fig


def review(ev):
    """Step 4B: what each review policy sent, its losses against automatic rejection, and the review contrasts."""
    e = ev['records']['step4b']['reliability_evaluation']
    plan, arms = ev['records']['step4b']['reliability_plan']['policies'], e['arms']
    fig, axes = _figure(1, 3, 'Step 4B review policies: no policy was promoted; GLASS review failed deferral value '
                        'and OPAQUE deferred no row', width=4.4, height=3.2)
    ax, labels, y = axes[0][0], [], 0
    parts = (('fp', 'false positive', '#d63031'), ('tp', 'true positive', '#00a37a'),
             ('fn', 'false negative', '#fdcb6e'), ('tn', 'true negative', '#74b9ff'))
    for arm in C.ARMS:
        for name, spec in plan[arm].items():
            p, left = arms[arm]['policies'][name], 0
            for key, label, color in parts:
                ax.barh(y, p['sent'][key], left=left, color=color, label=label if y == 0 else None)
                left += p['sent'][key]
            ax.annotate(f"{p['reviewed']} reviewed", (left, y), xytext=(4, 0), textcoords='offset points',
                        color=MUTED, fontsize=7, va='center')
            labels.append(f"{ARM[arm]} {name} ({spec['capacity']}, {spec['estimate']})")
            y += 1
    _labels(ax, labels)
    ax.set_xlim(0, 1.3 * max(arms[a]['policies'][n]['reviewed'] for a in C.ARMS for n in plan[a]))
    ax.legend(fontsize=7, frameon=False, loc='lower right')
    _style(ax, 'rows sent to review, by true outcome of the issued call', None, 'Composition of reviewed rows')
    ax = axes[0][1]
    p = arms['glass']['policies']['primary']
    bars = [('review disabled\n(full coverage)', p['counterfactuals']['disabled']['loss']),
            ('perfect\nreview', p['loss']['c0.25.perfect']),
            ('auto-reject\nsame rows', p['counterfactuals']['auto_reject']['loss'])]
    for x, (label, value) in enumerate(bars):
        ax.plot([x], [value], 'o', color=(INK, VERDICT['noninferior'], VERDICT['improved'])[x], markersize=7)
        ax.annotate(f'{value:.5f}', (x, value), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=7.5,
                    color=INK)
    ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=7.5)
    values = [b[1] for b in bars]
    pad = (max(values) - min(values)) * .6
    ax.set_ylim(min(values) - pad, max(values) + pad)
    ax.set_xlim(-.6, len(bars) - .4)
    _style(ax, None, 'loss per row (FP 1, FN 2, review 0.25)', f"GLASS primary policy: {p['reviewed']} rows "
           f"(deferral value {'passed' if arms['glass']['safeguards']['deferral_value']['passed'] else 'failed'})")
    ax, rows = axes[0][2], [(a, k) for a in C.ARMS for k in arms[a]['contrasts']]
    for y, (arm, key) in enumerate(rows):
        item = arms[arm]['contrasts'][key]
        _interval(ax, y, item['benefit'], *item['family']['interval'], VERDICT[item['family']['verdict']])
        ax.annotate(item['family']['verdict'] + (f" ({item['role']}, blocked)" if item['role'] == 'companion' else ''),
                    (item['family']['interval'][1], y), xytext=(4, 0), textcoords='offset points', color=MUTED,
                    fontsize=7, va='center')
    _margins(ax)
    _labels(ax, [k for _, k in rows])
    _style(ax, f"loss benefit per row (family {e['family']['level']:.2%} intervals)", None,
           'Review and reliability contrasts')
    _note(fig, 'Perfect review is a theoretical ceiling, not an assumed reviewer. A companion contrast is reported '
          'but blocked because its predecessor slot did not pass. ' + SCOPE + '.')
    return fig


def _strip(ax, rows, colors):
    """One row of values per label; a value shared by several entries is labelled with its multiplicity."""
    for y, (_, values) in enumerate(rows):
        single = len(values) == 1
        ax.plot(values, [y] * len(values), 'D' if single else 'o', color=colors[y], markersize=7 if single else 5)
        for value in sorted(set(values)):
            if values.count(value) > 1:
                ax.annotate(f'x{values.count(value)}', (value, y), xytext=(0, 6), textcoords='offset points',
                            ha='center', fontsize=7, color=MUTED)
    _labels(ax, [label for label, _ in rows])


def cut_transfer(ev):
    """Step 5B: nested, transfer-replica, pool and frozen cuts with the transfer dispositions."""
    arms = ev['records']['step5b']['exact_freeze']['arms']
    fig, axes = _figure(1, 2, 'Step 5B freeze: full-coverage operating points and transfer (the registered '
                        'transfer allocations are spent and may not be reused)', width=5.6, height=3.4)
    g, ax = arms['glass'], axes[0][0]
    _strip(ax, [('nested outer partitions', g['nested_cuts']),
                ('transfer replicas (local)', [x['cut'] for x in g['transfer']['local']]),
                ('transfer pool', [g['transfer']['pool']['cut']]),
                ('frozen artifact (all training OOF)', [g['freeze']['cut']])], (MUTED, MUTED, '#257de0', INK))
    ax.axvline(g['freeze']['cut'], color=INK, linewidth=.7, linestyle=':')
    _style(ax, 'classification cut on the raw EBM B score', None,
           f"GLASS: transfer sensitivity {g['transfer']['status']}\nexact frozen-policy transfer "
           f"{g['exact_artifact_transfer']}\n(pool cut {g['transfer']['pool']['cut']:.5f} != frozen cut "
           f"{g['freeze']['cut']:.5f})")
    b, ax = arms['blackbox'], axes[0][1]
    scope, spec = b['transfer']['scope'], b['freeze']['selection']['specification']
    _strip(ax, [('nested outer partitions', scope['nested_choices']), ('transfer pool', [scope['pool_choice']]),
                ('frozen PR 45 artifact', [spec['chosen']])], (MUTED, '#257de0', INK))
    ax.set_xticks(range(len(spec['objective']['f2_at_0_5'])))
    _style(ax, f"registered Meta-XGBoost proposal chosen (cut {b['freeze']['cut']} everywhere)", None,
           f"OPAQUE: transfer {b['transfer']['status']}\n({scope['reason'].lower()})\nexact frozen-policy "
           f"transfer {b['exact_artifact_transfer']}")
    _note(fig, 'GLASS: the registered transfer sensitivity failed; separately, the final frozen cut differs from the '
          'tested pool cut, so exact frozen-policy transfer is inconclusive. Both arms are executable on '
          'caller-aligned upstream outputs from a training-side fixture; neither is deployment-validated. '
          + SCOPE + '.')
    return fig


FIGURES = (stage_value, predictive, reliability, risk_coverage, review, cut_transfer)


def all_figures(ev):
    return [(f.__name__, f(ev)) for f in FIGURES]


def pdf(ev, path):
    """The six figures, one page each, with their provenance; only from the accepted Step 6A checkpoint."""
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt
    C.require(ev['run'] == CHECKPOINT['run'] and ev['record_sha256'] == CHECKPOINT['record_sha256'] and
              ev['checkpoint']['content_sha256'] == CHECKPOINT['content_sha256'],
              'Only the accepted Step 6A checkpoint is rendered as record figures')
    source = (f"Source: Step 6A checkpoint {ev['run']} (content SHA-256 {CHECKPOINT['content_sha256']}; record "
              f"SHA-256 {CHECKPOINT['record_sha256']}) and the accepted records it binds, authenticated by "
              f"pr46_checkpoint.load_records; rendered by feature_research.pr46_figures.")
    metadata = dict(Title='PR 46 Commit 6 research figures', Subject=source, Creator='feature_research.pr46_figures',
                    CreationDate=None)
    names = []
    with PdfPages(path, metadata=metadata) as out:
        for name, fig in all_figures(ev):
            note = next(t for t in fig.texts if SCOPE in t.get_text())
            note.set_text(note.get_text() + '\n' + source)
            out.savefig(fig, bbox_inches='tight')
            plt.close(fig)
            names.append(name)
    return dict(pages=len(names), figures=names, sha256=C.sha256_file(path))
