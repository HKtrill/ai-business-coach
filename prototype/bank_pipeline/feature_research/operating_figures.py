"""PR45 Commit 4 extension figures, read fit-free from an authenticated operating landscape.

Every figure says which scope it shows. Curves are exploratory: pooled outer predictions with cuts chosen
on those rows. Markers are locked operating points: fitting-local locks applied once to outer rows.
"""
import numpy as np

from feature_research.arbiter_landscape import BINS, CANDIDATES, CROSSOVER, REFERENCE, measures

INK, MUTED, GRID, SHADE = '#191919', '#666666', '#e6e6e6', '#f3f3f3'
COLOR = dict(formula='#257de0', normalized='#6a4ce2', linear='#f47230', meta='#00b894')
DASH = {name: '-' if name in CROSSOVER else (0, (5, 2)) for name in COLOR}
LABEL = dict(formula='Original formula', normalized='Normalized formula', linear='Linear Arbiter', meta='Searched Meta')
KIND = dict(registered='#257de0', margin='#f47230', probability='#f47230', rank='#00b894')
KIND_LABEL = dict(registered='registered', margin='margin distance', probability='issued-class probability',
                  rank='within-class rank')
POINTS = dict(full_coverage=('o', 'Full coverage (registered decision)'),
              commit4_selected=('*', 'Commit 4 selected'),
              pr39_rule=('^', 'PR 39 rule replayed'),
              complete_registered=('D', 'Complete registered search'),
              reference_recall=('P', 'Reference-recall anchor'),
              safeguard_aligned=('s', 'Safeguard-aligned'))
EXPLORATORY = 'curves: pooled outer, exploratory cuts; markers: locked inner cuts on outer rows'


def _style(ax, xlabel=None, ylabel=None, title=None):
    ax.grid(True, color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_xlabel(xlabel or '', color=INK, fontsize=9)
    ax.set_ylabel(ylabel or '', color=INK, fontsize=9)
    if title:
        ax.set_title(title, color=INK, fontsize=10, loc='left')


def _figure(rows, cols, title, width=3.6, height=2.9, **kw):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(rows, cols, figsize=(width*cols, height*rows), squeeze=False, layout='constrained', **kw)
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha='left')
    return fig, axes


def curve(record, arrays, key, kind='registered', scope='outer'):
    """Metrics along the exhaustive exploratory curve, from the empty set to full coverage."""
    counts = arrays[f'{scope}.{key}.{kind}.counts'].astype(float)
    tp, fp, fn, tn = counts[-1]
    m = measures(counts, tp+fn, fp+tn, tp+tn)
    m['cut'], m['counts'] = arrays[f'{scope}.{key}.{kind}.cuts'], counts
    m['loss'] = m['loss_0.25']
    m['feasible'] = feasible(record['streams'][key], counts, tp+fn, fp+tn)
    return m


def locked(arrays, key, kind='registered'):
    counts = arrays[f'locked.{key}.{kind}.counts'].astype(float)
    m = measures(counts, *_classes(counts))
    m['loss'] = m['loss_0.25']
    return m


def _classes(counts):
    tp, fp, fn, tn = counts[-1]
    return tp + fn, fp + tn


def feasible(stream, counts, pos, neg):
    """Pooled registered absolute floors, own-recall guard and, for challengers, the comparative safeguards."""
    tp, fp, fn, tn = np.moveaxis(np.asarray(counts, float), -1, 0)
    kept = tp + fp + fn + tn
    ok = (2*kept >= pos + neg) & (tp + fn >= max(20, .5*pos)) & (fp + tn >= max(20, .5*neg))
    ok &= tp/pos >= stream['own_full_effective_recall'] - .02
    ref = stream.get('safeguard_reference')
    if ref:
        ok &= ((tp + fn)/pos >= ref['positive_retention'] - .02) & ((fp + tn)/neg >= ref['negative_retention'] - .02)
        ok &= tp/pos >= ref['effective_recall'] - .02
    return ok


def _line(ax, x, y, ok, color, dash, label):
    ax.plot(x, y, color=color, linestyle=dash, linewidth=1.2, alpha=.3)
    ax.plot(x, np.where(ok, y, np.nan), color=color, linestyle=dash, linewidth=2, label=label)


def _points(ax, stream, xkey, ykey, color, names=POINTS):
    for name, (marker, _) in names.items():
        p = stream['points'].get(name)
        if p is None or p['pooled'].get(ykey) is None:
            continue
        ax.plot(p['pooled'][xkey], p['pooled'][ykey], marker=marker, markersize=12 if marker == '*' else 8, color=color,
                markeredgecolor='white', markeredgewidth=1.5, linestyle='none', zorder=5)


def _marker_legend(fig, note, names=()):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOR[n], linestyle=DASH[n], linewidth=2, label=LABEL[n]) for n in names]
    handles += [Line2D([], [], marker=m, color=MUTED, linestyle='none', markersize=7, label=text)
                for m, text in POINTS.values()]
    handles += [Line2D([], [], color=MUTED, linewidth=2, label='meets registered safeguards'),
                Line2D([], [], color=MUTED, linewidth=1.2, alpha=.3, label='excluded by registered safeguards')]
    fig.legend(handles=handles, loc='outside lower center', ncol=4, fontsize=8, frameon=False, title=note,
               title_fontsize=7)


def _floor(ax):
    ax.axvspan(0, .5, color=SHADE, zorder=0)
    ax.text(.25, .02, 'below the 0.50\ncoverage floor', transform=ax.get_xaxis_transform(), ha='center',
            va='bottom', fontsize=7, color=MUTED)


def _arms(record):
    return [(arm, [n for n in CANDIDATES[arm] if 'points' in record['streams'].get(f'{arm}.{n}', {})])
            for arm in ('glass', 'blackbox')]


# ----------------------------------------------------------------------------- 1-3: against the threshold
def by_threshold(record, arrays, metrics=('accuracy',), ylabel='Accuracy (retained rows)', title=None):
    """Registered confidence construction: metric against the numeric abstention threshold."""
    arms = _arms(record)
    fig, axes = _figure(2, max(len(v) for _, v in arms), title or f'{ylabel} versus abstention threshold')
    colors = ('#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2')
    for r, (arm, names) in enumerate(arms):
        for c, name in enumerate(names):
            ax, key = axes[r, c], f'{arm}.{name}'
            m = curve(record, arrays, key)
            x = np.where(np.isfinite(m['cut']), m['cut'], np.nan)
            for i, metric in enumerate(metrics):
                color = COLOR[name] if len(metrics) == 1 else colors[i]
                _line(ax, x, m[metric], m['feasible'], color, '-', metric.replace('_', ' ') if r == c == 0 else None)
            below = x[m['coverage'] < .5]
            if np.isfinite(below).any():
                ax.axvspan(np.nanmax(x[m['coverage'] >= .5]), np.nanmax(x), color=SHADE, zorder=0)
            stream = record['streams'][key]
            for lock in stream['points'].get('commit4_selected', {}).get('locks', []):
                if lock and lock['cut'] > 0 and lock['confidence'] in ('winning vote', 'class-cut distance') and \
                        lock['class_cut'] in (None, *stream['registered_threshold']):
                    ax.axvline(lock['cut'], color=MUTED, linewidth=1)
            for cut in stream['points'].get('pr39_rule', {}).get('cuts', []):
                ax.axvline(cut, color=MUTED, linewidth=1, linestyle=(0, (1, 2)))
            unit = 'winning vote' if name in ('formula', 'normalized') else \
                f"|score - {stream['registered_threshold'][0]:.3g}|"
            _style(ax, f'Abstention threshold ({unit})', ylabel if c == 0 else None, f'{arm}: {LABEL[name]}')
        for c in range(len(names), axes.shape[1]):
            axes[r, c].set_visible(False)
    note = ('Exploratory pooled outer curves; bold where the registered safeguards hold. Shaded: coverage below '
            '0.50; metrics are undefined at zero coverage, where each curve ends. Solid ticks: Commit 4 locked cuts; '
            'dotted: PR 39 rule cuts.')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncol=max(1, len(metrics)),
               fontsize=8, frameon=False, title=note, title_fontsize=7)
    return fig


def accuracy_by_threshold(record, arrays):
    return by_threshold(record, arrays)


def coverage_by_threshold(record, arrays):
    return by_threshold(record, arrays, ('coverage',), 'Coverage')


def classification_by_threshold(record, arrays):
    return by_threshold(record, arrays, ('precision', 'recall', 'effective_recall', 'f1', 'f2'), 'Metric value',
                        'Precision, recall, effective recall, F1 and F2 versus abstention threshold')


# ----------------------------------------------------------------------------- 4-6: against coverage
def by_coverage(record, arrays, metrics=('accuracy',), labels=('Accuracy (retained rows)',), title=None):
    arms = _arms(record)
    fig, axes = _figure(len(metrics), 2, title or f'{labels[0]} versus coverage', width=5, height=3.4)
    for r, (metric, label) in enumerate(zip(metrics, labels)):
        for c, (arm, names) in enumerate(arms):
            ax = axes[r, c]
            _floor(ax)
            for name in names:
                key = f'{arm}.{name}'
                m = curve(record, arrays, key)
                _line(ax, m['coverage'], m[metric], m['feasible'], COLOR[name], DASH[name], LABEL[name])
                _points(ax, record['streams'][key], 'coverage', 'loss' if metric == 'loss' else metric, COLOR[name])
            ax.set_xlim(0, 1.01)
            _style(ax, 'Coverage', label, f'{arm} upstream')
    _marker_legend(fig, EXPLORATORY + '. Registered confidence constructions.', CANDIDATES['glass'])
    return fig


def accuracy_by_coverage(record, arrays):
    return by_coverage(record, arrays)


def precision_recall_by_coverage(record, arrays):
    return by_coverage(record, arrays, ('precision', 'recall', 'effective_recall'),
                       ('Precision (retained)', 'Recall (retained)', 'Effective recall (all positives)'),
                       'Precision, retained recall and effective recall versus coverage')


def loss_by_coverage(record, arrays):
    return by_coverage(record, arrays, ('loss',), ('Whole-system loss (review cost 0.25)',))


# ----------------------------------------------------------------------------- 7-8: per construction
def _per_construction(record, arrays, title, draw, ylabel):
    arms = _arms(record)
    fig, axes = _figure(2, max(len(v) for _, v in arms), title)
    for r, (arm, names) in enumerate(arms):
        for c, name in enumerate(names):
            key, ax = f'{arm}.{name}', axes[r, c]
            for kind in record['streams'][key]['constructions']:
                draw(ax, curve(record, arrays, key, kind), KIND[kind], KIND_LABEL[kind])
            _style(ax, 'Coverage' if 'Risk' in title else 'Abstention rate', ylabel if c == 0 else None,
                   f'{arm}: {LABEL[name]}')
            if r == c == 0:
                ax.legend(fontsize=7, frameon=False)
        for c in range(len(names), axes.shape[1]):
            axes[r, c].set_visible(False)
    return fig


def deferred_outcomes(record, arrays):
    """Correct and incorrect decisions deferred, as shares of all rows, with the random-deferral reference."""
    def draw(ax, m, color, label):
        rate = 1 - m['coverage']
        ax.plot(rate, m['wrong_deferred']/ (m['wrong_deferred'][0] + m['correct_deferred'][0]), color=color,
                linewidth=2, label=f'{label}: incorrect')
        ax.plot(rate, m['correct_deferred']/(m['wrong_deferred'][0] + m['correct_deferred'][0]), color=color,
                linewidth=1.2, linestyle=(0, (5, 2)), label=f'{label}: correct')
        if label == 'registered':
            share = m['wrong_deferred'][0]/(m['wrong_deferred'][0] + m['correct_deferred'][0])
            ax.plot([0, 1], [0, share], color=MUTED, linewidth=1, linestyle=(0, (1, 2)), label='random: incorrect')
            ax.plot([0, 1], [0, 1-share], color=MUTED, linewidth=1, linestyle=(0, (1, 2)))
    fig = _per_construction(record, arrays, 'Correct versus incorrect decisions deferred as abstention increases',
                            draw, 'Share of all rows deferred')
    fig.text(.01, -.01, 'Exploratory pooled outer curves. Solid: incorrect decisions deferred; dashed: correct '
             'decisions deferred; dotted: the expectation under random deferral.', fontsize=7, color=MUTED)
    return fig


def risk_coverage(record, arrays):
    """Registered-cost risk (FP + 2 FN) / retained against coverage, with the oracle ordering."""
    def draw(ax, m, color, label):
        ax.plot(m['coverage'], m['risk'], color=color, linewidth=2, label=label)
        if label == 'registered':
            tp, fp, fn, tn = m['counts'][-1]
            rows, right = tp + fp + fn + tn, tp + tn
            k = np.linspace(1, rows, 400)
            risk = np.where(k <= right, 0, np.where(k <= right + fp, k - right, fp + 2*(k - right - fp)))/k
            ax.plot(k/rows, risk, color=MUTED, linewidth=1, linestyle=(0, (1, 2)), label='oracle (errors first)')
    fig = _per_construction(record, arrays, 'Risk–coverage curves by confidence construction', draw,
                            'Risk (FP + 2 FN) / retained')
    for ax in fig.axes:
        if ax.get_visible():
            _floor(ax)
            ax.set_xlim(0, 1.01)
    fig.text(.01, -.01, 'Exploratory pooled outer curves. A useful confidence lowers risk as coverage falls; a '
             'rising curve defers correct decisions first.', fontsize=7, color=MUTED)
    return fig


# ----------------------------------------------------------------------------- 9: joint heatmaps
def heatmap(record, arrays, key, kind='distance',
            metrics=(('accuracy', 'Accuracy', 'Blues'), ('coverage', 'Coverage', 'Blues'),
                     ('effective_recall', 'Effective recall', 'Blues'), ('loss_0.25', 'Loss (cost 0.25)', 'Oranges'))):
    """Classification threshold x abstention threshold for one stream and confidence construction."""
    stream = record['streams'][key]
    t, levels = arrays[f'heatmap.{key}.{kind}.thresholds'], arrays[f'heatmap.{key}.{kind}.levels']
    counts = arrays[f'heatmap.{key}.{kind}.counts'].astype(float)
    tp, fp, fn, tn = counts[0, 0]
    pos, neg = tp + fn, fp + tn
    m = measures(counts, pos, neg)
    ok = feasible(stream, counts, pos, neg)
    x, yy = np.arange(len(t)), np.arange(len(levels))
    level = lambda v: np.interp(v, levels, yy)
    fig, axes = _figure(1, len(metrics), f'{key}: classification threshold x abstention threshold ({kind})',
                        width=3.6, height=3.3)
    for ax, (metric, label, cmap) in zip(axes[0], metrics):
        image = ax.pcolormesh(x, yy, m[metric].T, cmap=cmap, shading='nearest', rasterized=True)
        fig.colorbar(image, ax=ax, shrink=.85).ax.tick_params(labelsize=7, colors=MUTED)
        ax.contour(x, yy, m['coverage'].T, levels=[.5], colors=INK, linewidths=1)
        if ok.any():
            ax.contour(x, yy, ok.T.astype(float), levels=[.5], colors='#ec4647', linewidths=1.2)
        ticks = np.linspace(0, len(t) - 1, 5).round().astype(int)
        ax.set_xticks(ticks, [f'{t[i]:.3g}' for i in ticks])
        ticks = np.linspace(0, len(levels) - 1, 6).round().astype(int)
        ax.set_yticks(ticks, [f'{levels[i]:.3g}' for i in ticks])
        native = stream['registered_threshold'][0]
        ax.plot(np.interp(native, t, x), 0, marker='o', markersize=8, color=INK, markeredgecolor='white',
                clip_on=False, zorder=5)
        for rule, marker in (('complete_registered', 'D'), ('safeguard_aligned', 's')):
            for pol in stream['points'].get(rule, {}).get('policies', []):
                if kind == 'distance' and pol['upper'] is not None and pol['lower'] is not None and not pol['full']:
                    ax.plot(np.interp((pol['upper'] + pol['lower'])/2, t, x), level((pol['upper'] - pol['lower'])/2),
                            marker=marker, markersize=7, color=INK, markeredgecolor='white', zorder=5)
                elif pol['class_threshold'] is not None and pol['full']:
                    ax.plot(np.interp(pol['class_threshold'], t, x), 0, marker=marker, markersize=7, color=INK,
                            markeredgecolor='white', clip_on=False, zorder=5)
        _style(ax, 'Classification threshold (score quantile grid)',
               'Abstention threshold (quantile grid)' if metric == 'accuracy' else None, label)
        ax.grid(False)
    fig.text(.01, -.04, 'Exploratory pooled outer rows. Black contour: coverage 0.50. Red contour: boundary of the '
             'region meeting the registered safeguards. Circle: registered threshold; diamonds and squares: locked '
             'complete-search and safeguard-aligned points per partition. Empty cells: zero coverage.',
             fontsize=7, color=MUTED)
    return fig


# ----------------------------------------------------------------------------- 10: Pareto frontiers
def frontier(arrays, key, objective, vote=False):
    """Best value attainable at each bin or beyond: the Pareto frontier on the common bin grid."""
    counts = arrays[f'family.{key}.vote.{objective}.counts' if vote else f'frontier.{key}.{objective}.counts']
    counts = counts.astype(float)
    tp, fp, fn, tn = arrays[f'outer.{key}.registered.counts'][-1].astype(float)
    ok = counts[:, 0] >= 0
    m = measures(np.where(ok[:, None], counts, 0), tp + fn, fp + tn)
    accuracy = objective.startswith('coverage_errors')
    value = np.where(ok, m['accuracy'] if accuracy else m['loss_0.25'], np.nan)
    best = (np.fmax if accuracy else np.fmin).accumulate(value[::-1])[::-1]
    return np.arange(len(counts))/BINS, np.where(np.isfinite(best), best, np.nan)


def pareto(record, arrays):
    """Exact two-cut frontiers: every class threshold with every score-monotone abstention threshold."""
    arms = _arms(record)
    fig, axes = _figure(4, 2, 'Pareto frontiers of attainable operating points (exact joint search)', width=5,
                        height=3.1)
    panels = (('recall_loss', 'effective_recall', 'loss', 'Effective recall', 'Least loss at this recall or more'),
              ('recall_loss', 'effective_recall', None, 'Effective recall', 'Loss minus reference frontier'),
              ('coverage_errors', 'coverage', 'accuracy', 'Coverage', 'Best accuracy at this coverage or more'),
              ('coverage_loss', 'coverage', 'loss', 'Coverage', 'Least loss at this coverage or more'))
    for r, (objective, xkey, ykey, xlabel, ylabel) in enumerate(panels):
        for c, (arm, names) in enumerate(arms):
            ax = axes[r, c]
            reference = frontier(arrays, f'{arm}.{REFERENCE[arm]}', objective)[1]
            for name in names:
                key = f'{arm}.{name}'
                x, y = frontier(arrays, key, objective)
                ax.plot(x, y if ykey else y - reference, color=COLOR[name], linestyle=DASH[name], linewidth=2,
                        label=LABEL[name])
                if f'family.{key}.vote.{objective}.counts' in arrays and ykey:
                    ax.plot(*frontier(arrays, key, objective, vote=True), color=COLOR[name], linewidth=1,
                            linestyle=(0, (1, 1.5)), label=f'{LABEL[name]}: winning-vote family')
                if ykey:
                    _points(ax, record['streams'][key], xkey, ykey, COLOR[name])
            if xkey == 'effective_recall':
                ref = record['streams'][f'{arm}.{REFERENCE[arm]}']['points']['commit4_selected']['pooled']
                ax.axvline(ref['effective_recall'] - .02, color=MUTED, linewidth=1)
                ax.text(ref['effective_recall'] - .02, .98, ' reference recall - 0.02', rotation=90, va='top',
                        fontsize=7, color=MUTED, transform=ax.get_xaxis_transform())
                ax.set_xlim(.3, .85)
                if ykey is None:
                    ax.axhline(0, color=MUTED, linewidth=1)
                    ax.set_ylim(-.03, .03)
                else:
                    ax.set_ylim(.12, .4)
            else:
                ax.axvspan(.45, .5, color=SHADE, zorder=0)
                ax.set_xlim(.45, 1.005)
            _style(ax, xlabel, ylabel, f'{arm} upstream')
            if r == 0:
                ax.legend(fontsize=7, frameon=False, loc='upper left')
    _marker_legend(fig, f'Lines: exact frontiers over all attainable (accept-above, reject-below) pairs on pooled outer '
                        f'rows ({BINS} bins), registered absolute floors per fold; exploratory. Dotted: the formulas\' '
                        'winning-vote family (exhaustive). Markers: locked nested points. Shaded: below the 0.50 floor.')
    return fig


# ----------------------------------------------------------------------------- tables
def percent_table(record, arrays, key, kind='registered', scope='locked'):
    """1-pp prescriptions: prescribed versus realized coverage, numeric cuts and metrics (locked or exploratory)."""
    import pandas as pd
    if scope == 'locked':
        counts, cuts = arrays[f'locked.{key}.{kind}.counts'], arrays[f'locked.{key}.{kind}.cuts'].T
    else:
        counts, cuts = arrays[f'outer.{key}.{kind}.prescribed_counts'], arrays[f'outer.{key}.{kind}.prescribed_cuts']
    tp, fp, fn, tn = arrays[f'outer.{key}.{kind}.counts'][-1].astype(float)
    m = measures(counts.astype(float), tp + fn, fp + tn, tp + tn)
    frame = pd.DataFrame({k: m[k] for k in ('coverage', 'accuracy', 'precision', 'recall', 'effective_recall', 'f1',
                                            'f2', 'positive_retention', 'negative_retention', 'correct_deferred',
                                            'wrong_deferred', 'loss_0.1', 'loss_0.25', 'loss_0.5')},
                         index=pd.Index(np.arange(1, 101)/100, name='prescribed'))
    if scope == 'locked':
        frame['fold_coverage_min'] = arrays[f'locked.{key}.{kind}.fold_coverage'].min(axis=0)
        frame['fold_coverage_max'] = arrays[f'locked.{key}.{kind}.fold_coverage'].max(axis=0)
        frame['cuts'] = [tuple(np.round(c, 6)) for c in cuts]
    else:
        frame['cut'] = cuts
    return frame.rename(columns=dict(coverage='realized_coverage'))


def tables(record):
    """The numerical summaries behind the figures, one DataFrame each."""
    import pandas as pd
    inventory = pd.DataFrame([dict(candidate=key, point=label, evaluated=len(v['partitions']),
                                   eligible=len(v['eligible']), realized_coverage=v['realized_coverage'],
                                   exclusions='; '.join(f'{t} ({n}/5)' for t, n in v['exclusions'].items()))
                              for key, c in record['commit4']['candidates'].items()
                              for label, v in c['searched'].items()]).set_index(['candidate', 'point'])
    quality = pd.DataFrame([dict(candidate=key, construction=kind, **q) for key, s in record['streams'].items()
                            for kind, q in s.get('quality', {}).items()]).set_index(['candidate', 'construction'])
    points = pd.DataFrame([dict(candidate=key, point=name, **{m: p['pooled'][m] for m in (
        'coverage', 'accuracy', 'precision', 'effective_recall', 'positive_retention', 'negative_retention', 'loss')},
        loss_cost_0_1=p['pooled']['sensitivity']['0.1'], loss_cost_0_5=p['pooled']['sensitivity']['0.5'],
        outer_support=p['outer_support'], own_recall=p['own_recall'], comparative=p.get('comparative'),
        partial_aurc=p.get('partial_aurc'), inner_folds_supported=p.get('inner_folds_supported'))
        for key, s in record['streams'].items() for name, p in s.get('points', {}).items()]
    ).set_index(['candidate', 'point'])
    frontier = pd.DataFrame([dict(candidate=key, recall_at_least=label, **{k: v for k, v in row.items()
                                                                          if not isinstance(v, dict)})
                             for key, s in record['streams'].items()
                             for label, row in s.get('frontier', {}).get('least_loss_at_recall', {}).items() if row]
                            ).set_index(['candidate', 'recall_at_least'])
    deciles = pd.DataFrame([dict(candidate=key, scope=scope, construction=kind, **row)
                            for key, s in record['streams'].items() for scope, group in s.get('deciles', {}).items()
                            for kind, rows in group.items() for row in rows]
                           ).set_index(['candidate', 'scope', 'construction', 'prescribed'])
    return dict(inventory=inventory, quality=quality, points=points, frontier=frontier, deciles=deciles)


# ----------------------------------------------------------------------------- Step 5A supplement
PROFILE_MARK = dict(recall_oriented='o', balanced='s', precision_oriented='D')


def routing_coefficients(locks):
    """Step 5A routing-indicator coefficients of every inner and outer fit, by upstream and specification."""
    fig, axes = _figure(1, 2, 'Routing-indicator coefficients: 15 inner and 5 outer fits per specification',
                        width=5, height=3.2)
    for ax, arm in zip(axes[0], ('glass', 'blackbox')):
        x = 0
        ticks = []
        for spec, names in (('L1', ('uncertain',)), ('L2s', ('pass1', 'pass2')), ('L2u', ('pass1', 'pass2'))):
            for i, name in enumerate(names):
                values = [beta[4 + i] for key, part in locks['partitions'].items() if key.startswith(arm)
                          for beta in part['variants'][spec]['coefficients'].values()]
                ax.plot(np.full(len(values), x) + np.linspace(-.15, .15, len(values)), values, 'o', markersize=5,
                        color=COLOR['linear'], alpha=.8 if spec != 'L2u' else .45)
                ticks.append((x, f'{spec}\n{name}'))
                x += 1
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_xticks(*zip(*ticks))
        _style(ax, None, 'Coefficient (log-odds)' if arm == 'glass' else None, f'{arm} upstream')
    fig.text(.01, -.04, 'L2s constrains Pass 1 <= 0 and Pass 2 >= 0; L2u (faded) is unrestricted and diagnostic. '
             'Voter slopes and intercepts are in the refinement records.', fontsize=7, color=MUTED)
    return fig


def profile_policies(evaluation, landscape_arrays=None):
    """Locked Step 5A profile policies (2% review budget) on outer rows; optional Step 4B exact frontier."""
    fig, axes = _figure(1, 2, 'Profile policies at a 2% review budget: achieved outer effective recall and loss',
                        width=5, height=3.6)
    for ax, arm in zip(axes[0], ('glass', 'blackbox')):
        for name in CANDIDATES[arm]:
            stream = evaluation['streams'].get(f'{arm}.{name}', {})
            if landscape_arrays is not None:
                x, y = frontier(landscape_arrays, f'{arm}.{name}', 'recall_loss')
                ax.plot(x, y, color=COLOR[name], linestyle=DASH[name], linewidth=1, alpha=.5)
            for profile, marker in PROFILE_MARK.items():
                ev = stream.get('policies', {}).get(profile, {}).get('0.02', {})
                if 'pooled' in ev:
                    ax.plot(ev['pooled']['effective_recall'], ev['pooled']['loss'], marker=marker, markersize=8,
                            color=COLOR[name], markeredgecolor='white', markeredgewidth=1.5, linestyle='none')
                    if name == 'formula':
                        ax.axvline(ev['outer']['target']['pooled_requested'], color=MUTED, linewidth=.8,
                                   linestyle=(0, (1, 2)))
        ax.set_xlim(.4, .75)
        ax.set_ylim(.15, .3)
        _style(ax, 'Achieved effective recall (outer)', 'Loss (review cost 0.25)' if arm == 'glass' else None,
               f'{arm} upstream')
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLOR[n], linestyle=DASH[n], linewidth=2, label=LABEL[n]) for n in CANDIDATES['glass']]
    handles += [Line2D([], [], marker=m, color=MUTED, linestyle='none', markersize=7, label=p.replace('_', '-'))
                for p, m in PROFILE_MARK.items()]
    fig.legend(handles=handles, loc='outside lower center', ncol=4, fontsize=8, frameon=False, title_fontsize=7,
               title='Markers: fitting-local locks scored once on outer rows. Dotted verticals: positive-weighted requested targets. '
                     'Thin lines: Step 4B exact frontiers (exploratory).')
    return fig


FIGURES = (accuracy_by_threshold, coverage_by_threshold, classification_by_threshold, accuracy_by_coverage,
           precision_recall_by_coverage, loss_by_coverage, deferred_outcomes, risk_coverage, pareto)


def all_figures(record, arrays):
    """The ten required figures in order; the heatmaps (9) cover every stream and joint construction."""
    for build in FIGURES[:8]:
        yield build.__name__, build(record, arrays)
    for key, stream in record['streams'].items():
        for kind in stream.get('joint_constructions', ()):
            yield f'heatmap {key} {kind}', heatmap(record, arrays, key, kind)
    yield 'pareto', pareto(record, arrays)
