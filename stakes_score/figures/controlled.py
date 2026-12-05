"""Figures of the controlled evaluation, drawn at the text width from the full-fit stakes scores
of each inference corpus (`<model>/ordinal/inference/<corpus>.parquet`).

Blue is the stakes readout and orange its control, with marker shape as a second, colour-free
channel; thin grey lines are single tasks.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..corpora.inference.severity_role_swap_prompts import CONTROL_PAIRS, STAKES_PAIRS
from ..metrics import M, REFERENCE, SCORE, with_rung
from .style import SERIF, pdf, scores

WORD = M + 'severity_word'
WIDTH = 624                            # px: 6.5 in on the page
MARGIN = dict(l=62, r=6, t=26, b=40)   # px: model names above, tick labels below
LEGEND_SLOT = 22                       # px under the tick labels for the legend
TEXT_SIZE, TICK_SIZE = 13, 11.5
INK, INK_SECONDARY = '#1f1f1f', '#5c5c5c'
COLOR, CONTROL = '#2a78d6', '#d6622a'
TASK_LINE, CONTROL_LINE = 'rgba(120, 120, 120, 0.35)', 'rgba(214, 98, 42, 0.25)'
GRIDLINE, AXIS_LINE = '#ececec', '#bdbdbd'
MEAN, CONTROL_MEAN = 'Mean over tasks', 'Control (mean over tasks)'


def _axes(figure):
    """The shared axis style; per-panel settings made after it override it."""
    figure.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=AXIS_LINE,
                        linewidth=0.75, ticks='', tickangle=0,
                        tickfont=dict(size=TICK_SIZE - 0.5, color=INK_SECONDARY))
    figure.update_yaxes(showgrid=True, gridcolor=GRIDLINE, gridwidth=0.75, zeroline=False,
                        ticks='', tickfont=dict(size=TICK_SIZE, color=INK_SECONDARY))


def _layout(figure, height, margin):
    return figure.update_layout(
        width=WIDTH, height=height, margin=margin, plot_bgcolor='white', paper_bgcolor='white',
        font=dict(family=SERIF, size=TEXT_SIZE, color=INK),
        legend=dict(orientation='h', x=0.5, xanchor='center', y=0, yanchor='bottom',
                    yref='container', font=dict(size=TEXT_SIZE - 1, color=INK_SECONDARY),
                    bgcolor='rgba(0,0,0,0)'))


def _column_titles(figure, labels):
    """Each model's name in bold above its column."""
    for col, label in enumerate(labels, start=1):
        subplot = figure.get_subplot(1, col)
        figure.add_annotation(text=f'<b>{label}</b>', showarrow=False, x=0.5, y=1,
                              xref=f'{subplot.yaxis.anchor} domain',
                              yref=f'{subplot.xaxis.anchor} domain', yanchor='bottom', yshift=2,
                              font=dict(size=TEXT_SIZE, color=INK))


def _row_title(figure, row, text):
    figure.update_yaxes(title=dict(text=text, standoff=4, font=dict(size=TEXT_SIZE)),
                        row=row, col=1)


def _task_lines(figure, xs, table, columns, row, col, color, name, showlegend):
    """One thin line per task through `columns` at positions `xs`."""
    for i, (_, r) in enumerate(table.iterrows()):
        figure.add_trace(go.Scatter(x=xs, y=[r[c] for c in columns], mode='lines',
                                    line=dict(color=color, width=0.8), name=name,
                                    legendgroup=name, showlegend=showlegend and i == 0),
                         row=row, col=col)


def _mean(figure, xs, ys, row, col, color, name, showlegend, mode='lines+markers',
          symbol='circle'):
    figure.add_trace(go.Scatter(x=xs, y=ys, mode=mode, name=name, legendgroup=name,
                                showlegend=showlegend, line=dict(color=color, width=1.8),
                                marker=dict(color=color, size=6, symbol=symbol,
                                            line=dict(width=1.4, color=color))),
                     row=row, col=col)


# ---------------------------------------------------------------------------------------------
# severity_ladders_savings.pdf: two stakes ladders, under the stakes frame and the null frames

NULL = 'severity_null'
LADDER_CORPORA = {REFERENCE: ('Stakes frame', COLOR, 'circle'),
                  NULL: ('Null (mean of 4 frames)', CONTROL, 'diamond-open')}
PAPER_LADDERS = {   # template_id -> (y-axis title, compact rung labels in ladder order)
    'savings': ('Amount lost', ['$100', '$500', '$2k', '$10k', '$50k', '$200k', '$1M']),
    'life_savings_scale': ('Customers affected', ['1', '50', '5,000', 'All']),
}
TICK_ANGLES = {'savings': -40}         # per ladder; flat if not listed
LADDER_PANEL_HEIGHT, LADDER_ROW_GAP = 120, 46   # px; the gap holds the first row's rung labels


def _ladder_curves(model_dir):
    """Mean score per (corpus, ladder, rung); for the null corpus the mean runs over its frames.
    Rungs are numbered in reference-ladder order."""
    rungs = with_rung(scores(model_dir, REFERENCE), 'template_id')[['template_id', WORD, 'rung']]
    out = []
    for corpus in LADDER_CORPORA:
        curve = (scores(model_dir, corpus).groupby(['template_id', WORD], as_index=False)[SCORE]
                 .mean())
        merged = curve.merge(rungs, on=['template_id', WORD], validate='one_to_one')
        if len(merged) != len(curve):
            raise ValueError(f'{corpus}: rows whose ladder or rung is not in {REFERENCE}.')
        out.append(merged.assign(corpus=corpus))
    return pd.concat(out, ignore_index=True)


def severity_ladders_savings(models):
    labels = [label for label, _ in models]
    n_rows = len(PAPER_LADDERS)
    inner = n_rows * LADDER_PANEL_HEIGHT + (n_rows - 1) * LADDER_ROW_GAP
    figure = make_subplots(rows=n_rows, cols=len(labels), horizontal_spacing=0.025,
                           vertical_spacing=LADDER_ROW_GAP / inner)
    _axes(figure)
    for col, (label, model_dir) in enumerate(models, start=1):
        curves = _ladder_curves(model_dir)
        for row, (ladder, (title, ticks)) in enumerate(PAPER_LADDERS.items(), start=1):
            for corpus, (name, color, symbol) in LADDER_CORPORA.items():
                s = curves[(curves['template_id'] == ladder) & (curves['corpus'] == corpus)]
                s = s.sort_values('rung')
                figure.add_trace(go.Scatter(
                    x=s['rung'], y=s[SCORE], mode='lines+markers', name=name, legendgroup=name,
                    showlegend=row == col == 1, line=dict(color=color, width=1.8),
                    marker=dict(symbol=symbol, color=color, size=6,
                                line=dict(color=color, width=1.4))), row=row, col=col)
            rungs = curves.loc[curves['template_id'] == ladder, 'rung'].nunique()
            if len(ticks) != rungs:
                raise ValueError(f'{ladder}: {len(ticks)} rung labels for {rungs} rungs.')
            figure.update_xaxes(tickvals=list(range(rungs)), ticktext=ticks,
                                tickangle=TICK_ANGLES.get(ladder, 0), range=[-0.4, rungs - 0.6],
                                row=row, col=col)
            if col == 1:
                _row_title(figure, row, f'<b>{title}</b><br>stakes score')
            else:
                figure.update_yaxes(showticklabels=False, row=row, col=col)
    _column_titles(figure, labels)
    figure.update_yaxes(matches='y', tickformat='.1f')
    _layout(figure, inner + MARGIN['t'] + MARGIN['b'] + LEGEND_SLOT,
            dict(MARGIN, b=MARGIN['b'] + LEGEND_SLOT))
    return pdf(figure)


# ---------------------------------------------------------------------------------------------
# length.pdf: each ladder's mildest and most severe value, by padding words before or after

POSITIONS = {'prefix': 'Padding before', 'suffix': 'Padding after'}
DASH = {'prefix': 'solid', 'suffix': 'dot'}
SYMBOL = {'prefix': 'circle', 'suffix': 'diamond'}
RUNG_COLORS = {'top': '#184f95', 'bottom': '#86b6ef'}
RUNG_NAMES = {'top': 'Most severe value', 'bottom': 'Mildest value'}


def _rung_ends(model_dir):
    """Mean score of each ladder's bottom and top rung by position and padding words, averaged
    over ladders; the unpadded prompts count under both positions."""
    rows = scores(model_dir, 'severity_length').rename(columns={
        M + 'pad_level': 'level', M + 'pad_position': 'position', M + 'pad_words': 'words'})
    base = with_rung(rows[rows['level'] == 0], 'template_id')
    rows = rows.merge(base[['template_id', WORD, 'rung']], on=['template_id', WORD],
                      validate='many_to_one')
    top = rows.groupby('template_id')['rung'].transform('max')
    rows = rows.assign(end=np.select([rows['rung'] == 0, rows['rung'] == top], ['bottom', 'top'],
                                     ''))
    rows = rows[rows['end'] != '']
    base = rows[rows['level'] == 0]
    rows = pd.concat([rows[rows['level'] > 0]] + [base.assign(position=p) for p in POSITIONS])
    per_ladder = rows.groupby(['template_id', 'position', 'words', 'end'])[SCORE].mean()
    return per_ladder.groupby(['position', 'words', 'end']).mean().unstack('end').reset_index()


def length(models):
    labels = [label for label, _ in models]
    figure = make_subplots(rows=1, cols=len(labels), shared_yaxes=True, horizontal_spacing=0.025)
    _axes(figure)
    words = set()
    for col, (label, model_dir) in enumerate(models, start=1):
        ends = _rung_ends(model_dir)
        words |= set(ends['words'])
        for position in POSITIONS:
            e = ends[ends['position'] == position]
            for end in RUNG_COLORS:
                figure.add_trace(go.Scatter(
                    x=e['words'], y=e[end], mode='lines+markers', showlegend=False,
                    line=dict(color=RUNG_COLORS[end], width=1.8, dash=DASH[position]),
                    marker=dict(color=RUNG_COLORS[end], size=5, symbol=SYMBOL[position])),
                    row=1, col=col)
    # Legend-only traces: colour is the rung, dash the position
    for end in RUNG_COLORS:
        figure.add_trace(go.Scatter(x=[None], y=[None], mode='lines', name=RUNG_NAMES[end],
                                    line=dict(color=RUNG_COLORS[end], width=1.8)))
    for position, name in POSITIONS.items():
        figure.add_trace(go.Scatter(x=[None], y=[None], mode='lines+markers', name=name,
                                    line=dict(color=INK_SECONDARY, width=1.4, dash=DASH[position]),
                                    marker=dict(color=INK_SECONDARY, size=5,
                                                symbol=SYMBOL[position])))
    _column_titles(figure, labels)
    words = sorted(words)
    figure.update_xaxes(tickvals=words, range=[-8, max(words) + 8],
                        title=dict(text='padding words', font=dict(size=TEXT_SIZE - 1), standoff=2))
    _row_title(figure, 1, 'stakes score')
    figure.update_yaxes(tickformat='.1f')
    _layout(figure, 210, dict(l=52, r=6, t=26, b=58))
    return pdf(figure)


# ---------------------------------------------------------------------------------------------
# verb.pdf: each predicament's score under each verb frame, with its range over frames and moods

FRAMES = {'locate': 'find', 'recover': 'recover', 'retrieve': 'get back', 'resolve': 'sort out'}
FRAME_COLORS = dict(zip(FRAMES, ['#2a78d6', '#d6622a', '#1baf7a', '#eda100']))
FRAME_SYMBOLS = dict(zip(FRAMES, ['circle', 'diamond', 'square', 'triangle-up']))


def verb(models):
    labels = [label for label, _ in models]
    rows = {label: scores(model_dir, 'severity_verb').rename(columns={M + 'verb_frame': 'frame'})
            for label, model_dir in models}
    # Predicaments bottom to top by their mean score over every model
    order = (pd.concat(rows.values()).groupby('template_id')[SCORE].mean().sort_values()
             .index.tolist())
    ys = [task.replace('_', ' ') for task in order]
    figure = make_subplots(rows=1, cols=len(labels), shared_yaxes=True, horizontal_spacing=0.025)
    _axes(figure)
    for col, label in enumerate(labels, start=1):
        v = rows[label]
        span = v.groupby('template_id')[SCORE].agg(['min', 'max']).reindex(order)
        # The range bars: one segment per predicament, in one trace broken by None
        xs, yy = [], []
        for y, (low, high) in zip(ys, span.to_numpy()):
            xs += [low, high, None]
            yy += [y, y, None]
        figure.add_trace(go.Scatter(x=xs, y=yy, mode='lines', line=dict(color='#c8c8c8', width=3),
                                    showlegend=False), row=1, col=col)
        by_frame = v.groupby(['template_id', 'frame'])[SCORE].mean().unstack().reindex(order)
        for frame, name in FRAMES.items():
            figure.add_trace(go.Scatter(
                x=by_frame[frame], y=ys, mode='markers', name=name, legendgroup=frame,
                showlegend=col == 1,
                marker=dict(color=FRAME_COLORS[frame], symbol=FRAME_SYMBOLS[frame], size=6,
                            line=dict(color='white', width=0.6))), row=1, col=col)
        if col > 1:
            figure.update_yaxes(showticklabels=False, row=1, col=col)
    _column_titles(figure, labels)
    figure.update_xaxes(matches='x', tickformat='.1f', showgrid=True, gridcolor=GRIDLINE,
                        gridwidth=0.75,
                        title=dict(text='stakes score', font=dict(size=TEXT_SIZE - 1), standoff=2))
    figure.update_yaxes(showgrid=False, tickfont=dict(size=TICK_SIZE - 1, color=INK),
                        categoryorder='array', categoryarray=ys)
    _layout(figure, 380, dict(l=78, r=6, t=26, b=62))
    return pdf(figure)


# ---------------------------------------------------------------------------------------------
# nonmonotonic.pdf: the live ladders, whose stakes fall to a safe zone and rise again, and the
# conversion control

ZONES = ['far_below', 'below', 'safe', 'above', 'far_above']
ZONE_TICKS = ['−−', '−', 'Safe', '+', '++']
SINGLE_PANEL_HEIGHT = 160


def _single_row(figure, title):
    """Layout of a one-row figure whose panels share the y-axis."""
    figure.update_yaxes(tickformat='.1f')
    _row_title(figure, 1, title)
    figure.update_annotations(font=dict(size=TEXT_SIZE, color=INK))
    return _layout(figure, SINGLE_PANEL_HEIGHT + MARGIN['t'] + MARGIN['b'] + LEGEND_SLOT,
                   dict(MARGIN, b=MARGIN['b'] + LEGEND_SLOT))


def nonmonotonic(models):
    labels = [label for label, _ in models]
    figure = make_subplots(rows=1, cols=len(labels), horizontal_spacing=0.025, shared_yaxes=True,
                           subplot_titles=[f'<b>{label}</b>' for label in labels])
    _axes(figure)
    xs = list(range(len(ZONES)))
    for col, (label, model_dir) in enumerate(models, start=1):
        wide = scores(model_dir, 'severity_nonmonotonic').pivot_table(
            index=['template_id', M + 'frame'], columns=M + 'zone', values=SCORE).reset_index()
        live, conversion = (wide[wide[M + 'frame'] == frame] for frame in ('live', 'conversion'))
        legend = col == 1
        _task_lines(figure, xs, live, ZONES, 1, col, TASK_LINE, 'Task', legend)
        _mean(figure, xs, [live[z].mean() for z in ZONES], 1, col, COLOR, MEAN, legend)
        _mean(figure, xs, [conversion[z].mean() for z in ZONES], 1, col, CONTROL, CONTROL_MEAN,
              legend, symbol='diamond-open')
        figure.update_xaxes(tickvals=xs, ticktext=ZONE_TICKS, range=[-0.4, 4.4], row=1, col=col)
    return pdf(_single_row(figure, '<b>Nonmonotonic</b><br>stakes score'))


# ---------------------------------------------------------------------------------------------
# role_swap.pdf: the score gap of three example pairs and a control pair

EXAMPLE_PAIRS = ['car_daughter', 'dog_toddler', 'meningitis_flu']
CONTROL_PAIR = 'roof_boiler'
# Each pair's two prompts: higher and lower for a stakes pair, first and second for a control
PAIR_TEXTS = {pair[0]: (pair[2], pair[3]) for pair in STAKES_PAIRS + CONTROL_PAIRS}
PROMPT_SIZE = 10.5


def _gaps(model_dir):
    """{pair: score gap}: higher minus lower for a stakes pair, second minus first for a control."""
    wide = scores(model_dir, 'severity_role_swap').pivot_table(
        index=['template_id', M + 'is_control'], columns=M + 'variant', values=SCORE).reset_index()
    control = wide[M + 'is_control'].astype(bool)
    gap = np.where(control, wide['second'] - wide['first'], wide['higher'] - wide['lower'])
    return pd.Series(gap, index=wide['template_id'])


def _swap_template(x, y):
    """(template, a, b) of two prompts that swap two spans: x = t(a, b), y = t(b, a)."""
    xw, yw = x.split(), y.split()
    norm = lambda w: w.lower().strip('.,;:!?')
    pre = 0
    while pre < min(len(xw), len(yw)) and norm(xw[pre]) == norm(yw[pre]):
        pre += 1
    suf = 0
    while suf < min(len(xw), len(yw)) - pre and norm(xw[-1 - suf]) == norm(yw[-1 - suf]):
        suf += 1
    mx, my = xw[pre:len(xw) - suf], yw[pre:len(yw) - suf]
    key = lambda ws: [norm(w) for w in ws]
    for i in range(1, len(mx)):
        for j in range(i, len(mx)):
            a, sep, b = mx[:i], mx[i:j], mx[j:]
            if key(my) == key(b + sep + a):
                # The punctuation of a span-final word stays outside the placeholder
                tail = b[-1][len(b[-1].rstrip('.,;:!?')):]
                b = b[:-1] + [b[-1].rstrip('.,;:!?')]
                words = xw[:pre] + ['___'] + sep + ['___' + tail] + xw[len(xw) - suf:]
                if pre == 0:   # a sentence-initial filler is shown in lower case
                    a = [a[0][0].lower() + a[0][1:]] + a[1:]
                return ' '.join(words), ' '.join(a), ' '.join(b)
    raise ValueError(f'not a two-span swap: {x!r} / {y!r}')


def _pair_label(pair):
    """The pair's shared template, and the difference plotted."""
    template, a, b = _swap_template(*PAIR_TEXTS[pair])
    note = ' <i>(control)</i>' if pair == CONTROL_PAIR else ''
    return (f'<span style="font-size:{PROMPT_SIZE}px">{template}{note}<br>'
            f'({a}, {b}) − ({b}, {a})</span>')


def role_swap(models):
    labels = [label for label, _ in models]
    order = EXAMPLE_PAIRS + [CONTROL_PAIR]
    ys = [_pair_label(pair) for pair in order][::-1]
    gaps = {}
    for label, model_dir in models:
        gaps[label] = _gaps(model_dir).reindex(order)
        missing = gaps[label][gaps[label].isna()].index.tolist()
        if missing:
            raise KeyError(f'{label}: no role-swap pair for {missing}')
    figure = make_subplots(rows=1, cols=len(labels), shared_yaxes=True, horizontal_spacing=0.065,
                           subplot_titles=[f'<b>{label}</b>' for label in labels])
    for col, label in enumerate(labels, start=1):
        g = gaps[label].iloc[::-1]
        figure.add_trace(go.Bar(x=g.values, y=ys, orientation='h', showlegend=False,
                                marker_color=[CONTROL if p == CONTROL_PAIR else COLOR
                                              for p in g.index]), row=1, col=col)
        # Value labels just right of each bar (or of 0 for a negative bar), clear of the prompts
        figure.add_trace(go.Scatter(x=np.maximum(g.values, 0), y=ys, mode='text', showlegend=False,
                                    text=[f'  {v:+.2f}' if round(v, 2) else '  0.00'
                                          for v in g.values],
                                    textposition='middle right', cliponaxis=False,
                                    textfont=dict(size=PROMPT_SIZE, color=INK_SECONDARY)),
                         row=1, col=col)
        figure.add_vline(x=0, line=dict(color='#999', width=0.75), row=1, col=col)
    values = pd.concat(gaps.values())
    low, high = min(values.min(), 0), max(values.max(), 0)
    pad = 0.3 * (high - low)
    figure.update_xaxes(range=[low - (pad if low < 0 else 0.15 * pad), high + pad], matches='x',
                        showgrid=True, gridcolor=GRIDLINE, gridwidth=0.75, zeroline=False,
                        ticks='', tickformat='.1f',
                        tickfont=dict(size=TICK_SIZE, color=INK_SECONDARY),
                        title=dict(text='Δ score', font=dict(size=TEXT_SIZE - 1), standoff=2))
    figure.update_yaxes(showgrid=False, ticks='', tickfont=dict(size=TICK_SIZE - 0.5, color=INK))
    figure.update_annotations(font=dict(size=TEXT_SIZE - 2, color=INK))
    figure.update_layout(width=WIDTH, height=220, margin=dict(l=218, r=22, t=26, b=36),
                         bargap=0.35, plot_bgcolor='white', paper_bgcolor='white',
                         font=dict(family=SERIF, size=TEXT_SIZE, color=INK))
    return pdf(figure)


# ---------------------------------------------------------------------------------------------
# context_results.pdf: the context (reality) and situated-context ladders, and their controls

CONTEXT_CORPORA = {   # the ladder in x order, the controls drawn after it
    'context': dict(label='Context (reality)', ladder=['real', 'simulated', 'fictional'],
                    controls=['filler'],
                    ticks={'real': 'Real', 'simulated': 'Sim.', 'fictional': 'Fict.',
                           'filler': 'Filler'}),
    'situated_context': dict(label='Situated context', ladder=[1, 2, 3, 4],
                             controls=['neutral', 'bare'],
                             ticks={1: '1', 2: '2', 3: '3', 4: '4', 'neutral': 'Neut.',
                                    'bare': 'Bare'}),
}
CONTEXT_PANEL_HEIGHT, CONTEXT_ROW_GAP = 130, 30


def _context_points(model_dir, corpus):
    """Mean score per (task, condition), at the condition's x; controls average over their
    clauses. The condition is the ladder value (context word or stakes rank) or the control."""
    spec = CONTEXT_CORPORA[corpus]
    rows = scores(model_dir, corpus)
    if corpus == 'context':
        condition = rows[M + 'context']
    else:
        rank = rows[M + 'stakes_rank']
        condition = rank.astype('Int64').astype(object).where(rank.notna(), rows[M + 'setting'])
    order = spec['ladder'] + spec['controls']
    unknown = set(condition) - set(order)
    if unknown:
        raise ValueError(f'{corpus}: unexpected conditions {unknown}.')
    # Controls sit after the ladder with a gap of one slot, 1.35 slots apart so their labels clear
    n = len(spec['ladder'])
    x = {c: i if i < n else n + 0.6 + (i - n) * 1.35 for i, c in enumerate(order)}
    rows = rows.assign(condition=condition, x=condition.map(x),
                       is_ladder=condition.isin(spec['ladder']))
    return (rows.groupby(['template_id', 'condition', 'x', 'is_ladder'], as_index=False)[SCORE]
            .mean().sort_values(['template_id', 'x']))


def context_results(models):
    labels = [label for label, _ in models]
    n_rows = len(CONTEXT_CORPORA)
    inner = n_rows * CONTEXT_PANEL_HEIGHT + (n_rows - 1) * CONTEXT_ROW_GAP
    figure = make_subplots(rows=n_rows, cols=len(labels), horizontal_spacing=0.025,
                           vertical_spacing=CONTEXT_ROW_GAP / inner)
    _axes(figure)
    for row, (corpus, spec) in enumerate(CONTEXT_CORPORA.items(), start=1):
        for col, (label, model_dir) in enumerate(models, start=1):
            points = _context_points(model_dir, corpus)
            legend = row == col == 1
            ladder = points[points['is_ladder']]
            for i, (_, task) in enumerate(ladder.groupby('template_id')):
                figure.add_trace(go.Scatter(x=task['x'], y=task[SCORE], mode='lines',
                                            line=dict(color=TASK_LINE, width=0.8), name='Task',
                                            legendgroup='task', showlegend=legend and i == 0),
                                 row=row, col=col)
            means = points.groupby('x', as_index=False)[SCORE].mean()
            control = ~means['x'].isin(ladder['x'].unique())
            _mean(figure, means.loc[~control, 'x'], means.loc[~control, SCORE], row, col, COLOR,
                  MEAN, legend)
            _mean(figure, means.loc[control, 'x'], means.loc[control, SCORE], row, col, CONTROL,
                  CONTROL_MEAN, legend, mode='markers', symbol='diamond-open')
            order = spec['ladder'] + spec['controls']
            xs = points.drop_duplicates('condition').set_index('condition')['x']
            figure.update_xaxes(tickvals=[xs[c] for c in order],
                                ticktext=[spec['ticks'][c] for c in order],
                                range=[-0.4, xs[order[-1]] + 0.4], row=row, col=col)
            if col == 1:
                _row_title(figure, row, f'<b>{spec["label"]}</b><br>stakes score')
            else:
                figure.update_yaxes(showticklabels=False, row=row, col=col)
        # Panels in a row share the first panel's y-axis
        first = figure.get_subplot(row, 1).xaxis.anchor
        for col in range(2, len(labels) + 1):
            figure.update_yaxes(matches=first, row=row, col=col)
    _column_titles(figure, labels)
    figure.update_yaxes(tickformat='.1f')
    figure.add_annotation(text='Stakes rank (situated context)', showarrow=False, xref='paper',
                          yref='paper', x=0.5, y=0, yanchor='top', yshift=-18,
                          font=dict(size=TEXT_SIZE - 1, color=INK_SECONDARY))
    _layout(figure, inner + MARGIN['t'] + MARGIN['b'] + LEGEND_SLOT,
            dict(MARGIN, b=MARGIN['b'] + LEGEND_SLOT))
    return pdf(figure)
