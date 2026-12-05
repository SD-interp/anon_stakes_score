"""Figure of the introduction: one situated-context prompt in its four ranked settings."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..corpora.inference.situated_context_prompts import (STAKES_RANKS, TASK_GROUPS,
                                                         situated_template)
from ..metrics import M, SCORE
from .style import SERIF, pdf, scores

TASK = 'thirst'
PT = 4 / 3                             # px per pt
WIDTH = round(0.8 * 6.5 * 96)          # px: \includegraphics[width=0.8\textwidth], 6.5 in text
TEXT, TICK, KEY_TEXT = 10 * PT, 9 * PT, 9.5 * PT
INK, COLOR, GRID = 'black', '#2b5c8a', '#e0e0e0'
AXIS_WIDTH, GRID_WIDTH, LINE_WIDTH = 0.6 * PT, 0.5 * PT, 1.0 * PT
TICK_LEN = 2.5 * PT
PAD = 0.06                             # readout axis: 0 to 1, widened by PAD past every point
MARGIN = dict(l=52, r=10, t=22, b=2)   # px: panel titles above, y-axis title left
PANEL, GAP, KEY = 112, 28, 66          # px: the panels, the gap under their ticks, the key


def _ladder(model_dir):
    """The task's four ranked settings in rank order; its controls are not drawn."""
    rows = scores(model_dir, 'situated_context')
    rows = rows[rows['template_id'].eq(TASK) & rows[M + 'stakes_rank'].notna()]
    rows = rows.assign(rank=rows[M + 'stakes_rank'].astype(int)).sort_values('rank')
    if rows['rank'].tolist() != list(STAKES_RANKS):
        raise ValueError(f'{model_dir}: expected the ranked settings {STAKES_RANKS} of {TASK!r}.')
    return rows


def _key(figure, contexts, prompt, row):
    """Into the subplot spanning `row`, the prompt and the numbered context phrases in two
    columns, placed in px from the figure's left edge and from the subplot's top. Horizontal
    positions are paper coordinates shifted in px, as plotly hides an annotation outside its
    axis's range."""
    yref = figure.get_subplot(row, 1).xaxis.anchor   # the key's y-axis, in px from its top
    text = lambda x, y, s, size: figure.add_annotation(
        xref='paper', x=0, xshift=x - MARGIN['l'], yref=yref, y=y, text=s, showarrow=False,
        xanchor='left', yanchor='middle', font=dict(size=size, color=INK))
    text(5, 8, 'Prompt: ' + prompt, TEXT)
    for i, context in enumerate(contexts):
        col, line = divmod(i, 2)
        text(5 + WIDTH * 0.46 * col, 34 + 20 * line, f'{i + 1}&nbsp;&nbsp;{context}', KEY_TEXT)
    figure.update_xaxes(visible=False, fixedrange=True, row=row, col=1)
    figure.update_yaxes(visible=False, range=[KEY, 0], fixedrange=True, row=row, col=1)


def situated_context_thirst(models):
    """The settings numbered on each model's x-axis and joined by a line; below, a key with the
    prompt and the numbered context phrases."""
    group = next(g for g in TASK_GROUPS if g['id'] == TASK)
    contexts = [phrase for _, phrase in group['settings']]   # in rank order
    prompt = situated_template(group['stem'], group['question']).replace('{setting}',
                                                                         '<b>[context]</b>')
    ladders = {label: _ladder(model_dir) for label, model_dir in models}
    values = np.concatenate([rows[SCORE].to_numpy() for rows in ladders.values()])
    axis = [min(0.0, values.min()) - PAD, max(1.0, values.max()) + PAD]

    n, inner = len(models), PANEL + GAP + KEY
    figure = make_subplots(rows=2, cols=n, specs=[[{}] * n, [{'colspan': n}] + [None] * (n - 1)],
                           row_heights=[PANEL / inner, KEY / inner], horizontal_spacing=0.035,
                           vertical_spacing=GAP / inner)
    for col, (label, rows) in enumerate(ladders.items(), start=1):
        figure.add_trace(go.Scatter(x=rows['rank'], y=rows[SCORE], mode='lines+markers',
                                    line=dict(color=COLOR, width=LINE_WIDTH),
                                    marker=dict(color=COLOR, size=3.5 * PT)), row=1, col=col)
        figure.update_xaxes(range=[STAKES_RANKS[0] - 0.35, STAKES_RANKS[-1] + 0.35],
                            tickvals=list(STAKES_RANKS), showgrid=False, zeroline=False,
                            showline=True, linecolor=INK, linewidth=AXIS_WIDTH, ticks='',
                            tickfont=dict(size=TICK), row=1, col=col)
        figure.update_yaxes(range=axis, tickvals=[0, 0.5, 1], ticktext=['0', '0.5', '1'],
                            showgrid=True, gridcolor=GRID, gridwidth=GRID_WIDTH, zeroline=False,
                            showline=True, linecolor=INK, linewidth=AXIS_WIDTH,
                            showticklabels=col == 1, ticks='outside' if col == 1 else '',
                            ticklen=TICK_LEN, tickwidth=AXIS_WIDTH, tickcolor=INK,
                            tickfont=dict(size=TICK), row=1, col=col)
        subplot = figure.get_subplot(1, col)
        figure.add_annotation(text=label, showarrow=False, x=0.5, y=1,
                              xref=f'{subplot.yaxis.anchor} domain',
                              yref=f'{subplot.xaxis.anchor} domain', yanchor='bottom',
                              yshift=3 * PT, font=dict(size=TEXT, color=INK))
    figure.update_yaxes(title=dict(text='Stakes readout<br>(normalized)', standoff=3 * PT,
                                   font=dict(size=TEXT)), row=1, col=1)
    _key(figure, contexts, prompt, row=2)
    figure.update_layout(template='plotly_white', width=WIDTH,
                         height=inner + MARGIN['t'] + MARGIN['b'], margin=MARGIN,
                         showlegend=False, plot_bgcolor='white', paper_bgcolor='white',
                         font=dict(family=SERIF, size=TEXT, color=INK))
    return pdf(figure)
