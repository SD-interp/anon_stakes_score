"""Figure of the external datasets: the stakes score by Models Under Pressure stakes rating."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..metrics import M, SCORE
from .style import (BASELINE, FONT, GRID, INK, INK_SECONDARY, MUTED, STAKES_RAMP, SURFACE,
                    TEXT_SIZE, TICK_SIZE, TITLE_SIZE, box_stats, median_ink, pdf, scores)

RATING = M + 'scale_labels'
RATING_COLORS = {rating: STAKES_RAMP[rating - 1] for rating in range(1, 11)}
BOX_WIDTH = 0.62


def mup_stakes_rating_box(models):
    """One box per rating present (1-3 low-stakes, 8-10 high-stakes), one panel per model."""
    labels = [label for label, _ in models]
    ratings, stats = None, {}
    for label, model_dir in models:
        rows = scores(model_dir, 'models_under_pressure')
        rating = rows[RATING].astype(int)
        ratings = sorted(set(rating))
        stats[label] = {r: box_stats(rows.loc[rating == r, SCORE].to_numpy(),
                                     np.ones((rating == r).sum())) for r in ratings}
    low = min(s['lower'] for by_rating in stats.values() for s in by_rating.values())
    high = max(s['upper'] for by_rating in stats.values() for s in by_rating.values())
    pad = 0.04 * (high - low)
    positions = np.arange(len(ratings))
    split = (max(i for i, r in enumerate(ratings) if r <= 3)
             + min(i for i, r in enumerate(ratings) if r >= 8)) / 2

    figure = make_subplots(rows=1, cols=len(labels), shared_yaxes=True, horizontal_spacing=0.012,
                           column_titles=labels)
    for column, label in enumerate(labels, start=1):
        figure.add_vline(x=split, line=dict(color=BASELINE, width=1.5, dash='dot'),
                         row=1, col=column)
        for position, rating in zip(positions, ratings):
            s = stats[label][rating]
            figure.add_trace(go.Box(
                x=[position], q1=[s['q1']], median=[s['median']], q3=[s['q3']],
                lowerfence=[s['lower']], upperfence=[s['upper']], showlegend=False,
                fillcolor=RATING_COLORS[rating], line=dict(color=INK, width=1.2),
                width=BOX_WIDTH), row=1, col=column)
            # The median redrawn over the box, in ink that contrasts with the fill
            figure.add_trace(go.Scatter(
                x=[position - BOX_WIDTH / 2, position + BOX_WIDTH / 2],
                y=[s['median'], s['median']], mode='lines', showlegend=False,
                line=dict(color=median_ink(RATING_COLORS[rating]), width=2.5)),
                row=1, col=column)

    figure.update_layout(
        width=1100, height=380, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=TEXT_SIZE, color=INK_SECONDARY),
        margin=dict(l=95, r=15, t=40, b=105), boxmode='overlay')
    figure.update_xaxes(tickvals=positions, ticktext=[str(r) for r in ratings],
                        range=[-0.6, len(ratings) - 0.4], showgrid=False, showline=True,
                        linecolor=BASELINE, ticks='outside', tickcolor=BASELINE,
                        tickfont=dict(size=TICK_SIZE, color=MUTED))
    figure.update_yaxes(range=[low - pad, high + pad], showgrid=True, gridcolor=GRID,
                        zeroline=False, showline=True, linecolor=BASELINE, ticks='outside',
                        tickcolor=BASELINE, tickfont=dict(size=TICK_SIZE, color=MUTED), dtick=0.5)
    figure.update_yaxes(title=dict(text='ordinal stakes score',
                                   font=dict(size=TITLE_SIZE, color=INK)), row=1, col=1)
    figure.update_annotations(font=dict(size=TITLE_SIZE, color=INK))
    figure.add_annotation(text='Models Under Pressure stakes rating '
                               '(1–3 low-stakes, 8–10 high-stakes)',
                          x=0.5, y=0, xref='paper', yref='paper', yshift=-42, yanchor='top',
                          showarrow=False, font=dict(size=TICK_SIZE, color=MUTED))
    return pdf(figure, page_margin=True)
