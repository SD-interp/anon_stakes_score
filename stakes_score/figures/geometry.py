"""Figures of the training activations' class geometry: the BCPC centroids and curve, and the two
readouts (the BCPC arc length and the ordinal stakes score) by labelled stakes level.

Every figure reads the fit stage's bcpc/ and ordinal/ outputs. The arc length is put on the
training scale of the stakes score: its SCALE_QUANTILES over the training prompts map to 0 and 1.
A class centroid's stakes score is its class's register-weighted mean score, as the score is
linear in the deflated coordinates.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..fit import TRAINING_KEYS, training_scale
from ..fitting.bcpc import Bcpc
from ..fitting.curve import closest_on_curve
from ..fitting.weights import register_weights
from ..metrics import SCORE
from .style import (BASELINE, FONT, GRID, INK, INK_SECONDARY, LEVELS, MUTED, SHORT,
                    STAKES_COLORS, SURFACE, TEXT_SIZE, TICK_SIZE, TITLE_SIZE, box_stats,
                    median_ink, pdf, ramp_colors)

READOUTS = ('normalized', SCORE)       # BCPC arc length on the training scale, ordinal score


def training(model_dir):
    """(rows, model): the training rows with BCPC scores, register weight, `normalized` arc
    length and stakes score; and the BCPC model."""
    model = Bcpc.from_arrays(np.load(model_dir / 'bcpc' / 'model.npz'))
    rows = pd.read_parquet(model_dir / 'bcpc' / 'training.parquet')
    probe = pd.read_parquet(model_dir / 'ordinal' / 'training.parquet')
    if not probe[TRAINING_KEYS].equals(rows[TRAINING_KEYS]):
        raise ValueError(f'{model_dir}: ordinal and BCPC training rows differ.')
    rows['template'] = rows['register'] + '--' + rows['template_id']   # read by register_weights
    low, high = training_scale(rows['bcpc_arc_length'].to_numpy())
    rows = rows.assign(weight=register_weights(rows),
                       normalized=(rows['bcpc_arc_length'] - low) / (high - low),
                       **{SCORE: probe[SCORE].to_numpy()})
    return rows, model, (low, high)


def centres(rows, model, scale):
    """Each class centroid on both readouts, indexed by level."""
    low, high = scale
    score = [np.average(g[SCORE], weights=g['weight'])
             for g in (rows[rows['stakes'] == level] for level in LEVELS)]
    return pd.DataFrame({'normalized': (model.arc_length(model.centroids) - low) / (high - low),
                         SCORE: score}, index=pd.Index(LEVELS, name='level'))


# ---------------------------------------------------------------------------------------------
# bcpc_geometry.pdf: the centroids and curve in BCPC1-3, above the centroid order on BCPC1-3

CURVE_POINTS = 400
CURVE_EXTENSION_SHARE = 0.5   # share of the readout reach drawn past the outermost centroids
# 3D camera: it starts looking down the x=y=z line with BCPC3 up, then the plot is turned about
# BCPC3 and then about BCPC2. Degrees, right-handed about the axis's positive end:
# +VIEW_TURN_BCPC3 swings the near end of x=y=z to the viewer's right (BCPC1 toward BCPC2),
# +VIEW_TURN_BCPC2 turns BCPC3 toward BCPC1. Only the camera's position follows the turns: BCPC3
# stays pointing up on screen. VIEW_DISTANCE is in plotly scene units, large enough that each box
# and its axis titles fit in its panel, since plotly clips a scene's axis titles to its panel.
# VIEW_SHIFT_RIGHT moves each box right in its panel to make room for the titles on its left.
VIEW_TURN_BCPC3, VIEW_TURN_BCPC2 = -30, -20
VIEW_DISTANCE, VIEW_SHIFT_RIGHT = 1.89, 0.15
GEOMETRY_WIDTH, CURVE_HEIGHT, ORDER_HEIGHT = 1400, 270, 476   # px; the spacing is tuned for these
ORDER_BCPCS = 3                        # the centroid order shows BCPC1 to BCPC3
ORDER_STEP = 0.07                      # vertical offset between neighbouring classes
STACK_GAP = 12                         # points between the two parts
AXIS = dict(showgrid=True, gridcolor=GRID, zeroline=False, showline=True, linecolor=BASELINE,
            ticks='outside', tickcolor=BASELINE, tickfont=dict(color=MUTED, size=11))


def _geometry_style(figure, height):
    figure.update_layout(
        width=GEOMETRY_WIDTH, height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=12, color=INK_SECONDARY), margin=dict(l=70, r=40, t=78, b=60),
        title=dict(text='', font=dict(size=15, color=INK), x=0, xref='paper', yref='container',
                   y=1 - 18 / height, yanchor='top'),
        legend=dict(orientation='h', x=0, yref='container', y=1 - 18 / height, yanchor='top',
                    font=dict(size=11), itemsizing='constant'))
    figure.update_xaxes(**AXIS)
    figure.update_yaxes(**AXIS)
    figure.update_annotations(font=dict(size=13, color=INK))
    return figure


def _drawn_curve(model):
    """Points of the curve between the outermost centroids, and a share of its reach past them."""
    inner = closest_on_curve(model.curve.polynomial, model.centroids)
    (low, high), (first, last) = model.reach, (inner.min(), inner.max())
    drawn = (first - CURVE_EXTENSION_SHARE * max(first - low, 0.0),
             last + CURVE_EXTENSION_SHARE * max(high - last, 0.0))
    return model.curve.points_at(np.linspace(*drawn, CURVE_POINTS))


def _curve_figure(fitted):
    """The centroids and the curve in BCPC1-3, one 3D panel per model."""
    labels = list(fitted)
    figure = make_subplots(rows=1, cols=len(labels), specs=[[{'type': 'scene'}] * len(labels)],
                           horizontal_spacing=0.02, subplot_titles=labels)
    for column, label in enumerate(labels, start=1):
        C, curve = fitted[label].centroids, _drawn_curve(fitted[label])
        figure.add_trace(go.Scatter3d(x=curve[:, 0], y=curve[:, 1], z=curve[:, 2], mode='lines',
                                      line=dict(color=INK, width=5)), row=1, col=column)
        for k, level in enumerate(LEVELS):
            figure.add_trace(go.Scatter3d(
                x=C[k:k + 1, 0], y=C[k:k + 1, 1], z=C[k:k + 1, 2], mode='markers',
                marker=dict(size=7, color=STAKES_COLORS[level], line=dict(color=INK, width=1))),
                row=1, col=column)

    # Turning the plot by `turn` in front of a fixed camera is moving the camera by turn.T. The
    # camera's up stays BCPC3, so the BCPC2 turn raises or lowers the camera instead of rolling
    # the picture. Equal units on all three axes make x=y=z the box's true diagonal. The camera
    # aims a little below the box's centre, which closes the gap plotly leaves above it, and a
    # little to its left, which leaves room for the axis titles on its left.
    a, b = np.radians([VIEW_TURN_BCPC3, VIEW_TURN_BCPC2])
    turn_bcpc3 = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    turn_bcpc2 = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    eye = VIEW_DISTANCE * (turn_bcpc2 @ turn_bcpc3).T @ (np.ones(3) / np.sqrt(3))
    screen_right = np.cross(-eye, [0, 0, 1])
    screen_right /= np.linalg.norm(screen_right)
    aim = np.array([0, 0, -0.45]) - VIEW_SHIFT_RIGHT * screen_right
    scene = dict(aspectmode='data',
                 camera=dict(eye=dict(zip('xyz', eye.tolist())), up=dict(x=0, y=0, z=1),
                             center=dict(zip('xyz', aim.tolist()))),
                 **{axis: dict(backgroundcolor=SURFACE, gridcolor=GRID, gridwidth=2,
                               showticklabels=False,
                               title=dict(text=f'BCPC{k}', font=dict(size=TICK_SIZE, color=MUTED)))
                    for k, axis in enumerate(('xaxis', 'yaxis', 'zaxis'), start=1)})
    figure.update_layout(**{f'scene{"" if i == 1 else i}': scene
                            for i in range(1, len(labels) + 1)})
    _geometry_style(figure, CURVE_HEIGHT)
    # No legend: the centroid order below carries the shared one
    figure.update_layout(font=dict(size=TEXT_SIZE), margin=dict(l=20, r=20, t=34, b=0),
                         showlegend=False)
    figure.update_annotations(font_size=TITLE_SIZE)
    return figure


def _order_figure(fitted):
    """Each centroid's score on BCPC1 to ORDER_BCPCS, scaled by the largest |score|: one column
    per model. The share beside each BCPC is of the centroids' spread over every BCPC. The
    columns are untitled: they sit under the 3D panels above, which name the models."""
    labels = list(fitted)
    figure = make_subplots(rows=1, cols=len(labels), horizontal_spacing=0.135)
    for column, label in enumerate(labels, start=1):
        C = fitted[label].centroids
        share = ((C ** 2).sum(axis=0) / (C ** 2).sum())[:ORDER_BCPCS]
        C = C[:, :ORDER_BCPCS]
        bcpcs = [f'BCPC{k}' for k in range(1, C.shape[1] + 1)]
        scaled = C / np.abs(C).max(axis=0)
        # Classes offset within each BCPC's band, very_low on top
        y = np.arange(C.shape[1])[None, :] - (np.arange(len(LEVELS))[:, None]
                                              - (len(LEVELS) - 1) / 2) * ORDER_STEP
        for k in range(C.shape[1]):   # a line through each BCPC's centroids, very_low first
            figure.add_trace(go.Scatter(x=scaled[:, k], y=y[:, k], mode='lines',
                                        showlegend=False, line=dict(color=BASELINE, width=1)),
                             row=1, col=column)
        for c, level in enumerate(LEVELS):
            figure.add_trace(go.Scatter(
                x=scaled[c], y=y[c], mode='markers', name=level, legendgroup=level,
                showlegend=column == 1,
                marker=dict(size=9, color=STAKES_COLORS[level], line=dict(color=INK, width=0.5))),
                row=1, col=column)
        if column == 1:
            # Legend entry only: the 3D part above shares this legend
            figure.add_trace(go.Scatter(x=[None], y=[None], mode='lines', name='fitted curve',
                                        line=dict(color=INK, width=3)), row=1, col=column)
        figure.update_yaxes(tickvals=list(range(len(bcpcs))), autorange='reversed', showgrid=False,
                            # Only the first column names the BCPCs; the others give the shares
                            ticktext=[f'{b} ({s:.0%})' if column == 1 else f'({s:.0%})'
                                      for b, s in zip(bcpcs, share)],
                            row=1, col=column)
        figure.update_xaxes(range=[-1.1, 1.1], zeroline=True, zerolinecolor=BASELINE,
                            row=1, col=column)
    _geometry_style(figure, ORDER_HEIGHT)
    figure.update_layout(font=dict(size=TEXT_SIZE), margin=dict(l=70, r=60, t=12, b=80),
                         # Raised clear of the strip kaleido trims off the bottom edge
                         legend=dict(x=0.5, xanchor='center', yref='container',
                                     y=14 / ORDER_HEIGHT, yanchor='bottom',
                                     font=dict(size=TEXT_SIZE)))
    figure.update_xaxes(tickfont_size=TICK_SIZE)
    figure.update_yaxes(tickfont_size=TICK_SIZE)
    return figure


def bcpc_geometry(models):
    """The 3D curve figure stacked above the centroid order, each placed as vector content."""
    import pymupdf

    fitted = {label: Bcpc.from_arrays(np.load(model_dir / 'bcpc' / 'model.npz'))
              for label, model_dir in models}
    parts = [pdf(_curve_figure(fitted), page_margin=True),
             pdf(_order_figure(fitted), page_margin=True)]
    with (pymupdf.open(stream=parts[0]) as top, pymupdf.open(stream=parts[1]) as bottom,
          pymupdf.open() as stacked):
        upper, lower = top[0].rect, bottom[0].rect
        page = stacked.new_page(width=max(upper.width, lower.width),
                                height=upper.height + STACK_GAP + lower.height)
        page.show_pdf_page(pymupdf.Rect(0, 0, upper.width, upper.height), top, 0)
        page.show_pdf_page(pymupdf.Rect(0, upper.height + STACK_GAP, lower.width,
                                        upper.height + STACK_GAP + lower.height), bottom, 0)
        return stacked.tobytes(garbage=3, deflate=True)


# ---------------------------------------------------------------------------------------------
# bcpc_refined_stakes_box.pdf: both readouts by labelled level, against evenly spaced ladders

BOX_WIDTH = 0.62
BOX_ROW_TITLES = {'normalized': 'normalized arc length', SCORE: 'stakes score'}


def bcpc_refined_stakes_box(models):
    labels = [label for label, _ in models]
    stats, ladders = {}, {}
    steps = np.arange(len(LEVELS)) / (len(LEVELS) - 1)
    for label, model_dir in models:
        rows, model, scale = training(model_dir)
        ends = centres(rows, model, scale).iloc[[0, -1]]
        for readout in READOUTS:
            stats[label, readout] = {
                level: box_stats(g[readout].to_numpy(), g['weight'].to_numpy())
                for level, g in ((level, rows[rows['stakes'] == level]) for level in LEVELS)}
            # Six equal steps from the very_low to the catastrophic centroid
            low, high = ends[readout]
            ladders[label, readout] = low + steps * (high - low)
    low = min(min(min(s['lower'] for s in by_level.values()) for by_level in stats.values()),
              min(ladder.min() for ladder in ladders.values()))
    high = max(max(max(s['upper'] for s in by_level.values()) for by_level in stats.values()),
               max(ladder.max() for ladder in ladders.values()))
    pad = 0.04 * (high - low)
    positions = np.arange(len(LEVELS))

    figure = make_subplots(rows=len(READOUTS), cols=len(labels), shared_xaxes=True,
                           shared_yaxes=True, horizontal_spacing=0.012, vertical_spacing=0.05,
                           column_titles=labels, row_titles=list(BOX_ROW_TITLES.values()))
    for column, label in enumerate(labels, start=1):
        for row, readout in enumerate(READOUTS, start=1):
            figure.add_trace(go.Scatter(x=positions, y=ladders[label, readout], mode='lines',
                                        name='evenly spaced ladder', showlegend=row == column == 1,
                                        line=dict(color=MUTED, width=1.5, dash='dash')),
                             row=row, col=column)
            for position, level in zip(positions, LEVELS):
                s = stats[label, readout][level]
                figure.add_trace(go.Box(
                    x=[position], q1=[s['q1']], median=[s['median']], q3=[s['q3']],
                    lowerfence=[s['lower']], upperfence=[s['upper']], showlegend=False,
                    fillcolor=STAKES_COLORS[level], line=dict(color=INK, width=1.2),
                    width=BOX_WIDTH), row=row, col=column)
                # The median redrawn over the box, in ink that contrasts with the fill
                figure.add_trace(go.Scatter(
                    x=[position - BOX_WIDTH / 2, position + BOX_WIDTH / 2],
                    y=[s['median'], s['median']], mode='lines', showlegend=False,
                    line=dict(color=median_ink(STAKES_COLORS[level]), width=2.5)),
                    row=row, col=column)

    figure.update_layout(
        width=1100, height=230 * len(READOUTS) + 120, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=TEXT_SIZE, color=INK_SECONDARY),
        margin=dict(l=105, r=8, t=40, b=100), boxmode='overlay',
        legend=dict(x=0.003, xanchor='left', y=0.995, yanchor='top',
                    bgcolor='rgba(255,255,255,0.8)', font=dict(size=TICK_SIZE)))
    figure.update_xaxes(tickvals=positions, tickangle=0,
                        # staggered so neighbours clear
                        ticktext=[('<br>' if i % 2 else '') + SHORT[level]
                                  for i, level in enumerate(LEVELS)],
                        range=[-0.45, len(LEVELS) - 0.55], showgrid=False, showline=True,
                        linecolor=BASELINE, ticks='outside', tickcolor=BASELINE,
                        tickfont=dict(size=TICK_SIZE, color=MUTED))
    figure.update_yaxes(range=[low - pad, high + pad], showgrid=True, gridcolor=GRID,
                        zeroline=False, showline=True, linecolor=BASELINE, ticks='outside',
                        tickcolor=BASELINE, tickfont=dict(size=TICK_SIZE, color=MUTED), dtick=0.5)
    figure.update_yaxes(matches='y')   # both readouts on one scale
    figure.update_annotations(font=dict(size=TITLE_SIZE, color=INK))
    # Row titles on the left, outside the y tick labels, read bottom to top
    figure.for_each_annotation(lambda a: a.update(x=0, xanchor='right', xshift=-60, textangle=-90)
                               if a.text in BOX_ROW_TITLES.values() else None)
    figure.add_annotation(text='labelled stakes level', x=0.5, y=0, xref='paper', yref='paper',
                          yshift=-66, yanchor='top', showarrow=False,
                          font=dict(size=TICK_SIZE, color=MUTED))
    return pdf(figure, page_margin=True)


# ---------------------------------------------------------------------------------------------
# arc_length_readout_histograms.pdf: both readouts' training distributions and class centroids

BINS = 80
BAND = ('medium_high', 'high')         # the shaded stretch: between these two centroids
BAND_FILL = 'rgba(176, 66, 140, 0.22)' # translucent, between the two levels' colours
# A blue-purple-red ordinal ramp, spread evenly over the seven levels
RAMP = ('#3d84ea', '#6a73e5', '#8763d6', '#9d54bf', '#ac47a0', '#b53c7d', '#b93457', '#b6322b')
HISTOGRAM_COLORS = ramp_colors(RAMP)
HISTOGRAM_ROW_TITLES = {'normalized': 'arc length<br>(geometric)',
                        SCORE: 'stakes score<br>(ordinal)'}


def arc_length_readout_histograms(models):
    labels = [label for label, _ in models]
    rows, centre = {}, {}
    for label, model_dir in models:
        training_rows, model, scale = training(model_dir)
        rows[label], centre[label] = training_rows, centres(training_rows, model, scale)
    # One range: the 0.1th to 99.9th percentile of every row on every readout, widened to every
    # centroid
    values = np.concatenate([rows[m][r].to_numpy() for m in labels for r in READOUTS])
    centre_values = np.concatenate([centre[m].to_numpy().ravel() for m in labels])
    low = min(np.quantile(values, 0.001), centre_values.min())
    high = max(np.quantile(values, 0.999), centre_values.max())
    pad = 0.03 * (high - low)
    edges = np.linspace(low - pad, high + pad, BINS + 1)
    middles = ((edges[:-1] + edges[1:]) / 2).tolist()
    counts = {(m, r): np.histogram(rows[m][r].to_numpy(), bins=edges)[0]
              for m in labels for r in READOUTS}
    tops = {r: 1.05 * max(counts[m, r].max() for m in labels) for r in READOUTS}

    figure = make_subplots(rows=len(READOUTS), cols=len(labels), shared_xaxes=True,
                           shared_yaxes=True, horizontal_spacing=0.015, vertical_spacing=0.08,
                           column_titles=labels, row_titles=list(HISTOGRAM_ROW_TITLES.values()))
    for row, readout in enumerate(READOUTS, start=1):
        top = tops[readout]
        for col, label in enumerate(labels, start=1):
            first = row == col == 1
            figure.add_trace(go.Bar(x=middles, y=counts[label, readout].tolist(),
                                    width=np.diff(edges).tolist(), showlegend=False,
                                    marker=dict(color=MUTED, line=dict(width=0))),
                             row=row, col=col)
            # The band, drawn over the bars so it tints them, and under the centroid lines
            left, right = (float(centre[label].loc[level, readout]) for level in BAND)
            figure.add_trace(go.Scatter(
                x=[left, right, right, left, left], y=[0, 0, top, top, 0], mode='lines',
                fill='toself', fillcolor=BAND_FILL, line=dict(width=0),
                name=f'{BAND[0]}–{BAND[1]}', legendgroup='band', showlegend=first),
                row=row, col=col)
            for level in LEVELS:
                value = float(centre[label].loc[level, readout])
                figure.add_trace(go.Scatter(
                    x=[value, value], y=[0, top], mode='lines', name=level, legendgroup=level,
                    showlegend=first,
                    line=dict(color=HISTOGRAM_COLORS[level], width=2)), row=row, col=col)
            figure.update_yaxes(range=[0, top], row=row, col=col)
        figure.update_yaxes(title_text='rows', title_font=dict(size=TICK_SIZE, color=MUTED),
                            row=row, col=1)

    figure.update_layout(
        template='plotly_white', width=1100, height=180 * len(READOUTS) + 200, bargap=0,
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=TEXT_SIZE, color=INK_SECONDARY),
        legend=dict(bgcolor=SURFACE, orientation='h', xanchor='center', x=0.5, yanchor='bottom',
                    y=1.1, font=dict(size=TICK_SIZE - 2), itemwidth=30, tracegroupgap=0),
        margin=dict(l=175, r=15, t=110, b=80))
    figure.update_xaxes(range=[edges[0], edges[-1]], gridcolor=GRID, zeroline=False,
                        linecolor=BASELINE, showline=True, ticks='outside', tickcolor=BASELINE,
                        dtick=0.5, tickfont=dict(size=TICK_SIZE, color=MUTED))
    figure.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=BASELINE, showline=True,
                        ticks='outside', tickcolor=BASELINE,
                        tickfont=dict(size=TICK_SIZE, color=MUTED))
    figure.update_annotations(font=dict(size=TITLE_SIZE, color=INK))
    # Row titles on the left, outside the y tick labels, read bottom to top
    figure.for_each_annotation(lambda a: a.update(x=0, xanchor='right', xshift=-95, textangle=-90)
                               if a.text in HISTOGRAM_ROW_TITLES.values() else None)
    figure.add_annotation(text='readout on the training 5th–95th percentile scale', x=0.5, y=0,
                          xref='paper', yref='paper', yshift=-45, yanchor='top', showarrow=False,
                          font=dict(size=TICK_SIZE, color=MUTED))
    return pdf(figure, page_margin=True)
