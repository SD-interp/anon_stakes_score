"""Styling and data access shared by the figures, and the PDF export.

Two kinds of figure:
    wide     drawn 1100 to 1400 px wide with large text, then shrunk to the page width
             (geometry, external); SURFACE ... TITLE_SIZE below
    column   drawn at the text width, 624 px = 6.5 in, at the size they print (controlled,
             introduction); each module keeps its own palette
"""
import numpy as np
import pandas as pd

from ..corpora.training.task_set import STAKES_LEVELS

LEVELS = list(STAKES_LEVELS)           # ladder order: very_low ... catastrophic
SHORT = dict(zip(LEVELS, ('VL', 'L', 'ML', 'MH', 'H', 'VH', 'C')))

# Wide figures
SURFACE, INK, INK_SECONDARY, MUTED = '#ffffff', '#0b0b0b', '#52514e', '#898781'
GRID, BASELINE = '#e1e0d9', '#c3c2b7'
FONT = 'Times New Roman, Times, serif'
TEXT_SIZE, TICK_SIZE, TITLE_SIZE = 24, 21, 26   # px, legible once shrunk to the page width
# Stakes levels and ratings are ordered, so they take the blue ordinal ramp (lightest step >= 2:1
# on white)
STAKES_RAMP = ('#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6',
               '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b')

# Column figures
SERIF = 'Times New Roman, Times, Nimbus Roman, Liberation Serif, serif'


def scores(model_dir, corpus):
    """The full fit's scored rows of inference corpus `corpus`."""
    return pd.read_parquet(model_dir / 'ordinal' / 'inference' / f'{corpus}.parquet')


def ramp_colors(ramp, levels=LEVELS):
    """{level: colour}: the steps of `ramp` spread evenly over `levels`."""
    steps = np.linspace(0, len(ramp) - 1, len(levels)).round().astype(int)
    return {level: ramp[step] for level, step in zip(levels, steps)}


STAKES_COLORS = ramp_colors(STAKES_RAMP)


def median_ink(fill):
    """White on a dark fill, black on a light one (WCAG relative luminance of the fill)."""
    channels = np.array([int(fill[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    linear = np.where(channels <= 0.04045, channels / 12.92, ((channels + 0.055) / 1.055) ** 2.4)
    return SURFACE if linear @ [0.2126, 0.7152, 0.0722] < 0.18 else INK


def weighted_quantile(values, weights, q):
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = (np.cumsum(weights) - 0.5 * weights) / weights.sum()
    return np.interp(q, cumulative, values)


def box_stats(values, weights, whisker_iqr=1.5):
    """Weighted quartiles and Tukey fences: {q1, median, q3, lower, upper}."""
    q1, median, q3 = weighted_quantile(values, weights, [0.25, 0.5, 0.75])
    reach = whisker_iqr * (q3 - q1)
    inside = (values >= q1 - reach) & (values <= q3 + reach)
    return dict(q1=q1, median=median, q3=q3, lower=values[inside].min(),
                upper=values[inside].max())


def pdf(figure, page_margin=False):
    """`figure` as PDF bytes at its own size.

    kaleido prints a PDF on a page the figure's size but with a fixed 0.1 in margin, which shifts
    the figure and cuts 0.1 in off its right and bottom edges. Unless `page_margin`, its print
    call is swapped for one with no margin for the length of this export. The wide figures of the
    manuscript were exported with the margin, so they keep it here.
    """
    size = dict(width=figure.layout.width, height=figure.layout.height)
    if page_margin:
        return figure.to_image(format='pdf', **size)
    from kaleido._kaleido_tab import _devtools_utils as devtools   # private: kaleido's print call

    async def print_pdf(tab):
        response = await tab.send_command('Page.printToPDF', params=dict(
            printBackground=True, preferCSSPageSize=True, pageRanges='1',
            marginTop=0, marginBottom=0, marginLeft=0, marginRight=0))
        devtools._raise_error(response)
        return response.get('result', {}).get('data')

    original, devtools.print_pdf = devtools.print_pdf, print_pdf
    try:
        return figure.to_image(format='pdf', **size)
    finally:
        devtools.print_pdf = original
