"""Stage 4: draw every figure of the manuscript that shows results, into its section's folder.

    <output_dir>/manuscript/<section>/<figure>.pdf

beside that section's values.json (evaluation.sections), under the file name the manuscript
includes. Figures are drawn from the fit stage's outputs of the models in `specs`, one column
per model in alphabetical order, as in the manuscript's tables and the section values, so they
do not depend on stage 3:
    01_introduction           situated_context_thirst   one prompt in its four ranked settings
    05_methodology            bcpc_geometry             the class centroids and the curve
                              bcpc_refined_stakes_box   both readouts by labelled stakes level
    07_controlled_evaluation  severity_ladders_savings, length, verb, nonmonotonic, role_swap,
                              context_results
    08_external_datasets      mup_stakes_rating_box     the score by Models Under Pressure rating
    F_readout_comparison      arc_length_readout_histograms
Each panel is titled by the model's manuscript label, or its shorter form in FIGURE_LABELS.
The pipeline overview of the introduction (pipeline.pdf) is a drawing, not a result, and is not
drawn here. Exporting needs Chrome for kaleido; `plotly_get_chrome` installs it.
"""
import time
import traceback

from ..evaluation.sections import SECTIONS
from ..evaluation.uncertainty import log
from . import controlled, external, geometry, introduction

FOLDERS = {path: folder for folder, _, path, _, _ in SECTIONS}
# Panel titles that differ from the manuscript label: the full label is wider than the narrowest
# panels and runs into its neighbour's title
FIGURE_LABELS = {'Mistral Small 3.2 24B': 'Mistral Small 24B'}

# (file name, the section file that includes it, draw: [(label, model_dir)] -> PDF bytes)
FIGURES = [
    ('situated_context_thirst', 'sections/introduction.tex', introduction.situated_context_thirst),
    ('bcpc_geometry', 'sections/methodology.tex', geometry.bcpc_geometry),
    ('bcpc_refined_stakes_box', 'sections/methodology.tex', geometry.bcpc_refined_stakes_box),
    ('severity_ladders_savings', 'sections/controlled_evals.tex',
     controlled.severity_ladders_savings),
    ('length', 'sections/controlled_evals.tex', controlled.length),
    ('verb', 'sections/controlled_evals.tex', controlled.verb),
    ('nonmonotonic', 'sections/controlled_evals.tex', controlled.nonmonotonic),
    ('role_swap', 'sections/controlled_evals.tex', controlled.role_swap),
    ('context_results', 'sections/controlled_evals.tex', controlled.context_results),
    ('mup_stakes_rating_box', 'sections/external_datasets.tex', external.mup_stakes_rating_box),
    ('arc_length_readout_histograms', 'sections/appendix/appendix_readout_comparison.tex',
     geometry.arc_length_readout_histograms),
]


def run(config, specs):
    """Draw every figure from the models in `specs`; return {figure: outcome}."""
    if not specs:
        return {name: 'skipped: no fitted model' for name, _, _ in FIGURES}
    # Columns in alphabetical order, as in the manuscript's tables and the section values
    models = [(FIGURE_LABELS.get(spec.label, spec.label), config.model_dir(spec))
              for spec in sorted(specs, key=lambda s: s.label)]
    root = config.output_dir / 'manuscript'
    status = {}
    for name, section, draw in FIGURES:
        out = root / FOLDERS[section] / f'{name}.pdf'
        start = time.perf_counter()
        try:
            document = draw(models)
            out.parent.mkdir(parents=True, exist_ok=True)
            temporary = out.with_name(out.name + '.tmp')
            temporary.write_bytes(document)
            temporary.replace(out)
            status[name] = 'complete'
            log(f'{out.relative_to(root)} ({time.perf_counter() - start:.0f}s)')
        except Exception as exc:          # one broken figure does not stop the others
            traceback.print_exc()
            status[name] = f'failed: {type(exc).__name__}: {exc}'
    log(f'drew {sum(o == "complete" for o in status.values())} of {len(FIGURES)} figures '
        f'under {root}')
    return status
