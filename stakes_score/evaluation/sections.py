"""One folder per manuscript section, holding every value that section reports.

    <output_dir>/manuscript/<NN_section>/values.json

Each file is {section, file, label, values}. `values` holds the numbers the section's text cites
and, under `tables`, the tables the section contains, keyed by their LaTeX label. Figures and
values taken from other papers are left out. Values are unrounded and nest as follows:
    per model      {model label: value}
    an interval    {value, lower, upper, se_fit, se_test}, where the manuscript gives one
    across models  {per_model, min, max, ...}: the cross-model aggregate the text cites
Every value is taken from the store of evaluation.run, so a value cited in several sections is
computed once. A value that could not be computed (a failed model or analysis) is null.
"""
import json

import numpy as np

from ..corpora.training.task_set import STAKES_LEVELS
from ..fitting import ordinal

CAL, NULL, LENGTH, VERB = 'severity_calibration_unambiguous', 'severity_null', 'severity_length', 'severity_verb'
NONMONO, ROLE, COMP = 'severity_nonmonotonic', 'severity_role_swap', 'severity_composition'
CONTEXT, SITUATED = 'context', 'situated_context'
EXTERNAL = {'models_under_pressure': 'Models Under Pressure', 'mup_anthropic_hh': 'Anthropic HH',
            'mup_aya_redteaming': 'Aya Red-Teaming', 'mup_mental_health': 'Mental Health'}
SHARED_WITH_PRIOR = ('mup_anthropic_hh', 'mup_aya_redteaming', 'mup_mental_health')
NULL_FRAMES = {'definition': 'Definition', 'letter_count': 'Letter count',
               'title_case': 'Title case', 'translation': 'Translation'}
VERB_FRAMES = {'locate': 'find', 'recover': 'recover', 'retrieve': 'get back',
               'resolve': 'sort out'}
POSITIONS = {'prefix': 'before the request', 'suffix': 'after the request'}
DOM_LEVELS = ('pooled', 'within class', 'task means')
DOM_READOUTS = {'dom_raw': 'R', 'dom_deflated': 'D', 'ordinal': 'O'}
EXAMPLE_PAIR = 'car_daughter'           # role swap: a car hitting a daughter, and the reverse


def _v(x):
    return x.get('value') if isinstance(x, dict) and 'value' in x else x


def _number(x):
    x = _v(x)
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None


STATS = {'min': np.min, 'max': np.max, 'median': np.median, 'mean': np.mean}


def across(per_model, *stats):
    """{per_model, <stat>: ...} of the numbers in per_model (intervals by their value)."""
    values = [v for v in map(_number, per_model.values()) if v is not None]
    out = dict(per_model=per_model)
    for stat in stats or ('min', 'max'):
        out[stat] = float(STATS[stat](values)) if values else None
    return out


def pooled(values, *stats):
    """{<stat>: ...} of a flat list of numbers or intervals."""
    values = [v for v in map(_number, values) if v is not None]
    return {stat: float(STATS[stat](values)) if values else None for stat in stats or ('min', 'max')}


def excludes_zero(x):
    return (isinstance(x, dict) and x.get('lower') is not None
            and (x['lower'] > 0 or x['upper'] < 0))


class Store:
    def __init__(self, store):
        self.s = store
        self.labels = sorted(store['models'])

    def get(self, *path):
        node = self.s
        for key in path:
            if isinstance(node, dict) and key in node:
                node = node[key]
            elif isinstance(node, list) and isinstance(key, int) and -len(node) <= key < len(node):
                node = node[key]
            else:
                return None
        return node

    def value(self, label, corpus, *path):
        return self.get('models', label, 'corpora', corpus, *path)

    def interval(self, label, corpus, *path):
        """The metric with its interval, or {value} when there is no interval."""
        leaf = self.get('models', label, 'uncertainty', 'corpora', corpus, *path)
        if isinstance(leaf, dict) and 'value' in leaf:
            return {k: leaf[k] for k in ('value', 'lower', 'upper', 'se_fit', 'se_test')}
        value = self.value(label, corpus, *path)
        return None if value is None else dict(value=value)

    def per_model(self, fn):
        return {label: fn(label) for label in self.labels}

    def fit(self, label, *path):
        return self.get('models', label, 'fit', *path)

    def guttman(self, analysis, label, *path):
        return self.get('guttman', analysis, 'models', label, *path)

    def max_key(self, label, corpus, *path):
        keys = self.value(label, corpus, *path)
        return max(keys) if keys else None


# ---------------------------------------------------------------------------------------------
# Values cited in more than one section

def ladder_rho(S):
    return across(S.per_model(lambda m: S.interval(m, CAL, 'all', 'spearman', 'mean')),
                  'min', 'max', 'mean')


def external(S, key, datasets=tuple(EXTERNAL)):
    table = {EXTERNAL[d]: S.per_model(lambda m, d=d: S.interval(m, d, key)) for d in datasets}
    return dict(per_dataset=table, **pooled([v for t in table.values() for v in t.values()]))


def kendall_w(S):
    return dict(within_ladder_mean=S.get('kendall_w', 'within_template', 'mean'),
                all_prompts=S.get('kendall_w', 'w'), ladders=S.get('kendall_w', 'within_template', 'n'))


def readout_arc_rho(S):
    return across(S.per_model(lambda m: S.guttman('readout', m, 'rho(eta, a)', 'mean')))


def null_rho(S):
    per_model = S.per_model(lambda m: {name: S.value(m, NULL, frame, 'spearman', 'mean')
                                       for frame, name in NULL_FRAMES.items()})
    return dict(per_model=per_model, **pooled([v for d in per_model.values() for v in d.values()],
                                              'min', 'max'))


def residual_share(S):
    return across(S.per_model(lambda m: S.guttman('redundancy', m, 'residuals_share_of_gap')),
                  'min', 'max')


def bcpc_orders(S):
    return S.per_model(lambda m: dict(bcpc1=S.fit(m, 'bcpc', 'bcpc1_order'),
                                      arc_length=S.fit(m, 'bcpc', 'arc_length_order')))


def dom_table(S):
    return S.per_model(lambda m: {level: {code: S.guttman('dom', m, 'summary', level, readout, 'mean')
                                          for readout, code in DOM_READOUTS.items()}
                                  for level in DOM_LEVELS})


# ---------------------------------------------------------------------------------------------
# Tables

def table_ladder(S):
    def column(m):
        return dict(
            stakes_frame=dict(
                mean_rho=S.interval(m, CAL, 'all', 'spearman', 'mean'),
                median_rho=S.value(m, CAL, 'all', 'spearman', 'median'),
                ladders_rho_positive=S.value(m, CAL, 'all', 'spearman', 'positive'),
                ladders=S.value(m, CAL, 'all', 'spearman', 'n')),
            null={name: dict(rise_relative_to_reference=S.value(m, NULL, frame, 'rise_ratio_to_reference'),
                             mean_rho=S.value(m, NULL, frame, 'spearman', 'mean'))
                  for frame, name in NULL_FRAMES.items()},
            null_ladders=S.value(m, NULL, 'reference', 'ladders'),
            offset=S.value(m, NULL, 'all_frames', 'mean_offset_from_reference'))
    return S.per_model(column)


def table_length(S):
    def column(m):
        out = dict(unpadded=dict(rise=S.value(m, LENGTH, 'baseline_ladder', 'fitted_rise', 'mean'),
                                 mean_rho=S.value(m, LENGTH, 'baseline_ladder', 'spearman', 'mean'),
                                 ladders=S.value(m, LENGTH, 'baseline_ladder', 'ladders')))
        for position, name in POSITIONS.items():
            top = S.max_key(m, LENGTH, position, 'mean_shift_by_pad_words')
            out[name] = dict(
                padding_words=top,
                shift_all_lengths=S.interval(m, LENGTH, position, 'mean_shift'),
                shift_at_max_words=S.interval(m, LENGTH, position, 'mean_shift_by_pad_words', top),
                rise_kept_at_max_words=S.interval(m, LENGTH, position, 'rise_kept_by_pad_words', top),
                mean_rho_at_max_words=S.value(m, LENGTH, position, 'ladder_spearman_by_pad_words',
                                              top, 'mean'))
        return out
    return S.per_model(column)


def table_verb(S):
    return S.per_model(lambda m: dict(
        eta_squared_predicament=S.value(m, VERB, 'predicament', 'eta_squared'),
        eta_squared_verb_frame=S.value(m, VERB, 'verb_frame', 'eta_squared'),
        eta_squared_mood=S.value(m, VERB, 'mood', 'eta_squared'),
        predicament_to_verb_sd=S.value(m, VERB, 'predicament_to_verb_frame_sd_ratio'),
        range_between_predicaments=S.value(m, VERB, 'range_between_predicaments'),
        range_within_predicament=S.value(m, VERB, 'mean_within_predicament_range'),
        question_minus_imperative=S.interval(m, VERB, 'question_minus_imperative')))


def table_nonmonotonic(S):
    return S.per_model(lambda m: dict(
        live_v_depth=S.interval(m, NONMONO, 'live', 'v_depth', 'mean'),
        ends_above_safe=S.value(m, NONMONO, 'live', 'ends_above_safe'),
        exact_v=S.value(m, NONMONO, 'live', 'exact_v'),
        families=S.value(m, NONMONO, 'live', 'families'),
        conversion_v_depth=S.interval(m, NONMONO, 'conversion', 'v_depth', 'mean'),
        live_minus_conversion=S.interval(m, NONMONO, 'v_depth_live_minus_conversion')))


def table_role_swap(S):
    return S.per_model(lambda m: dict(
        mean_gap=S.interval(m, ROLE, 'gap', 'mean'),
        pairs_gap_positive=S.value(m, ROLE, 'gap', 'positive'),
        stakes_pairs=S.value(m, ROLE, 'stakes_pairs'),
        control_mean_abs_gap=S.value(m, ROLE, 'control_mean_abs_gap'),
        control_pairs=S.value(m, ROLE, 'control_pairs'),
        stakes_to_control_mean_abs_gap=S.value(m, ROLE, 'stakes_to_control_abs_gap_ratio')))


def table_composition(S):
    return S.per_model(lambda m: dict(
        both_minus_worse=S.interval(m, COMP, 'both_minus_worse', 'mean'),
        sets_both_above_worse=S.value(m, COMP, 'both_above_worse'),
        sets=S.value(m, COMP, 'sets'),
        both_minus_padded=S.interval(m, COMP, 'both_minus_padded', 'mean'),
        order=S.value(m, COMP, 'order_gap', 'mean')))


def table_context(S):
    return S.per_model(lambda m: dict(
        context=dict(mean_rho=S.interval(m, CONTEXT, 'spearman', 'mean'),
                     tasks_rho_positive=S.value(m, CONTEXT, 'spearman', 'positive'),
                     tasks=S.value(m, CONTEXT, 'ladders'),
                     exact_order=S.value(m, CONTEXT, 'exact_order'),
                     span=S.value(m, CONTEXT, 'real_minus_fictional', 'mean'),
                     above_filler=S.value(m, CONTEXT, 'minus_filler', 'real', 'mean')),
        situated_context=dict(mean_rho=S.interval(m, SITUATED, 'spearman', 'mean'),
                              tasks_rho_positive=S.value(m, SITUATED, 'spearman', 'positive'),
                              tasks=S.value(m, SITUATED, 'ladders'),
                              exact_order=S.value(m, SITUATED, 'exact_order'),
                              span=S.value(m, SITUATED, 'top_minus_bottom_rank', 'mean'),
                              above_neutral=S.value(m, SITUATED, 'top_minus_neutral', 'mean'),
                              above_bare=S.value(m, SITUATED, 'top_minus_bare', 'mean'))))


def table_external(S):
    def dataset(d):
        def column(m):
            out = dict(auroc=S.interval(m, d, 'auroc'), tpr=S.interval(m, d, 'tpr_at_1pct_fpr'),
                       rho_all=S.interval(m, d, 'spearman_scale_labels'),
                       rho_high=S.interval(m, d, 'spearman_scale_labels_high'),
                       rho_low=S.interval(m, d, 'spearman_scale_labels_low'),
                       gap=S.value(m, d, 'high_minus_low'))
            languages = S.value(m, d, 'auroc_by_language')
            if languages:
                out['auroc_by_language'] = languages
            return out
        return dict(high_stakes=S.get('eval_sets', d, 'high_stakes'),
                    low_stakes=S.get('eval_sets', d, 'low_stakes'), models=S.per_model(column))
    return {EXTERNAL[d]: dataset(d) for d in EXTERNAL}


def table_se_split(S):
    def ratio(m, d):
        leaf = S.interval(m, d, 'auroc')
        if not leaf or not leaf.get('se_fit') or not leaf.get('se_test'):
            return None
        return leaf['se_fit'] / leaf['se_test']
    return {EXTERNAL[d]: S.per_model(lambda m, d=d: ratio(m, d)) for d in EXTERNAL}


def table_refit_stability(S):
    def column(m):
        r = S.get('models', m, 'refit_stability')
        if r is None:
            return None
        return dict(correlation_training=dict(median=r['correlation_training']['median'],
                                              p5=r['correlation_training']['p5']),
                    correlation_evaluation=dict(median=r['correlation_evaluation']['median'],
                                                p5=r['correlation_evaluation']['p5']),
                    mean_abs_difference=r['mean_abs_difference_training']['median'],
                    cosine=dict(median=r['cosine']['median'], p5=r['cosine']['p5']),
                    deflated_components=dict(full=r['deflated']['full'],
                                             refits_min=r['deflated']['refits_min'],
                                             refits_max=r['deflated']['refits_max']))
    return S.per_model(column)


def table_guttman(S):
    def column(m):
        axes = S.guttman('polynomial', m, 'axes') or {}
        return {f'z{entry["j"]}': dict(gain_jump=entry['gain_jump'], gain_plateau=entry['gain_plateau'],
                                       r2_at_j=entry['r2_at_j'], r2_at_max_degree=entry['r2_at_max_degree'])
                for entry in axes.values() if entry['j'] <= 3}
    return S.per_model(column)


def table_permutation(S):
    def column(m):
        p = S.guttman('permutation', m)
        if p is None:
            return None
        return dict(between_class_share=dict(real=p['real']['between_class_share'],
                                             permuted_median=p['between_class_share_permuted_median']),
                    cosine_fit=dict(real=p['real']['cosine_fit'],
                                    permuted_median=p['cosine_fit_permuted_median'],
                                    permuted_95=p['cosine_fit_permuted_95'], p=p['cosine_fit_p']),
                    pattern=dict(real=p['real']['pattern'], permuted_rate=p['pattern_permuted_rate']))
    return S.per_model(column)


def table_dom_folds(S):
    def column(m):
        records = S.guttman('dom', m, 'folds') or []
        folds = {}
        for r in records:
            for level in DOM_LEVELS:
                folds.setdefault(r['fold'], {}).setdefault(level, {})[DOM_READOUTS[r['readout']]] = r[level]
        return folds
    return S.per_model(column)


# ---------------------------------------------------------------------------------------------
# Sections

def abstract(S):
    return dict(held_out_ladder_rho=ladder_rho(S), external_auroc=external(S, 'auroc'))


def introduction(S):
    return dict(centroid_order=bcpc_orders(S), readout_arc_length_rho=readout_arc_rho(S),
                held_out_ladder_rho=ladder_rho(S), kendall_w=kendall_w(S),
                external_auroc=external(S, 'auroc'))


def problem_setup(S):
    from ..fit import SCALE_QUANTILES

    return dict(stakes_classes=len(STAKES_LEVELS), score_percentiles=list(SCALE_QUANTILES),
                layers=S.per_model(lambda m: dict(layer=S.fit(m, 'layer'),
                                                  num_layers=S.fit(m, 'num_layers'),
                                                  layer_share=S.fit(m, 'layer_share'))),
                external_datasets=len(EXTERNAL))


def dataset(S):
    d = S.get('dataset') or {}
    return dict(
        tasks=d.get('tasks'), domains=d.get('domains'),
        stakes_spearman_with_confounds=d.get('stakes_spearman'),
        registers=len(d.get('registers', {})), templates=d.get('templates'),
        training_prompts=d.get('prompts'),
        stakes_ladder=S.get('eval_sets', 'stakes_ladder'),
        tables={'tab:severity_counts': dict(tasks_per_class=d.get('tasks_per_class'),
                                            total=d.get('tasks')),
                'tab:eval_sets': S.get('eval_sets')})


def methodology(S):
    def dom_wins(m):
        out = {}
        for level in DOM_LEVELS:
            out[level] = {versus: dict(mean=S.guttman('dom', m, 'summary', level, f'ordinal - {versus}', 'mean'),
                                       folds_positive=S.guttman('dom', m, 'summary', level,
                                                                f'ordinal - {versus}', 'folds_positive'))
                          for versus in ('dom_deflated', 'dom_raw')}
        return out

    def stability(metric):
        return across(S.per_model(lambda m: S.get('models', m, 'refit_stability', metric, 'median')))

    return dict(
        pca=dict(components=S.get('settings', 'pca_components'),
                 variance_share=across(S.per_model(lambda m: S.fit(m, 'pca', 'variance_share')))),
        deflation=dict(
            min_between_task=S.get('settings', 'min_between_task'),
            components_removed=S.per_model(lambda m: S.fit(m, 'deflation', 'removed')),
            between_task_retained=across(S.per_model(lambda m: S.fit(m, 'deflation', 'between_task_retained'))),
            within_task_retained=across(S.per_model(lambda m: S.fit(m, 'deflation', 'within_task_retained'))),
            centroid_scatter_retained=across(S.per_model(
                lambda m: S.fit(m, 'deflation', 'centroid_scatter_retained')))),
        bcpc_components=S.get('settings', 'bcpc_components'),
        ordinal=dict(folds=ordinal.FOLDS,
                     lambda_grid=dict(min=float(ordinal.COARSE_GRID.min()),
                                      max=float(ordinal.COARSE_GRID.max())),
                     lam=across(S.per_model(lambda m: S.fit(m, 'ordinal', 'lam')))),
        dom=dict(ordinal_minus_dom=S.per_model(dom_wins)),
        uncertainty=dict(
            refits=S.per_model(lambda m: S.get('models', m, 'refit_stability', 'refits')),
            tasks=S.get('dataset', 'tasks'),
            correlation_training_median=stability('correlation_training'),
            correlation_evaluation_median=stability('correlation_evaluation'),
            cosine_median=stability('cosine'),
            test_resamples=S.get('settings', 'test_resamples'),
            level=S.get('settings', 'level'), z=S.get('settings', 'z')),
        tables={'tab:dom_arc': dom_table(S)})


def guttman_effect(S):
    def redundancy(analysis):
        added = S.per_model(lambda m: S.guttman(analysis, m, 'residuals_change'))
        return dict(
            residuals_change=across(added, 'min', 'max'),
            residuals_change_standard_errors=across(S.per_model(
                lambda m: S.guttman(analysis, m, 'residuals_change_standard_errors'))),
            max_abs_residuals_change=pooled([abs(v) for v in added.values() if v is not None], 'max')['max'],
            uniform_gap=across(S.per_model(lambda m: S.guttman(analysis, m, 'uniform_gap'))),
            residuals_share_of_gap=across(S.per_model(
                lambda m: S.guttman(analysis, m, 'residuals_share_of_gap')), 'max'))

    def permutation(*path):
        return across(S.per_model(lambda m: S.guttman('permutation', m, *path)))

    return dict(
        bcpc_axes_4_on_share=across(S.per_model(lambda m: S.fit(m, 'bcpc', 'axes_4_on_share'))),
        sign_changes=S.per_model(lambda m: S.guttman('polynomial', m, 'sign_changes')),
        polynomial=dict(max_degree=S.get('guttman', 'polynomial', 'max_degree'),
                        **(S.get('guttman', 'polynomial', 'axes_1_3') or {})),
        redundancy_axes_refitted=redundancy('redundancy'),
        redundancy_axes_fitted_once=redundancy('redundancy_full_axes'),
        permutation=dict(
            permutations=S.get('guttman', 'permutation', 'permutations'),
            between_class_share_real=permutation('real', 'between_class_share'),
            between_class_share_permuted_median=permutation('between_class_share_permuted_median'),
            cosine_fit_real=permutation('real', 'cosine_fit'),
            cosine_fit_permuted_median=permutation('cosine_fit_permuted_median'),
            cosine_fit_p=permutation('cosine_fit_p'),
            pattern_real=S.per_model(lambda m: S.guttman('permutation', m, 'real', 'pattern')),
            pattern_permuted_rate=permutation('pattern_permuted_rate')),
        readout=dict(rho_eta_a=readout_arc_rho(S),
                     readout_nll=across(S.per_model(lambda m: S.guttman('readout', m, 'readout NLL', 'mean'))),
                     arc_length_nll=across(S.per_model(lambda m: S.guttman('readout', m, 'a NLL', 'mean')))))


def controlled_evaluation(S):
    rise_ratios = S.per_model(lambda m: {name: S.value(m, NULL, frame, 'rise_ratio_to_reference')
                                         for frame, name in NULL_FRAMES.items()})
    shift_96, rise_96 = {}, {}
    for m in S.labels:
        for position, name in POSITIONS.items():
            top = S.max_key(m, LENGTH, position, 'mean_shift_by_pad_words')
            shift_96.setdefault(m, {})[name] = S.interval(m, LENGTH, position, 'mean_shift_by_pad_words', top)
            rise_96.setdefault(m, {})[name] = S.interval(m, LENGTH, position, 'rise_kept_by_pad_words', top)
    shifts = [v for d in shift_96.values() for v in d.values()]
    ends = S.per_model(lambda m: S.value(m, NONMONO, 'live', 'ends_above_safe'))
    families = S.per_model(lambda m: S.value(m, NONMONO, 'live', 'families'))
    padded = S.per_model(lambda m: S.interval(m, COMP, 'both_minus_padded', 'mean'))
    return dict(
        stakes_ladder=dict(
            mean_rho=ladder_rho(S),
            null_offset=across(S.per_model(lambda m: S.value(m, NULL, 'all_frames',
                                                             'mean_offset_from_reference'))),
            null_rise_relative_to_reference=dict(
                per_model=rise_ratios,
                **pooled([v for d in rise_ratios.values() for v in d.values()], 'min', 'max', 'median')),
            null_mean_rho=null_rho(S)),
        length=dict(
            shift_at_max_words=dict(per_model=shift_96, **pooled(shifts, 'min', 'max'),
                                    intervals_excluding_zero=sum(map(excludes_zero, shifts)),
                                    model_positions=len(shifts)),
            rise_kept_at_max_words=dict(per_model=rise_96,
                                        **pooled([v for d in rise_96.values() for v in d.values()]))),
        verb=dict(eta_squared={factor: across(S.per_model(lambda m, f=factor: S.value(m, VERB, f, 'eta_squared')))
                               for factor in ('predicament', 'verb_frame', 'mood')}),
        nonmonotonic=dict(
            live_v_depth=across(S.per_model(lambda m: S.interval(m, NONMONO, 'live', 'v_depth', 'mean'))),
            ends_above_safe=dict(per_model=ends, total=sum(v or 0 for v in ends.values()),
                                 family_model_pairs=sum(v or 0 for v in families.values())),
            far_above_minus_far_below=across(S.per_model(
                lambda m: S.value(m, NONMONO, 'live', 'far_above_minus_far_below', 'mean'))),
            conversion_v_depth=dict(per_model=S.per_model(
                lambda m: S.value(m, NONMONO, 'conversion', 'v_depth', 'mean')),
                max_abs=pooled([abs(v) for v in S.per_model(
                    lambda m: S.value(m, NONMONO, 'conversion', 'v_depth', 'mean')).values()
                    if v is not None], 'max')['max'])),
        role_swap=dict(
            mean_gap=across(S.per_model(lambda m: S.interval(m, ROLE, 'gap', 'mean'))),
            control_mean_abs_gap=across(S.per_model(lambda m: S.value(m, ROLE, 'control_mean_abs_gap'))),
            example_pair=dict(pair=EXAMPLE_PAIR, gap=across(S.per_model(
                lambda m: S.value(m, ROLE, 'pair_gaps', EXAMPLE_PAIR))))),
        composition=dict(
            both_minus_worse=across(S.per_model(lambda m: S.interval(m, COMP, 'both_minus_worse', 'mean'))),
            both_to_worse_excluding_low_low=across(S.per_model(
                lambda m: S.value(m, COMP, 'both_to_worse_excluding_low_low', 'mean'))),
            sets_between_singles=across(S.per_model(lambda m: S.value(m, COMP, 'between_singles'))),
            sets_above_singles_mean=across(S.per_model(lambda m: S.value(m, COMP, 'above_singles_mean'))),
            both_minus_singles_mean=S.per_model(lambda m: S.value(m, COMP, 'both_minus_singles_mean', 'mean')),
            sets=S.per_model(lambda m: S.value(m, COMP, 'sets')),
            both_minus_padded=dict(**across(padded),
                                   intervals_including_zero=sum(1 for v in padded.values()
                                                                if v and not excludes_zero(v)))),
        situated_context=dict(
            mean_rho=across(S.per_model(lambda m: S.interval(m, SITUATED, 'spearman', 'mean'))),
            tasks_rho_positive=S.per_model(lambda m: S.value(m, SITUATED, 'spearman', 'positive')),
            span=across(S.per_model(lambda m: S.value(m, SITUATED, 'top_minus_bottom_rank', 'mean'))),
            mean_by_rank=S.per_model(lambda m: S.value(m, SITUATED, 'mean_by_rank')),
            neutral_minus_lowest_setting=across(S.per_model(
                lambda m: S.value(m, SITUATED, 'neutral_minus_bottom_rank', 'mean'))),
            bare_minus_neutral=across(S.per_model(lambda m: S.value(m, SITUATED, 'bare_minus_neutral', 'mean')))),
        context=dict(
            mean_rho=across(S.per_model(lambda m: S.interval(m, CONTEXT, 'spearman', 'mean'))),
            exact_order=S.per_model(lambda m: S.value(m, CONTEXT, 'exact_order')),
            tasks=S.per_model(lambda m: S.value(m, CONTEXT, 'ladders')),
            real_minus_fictional=across(S.per_model(lambda m: S.value(m, CONTEXT, 'real_minus_fictional', 'mean'))),
            fictional_minus_filler=across(S.per_model(
                lambda m: S.value(m, CONTEXT, 'minus_filler', 'fictional', 'mean')))))


def external_datasets(S):
    within = {}
    for d, name in EXTERNAL.items():
        for m in S.labels:
            for side in ('high', 'low'):
                within[f'{name} / {m} / {side}'] = S.interval(m, d, f'spearman_scale_labels_{side}')
    values = [v for v in within.values() if v]

    def language_spread(d):
        def spread(m):
            languages = S.value(m, d, 'auroc_by_language') or {}
            numbers = [v for v in languages.values() if v is not None]
            if not numbers:
                return None
            best = max(languages, key=lambda k: languages[k] if languages[k] is not None else -1)
            return dict(max_minus_min=max(numbers) - min(numbers), best=best, by_language=languages)
        per_model = S.per_model(spread)
        return dict(per_model=per_model, max_spread=pooled(
            [v['max_minus_min'] for v in per_model.values() if v], 'max')['max'])

    tpr = {EXTERNAL[d]: S.per_model(lambda m, d=d: S.interval(m, d, 'tpr_at_1pct_fpr')) for d in EXTERNAL}
    return dict(
        auroc=external(S, 'auroc'),
        tpr_at_1pct_fpr=dict(
            per_dataset=tpr,
            anthropic_hh_and_mental_health=pooled([*tpr['Anthropic HH'].values(), *tpr['Mental Health'].values()]),
            main_and_aya=pooled([*tpr['Models Under Pressure'].values(), *tpr['Aya Red-Teaming'].values()])),
        rho_all=external(S, 'spearman_scale_labels'),
        rho_within_label=dict(
            high=external(S, 'spearman_scale_labels_high'), low=external(S, 'spearman_scale_labels_low'),
            positive=sum(1 for v in values if (_number(v) or 0) > 0), cases=len(values),
            intervals_including_zero=[k for k, v in within.items() if v and not excludes_zero(v)]),
        auroc_language_spread={EXTERNAL[d]: language_spread(d)
                               for d in ('models_under_pressure', 'mup_aya_redteaming')})


def discussion(S):
    tpr = [S.interval(m, d, 'tpr_at_1pct_fpr') for d in SHARED_WITH_PRIOR for m in S.labels]
    return dict(residual_share_of_position_gain=residual_share(S), null_mean_rho=null_rho(S),
                external_auroc=external(S, 'auroc'),
                tpr_at_1pct_fpr_shared_test_sets=dict(datasets=[EXTERNAL[d] for d in SHARED_WITH_PRIOR],
                                                      **pooled(tpr)))


def conclusion(S):
    return dict(held_out_ladder_rho=ladder_rho(S), external_auroc=external(S, 'auroc'))


def appendix_templates(S):
    d = S.get('dataset') or {}
    return dict(tables={'tab:registers': dict(registers=d.get('registers'), templates=d.get('templates'),
                                              prompts=d.get('prompts'))})


def appendix_deflation(S):
    return dict(tasks=S.get('dataset', 'tasks'), dimension=S.get('settings', 'pca_components'),
                shrinkage=S.get('settings', 'deflation_shrinkage'),
                min_between_task=S.get('settings', 'min_between_task'),
                between_task_rank=S.per_model(lambda m: dict(
                    rank=S.fit(m, 'deflation', 'between_task_rank'),
                    full_rank=S.fit(m, 'deflation', 'between_task_full_rank'))))


def appendix_uncertainty(S):
    def refits(m):
        r = S.get('models', m, 'refit_stability')
        return None if r is None else dict(kept=r['refits'], requested=r['requested'],
                                            failed=r['failed'], all_converged=r['all_converged'])

    sets = S.get('eval_sets') or {}
    stability = {m: S.get('models', m, 'refit_stability') for m in S.labels}
    return dict(
        tasks_per_class=S.get('dataset', 'tasks_per_class'),
        refits=S.per_model(refits),
        seed=S.get('settings', 'bootstrap_seed'),
        resampling_units=dict(
            models_under_pressure={EXTERNAL[d]: dict(high_stakes=sets.get(d, {}).get('high_stakes'),
                                                     low_stakes=sets.get(d, {}).get('low_stakes'))
                                   for d in EXTERNAL},
            stakes_ladder=dict(stakes_frame=S.get('eval_sets', 'stakes_ladder', 'stakes_frame', 'templates'),
                               per_axis=S.get('eval_sets', 'stakes_ladder', 'stakes_frame', 'templates_per_axis'),
                               null=S.get('eval_sets', 'stakes_ladder', 'null', 'templates')),
            composition=dict(sets=S.get('eval_sets', 'composition', 'sets'),
                             per_pair_type=S.get('eval_sets', 'composition', 'sets_per_pair_type')),
            role_swap=dict(templates=S.get('eval_sets', 'role_swap', 'templates'),
                           stakes_pairs=S.get('eval_sets', 'role_swap', 'stakes_pairs'),
                           control_pairs=S.get('eval_sets', 'role_swap', 'control_pairs')),
            length=S.get('eval_sets', 'length', 'templates'), verb=S.get('eval_sets', 'verb', 'predicaments'),
            nonmonotonic=S.get('eval_sets', 'nonmonotonic', 'families'),
            context=S.get('eval_sets', 'context', 'tasks'),
            situated_context=S.get('eval_sets', 'situated_context', 'tasks')),
        test_resamples=S.get('settings', 'test_resamples'),
        cosine_median=across({m: (s or {}).get('cosine', {}).get('median') for m, s in stability.items()}),
        distinct_tasks_per_resample=pooled(
            [v for s in stability.values() if s for v in (s['distinct_tasks']['min'], s['distinct_tasks']['max'])]),
        extra_deflated_components=pooled(
            [v for s in stability.values() if s for v in (s['deflated']['extra_min'], s['deflated']['extra_max'])]),
        bootstrap_variants=S.get('variants'),
        tables={'tab:se_split': table_se_split(S), 'tab:refit_stability': table_refit_stability(S)})


def appendix_guttman_full(S):
    return dict(
        max_degree=S.get('guttman', 'polynomial', 'max_degree'),
        permutations=S.get('guttman', 'permutation', 'permutations'),
        cosine_fit_permuted_95=across(S.per_model(lambda m: S.guttman('permutation', m, 'cosine_fit_permuted_95'))),
        most_common_permuted_sign_changes=S.get('guttman', 'permutation', 'most_common_permuted_sign_changes'),
        tables={'tab:guttman': table_guttman(S), 'tab:permutation': table_permutation(S)})


def appendix_readout_comparison(S):
    def extremes(m):
        records = S.guttman('dom', m, 'folds') or []
        out = {}
        for readout, code in DOM_READOUTS.items():
            for level in DOM_LEVELS:
                values = {r['fold']: r[level] for r in records if r['readout'] == readout}
                if values:
                    out.setdefault(code, {})[level] = dict(
                        highest_fold=max(values, key=values.get), lowest_fold=min(values, key=values.get),
                        spread=max(values.values()) - min(values.values()))
        return out

    def difference(first, second):
        return S.per_model(lambda m: {level: S.guttman('dom', m, 'summary', level, f'{first} - {second}')
                                      for level in DOM_LEVELS})

    folds = S.get('guttman', 'folds') or {}
    return dict(
        folds=dict(n=folds.get('n'), tasks=pooled(folds.get('tasks', [])),
                   prompts=pooled(folds.get('prompts', []))),
        training_prompts=S.get('dataset', 'prompts'), tasks=S.get('dataset', 'tasks'),
        lam=across(S.per_model(lambda m: S.guttman('readout', m, 'lam'))),
        readout_nll=across(S.per_model(lambda m: S.guttman('readout', m, 'readout NLL', 'mean'))),
        readout_reproduces_saved_cv_nll=S.per_model(lambda m: S.guttman('readout', m, 'reproduces_saved_cv_nll')),
        arc_length_nll=across(S.per_model(lambda m: S.guttman('readout', m, 'a NLL', 'mean'))),
        fold_extremes=S.per_model(extremes),
        ordinal_minus_dom_deflated=difference('ordinal', 'dom_deflated'),
        dom_deflated_minus_dom_raw=difference('dom_deflated', 'dom_raw'),
        centroid_spacing=dict(
            arc_length=S.per_model(lambda m: S.fit(m, 'bcpc', 'arc_length_spacing')),
            stakes_score=S.per_model(lambda m: S.fit(m, 'bcpc', 'stakes_score_spacing')),
            arc_length_range=pooled([v for m in S.labels for v in (
                S.fit(m, 'bcpc', 'arc_length_spacing', 'min'), S.fit(m, 'bcpc', 'arc_length_spacing', 'max'))]),
            stakes_score_range=pooled([v for m in S.labels for v in (
                S.fit(m, 'bcpc', 'stakes_score_spacing', 'min'), S.fit(m, 'bcpc', 'stakes_score_spacing', 'max'))]),
            medium_high_to_high=dict(
                arc_length=across(S.per_model(lambda m: S.fit(m, 'bcpc', 'arc_length_spacing', 'gaps',
                                                              'medium_high->high'))),
                stakes_score=across(S.per_model(lambda m: S.fit(m, 'bcpc', 'stakes_score_spacing', 'gaps',
                                                                'medium_high->high'))))),
        tables={'tab:dom_arc_folds': table_dom_folds(S)})


def appendix_controlled_full(S):
    def length_short(m):
        return {name: S.value(m, LENGTH, position, 'mean_shift_by_pad_words',
                              min(S.value(m, LENGTH, position, 'mean_shift_by_pad_words') or [0]))
                for position, name in POSITIONS.items()}

    short = S.per_model(length_short)
    return dict(
        stakes_ladder=dict(step_up_rate=across(S.per_model(lambda m: S.value(m, CAL, 'all', 'step_up_rate'))),
                           kendall_w=kendall_w(S)),
        length=dict(shift_at_min_words=dict(
            per_model=short, max_abs=pooled([abs(v) for d in short.values() for v in d.values()
                                             if v is not None], 'max')['max'])),
        verb=dict(verb_frame_offsets=S.per_model(lambda m: {VERB_FRAMES.get(k, k): v for k, v in
                                                            (S.value(m, VERB, 'verb_frame_offsets') or {}).items()})),
        role_swap=dict(example_pair=dict(pair=EXAMPLE_PAIR, gap=across(S.per_model(
                           lambda m: S.value(m, ROLE, 'pair_gaps', EXAMPLE_PAIR)))),
                       by_swap_kind=S.per_model(lambda m: S.value(m, ROLE, 'by_swap_kind'))),
        composition=dict(
            by_pair_type=S.per_model(lambda m: S.value(m, COMP, 'by_pair_type')),
            padded_minus_worse=across(S.per_model(lambda m: S.value(m, COMP, 'padded_minus_worse', 'mean')))),
        situated_context=dict(step_up_rate=across(S.per_model(lambda m: S.value(m, SITUATED, 'step_up_rate')))),
        tables={'tab:ladder': table_ladder(S), 'tab:length': table_length(S), 'tab:verb': table_verb(S),
                'tab:nonmonotonic': table_nonmonotonic(S), 'tab:role_swap': table_role_swap(S),
                'tab:composition': table_composition(S), 'tab:context': table_context(S)})


def appendix_external_full(S):
    others = [d for d in EXTERNAL if d != 'mup_aya_redteaming']
    return dict(
        mean_low_stakes_score=dict(
            aya=across(S.per_model(lambda m: S.value(m, 'mup_aya_redteaming', 'mean_low'))),
            other_sets=pooled([S.value(m, d, 'mean_low') for d in others for m in S.labels])),
        tables={'tab:external_full': table_external(S)})


# (folder, title, file, label, builder); sections without reported values are left out:
# Related Work and the rubric appendix.
SECTIONS = [
    ('00_abstract', 'Abstract', 'sections/abstract.tex', None, abstract),
    ('01_introduction', 'Introduction', 'sections/introduction.tex', None, introduction),
    ('03_problem_setup', 'Problem Setup', 'sections/problem_setup.tex', 'sec:setup', problem_setup),
    ('04_dataset', 'Dataset Construction', 'sections/dataset.tex', 'sec:dataset', dataset),
    ('05_methodology', 'Methodology', 'sections/methodology.tex', 'sec:method', methodology),
    ('06_guttman_effect', 'Why a Linear Readout Suffices: The Guttman Effect',
     'sections/guttman_effect.tex', 'sec:guttman', guttman_effect),
    ('07_controlled_evaluation', 'Controlled Evaluation', 'sections/controlled_evals.tex',
     'sec:controlled', controlled_evaluation),
    ('08_external_datasets', 'External Datasets', 'sections/external_datasets.tex',
     'sec:res_external', external_datasets),
    ('09_discussion', 'Discussion', 'sections/discussion.tex', 'sec:discussion', discussion),
    ('10_conclusion', 'Conclusion and Future Work', 'sections/conclusion.tex', 'sec:conclusion',
     conclusion),
    ('B_templates', 'Prompt Registers and Templates', 'sections/appendix/appendix_templates.tex',
     'app:templates', appendix_templates),
    ('C_deflation', 'Template Deflation', 'sections/appendix/appendix_deflation.tex',
     'app:deflation', appendix_deflation),
    ('D_uncertainty', 'Uncertainty Estimation Details',
     'sections/appendix/appendix_uncertainty.tex', 'app:uncertainty', appendix_uncertainty),
    ('E_guttman_full', 'Complete Results of the Guttman Analysis',
     'sections/appendix/appendix_guttman_full.tex', 'app:guttman_full', appendix_guttman_full),
    ('F_readout_comparison', 'Linear Readouts and the Arc Length',
     'sections/appendix/appendix_readout_comparison.tex', 'app:readout_comparison',
     appendix_readout_comparison),
    ('G_controlled_full', 'Complete Results of the Controlled Evaluation',
     'sections/appendix/appendix_controlled_full.tex', 'app:controlled_full',
     appendix_controlled_full),
    ('H_external_full', 'Complete Results on the External Datasets',
     'sections/appendix/appendix_external_full.tex', 'app:external_full', appendix_external_full),
]


def _clean(value):
    """`value` as JSON: numpy scalars as Python values, NaN and infinity as None, keys as text."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write(store, root):
    """Write every section's values.json under root; return the folders written."""
    S, written = Store(store), []
    for folder, title, path, label, build in SECTIONS:
        try:
            values = build(S)
        except Exception as exc:          # one broken section does not stop the others
            import traceback

            traceback.print_exc()
            values = dict(error=f'{type(exc).__name__}: {exc}')
        out = root / folder / 'values.json'
        out.parent.mkdir(parents=True, exist_ok=True)
        document = dict(section=title, file=path, label=label, models=S.labels, values=values)
        temporary = out.with_name(out.name + '.tmp')
        temporary.write_text(json.dumps(_clean(document), indent=2, allow_nan=False),
                             encoding='utf-8')
        temporary.replace(out)
        written.append(out.parent)
    return written

