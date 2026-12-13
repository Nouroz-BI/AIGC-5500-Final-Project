"""Build the tables used in the report and the recording from the same frozen runs."""

from pathlib import Path

import pandas as pd


LABELS = {
    'baseline_mlp': 'Pooled MLP', 'scratch_cnn': 'Scratch CNN',
    'scratch_cnn_no_warmup': 'CNN without warm-up', 'head_only': 'Head only',
    'low_rank_adapters': 'Low-rank adapters', 'full_depth_dependent': 'Full FP32',
    'random_init_control': 'Random ResNet-18', 'labels_only_student': 'Labels only',
    'distilled_student': 'Distilled student', 'dynamic_int8': 'Dynamic INT8',
    'static_int8_per_channel': 'INT8 per channel', 'static_int8_per_tensor': 'INT8 per tensor',
    'full_depth_dependent_weighted': 'Weighted FP32',
    'no_additions': 'No additions', 'equal_count_real_repeat': 'Repeat real',
    'conditional_vae_generated': 'Generated', 'always_cheap': 'Always CNN',
    'always_expensive': 'Always ResNet', 'always_review': 'Always review',
    'gradient': 'Learned router', 'confidence': 'Confidence rule',
    'oracle': 'Oracle', 'scratch_cnn_weighted': 'Weighted CNN',
}


def percent(value):
    return f'{100 * value:.2f}%'


def series(values, scale = 100, digits = 2):
    return ' / '.join(f'{scale * v:.{digits}f}' for v in values)


def spread(values, scale = 100, digits = 2):
    return f'{scale * values.mean():.{digits}f} ± {scale * values.std():.{digits}f}'


def by_seed(frame, key):
    """Require one observation per training seed before summarizing a method."""
    for method, group in frame.groupby(key, sort = False):
        group = group.sort_values('seed')
        if group.seed.tolist() != [0, 1, 2]:
            raise ValueError(f'Incomplete or duplicated seeds for {method}')
        yield method, group


def report_tables(root, master):
    results = Path(root) / 'results'
    master = Path(master)
    tables = {}

    def add(name, headers, rows):
        tables[name] = pd.DataFrame(rows, columns = headers.split('|'))

    def read(relative):
        return pd.read_csv(results / relative)

    splits = read('data_audit/final_split_summary.csv').set_index('split')
    add('splits', 'Split|Images|Textiles|Low contrast|Purpose', [
        [label, *[f'{splits.loc[key, field]:,}' for field in ('images', 'textiles', 'low_contrast')], role]
        for key, label, role in [('train', 'Training', 'Learn weights'), ('holdout', 'Holdout', 'Fit policies'),
                                 ('val', 'Validation', 'Select models'), ('test', 'Test', 'Check frozen rule')]
    ])

    # The numbered studies store original training times, including all ten epochs.
    for name, folder in [('foundations', 'foundations/study_223d9b170280de72'),
                         ('adaptation', 'adaptation/study_97fb2041c7d85535'),
                         ('generation', 'generated_data/study_493a7b9b36b1754c')]:
        data = read(folder + '/per_seed_metrics.csv')
        records, times = [], []
        for key, group in by_seed(data, 'condition' if name == 'generation' else 'method'):
            records.append([LABELS[key], series(group.macro_f1), spread(group.macro_f1),
                            series(group.textile_tp, 1, 0), spread(group.textile_recall)])
            if name == 'adaptation':
                times.append([LABELS[key], f'{group.trainable_parameters.iloc[0]:,}',
                              series(group.training_loop_seconds, 1, 1), spread(group.training_loop_seconds, 1, 1)])
        add(name, 'Method|Macro F1 by seed|F1 ± SD|Hits of 47|Recall ± SD', records)
        if times:
            add('training', 'Method|Trainable|Seconds by seed|Seconds ± SD', times)

    # The oracle has access to labels and cannot be timed as a deployable router.
    policies = read('decision_layer/validation_v2/per_seed.csv')
    replay = read('decision_layer/validation_v2/measured_costs.csv')
    routing, measured = [], []
    for key, group in by_seed(policies, 'policy'):
        routing.append([LABELS[key], series(group.mean_reward, 1, 3), spread(group.mean_reward, 1, 3),
                        percent(group.expensive_rate.mean()), percent(group.review_rate.mean()),
                        percent(group.recall.mean())])
    for key, group in by_seed(replay, 'policy'):
        measured.append([LABELS[key], series(group.measured_reward, 1, 3),
                         spread(group.measured_reward, 1, 3), f'{group.median_ms.mean():.3f}',
                         f'{group.p95_ms.mean():.3f}'])
    add('routing', 'Policy|Reward by seed|Mean ± SD|ResNet|Review|Recall', routing)
    add('replay', 'Policy|Reward by seed|Mean ± SD|Median ms|P95 ms', measured)

    ref = 'compression_cost/reference_cpu_20261213T072227Z/'
    weighted = 'trust/reference_weighted_20261213T082037Z/'
    test = 'final_test/frozen_weighted_d4a13f913378/'
    study = 'trust/study_018c41c15ce356ff/'
    methods = read(ref + 'audit_per_seed.csv')
    timing = read(ref + 'benchmark_repeats.csv')
    budget = pd.read_csv(master / 'candidate_summary.csv').set_index('method')
    chosen = 'full_depth_dependent_weighted'
    if len(budget) != 22 or budget.index[budget.seeds_passing == 3].tolist() != [chosen]:
        raise ValueError('The candidate list or decision changed. Review the report before release.')

    costs, scores, comparison = [], [], []
    for key in ['full_depth_dependent', 'labels_only_student', 'distilled_student',
                'dynamic_int8', 'static_int8_per_tensor', 'static_int8_per_channel']:
        group = methods[methods.method == key].sort_values('seed')
        peak = timing.loc[timing.method == key, 'peak_process_rss_mb'].max()
        scores.append([LABELS[key], series(group.macro_f1), spread(group.macro_f1),
                       series(group.textile_tp, 1, 0), spread(group.textile_recall)])
        costs.append([LABELS[key], f'{group.state_mb.max():.2f}', f'{group.mean_repeat_median_ms.mean():.2f}',
                      f'{group.mean_repeat_p95_ms.mean():.2f}', f'{peak:.1f}', f'{budget.loc[key, "seeds_passing"]}/3'])
    add('compression', 'Method|Macro F1 by seed|F1 ± SD|Hits of 47|Recall ± SD', scores)
    add('costs', 'Method|State MB|Median ms|P95 ms|Peak RSS MB|Passes', costs)

    # Use maxima for limits. Unmeasured alternatives cannot receive a documented pass.
    for key in [chosen, *[k for k in LABELS if k in budget.index and k != chosen],
                *[k for k in budget.index if k.startswith('router_')]]:
        row = budget.loc[key]
        evidence = 'Full' if key == chosen else ('Partial' if pd.notna(row.max_state_mb) else 'Missing')
        values = [row.max_state_mb, row.worst_median_ms, row.worst_p95_ms]
        comparison.append([LABELS[key.removeprefix('router_')], percent(row.mean_textile_recall),
                           percent(row.min_textile_recall), *['n/a' if pd.isna(v) else f'{v:.2f}' for v in values],
                           evidence, f'{int(row.seeds_passing)}/3' if evidence != 'Missing' else 'n/a'])
    if len(comparison) != len(budget):
        raise ValueError('An alternative is missing from the budget table.')
    add('budget', 'Candidate|Mean|Min|MB|Median|P95|Evidence|Passes', comparison)

    validation = read(weighted + 'validation_metrics.csv')
    final = read(test + 'per_seed_metrics.csv').sort_values('seed')
    groups, shifts, outcomes = [], [], []
    for label, frame in [('Argmax', validation[validation.policy == 'argmax']),
                         ('Weighted', validation[validation.policy == 'weighted']), ('Test', final)]:
        frame = frame.sort_values('seed')
        outcomes.append([label, series(frame.textile_hits, 1, 0), spread(frame.textile_recall),
                         series(frame.false_textiles, 1, 0), percent(frame.textile_fpr.mean()),
                         percent(frame.macro_f1.mean())])
    add('policies', 'Decision|Hits|Recall ± SD|False calls|FPR|Macro F1', outcomes)
    original = read(study + 'validation_metrics.csv')
    original = original[(original.method == 'full_depth_dependent') & (original.policy == 'weighted')]
    for condition, frame in by_seed(original, 'condition'):
        shifts.append([condition.capitalize(), series(frame.textile_hits, 1, 0),
                       spread(frame.textile_recall), spread(frame.macro_f1), percent(frame.textile_fpr.mean())])
    add('shifts', 'Input|Hits of 47|Recall ± SD|F1 ± SD|FPR', shifts)

    for label, folder in [('Validation', weighted), ('Test', test)]:
        audits = read(folder + 'material_audits.csv')
        audits = audits[(audits.policy == 'weighted') & (audits.class_id == 7) & (audits.slice != 'all')]
        for key, frame in by_seed(audits, 'slice'):
            group = 'low' if key == 'low_contrast' else 'other'
            groups.append([label + ', ' + group, str(frame.support.iloc[0]), series(frame.tp, 1, 0),
                           percent(frame.recall.mean()), str(frame.negative_support.iloc[0]),
                           series(frame.fp, 1, 0), percent(frame.fpr.mean())])
    add('contrast', 'Split and contrast|Textiles|Hits|Recall|Others|False calls|FPR', groups)
    add('test', 'Seed|Accuracy|Macro F1|Textiles|Recall|95% Wilson interval|ECE', [
        [str(r.seed), percent(r.accuracy), percent(r.macro_f1), f'{r.textile_hits}/50', percent(r.textile_recall),
         f'{percent(r.ci_low)} to {percent(r.ci_high)}', percent(r.ece_after)] for r in final.itertuples()
    ])
    bench = read(weighted + 'benchmark_repeats.csv')
    add('timing', 'Seed|Repeat|Median ms|P95 ms|State MB|Peak RSS MB', [
        [str(r.seed), str(r.repeat), f'{r.median_ms:.2f}', f'{r.p95_ms:.2f}', f'{r.state_mb:.2f}',
         f'{r.peak_process_rss_mb:.1f}'] for r in bench.itertuples()
    ])
    return tables


def export_tables(tables, folder):
    folder.mkdir(parents = True, exist_ok = True)
    for name, table in tables.items():
        table.to_csv(folder / f'{name}.csv', index = False, lineterminator = '\n')
