'''Per-seed evidence, paired ablations and portable handoffs for notebook 01.'''

# Import required libraries
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import pandas as pd

from src.artifacts import verify_record, write_json, write_table
from src.config import CLASS_NAMES
from src.foundations import METHODS, export_holdout
from src.preparation import file_sha256, object_sha256


def validate_paired_runs(runs):
    '''Require all nine final runs and paired CNN initialization, ordering and settings.'''

    lookup = {(run.record['config']['method'], run.record['config']['seed']): run for run in runs}
    expected = {(method, seed) for method in METHODS for seed in (0, 1, 2)}
    if len(runs) != len(lookup) or set(lookup) != expected:
        raise ValueError('Final evidence requires exactly three seeds for all three conditions.')
    if len({run.record['study_signature'] for run in runs}) != 1:
        raise ValueError('Final comparison runs come from different studies.')

    for seed in (0, 1, 2):
        base = lookup['scratch_cnn', seed].record
        ablated = lookup['scratch_cnn_no_warmup', seed].record
        unchanged = set(base['config']) - {'method', 'warmup'}
        if (
            any(base['config'][key] != ablated['config'][key] for key in unchanged)
            or not base['config']['warmup'] or ablated['config']['warmup']
            or base['initial_state_sha256'] != ablated['initial_state_sha256']
            or base['epoch_order_sha256'] != ablated['epoch_order_sha256']
        ):
            raise ValueError(f'CNN ablation is not paired correctly for seed {seed}.')
    return lookup


def per_seed_results(runs):
    '''Keep every seed's textile numerator, denominator and Wilson interval visible.'''

    rows = []
    for run in runs:
        record, config = run.record, run.record['config']
        report = record['val_report']
        textile = next(row for row in report['audit_rows']
                       if row['slice'] == 'all' and row['class_name'] == 'Textile Trash')
        rows.append({
            'method': config['method'], 'seed': config['seed'], 'split': 'val',
            'run_id': record['signature'][:16], 'learning_rate': config['learning_rate'],
            'best_epoch': record['best']['epoch'], 'n': report['n'],
            'accuracy': report['accuracy'], 'macro_f1': report['macro_f1'],
            'val_loss': report['loss'], 'textile_tp': textile['tp'],
            'textile_support': textile['support'], 'textile_recall': textile['recall'],
            'textile_ci95_low': textile['recall_ci95_low'],
            'textile_ci95_high': textile['recall_ci95_high'],
            'textile_fpr': textile['false_positive_rate'],
            'textile_negative_support': textile['negative_support'],
            'training_loop_seconds': record['training_loop_seconds'],
            'parameters': record['parameters'],
            'serialized_state_mb': record['serialized_state_mb'],
            'seed0_tuning_reused': config['seed'] == 0
            and config['method'] != 'scratch_cnn_no_warmup',
        })
    return pd.DataFrame(rows).sort_values(['method', 'seed']).reset_index(drop = True)


def mean_sd_table(frame, group_columns, metrics):
    '''Summarize seed variation without pooling repeated predictions or hiding nulls.'''

    rows = []
    for group, part in frame.groupby(group_columns, sort = True):
        values = group if isinstance(group, tuple) else (group,)
        identity = dict(zip(group_columns, values))
        for metric in metrics:
            series = part[metric]
            defined = series.notna().all()
            rows.append(dict(identity, **{
                'metric': metric, 'seeds': len(part), 'defined_seeds': int(series.notna().sum()),
                'mean': float(series.mean()) if defined else None,
                'sample_sd': float(series.std(ddof = 1)) if defined and len(part) > 1 else None,
            }))
    return pd.DataFrame(rows)


def slice_results(runs):
    rows = []
    for run in runs:
        config = run.record['config']
        for audit in run.record['val_report']['audit_rows']:
            rows.append(dict(audit, method = config['method'], seed = config['seed']))
    return pd.DataFrame(rows)


def paired_differences(lookup):
    '''Use ablation minus full recipe, preserving the per-seed pairing evidence.'''

    table = per_seed_results(list(lookup.values())).set_index(['method', 'seed'])
    rows = []
    for seed in (0, 1, 2):
        base = table.loc[('scratch_cnn', seed), :]
        ablated = table.loc[('scratch_cnn_no_warmup', seed), :]
        rows.append({
            'seed': seed, 'initial_state_equal': True, 'epoch_orders_equal': True,
            'delta_macro_f1': ablated['macro_f1'] - base['macro_f1'],
            'delta_textile_recall': ablated['textile_recall'] - base['textile_recall'],
            'delta_textile_fpr': ablated['textile_fpr'] - base['textile_fpr'],
            'delta_training_seconds': ablated['training_loop_seconds']
            - base['training_loop_seconds'],
        })
    return pd.DataFrame(rows)


def export_foundations_results(study, runs, selected):
    '''Export final validation evidence and holdout predictions for downstream owners.'''

    lookup = validate_paired_runs(runs)
    per_seed = per_seed_results(runs)
    summary = mean_sd_table(per_seed, ['method'], [
        'accuracy', 'macro_f1', 'textile_recall', 'textile_fpr',
        'val_loss', 'training_loop_seconds',
    ])
    audits = slice_results(runs)
    count_variation = audits.groupby(['method', 'slice', 'class_name'])[
        ['support', 'negative_support']
    ].nunique()
    if (count_variation > 1).any().any():
        raise ValueError('Group denominators differ across experiment seeds.')
    groups = mean_sd_table(audits, ['method', 'slice', 'class_name'], [
        'recall', 'false_positive_rate',
    ])
    counts = audits.groupby(['method', 'slice', 'class_name']).agg(
        support_per_seed = ('support', 'first'),
        negative_support_per_seed = ('negative_support', 'first'),
    ).reset_index()
    groups = groups.merge(counts, on = ['method', 'slice', 'class_name'], validate = 'many_to_one')
    pairs = paired_differences(lookup)
    pair_summary = mean_sd_table(pairs.assign(comparison = 'no_warmup_minus_full'),
                                 ['comparison'], ['delta_macro_f1', 'delta_textile_recall',
                                                  'delta_textile_fpr', 'delta_training_seconds'])
    selections = pd.DataFrame([
        {'method': method, 'learning_rate': run.record['config']['learning_rate'],
         'selected_trial': run.record['signature'][:16],
         'selected_epoch': run.record['best']['epoch'],
         'selection_uses': 'validation_only'}
        for method, run in selected.items()
    ])

    registry, confusion = [], []
    for run in runs:
        heldout = export_holdout(study, run)
        record, config = run.record, run.record['config']
        frame = pd.read_csv(run.folder / 'val_predictions.csv')
        for truth in range(len(CLASS_NAMES)):
            support = int(frame['y_true'].eq(truth).sum())
            for prediction in range(len(CLASS_NAMES)):
                count = int((frame['y_true'].eq(truth) & frame['y_pred'].eq(prediction)).sum())
                confusion.append({
                    'method': config['method'], 'seed': config['seed'],
                    'true_class': CLASS_NAMES[truth], 'predicted_class': CLASS_NAMES[prediction],
                    'count': count, 'true_support': support,
                    'fraction_of_true_class': count / support if support else None,
                })
        registry.append({
            'method': config['method'], 'architecture': config['architecture'],
            'seed': config['seed'], 'run_signature': record['signature'],
            'checkpoint_path': record['checkpoint_path'],
            'checkpoint_sha256': record['checkpoint_sha256'],
            'manifest_file_sha256': study.prepared.metadata['manifest_file_sha256'],
            'config_sha256': object_sha256(config),
            'run_record': (run.folder / 'run.json').relative_to(study.project_root).as_posix(),
            'val_predictions': (run.folder / 'val_predictions.csv').relative_to(
                study.project_root,
            ).as_posix(),
            'holdout_predictions': (run.folder / 'holdout_predictions.csv').relative_to(
                study.project_root,
            ).as_posix(),
            'holdout_export_signature': heldout['signature'],
        })

    tables = {
        'per_seed_metrics': per_seed, 'metric_summary': summary,
        'per_seed_slice_audits': audits, 'slice_summary': groups,
        'paired_ablation': pairs, 'paired_ablation_summary': pair_summary,
        'selected_configurations': selections, 'checkpoint_registry': pd.DataFrame(registry),
        'confusion_counts': pd.DataFrame(confusion),
    }
    for name, frame in tables.items():
        write_table(frame, name, study.folder)
    write_json(study.folder / 'completion.json', {
        'study_signature': study.context['signature'],
        'status': 'foundations_validation_complete_test_not_evaluated',
        'purpose': study.protocol['purpose'], 'final_runs': len(runs),
        'validation_images_per_seed': len(study.prepared.split('val')),
        'holdout_images_per_seed': len(study.prepared.split('holdout')),
        'test_predictions': False,
        'report_source_sha256': file_sha256(Path(__file__)),
        'uncertainty': 'Wilson intervals per seed; sample SD across three seeds; no pooled n',
    })
    return tables


def make_checkpoint_bundle(study, runs):
    '''Create an ignored ZIP with registered selected checkpoints and their evidence.'''

    paths = {study.folder / 'study.json', study.folder / 'checkpoint_registry.json',
             study.folder / 'checkpoint_registry.csv'}
    for run in runs:
        paths.add(run.folder / 'run.json')
        paths.add(run.folder / 'holdout_export.json')
        verified = verify_record(
            run.folder / 'run.json', study.project_root, run.record['signature'],
        )
        heldout = export_holdout(study, run)
        for record in (verified, heldout):
            paths.update(study.project_root / name for name in record['artifact_sha256'])
    destination = study.project_root / 'checkpoints' / 'foundations' / (
        f'handoff_{study.context["signature"][:16]}.zip'
    )
    temporary = destination.with_suffix('.tmp')
    with ZipFile(temporary, 'w', compression = ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            archive.write(path, path.relative_to(study.project_root).as_posix())
    temporary.replace(destination)
    return destination


def interpretation_markdown(study, tables):
    '''Describe measured validation evidence without inventing a deployment verdict.'''

    per_seed = tables['per_seed_metrics']
    summary = tables['metric_summary']
    f1 = summary.loc[summary['metric'].eq('macro_f1')].sort_values('mean', ascending = False)
    winner = f1.iloc[0]
    paired = tables['paired_ablation']['delta_macro_f1']
    lines = [
        f'**Run purpose:** `{study.protocol["purpose"]}`. '
        'The values below come from this study\'s saved predictions and histories.',
        '',
        f'**Highest mean validation macro F1:** `{winner["method"]}` '
        f'({winner["mean"]:.4f}; sample SD {winner["sample_sd"]:.4f}). '
        'This ranks the three foundations conditions; other team methods remain separate.',
        '',
        '**Textile recall against the fixed 70% requirement:**',
        '',
    ]
    for method, part in per_seed.groupby('method'):
        passed = int(part['textile_recall'].ge(0.70).sum())
        lines.append(
            f'- `{method}`: {passed}/3 seeds meet the point-recall requirement; '
            f'range {part["textile_recall"].min():.3f} to '
            f'{part["textile_recall"].max():.3f}. '
            'Per-seed Wilson intervals and counts are reported above.'
        )
    lines.extend([
        '',
        f'**Paired warm-up ablation:** mean macro F1 difference '
        f'(no warm-up minus full recipe) {paired.mean():+.4f}, '
        f'sample SD {paired.std(ddof = 1):.4f}. '
        'Initialization, image order, learning rate and the later cosine phase are matched.',
        '',
        '**Scope:** model weights were fitted on train, epoch/LR selection used validation, '
        'and holdout predictions were exported after selection. Test was not evaluated. '
        'Training times and state sizes do not establish the full CPU deployment budget; '
        'the final decision requires the common CPU benchmark and trust work.',
        '',
        '**Uncertainty:** the three seeds reuse the same validation images. '
        'Their predictions are not independent additional examples. The limited '
        'photographic-duplicate audit and deliberately scarce training textiles remain '
        'limitations of these generalization estimates.',
    ])
    return '\n'.join(lines)
