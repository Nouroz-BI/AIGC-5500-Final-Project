'''
Sample quality, memorization and downstream tables for component 3.

Nothing here fits a model. Quality metrics follow the course's Module 07
metrics.py: Frechet distance and k-nearest-neighbour precision/recall in a fixed
feature space, plus pixel-space distance to the nearest training image. Here the
feature space is the pooled 128-dimensional layer of the same-seed no-addition
scratch CNN, which plays the role M07 gives its FeatureNet.
'''

# Import required libraries
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg
import torch

from src.artifacts import write_json, write_table
from src.config import CLASS_NAMES, TRAINING_SEEDS
from src.generated_data import (
    CONDITIONS, SAMPLE_STREAM, TEXTILE_ID, export_holdout, load_condition_model,
    load_generated_samples, load_generator, sample_material,
)


# Samples per material for the conditioning check, separate from the 120 additions
CONDITIONING_SAMPLES = 64


def nearest_neighbors(queries, reference, chunk = 32):
    '''Exact L2 distance in [0, 1] pixel space to the nearest reference image (M07).'''

    queries = queries.to(torch.float32).div(255).flatten(1)
    reference = reference.to(torch.float32).div(255).flatten(1)
    distances, indices = [], []

    for start in range(0, len(queries), chunk):
        block = torch.cdist(queries[start:start + chunk], reference,
                            compute_mode = 'donot_use_mm_for_euclid_dist')
        values, positions = block.min(1)
        distances.append(values)
        indices.append(positions)

    return torch.cat(distances).numpy(), torch.cat(indices).numpy()


def mean_pairwise_distance(images):
    '''Average pixel-space L2 between distinct images; a simple diversity measure.'''

    flat = images.to(torch.float32).div(255).flatten(1)
    distances = torch.cdist(flat, flat, compute_mode = 'donot_use_mm_for_euclid_dist')
    count = len(flat)
    return float(distances.sum() / (count * (count - 1)))


def frechet_distance(first, second):
    '''Frechet distance between Gaussians fitted to two feature sets (M07 metrics.py).'''

    mean_a, mean_b = first.mean(0), second.mean(0)
    eps = 1e-6 * np.eye(first.shape[1])
    cov_a = np.cov(first, rowvar = False) + eps
    cov_b = np.cov(second, rowvar = False) + eps
    covmean = linalg.sqrtm(cov_a @ cov_b).real
    return float(((mean_a - mean_b) ** 2).sum() + np.trace(cov_a) + np.trace(cov_b)
                 - 2 * np.trace(covmean))


def _knn_radius(features, k):
    distances = np.linalg.norm(features[:, None] - features[None], axis = -1)
    return np.sort(distances, axis = 1)[:, k]


def precision_recall(real, fake, k = 3):
    '''k-NN precision (fakes inside the real manifold) and recall (reals covered) (M07).'''

    radius_real, radius_fake = _knn_radius(real, k), _knn_radius(fake, k)
    distances = np.linalg.norm(fake[:, None] - real[None], axis = -1)
    precision = float((distances <= radius_real[None]).any(1).mean())
    recall = float((distances.T <= radius_fake[None]).any(1).mean())
    return precision, recall


@torch.inference_mode()
def classifier_outputs(model, images, normalization, batch_size = 256):
    '''Return pooled 128-d features and predicted labels for 8-bit images.'''

    mean = torch.tensor(normalization['mean'], dtype = torch.float32)[:, None, None]
    std = torch.tensor(normalization['std'], dtype = torch.float32)[:, None, None]
    features, predictions = [], []
    device = next(model.parameters()).device

    for start in range(0, len(images), batch_size):
        batch = (images[start:start + batch_size].to(torch.float32) / 255.0 - mean) / std
        hidden = model.features(batch.to(device))
        pooled = model.classifier[1](model.classifier[0](hidden))
        features.append(pooled.cpu())
        predictions.append(model.classifier[2:](pooled).argmax(1).cpu())

    return torch.cat(features).double().numpy(), torch.cat(predictions).numpy()


@torch.inference_mode()
def reconstruction_mse(model, images, labels):
    '''Mean squared error of the decoded posterior mean, in [0, 1] pixel units.'''

    unit = images.to(torch.float32) / 255.0
    condition = model.one_hot(labels)
    mu, _ = model.encode(unit, condition)
    return float((torch.sigmoid(model.decode(mu, condition)) - unit).pow(2).mean())


def _textiles(cache):
    mask = cache.labels.eq(TEXTILE_ID)
    return cache.images[mask], torch.nonzero(mask).flatten().numpy()


def sample_quality(study, generators, feature_runs):
    '''
    Compare each seed's 120 generated textiles with real textiles.

    The memorization threshold is fixed in advance: a generated image is a
    near-copy if it is closer to a training image than any validation textile is.
    '''

    normalization = study.prepared.metadata['normalization']
    train, val = study.caches['train'], study.caches['val']
    train_textiles, train_textile_index = _textiles(train)
    val_textiles, _ = _textiles(val)

    # Real references: unseen validation textiles, and each train textile against the rest
    val_distance, _ = nearest_neighbors(val_textiles, train.images)
    loo_distance = _leave_one_out(train_textiles, train.images, train_textile_index)
    threshold = float(val_distance.min())

    quality_rows, neighbor_rows, conditioning_rows = [], [], []
    reference_rows = (
        [{'group': 'validation textile (unseen real)', 'seed': None, 'image_id': image_id,
          'nearest_train_distance': float(value)}
         for image_id, value in zip(np.array(val.image_ids)[val.labels.eq(TEXTILE_ID).numpy()],
                                    val_distance)]
        + [{'group': 'train textile (leave-one-out)', 'seed': None,
            'image_id': train.image_ids[index], 'nearest_train_distance': float(value)}
           for index, value in zip(train_textile_index, loo_distance)]
    )

    for seed in TRAINING_SEEDS:
        generator_run = generators[seed]
        images, image_ids = load_generated_samples(study, generator_run)
        distance, nearest = nearest_neighbors(images, train.images)

        for image_id, value, index in zip(image_ids, distance, nearest):
            neighbor_rows.append({
                'group': f'generated seed {seed}', 'seed': seed, 'image_id': image_id,
                'nearest_train_distance': float(value),
                'nearest_train_id': train.image_ids[index],
                'nearest_train_class': CLASS_NAMES[int(train.labels[index])],
                'near_copy': bool(value < threshold),
            })

        # Feature space of the same-seed no-addition classifier (M07's FeatureNet role)
        classifier = load_condition_model(study, feature_runs[seed])
        generated_features, generated_pred = classifier_outputs(classifier, images, normalization)
        train_features, _ = classifier_outputs(classifier, train_textiles, normalization)
        val_features, val_pred = classifier_outputs(classifier, val_textiles, normalization)
        precision, recall = precision_recall(train_features, generated_features)
        ref_precision, ref_recall = precision_recall(train_features, val_features)

        generator = load_generator(study, generator_run)
        textile_labels = torch.full((len(train_textiles),), TEXTILE_ID)
        quality_rows.append({
            'seed': seed, 'generator_run': generator_run.record['signature'][:16],
            'generated': len(images),
            'nearest_train_median': float(np.median(distance)),
            'nearest_train_min': float(distance.min()),
            'val_textile_nearest_train_median': float(np.median(val_distance)),
            'near_copy_threshold': threshold,
            'near_copies': int((distance < threshold).sum()),
            'nearest_is_textile_share': float(np.mean(train.labels[nearest].numpy() == TEXTILE_ID)),
            'generated_diversity': mean_pairwise_distance(images),
            'train_textile_diversity': mean_pairwise_distance(train_textiles),
            'fd_generated_to_val_textiles': frechet_distance(generated_features, val_features),
            'fd_train_textiles_to_val_textiles': frechet_distance(train_features, val_features),
            'precision_vs_train_textiles': precision, 'recall_vs_train_textiles': recall,
            'val_textile_precision_reference': ref_precision,
            'val_textile_recall_reference': ref_recall,
            'classified_textile_share': float(np.mean(generated_pred == TEXTILE_ID)),
            'val_textile_classified_share': float(np.mean(val_pred == TEXTILE_ID)),
            'train_textile_reconstruction_mse': reconstruction_mse(
                generator, train_textiles, textile_labels),
            'val_textile_reconstruction_mse': reconstruction_mse(
                generator, val_textiles, torch.full((len(val_textiles),), TEXTILE_ID)),
        })

        # Does the label steer the decoder? The same classifier judges samples per material
        recalls = {row['class_id']: row['recall'] for row in
                   feature_runs[seed].record['val_report']['audit_rows'] if row['slice'] == 'all'}
        for class_id, class_name in enumerate(CLASS_NAMES):
            samples = sample_material(generator, class_id, CONDITIONING_SAMPLES,
                                      SAMPLE_STREAM + 1000 * (class_id + 1) + seed)
            _, predicted = classifier_outputs(classifier, samples, normalization)
            conditioning_rows.append({
                'seed': seed, 'class_id': class_id, 'class_name': class_name,
                'samples': CONDITIONING_SAMPLES,
                'classified_as_requested': float(np.mean(predicted == class_id)),
                'classifier_val_recall': recalls[class_id],
            })

    return {
        'sample_quality': pd.DataFrame(quality_rows),
        'nearest_neighbors': pd.DataFrame(reference_rows + neighbor_rows),
        'conditioning_check': pd.DataFrame(conditioning_rows),
    }


def _leave_one_out(queries, reference, query_index):
    '''Nearest-train distance for train images, excluding each image itself.'''

    queries_flat = queries.to(torch.float32).div(255).flatten(1)
    reference_flat = reference.to(torch.float32).div(255).flatten(1)
    block = torch.cdist(queries_flat, reference_flat,
                        compute_mode = 'donot_use_mm_for_euclid_dist')
    block[torch.arange(len(block)), torch.as_tensor(query_index)] = float('inf')
    return block.min(1).values.numpy()


def per_seed_results(runs):
    '''Keep every seed's textile numerator, denominator and Wilson interval visible.'''

    rows = []

    for run in runs:
        record, config = run.record, run.record['config']
        report = record['val_report']
        textile = next(row for row in report['audit_rows']
                       if row['slice'] == 'all' and row['class_id'] == TEXTILE_ID)
        rows.append({
            'condition': config['method'], 'seed': config['seed'], 'split': 'val',
            'run_id': record['signature'][:16], 'learning_rate': config['learning_rate'],
            'train_images': record['train_images'], 'added_textiles': config['added_textiles'],
            'best_epoch': record['best']['epoch'], 'n': report['n'],
            'accuracy': report['accuracy'], 'macro_f1': report['macro_f1'],
            'val_loss': report['loss'], 'textile_tp': textile['tp'],
            'textile_support': textile['support'], 'textile_recall': textile['recall'],
            'textile_ci95_low': textile['recall_ci95_low'],
            'textile_ci95_high': textile['recall_ci95_high'],
            'textile_fp': textile['fp'], 'textile_fpr': textile['false_positive_rate'],
            'textile_negative_support': textile['negative_support'],
            'textile_precision': textile['precision'],
            'training_loop_seconds': record['training_loop_seconds'],
        })

    order = {condition: index for index, condition in enumerate(CONDITIONS)}
    frame = pd.DataFrame(rows)
    return (frame.assign(_order = frame['condition'].map(order))
            .sort_values(['_order', 'seed']).drop(columns = '_order').reset_index(drop = True))


def mean_sd_table(frame, group_columns, metrics):
    '''Summarize seed variation without pooling repeated predictions on the same images.'''

    rows = []

    for group, part in frame.groupby(group_columns, sort = False):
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


def paired_differences(table):
    '''Each addition minus no additions for the same seed (same weights and base order).'''

    indexed = table.set_index(['condition', 'seed'])
    rows = []

    for condition in CONDITIONS[1:]:
        for seed in TRAINING_SEEDS:
            treated, base = indexed.loc[(condition, seed)], indexed.loc[('no_additions', seed)]
            rows.append({
                'comparison': f'{condition} minus no_additions', 'seed': seed,
                'delta_macro_f1': treated['macro_f1'] - base['macro_f1'],
                'delta_textile_recall': treated['textile_recall'] - base['textile_recall'],
                'delta_textile_tp': int(treated['textile_tp'] - base['textile_tp']),
                'delta_textile_fpr': treated['textile_fpr'] - base['textile_fpr'],
                'delta_accuracy': treated['accuracy'] - base['accuracy'],
            })

    for seed in TRAINING_SEEDS:
        treated = indexed.loc[('conditional_vae_generated', seed)]
        base = indexed.loc[('equal_count_real_repeat', seed)]
        rows.append({
            'comparison': 'conditional_vae_generated minus equal_count_real_repeat', 'seed': seed,
            'delta_macro_f1': treated['macro_f1'] - base['macro_f1'],
            'delta_textile_recall': treated['textile_recall'] - base['textile_recall'],
            'delta_textile_tp': int(treated['textile_tp'] - base['textile_tp']),
            'delta_textile_fpr': treated['textile_fpr'] - base['textile_fpr'],
            'delta_accuracy': treated['accuracy'] - base['accuracy'],
        })

    return pd.DataFrame(rows)


def check_pairing(runs):
    '''All conditions of one seed must share initial weights; generated rows must differ.'''

    lookup = {(run.record['config']['method'], run.record['config']['seed']): run for run in runs}
    expected = {(condition, seed) for condition in CONDITIONS for seed in TRAINING_SEEDS}

    if len(runs) != len(lookup) or set(lookup) != expected:
        raise ValueError('Final evidence requires three seeds for all three conditions.')

    rows = []
    for seed in TRAINING_SEEDS:
        initial = {lookup[(condition, seed)].record['initial_state_sha256']
                   for condition in CONDITIONS}
        rows.append({
            'seed': seed, 'shared_initial_weights': len(initial) == 1,
            'train_images': {condition: lookup[(condition, seed)].record['train_images']
                             for condition in CONDITIONS},
        })
        if len(initial) != 1:
            raise ValueError(f'Conditions do not share initial weights for seed {seed}.')

    return rows


def cpu_reproduction(runs, foundations_runs_dir):
    '''Compare each CPU no-addition fit with Daniel's GPU fit of the same seed and lr.'''

    reference = {}
    for path in Path(foundations_runs_dir).glob('*/run.json'):
        record = json.loads(path.read_text(encoding = 'utf-8'))
        config = record['config']
        if config['method'] == 'scratch_cnn':
            reference[(config['seed'], config['learning_rate'])] = record

    rows = []
    for run in runs:
        record, config = run.record, run.record['config']
        if config['method'] != 'no_additions':
            continue
        gpu = reference.get((config['seed'], config['learning_rate']))
        if gpu is None:
            continue

        def textile_tp(report):
            return next(row['tp'] for row in report['audit_rows']
                        if row['slice'] == 'all' and row['class_id'] == TEXTILE_ID)

        rows.append({
            'seed': config['seed'], 'learning_rate': config['learning_rate'],
            'same_initial_weights': record['initial_state_sha256'] == gpu['initial_state_sha256'],
            'same_epoch_orders': record['epoch_order_sha256'] == gpu['epoch_order_sha256'],
            'gpu_best_epoch': gpu['best']['epoch'], 'cpu_best_epoch': record['best']['epoch'],
            'gpu_macro_f1': gpu['val_report']['macro_f1'],
            'cpu_macro_f1': record['val_report']['macro_f1'],
            'gpu_textile_tp': textile_tp(gpu['val_report']),
            'cpu_textile_tp': textile_tp(record['val_report']),
            'gpu_training_loop_seconds': gpu['training_loop_seconds'],
            'cpu_training_loop_seconds': record['training_loop_seconds'],
        })

    return pd.DataFrame(rows).drop_duplicates(['seed', 'learning_rate']).sort_values(
        ['learning_rate', 'seed']).reset_index(drop = True)


def tuning_table(trials):
    '''Every seed-0 trial, including the learning rates that were not selected.'''

    return pd.DataFrame([{
        'condition': run.record['config']['method'],
        'learning_rate': run.record['config']['learning_rate'], 'seed': 0,
        'best_epoch': run.record['best']['epoch'],
        'val_macro_f1': run.record['val_report']['macro_f1'],
        'val_loss': run.record['val_report']['loss'],
        'training_loop_seconds': run.record['training_loop_seconds'],
        'run_id': run.record['signature'][:16], 'cache_reused': run.reused,
    } for run in trials])


def generator_table(generators):
    rows = []
    for seed, run in generators.items():
        final = run.record['final_epoch']
        rows.append({
            'seed': seed, 'generator_run': run.record['signature'][:16],
            'epochs': run.record['config']['epochs'],
            'train_negative_elbo': final['train_negative_elbo'],
            'val_negative_elbo': final['val_negative_elbo'],
            'val_textile_negative_elbo': final['val_textile_negative_elbo'],
            'train_kl': final['train_kl'], 'val_kl': final['val_kl'],
            'parameters': run.record['parameters'],
            'training_loop_seconds': run.record['training_loop_seconds'],
            'checkpoint_path': run.record['checkpoint_path'],
            'checkpoint_sha256': run.record['checkpoint_sha256'],
            'samples_sha256': run.record['samples_sha256'], 'cache_reused': run.reused,
        })
    return pd.DataFrame(rows)


def export_generated_results(study, generators, trials, selected, runs, quality,
                             foundations_runs_dir):
    '''Write CSV and JSON tables plus holdout predictions for downstream owners.'''

    folder = study.folder
    check_pairing(runs)
    per_seed = per_seed_results(runs)
    slices = pd.DataFrame([
        dict(audit, condition = run.record['config']['method'], seed = run.record['config']['seed'])
        for run in runs for audit in run.record['val_report']['audit_rows']
    ])
    metrics = ['accuracy', 'macro_f1', 'textile_recall', 'textile_fpr', 'val_loss',
               'training_loop_seconds']

    tables = {
        'generator_summary': generator_table(generators),
        'tuning_trials': tuning_table(trials).drop(columns = 'cache_reused'),
        'per_seed_metrics': per_seed,
        'metric_summary': mean_sd_table(per_seed, ['condition'], metrics),
        'paired_differences': paired_differences(per_seed),
        'slice_audits': slices,
        'cpu_reproduction': cpu_reproduction(trials + runs, foundations_runs_dir),
        **quality,
    }
    tables['paired_summary'] = mean_sd_table(
        tables['paired_differences'], ['comparison'],
        ['delta_macro_f1', 'delta_textile_recall', 'delta_textile_fpr'],
    )

    for name, table in tables.items():
        write_table(table if name != 'generator_summary' else table.drop(columns = 'cache_reused'),
                    name, folder)

    write_json(folder / 'selected_learning_rates.json', {
        condition: {'run_signature': run.record['signature'],
                    'learning_rate': run.record['config']['learning_rate']}
        for condition, run in selected.items()
    })

    # Holdout predictions come after selection; they never influenced any choice
    registry = []
    for run in runs:
        export = export_holdout(study, run)
        config = run.record['config']
        registry.append({
            'condition': config['method'], 'seed': config['seed'],
            'learning_rate': config['learning_rate'], 'run_id': run.record['signature'][:16],
            'checkpoint_path': run.record['checkpoint_path'],
            'checkpoint_sha256': run.record['checkpoint_sha256'],
            'generator_signature': config['generator_signature'],
            'val_predictions': (run.folder / 'val_predictions.csv').relative_to(
                study.project_root).as_posix(),
            'holdout_predictions': (run.folder / 'holdout_predictions.csv').relative_to(
                study.project_root).as_posix(),
            'holdout_export_signature': export['signature'],
        })

    tables['checkpoint_registry'] = pd.DataFrame(registry)
    write_table(tables['checkpoint_registry'], 'checkpoint_registry', folder)
    return tables
