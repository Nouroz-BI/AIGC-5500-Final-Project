'''Plot saved generated-data evidence; each function returns exactly one figure.'''

# Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import CLASS_NAMES
from src.foundations_plots import save_figure
from src.generated_data import CONDITIONS, SAMPLE_STREAM, load_generated_samples, load_generator, sample_material


LABELS = {
    'no_additions': 'No additions',
    'equal_count_real_repeat': 'Real textiles repeated',
    'conditional_vae_generated': 'CVAE textiles added',
}

# One fixed color per condition (validated categorical slots 1-3); text stays gray
COLORS = {
    'no_additions': '#257de0',
    'equal_count_real_repeat': '#f47230',
    'conditional_vae_generated': '#00b894',
}
TEXT, MUTED, GRID = '#191919', '#666666', '#e6e6e6'

__all__ = ['save_figure']


def _style(axis):
    axis.grid(axis = 'y', color = GRID, linewidth = 0.8)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        axis.spines[side].set_color(MUTED)
    axis.tick_params(colors = MUTED)
    axis.title.set_color(TEXT)


def plot_generator_history(generators):
    '''Training and validation negative ELBO per image for every generator seed.'''

    figure, axis = plt.subplots(figsize = (9, 5))

    for seed, run in sorted(generators.items()):
        history = pd.read_csv(run.folder / 'history.csv')
        # Generator color for train; neutral gray for validation (blue and orange mean conditions)
        axis.plot(history['epoch'], history['train_negative_elbo'],
                  color = COLORS['conditional_vae_generated'], linewidth = 2, alpha = 0.8,
                  label = 'Train' if seed == 0 else None)
        axis.plot(history['epoch'], history['val_negative_elbo'], color = MUTED, linewidth = 2,
                  alpha = 0.8, linestyle = '--',
                  label = 'Validation (monitored only)' if seed == 0 else None)

    axis.set(xlabel = 'Epoch', ylabel = 'Negative ELBO per image (nats)',
             title = 'Conditional VAE training, seeds 0, 1 and 2 (one line per seed)')
    axis.legend(frameon = False)
    _style(axis)
    figure.tight_layout()
    return figure


def _show(axis, image):
    axis.imshow(image.permute(1, 2, 0).numpy())
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def plot_class_samples(study, generator_run, per_class = 8):
    '''Decoded prior samples for every material from one generator (rows = labels).'''

    seed = generator_run.record['config']['seed']
    model = load_generator(study, generator_run)
    figure, axes = plt.subplots(len(CLASS_NAMES), per_class,
                                figsize = (per_class * 1.1, len(CLASS_NAMES) * 1.15))

    for class_id, class_name in enumerate(CLASS_NAMES):
        samples = sample_material(model, class_id, per_class,
                                  SAMPLE_STREAM + 1000 * (class_id + 1) + seed)
        for column in range(per_class):
            _show(axes[class_id, column], samples[column])
        axes[class_id, 0].set_ylabel(class_name, rotation = 0, ha = 'right', va = 'center',
                                     fontsize = 9, color = TEXT)

    figure.suptitle(f'Conditional VAE samples by requested material (generator seed {seed})',
                    color = TEXT)
    figure.tight_layout()
    return figure


def plot_nearest_neighbors(study, generator_run, neighbor_table, count = 8):
    '''The generated textiles closest to training data, above their nearest train image.'''

    seed = generator_run.record['config']['seed']
    images, image_ids = load_generated_samples(study, generator_run)
    rows = (neighbor_table.loc[neighbor_table['seed'].eq(seed)]
            .nsmallest(count, 'nearest_train_distance'))
    train = study.caches['train']
    position = {image_id: index for index, image_id in enumerate(train.image_ids)}
    generated_position = {image_id: index for index, image_id in enumerate(image_ids)}
    figure, axes = plt.subplots(2, count, figsize = (count * 1.3, 3.2))

    for column, row in enumerate(rows.itertuples()):
        _show(axes[0, column], images[generated_position[row.image_id]])
        _show(axes[1, column], train.images[position[row.nearest_train_id]])
        axes[1, column].set_xlabel(f'{row.nearest_train_distance:.1f}\n{row.nearest_train_class}',
                                   fontsize = 7, color = MUTED)

    axes[0, 0].set_ylabel('Generated', fontsize = 9, color = TEXT)
    axes[1, 0].set_ylabel('Nearest train', fontsize = 9, color = TEXT)
    figure.suptitle(f'The {count} generated textiles closest to a training image '
                    f'(seed {seed}; L2 distance below)', color = TEXT)
    figure.tight_layout()
    return figure


def plot_reconstructions(study, generator_run, count = 8):
    '''Validation textiles and their decoded posterior means (never used in fitting).'''

    model = load_generator(study, generator_run)
    val = study.caches['val']
    index = torch.nonzero(val.labels.eq(CLASS_NAMES.index('Textile Trash'))).flatten()[:count]
    unit = val.unit(index)
    labels = val.labels[index]

    with torch.inference_mode():
        condition = model.one_hot(labels)
        mu, _ = model.encode(unit, condition)
        decoded = torch.sigmoid(model.decode(mu, condition))

    figure, axes = plt.subplots(2, count, figsize = (count * 1.3, 3))
    for column in range(len(index)):
        _show(axes[0, column], val.images[index[column]])
        _show(axes[1, column], torch.round(decoded[column] * 255).to(torch.uint8))

    axes[0, 0].set_ylabel('Validation', fontsize = 9, color = TEXT)
    axes[1, 0].set_ylabel('Reconstructed', fontsize = 9, color = TEXT)
    figure.suptitle('Validation textiles through the generator '
                    f'(seed {generator_run.record["config"]["seed"]})', color = TEXT)
    figure.tight_layout()
    return figure


def plot_nearest_distances(neighbor_table, threshold):
    '''Distance to the nearest training image: generated versus real textile references.'''

    groups = list(dict.fromkeys(neighbor_table['group']))
    figure, axis = plt.subplots(figsize = (9, 4.5))
    jitter = np.random.default_rng(0)

    for position, group in enumerate(groups):
        values = neighbor_table.loc[neighbor_table['group'].eq(group), 'nearest_train_distance']
        generated = group.startswith('generated')
        color = COLORS['conditional_vae_generated'] if generated else MUTED
        axis.scatter(values, position + jitter.uniform(-0.18, 0.18, len(values)), s = 14,
                     color = color, alpha = 0.6, edgecolors = 'white', linewidths = 0.5)
        axis.plot([values.median()] * 2, [position - 0.3, position + 0.3], color = TEXT,
                  linewidth = 2)

    axis.axvline(threshold, color = TEXT, linestyle = ':', linewidth = 1.5)
    axis.text(threshold, -0.62, ' near-copy threshold', color = TEXT, fontsize = 8, va = 'center')
    axis.set_ylim(-0.8, len(groups) - 0.5)
    axis.set_yticks(range(len(groups)), groups)
    axis.set(xlabel = 'L2 distance to the nearest training image ([0, 1] pixels, 64 x 64 RGB)',
             title = 'Memorization check (black tick: median)')
    axis.grid(axis = 'x', color = GRID, linewidth = 0.8)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors = MUTED)
    figure.tight_layout()
    return figure


def plot_condition_metric(table, metric, title, ylabel):
    '''Individual seeds per condition with the seed mean and sample SD.'''

    figure, axis = plt.subplots(figsize = (9, 5))

    for position, condition in enumerate(CONDITIONS):
        values = table.loc[table['condition'].eq(condition)].sort_values('seed')[metric].to_numpy()
        axis.scatter(position + np.linspace(-0.12, 0.12, len(values)), values, s = 40,
                     color = COLORS[condition], label = LABELS[condition], zorder = 3)
        axis.errorbar(position + 0.25, values.mean(), yerr = values.std(ddof = 1), fmt = 's',
                      color = TEXT, capsize = 4, markersize = 5)

    axis.set_xticks(range(len(CONDITIONS)), [LABELS[condition] for condition in CONDITIONS])
    axis.set(ylabel = ylabel,
             title = title + '\nDots: seeds 0, 1, 2; black square: mean +/- sample SD')
    axis.legend(frameon = False, loc = 'best')
    _style(axis)
    figure.tight_layout()
    return figure


def plot_textile_recall(table):
    '''Per-seed validation textile recall with 95% Wilson intervals and the fixed budget.'''

    figure, axis = plt.subplots(figsize = (9, 5))

    for position, condition in enumerate(CONDITIONS):
        part = table.loc[table['condition'].eq(condition)].sort_values('seed')
        x = position + np.linspace(-0.16, 0.16, len(part))
        values = part['textile_recall'].to_numpy()
        # Clip float rounding at recall 0 or 1, where an interval end equals the estimate
        errors = np.clip(np.vstack([values - part['textile_ci95_low'].to_numpy(),
                                    part['textile_ci95_high'].to_numpy() - values]), 0, None)
        axis.errorbar(x, values, yerr = errors, fmt = 'o', color = COLORS[condition],
                      capsize = 4, markersize = 7, label = LABELS[condition])

    axis.axhline(0.70, color = TEXT, linestyle = '--', linewidth = 1.2)
    # x in axes units keeps the label inside the plot at its right edge
    axis.text(0.99, 0.71, 'fixed 70% recall requirement', transform = axis.get_yaxis_transform(),
              ha = 'right', va = 'bottom', fontsize = 8, color = TEXT)
    axis.set_xticks(range(len(CONDITIONS)), [LABELS[condition] for condition in CONDITIONS])
    axis.set(ylim = (-0.02, 1.02), ylabel = 'Validation textile recall (47 textiles)',
             title = 'Textile recall per seed (0, 1, 2 left to right) with 95% Wilson intervals')
    axis.legend(frameon = False, loc = 'upper left')
    _style(axis)
    figure.tight_layout()
    return figure


def plot_conditioning(table):
    '''Share of generated samples the no-addition CNN assigns to the requested material.'''

    figure, axis = plt.subplots(figsize = (9, 5.5))
    summary = table.groupby('class_name', sort = False).agg(
        generated = ('classified_as_requested', 'mean'), real = ('classifier_val_recall', 'mean'))
    positions = np.arange(len(summary))

    for seed, part in table.groupby('seed'):
        axis.scatter(part['classified_as_requested'], positions, s = 16, alpha = 0.45,
                     color = COLORS['conditional_vae_generated'])

    axis.scatter(summary['generated'], positions, s = 60, marker = 'D',
                 color = COLORS['conditional_vae_generated'],
                 label = 'Generated samples (diamond: mean of 3 seeds; dots: seeds)')
    axis.scatter(summary['real'], positions, s = 60, marker = '|', linewidths = 3,
                 color = COLORS['no_additions'], label = 'Real validation images (same CNN recall)')
    axis.set_yticks(positions, summary.index)
    axis.invert_yaxis()
    axis.set(xlim = (-0.02, 1.02), xlabel = 'Share classified as the requested material',
             title = 'Conditioning check with the same-seed no-addition CNN')
    # Below the axis, so it never covers a marker
    axis.legend(frameon = False, loc = 'upper center', bbox_to_anchor = (0.5, -0.12), ncol = 2,
                fontsize = 8)
    axis.grid(axis = 'x', color = GRID, linewidth = 0.8)
    axis.set_axisbelow(True)
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors = MUTED)
    figure.tight_layout()
    return figure
