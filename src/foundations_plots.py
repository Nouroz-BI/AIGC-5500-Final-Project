'''Plot saved foundations tables; each function returns exactly one figure.'''

# Import required libraries
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import CLASS_NAMES
from src.foundations import METHODS


LABELS = {
    'baseline_mlp': 'Pooled MLP',
    'scratch_cnn': 'Scratch CNN',
    'scratch_cnn_no_warmup': 'CNN without warm-up',
}


def save_figure(figure, name, folder):
    path = Path(folder) / 'figures' / f'{name}.png'
    path.parent.mkdir(parents = True, exist_ok = True)
    figure.savefig(path, dpi = 150, bbox_inches = 'tight')
    return path


def plot_history(runs, metric, title, ylabel):
    '''Show each seed lightly, with the mean and sample SD across three seeds.'''

    figure, axis = plt.subplots(figsize = (9, 5))
    for method in METHODS:
        histories = []
        for run in runs:
            if run.record['config']['method'] == method:
                frame = pd.read_csv(run.folder / 'history.csv')
                frame['seed'] = run.record['config']['seed']
                histories.append(frame)
        combined = pd.concat(histories)
        values = combined.pivot(index = 'epoch', columns = 'seed', values = metric)
        line, = axis.plot(values.index, values.mean(axis = 1), label = LABELS[method])
        color = line.get_color()
        for seed in values.columns:
            axis.plot(values.index, values[seed], color = color, alpha = 0.18, linewidth = 1)
        mean, spread = values.mean(axis = 1), values.std(axis = 1, ddof = 1)
        axis.fill_between(values.index, mean - spread, mean + spread, color = color, alpha = 0.12)
    axis.set(xlabel = 'Epoch', ylabel = ylabel, title = title)
    axis.legend()
    axis.grid(alpha = 0.2)
    figure.tight_layout()
    return figure


def plot_seed_metric(table, metric, title, ylabel):
    figure, axis = plt.subplots(figsize = (9, 5))
    for position, method in enumerate(METHODS):
        values = table.loc[table['method'].eq(method)].sort_values('seed')[metric].to_numpy()
        axis.scatter(position + np.linspace(-0.12, 0.12, len(values)), values, label = None)
        axis.errorbar(position, values.mean(), yerr = values.std(ddof = 1),
                      fmt = 'ks', capsize = 5)
    axis.set_xticks(range(len(METHODS)), [LABELS[method] for method in METHODS])
    axis.set(ylabel = ylabel,
             title = title + '\nPoints: individual seeds; black: mean +/- sample SD')
    axis.grid(axis = 'y', alpha = 0.2)
    figure.tight_layout()
    return figure


def plot_textile_intervals(table):
    figure, axis = plt.subplots(figsize = (9, 5))
    for position, method in enumerate(METHODS):
        part = table.loc[table['method'].eq(method)].sort_values('seed')
        x = position + np.linspace(-0.16, 0.16, len(part))
        values = part['textile_recall'].to_numpy()
        errors = np.vstack([
            values - part['textile_ci95_low'].to_numpy(),
            part['textile_ci95_high'].to_numpy() - values,
        ])
        axis.errorbar(x, values, yerr = errors, fmt = 'o', capsize = 4)
    axis.axhline(0.70, color = 'red', linestyle = '--', label = 'Fixed 70% recall requirement')
    axis.set_xticks(range(len(METHODS)), [LABELS[method] for method in METHODS])
    axis.set(ylim = (-0.02, 1.02), ylabel = 'Validation textile recall',
             title = 'Individual seeds and 95% Wilson intervals')
    axis.legend()
    axis.grid(axis = 'y', alpha = 0.2)
    figure.tight_layout()
    return figure


def plot_confusion(table, method = 'scratch_cnn', seed = 0):
    part = table.loc[table['method'].eq(method) & table['seed'].eq(seed)]
    matrix = part.pivot(index = 'true_class', columns = 'predicted_class',
                        values = 'fraction_of_true_class').reindex(
        index = CLASS_NAMES, columns = CLASS_NAMES,
    )
    figure, axis = plt.subplots(figsize = (9, 8))
    image = axis.imshow(matrix.to_numpy(), vmin = 0, vmax = 1, cmap = 'Blues')
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation = 60, ha = 'right')
    axis.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    for row in range(len(CLASS_NAMES)):
        for column in range(len(CLASS_NAMES)):
            value = matrix.iloc[row, column]
            axis.text(column, row, f'{value:.2f}', ha = 'center', va = 'center', fontsize = 8,
                      color = 'white' if value > 0.5 else 'black')
    axis.set(xlabel = 'Predicted material', ylabel = 'True material',
             title = f'{LABELS[method]}, seed {seed}: validation confusion by true-class share')
    figure.colorbar(image, ax = axis, fraction = 0.046)
    figure.tight_layout()
    return figure


def plot_ablation(pairs):
    figure, axis = plt.subplots(figsize = (8, 4))
    axis.scatter(pairs['seed'], pairs['delta_macro_f1'], s = 60)
    axis.axhline(0, color = 'black', linewidth = 1)
    axis.axhline(pairs['delta_macro_f1'].mean(), color = 'tab:orange', linestyle = '--',
                 label = 'Mean paired difference')
    axis.set(xticks = [0, 1, 2], xlabel = 'Paired training seed',
             ylabel = 'Macro F1: no warm-up minus full recipe',
             title = 'Warm-up ablation: initialization and image order matched')
    axis.legend()
    axis.grid(alpha = 0.2)
    figure.tight_layout()
    return figure


def plot_sanity(folder):
    figure, axis = plt.subplots(figsize = (8, 4))
    for architecture in ('pooled_mlp', 'scratch_cnn'):
        frame = pd.read_csv(Path(folder) / f'sanity_{architecture}_history.csv')
        axis.plot(frame['step'], frame['train_loss'], label = architecture)
    axis.set(xlabel = 'Diagnostic optimization step', ylabel = 'Tiny training-batch loss',
             title = 'Train-only correctness check; separate from comparison training')
    axis.legend()
    axis.grid(alpha = 0.2)
    figure.tight_layout()
    return figure
