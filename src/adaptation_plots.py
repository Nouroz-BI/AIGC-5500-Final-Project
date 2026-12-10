'''Plot saved adaptation tables; each function returns exactly one figure.'''

# Import required libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.adaptation_models import CONDITIONS
from src.foundations_plots import save_figure


LABELS = {
    'head_only': 'Head only',
    'low_rank_adapters': 'Low-rank adapters',
    'full_depth_dependent': 'Full fine-tune (depth LR)',
    'random_init_control': 'Random-init control',
}


def plot_history(runs, metric, title, ylabel):
    '''Show each seed lightly, with the mean across three seeds.'''

    figure, axis = plt.subplots(figsize = (9, 5))
    for condition in CONDITIONS:
        frames = []
        for run in runs:
            if run.record['config']['method'] == condition:
                frame = pd.read_csv(run.folder / 'history.csv')
                frame['seed'] = run.record['config']['seed']
                frames.append(frame)
        values = pd.concat(frames).pivot(index = 'epoch', columns = 'seed', values = metric)
        line, = axis.plot(values.index, values.mean(axis = 1), label = LABELS[condition])
        for seed in values.columns:
            axis.plot(values.index, values[seed], color = line.get_color(), alpha = 0.18,
                      linewidth = 1)
    axis.set(xlabel = 'Epoch', ylabel = ylabel, title = title)
    axis.legend()
    axis.grid(alpha = 0.2)
    figure.tight_layout()
    return figure


def plot_seed_metric(table, metric, title, ylabel, threshold = None):
    '''Plot all three seeds per condition with mean and sample SD.'''

    figure, axis = plt.subplots(figsize = (9, 5))
    for position, condition in enumerate(CONDITIONS):
        values = table.loc[table['method'].eq(condition)].sort_values('seed')[metric].to_numpy()
        axis.scatter(position + np.linspace(-0.12, 0.12, len(values)), values)
        axis.errorbar(position, values.mean(), yerr = values.std(ddof = 1), fmt = 'ks', capsize = 5)
    if threshold is not None:
        axis.axhline(threshold, color = 'crimson', linestyle = '--', label = 'Fixed requirement')
        axis.legend()
    axis.set_xticks(range(len(CONDITIONS)), [LABELS[c] for c in CONDITIONS], rotation = 12)
    axis.set(ylabel = ylabel, title = title)
    axis.grid(alpha = 0.2)
    figure.tight_layout()
    return figure


def plot_textile_intervals(table):
    '''Show every seed's textile recall with its 95% Wilson interval.'''

    figure, axis = plt.subplots(figsize = (9, 5))
    for position, condition in enumerate(CONDITIONS):
        part = table.loc[table['method'].eq(condition)].sort_values('seed')
        x = position + np.linspace(-0.15, 0.15, len(part))
        axis.errorbar(
            x, part['textile_recall'],
            yerr = [part['textile_recall'] - part['textile_ci95_low'],
                    part['textile_ci95_high'] - part['textile_recall']],
            fmt = 'o', capsize = 4,
        )
    axis.axhline(0.70, color = 'crimson', linestyle = '--', label = 'Fixed 70% requirement')
    axis.set_xticks(range(len(CONDITIONS)), [LABELS[c] for c in CONDITIONS], rotation = 12)
    axis.set(ylabel = 'Validation textile recall', ylim = (0, 1),
             title = 'Textile recall by seed with 95% Wilson intervals')
    axis.legend()
    axis.grid(alpha = 0.2)
    figure.tight_layout()
    return figure
