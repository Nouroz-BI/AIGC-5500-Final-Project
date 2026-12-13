'''Validation figures, interpretation and portable evidence for notebook 06.'''

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.artifacts import artifact_hashes, finish_record, verify_record, write_table
from src.config import FIXED_BUDGET, TRAINING_SEEDS
from src.foundations import _environment, _git_identity
from src.trust import BINS, TEMPERATURE_LIMITS, TEXTILE_WEIGHT
from src.trust_images import SHIFTS
from src.trust_inputs import IMAGE_METHODS, STUDIES, COMPRESSION_RUN
from src.preparation import object_sha256


NAMES = {'scratch_cnn': 'Scratch CNN', 'full_depth_dependent': 'Fine-tuned ResNet-18'}
BLUE, ORANGE = '#155888', '#b55112'


def protocol():
    return {
        'studies': STUDIES, 'compression_run': COMPRESSION_RUN,
        'image_methods': list(IMAGE_METHODS), 'seeds': list(TRAINING_SEEDS),
        'temperature_range': list(TEMPERATURE_LIMITS), 'fit': 'holdout_nll',
        'evaluation': 'val', 'ece_bins': BINS, 'intervals': '(lower, upper]',
        'shifts': SHIFTS, 'textile_weight': TEXTILE_WEIGHT, 'budget': FIXED_BUDGET,
        'explanation': 'max absolute input gradient, fixed clean target, full randomization',
        'timing': {'sample_seed': 2026, 'inputs': 300, 'warmups': 30, 'unit': 'ms'},
    }


def reliability_figure(bins):
    fig, axes = plt.subplots(2, 3, figsize = (11, 6.6), sharex = True, sharey = True,
                             layout = 'constrained')
    for row, method in enumerate(IMAGE_METHODS):
        for seed in TRAINING_SEEDS:
            ax = axes[row, seed]
            ax.plot([0, 1], [0, 1], '--', color = '0.65', linewidth = 1)
            subset = bins[(bins.method == method) & (bins.seed == seed) & (bins['count'] > 0)]
            for stage, color in [('before', ORANGE), ('after', BLUE)]:
                points = subset[subset.stage == stage]
                ax.plot(points.confidence, points.accuracy, color = color, linewidth = 1)
                ax.scatter(points.confidence, points.accuracy, s = 9 + points['count'] * 0.25,
                           color = color, label = stage.capitalize())
            ax.set(title = f'{NAMES[method]} · seed {seed}', xlim = (0, 1.02), ylim = (0, 1.02))
            ax.grid(alpha = 0.18)
    axes[0, 0].legend(loc = 'upper left', frameon = False)
    fig.supxlabel('Mean confidence in each populated bin')
    fig.supylabel('Observed accuracy')
    return fig


def shift_figure(metrics):
    fig, axes = plt.subplots(1, 2, figsize = (10, 4), layout = 'constrained')
    conditions = ['clean', *SHIFTS]
    for ax, method in zip(axes, IMAGE_METHODS):
        for policy, offset, color in [('argmax', -0.07, BLUE), ('weighted', 0.07, ORANGE)]:
            data = metrics[(metrics.method == method) & (metrics.policy == policy)]
            scores = data.pivot(index = 'condition', columns = 'seed', values = 'textile_recall')
            values = scores.loc[conditions].to_numpy()
            x = np.arange(len(conditions)) + offset
            ax.scatter(np.repeat(x, 3), values.ravel(), color = color, s = 18, alpha = 0.55)
            ax.plot(x, values.mean(axis = 1), '_', markersize = 16, markeredgewidth = 3,
                    label = policy.capitalize(), color = color)
        ax.axhline(FIXED_BUDGET['rare_recall'], linestyle = '--', color = '0.4', linewidth = 1)
        ax.set(title = NAMES[method], ylim = (-0.04, 1.04), xticks = range(len(conditions)),
               xticklabels = [s.capitalize() for s in conditions])
        ax.grid(axis = 'y', alpha = 0.2)
    axes[0].legend(frameon = False)
    axes[0].set_ylabel('Textile recall')
    return fig


def saliency_figure(samples, maps, explanations, method, seed):
    trained, control = maps[method, seed]
    items = explanations[(explanations.method == method) & (explanations.seed == seed)]
    fig, axes = plt.subplots(len(items), 3, figsize = (9, 2.55 * len(items)),
                             squeeze = False, layout = 'constrained')
    fig.suptitle(f'{NAMES[method]} · validation examples · seed {seed}')
    for i, row in enumerate(items.itertuples()):
        axes[i, 0].imshow(samples[i])
        axes[i, 0].set_title(Path(row.image_id).stem, fontsize = 10)
        for ax, image in zip(axes[i, 1:], (trained[i], control[i])):
            # Independent scales emphasize spatial structure, not gradient amplitude.
            ax.imshow(image, cmap = 'magma', vmin = 0, vmax = max(np.quantile(image, 0.99), 1e-12))
        axes[i, 1].set_title(f'Trained · {row.target}', fontsize = 10)
        axes[i, 2].set_title(f'Randomized · r = {row.correlation:.2f}', fontsize = 10)
        for ax in axes[i]:
            ax.axis('off')
    return fig


def interpretation(tables):
    '''Report benefits, costs and missing evidence from this execution only.'''

    method = 'full_depth_dependent'
    cal = tables['calibration'].query('method == @method')
    metrics = tables['validation_metrics'].query('method == @method')
    base = metrics.query("condition == 'clean' and policy == 'argmax'").sort_values('seed')
    weighted = metrics.query("condition == 'clean' and policy == 'weighted'").sort_values('seed')
    shifted = metrics.query("condition != 'clean' and policy == 'weighted'")
    worst = shifted.groupby('condition').accuracy.mean().idxmin()
    budget = tables['budget']
    candidate = budget.query("method == @method and policy == 'weighted'")
    passed = int(candidate.recall_ok.sum())
    ready = int(candidate.eligible.sum())
    correlations = tables['explanations'].query('method == @method').correlation.dropna()

    def counts(frame, column):
        return ', '.join(str(value) for value in frame[column])

    timing = 'The timing host differs from the approved laptop. All timings are supplemental.'
    if candidate.reference_machine.all():
        timing = 'These timings were collected on the designated laptop configuration.'

    verdict = 'Hold deployment. The weighted ResNet-18 lacks verified compliance across all three seeds.'
    if ready == len(TRAINING_SEEDS):
        verdict = 'Advance the weighted ResNet-18 to team review for the final freeze. Deployment still requires the final evaluation.'

    return '\n\n'.join([
        f'**Calibration.** Mean validation ECE for the fine-tuned ResNet-18 moved from '
        f'{cal.ece_before.mean():.4f} to {cal.ece_after.mean():.4f}. '
        f'The predicted labels stayed identical after temperature scaling.',
        f'**Textile decisions.** In seed order, the original rule caught '
        f'{counts(base, "textile_hits")} of {int(base.textile_support.iloc[0])} textiles. '
        f'The weighted rule caught {counts(weighted, "textile_hits")}. False textile '
        f'alarms changed from {counts(base, "false_textiles")} to '
        f'{counts(weighted, "false_textiles")} among {int(base.non_textiles.iloc[0])} other images. '
        f'Mean macro F1 moved from {base.macro_f1.mean():.4f} to {weighted.macro_f1.mean():.4f}.',
        f'**Contrast and shift.** With weighting, mean accuracy was {weighted.low_accuracy.mean():.1%} '
        f'on low-contrast images and {weighted.other_accuracy.mean():.1%} on the remaining images. '
        f'Of the three simulated shifts, {worst} had the lowest mean accuracy '
        f'({shifted[shifted.condition == worst].accuracy.mean():.1%} versus '
        f'{weighted.accuracy.mean():.1%} clean).',
        f'**Explanations.** The median trained-versus-randomized map correlation was '
        f'{correlations.median():.3f} across {len(correlations)} defined comparisons. '
        'Inspect the maps for persistent edges or background patterns before attributing them to learning.'
        if len(correlations) else '**Explanations.** Constant maps prevented a correlation estimate.',
        f'**Recommendation.** {verdict} The weighted rule met the textile threshold on '
        f'{passed}/3 seeds and all verified constraints on {ready}/3. {timing}',
    ])


def export_study(root, folder, identity, device, tables, figures, narrative):
    '''Publish a complete run in one rename and verify every exported file.'''

    root, folder = Path(root).resolve(), Path(folder).resolve()
    folder.mkdir(parents = True, exist_ok = True)
    source = sorted((root / 'src').glob('*.py'))
    context = {
        'protocol': protocol(), 'data': identity, 'environment': _environment(torch.device(device)),
        'git': _git_identity(root), 'source_sha256': artifact_hashes(source, root),
        'created_utc': datetime.now(timezone.utc).isoformat(), 'test_evaluated': False,
    }
    signature = object_sha256(context)
    destination = folder / f'study_{signature[:16]}'
    with TemporaryDirectory(dir = folder) as staging:
        working = Path(staging) / 'study'
        working.mkdir()
        for name, table in tables.items():
            write_table(table, name, working)
        for name, figure in figures.items():
            figure.savefig(working / f'{name}.png', dpi = 150, bbox_inches = 'tight')
        (working / 'interpretation.md').write_text(narrative + '\n', encoding = 'utf-8')
        record = {
            'signature': signature, 'context': context,
            'artifact_sha256': artifact_hashes(working.iterdir(), working),
        }
        finish_record(working / 'completion.json', record)
        verify_record(working / 'completion.json', working, signature)
        working.rename(destination)
    return destination
