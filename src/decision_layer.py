'''Three-action RealWaste router. Fit on holdout and compare on validation.'''

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.artifacts import verify_record, write_table, write_json
from src.config import CLASS_NAMES, ROUTER_REWARD, TRAINING_SEEDS
from src.evaluation import classification_report
from src.preparation import file_sha256
from src.trust import TEXTILE, probabilities, seed_summary
from src.trust_inputs import IMAGE_METHODS, read_evidence


STUDY = '018c41c15ce356fffaaeae1ab10fa896643692871e19835fcd03c6af525dd772'
ACTIONS = ('cheap', 'expensive', 'review')
POLICIES = ('always_cheap', 'always_expensive', 'always_review', 'confidence', 'gradient', 'oracle')
EPOCHS = 250
LR = 0.01
ENTROPY = 0.01


def reward(labels, predictions, milliseconds):
    '''Review has a separate penalty. Missed textiles replace the ordinary error.'''

    rule = ROUTER_REWARD
    scores = np.select(
        [predictions == -1, predictions == labels, labels == TEXTILE],
        [rule['review'], rule['correct'], rule['missed_textile']],
        default = rule['wrong'],
    )
    return scores - rule['latency_coefficient'] * milliseconds / rule['latency_scale_ms']


def load_inputs(root, frames, identity):
    '''Use canonical prediction files and the same CPU host for both model costs.'''

    folder = Path(root) / 'results' / 'trust' / f'study_{STUDY[:16]}'
    record = verify_record(folder / 'completion.json', folder, STUDY)
    if record['context']['data'] != identity:
        raise ValueError('The timing study used another data identity.')
    registry, evidence = read_evidence(root, frames, identity)
    timings = pd.read_csv(folder / 'budget.csv')
    medians = timings[timings.policy == 'argmax'].pivot(
        index = 'seed', columns = 'method', values = 'median_ms',
    )
    costs = {s: medians.loc[s, list(IMAGE_METHODS)].to_numpy(float) for s in TRAINING_SEEDS}
    selected = registry[registry.method.isin(IMAGE_METHODS)]
    return selected, evidence, costs


def observations(frame, evidence, seed, split):
    '''Only the scratch CNN confidence is observable by the learned policy.'''

    if split not in ('holdout', 'val') or not frame.split.eq(split).all():
        raise ValueError('Expected the designated development split.')
    small, large = [evidence[method, seed][split] for method in IMAGE_METHODS]
    data = frame[['image_id', 'split', 'label', 'low_contrast']].copy()
    data['confidence'] = probabilities(small, 1.0).max(axis = 1)
    data['cheap'] = small.argmax(axis = 1)
    data['expensive'] = large.argmax(axis = 1)
    return data.sort_values('image_id').reset_index(drop = True)


def outcomes(data, costs, routed):
    # A confidence-based decision always pays for the CNN, even on review.
    cheap, expensive = costs
    times = np.array([cheap, expensive + cheap if routed else expensive, cheap if routed else 0.0])
    predictions = np.column_stack([data.cheap, data.expensive, np.full(len(data), -1)])
    scores = reward(data.label.to_numpy()[:, None], predictions, times)
    return predictions, scores, times


def policy_network():
    return nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 3))


def fit_router(data, costs, seed):
    '''Retain the original REINFORCE architecture and training budget.'''

    if data.empty or not data.split.eq('holdout').all():
        raise ValueError('Fit only on holdout.')
    _, scores, _ = outcomes(data, costs, True)
    x = torch.tensor(data[['confidence']].to_numpy(), dtype = torch.float32)
    values = torch.tensor(scores, dtype = torch.float32)
    history = []
    with torch.random.fork_rng(devices = []):
        torch.random.default_generator.manual_seed(2026 + seed)
        model = policy_network()
        optimizer = torch.optim.Adam(model.parameters(), lr = LR)
        for epoch in range(EPOCHS):
            distribution = torch.distributions.Categorical(logits = model(x))
            actions = distribution.sample()
            observed = values.gather(1, actions[:, None]).squeeze(1)
            baseline = (distribution.probs * values).sum(1).detach()
            loss = -(distribution.log_prob(actions) * (observed - baseline)).mean()
            loss = loss - ENTROPY * distribution.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            history.append(dict(seed = seed, epoch = epoch + 1, loss = loss.item(),
                                sampled_reward = observed.mean().item()))
    return model.eval(), history


def tune_threshold(frames, costs):
    # One threshold across seeds. Ascending order breaks ties at the lowest value.
    rows = []
    for seed, data in frames.items():
        if data.empty or not data.split.eq('holdout').all():
            raise ValueError('Tune only on holdout.')
        _, scores, _ = outcomes(data, costs[seed], True)
        for threshold in np.linspace(0, 1, 101):
            use_small = data.confidence.to_numpy() >= threshold
            value = np.where(use_small, scores[:, 0], scores[:, 1]).mean()
            rows.append(dict(seed = seed, threshold = threshold, mean_reward = value))
    grid = pd.DataFrame(rows)
    return float(grid.groupby('threshold').mean_reward.mean().idxmax()), grid


@torch.inference_mode()
def choose(confidence, model):
    x = torch.tensor(np.asarray(confidence)[:, None], dtype = torch.float32)
    return model(x).argmax(1).numpy()


def compare(data, costs, model, threshold, seed):
    '''Use a clairvoyant direct-action oracle as an optimistic reward bound.'''

    if not data.split.eq('val').all():
        raise ValueError('Compare on validation.')
    metrics, audits, decisions = [], [], []
    direct = outcomes(data, costs, False)
    routed = outcomes(data, costs, True)
    choices = [np.full(len(data), i) for i in range(3)]
    choices.extend([(data.confidence.to_numpy() < threshold).astype(int),
                    choose(data.confidence, model), direct[1].argmax(1)])
    for name, action in zip(POLICIES, choices):
        pred, scores, times = routed if name in ('gradient', 'confidence') else direct
        idx = np.arange(len(data)), action
        y = pred[idx]
        report = classification_report(data.label, y, CLASS_NAMES, data.low_contrast)
        rare = next(row for row in report['audit_rows']
                    if row['slice'] == 'all' and row['class_id'] == TEXTILE)
        key = dict(seed = seed, policy = name)
        rates = np.bincount(action, minlength = 3) / len(data)
        metrics.append({
            **key, 'mean_reward': scores[idx].mean(), 'model_ms': times[action].mean(),
            'coverage': 1 - rates[2], 'accuracy': report['accuracy'], 'macro_f1': report['macro_f1'],
            'cheap_rate': rates[0], 'expensive_rate': rates[1], 'review_rate': rates[2],
            'dominant_action': rates.max() >= 0.95, 'excess_review': rates[2] > 0.50,
            'hits': rare['tp'], 'textiles': rare['support'], 'recall': rare['recall'],
            'ci_low': rare['recall_ci95_low'], 'ci_high': rare['recall_ci95_high'],
            'false_alarms': rare['fp'], 'negatives': rare['negative_support'],
            'textile_fpr': rare['false_positive_rate'],
        })
        audits.extend({**key, **row} for row in report['audit_rows'])
        decisions.append(data.assign(**key, action = np.array(ACTIONS)[action], prediction = y,
                                     reward = scores[idx], model_ms = times[action]))
    return pd.DataFrame(metrics), pd.DataFrame(audits), pd.concat(decisions, ignore_index = True)


def run_study(frames, evidence, costs):
    if set(frames['holdout'].image_id) & set(frames['val'].image_id):
        raise ValueError('Overlapping policy development and validation images.')
    fit = {s: observations(frames['holdout'], evidence, s, 'holdout') for s in TRAINING_SEEDS}
    threshold, grid = tune_threshold(fit, costs)
    models, history, results = {}, [], []
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for seed in TRAINING_SEEDS:
            models[seed], trace = fit_router(fit[seed], costs[seed], seed)
            history.extend(trace)
        for seed in TRAINING_SEEDS:
            data = observations(frames['val'], evidence, seed, 'val')
            results.append(compare(data, costs[seed], models[seed], threshold, seed))
    finally:
        torch.set_num_threads(previous)

    metrics, audits, predictions = [pd.concat(parts, ignore_index = True) for parts in zip(*results)]
    columns = ['mean_reward', 'model_ms', 'coverage', 'accuracy', 'macro_f1', 'recall',
               'textile_fpr', 'cheap_rate', 'expensive_rate', 'review_rate']
    summary = seed_summary(metrics, ['policy'], columns)
    tables = dict(per_seed = metrics, summary = summary, validation_decisions = predictions,
                  material_audits = audits, training_history = pd.DataFrame(history), thresholds = grid)
    return models, threshold, tables


def export(root, registry, models, threshold, tables):
    folder = Path(root) / 'results' / 'decision_layer' / 'validation_v2'
    folder.mkdir(exist_ok = True, parents = True)
    for name, frame in tables.items():
        write_table(frame, name, folder)
    write_table(registry, 'inputs', folder)
    # Store the tiny router parameters as JSON for portable CPU replay.
    weights = {str(s): {k: v.tolist() for k, v in m.state_dict().items()} for s, m in models.items()}
    write_json(folder / 'router_weights.json', weights)
    write_json(folder / 'protocol.json', {
        'fit': 'holdout', 'evaluation': 'val', 'test_evaluated': False, 'threshold': threshold,
        'epochs': EPOCHS, 'learning_rate': LR, 'entropy': ENTROPY, 'reward': ROUTER_REWARD,
        'seeds': TRAINING_SEEDS, 'timing_study': STUDY, 'cost': 'MSI model median proxy only',
        'torch': str(torch.__version__), 'source': file_sha256(Path(__file__)),
    })
    return folder
