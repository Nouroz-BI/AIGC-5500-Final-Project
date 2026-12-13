'''Calibration and validation audits for the frozen RealWaste classifiers.'''

import numpy as np
import pandas as pd

from src.config import CLASS_NAMES, RARE_CLASS, ROUTER_REWARD
from src.evaluation import classification_report
from src.trust_inputs import IMAGE_METHODS
from src.utils import ece


TEXTILE = CLASS_NAMES.index(RARE_CLASS)
BINS = 15
TEMPERATURE_LIMITS = (0.05, 20.0)

# Missing a textile costs four points. An ordinary error costs two, and a
# correct decision earns one. Compare the gains from correcting either error.
TEXTILE_WEIGHT = (
    (ROUTER_REWARD['correct'] - ROUTER_REWARD['missed_textile'])
    / (ROUTER_REWARD['correct'] - ROUTER_REWARD['wrong'])
)


def probabilities(logits, temperature):
    '''Compute a stable row-wise softmax with one positive temperature.'''

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive.')
    shifted = (logits - logits.max(axis = 1, keepdims = True)) / temperature
    weights = np.exp(shifted)
    return weights / weights.sum(axis = 1, keepdims = True)


def negative_log_likelihood(logits, labels, temperature):
    scaled = logits / temperature
    return float(np.mean(
        np.logaddexp.reduce(scaled, axis = 1) - scaled[np.arange(len(labels)), labels]
    ))


def fit_temperature(logits, holdout):
    '''Minimize holdout cross-entropy by bisection on inverse temperature.'''

    if (holdout.empty or not holdout['split'].eq('holdout').all()
            or logits.shape != (len(holdout), len(CLASS_NAMES))
            or not np.isfinite(logits).all()):
        raise ValueError('Temperature fitting requires finite, aligned holdout logits.')

    labels = holdout['label'].to_numpy()
    observed = logits[np.arange(len(labels)), labels]
    lower, upper = 1 / TEMPERATURE_LIMITS[1], 1 / TEMPERATURE_LIMITS[0]

    # Cross-entropy is convex in inverse temperature. Its derivative is the
    # expected logit under the scaled distribution minus the true-class logit.
    for _ in range(50):
        middle = (lower + upper) / 2
        expected = (probabilities(logits, 1 / middle) * logits).sum(axis = 1)
        if (expected - observed).mean() > 0:
            upper = middle
        else:
            lower = middle

    candidate = 2 / (lower + upper)
    before = negative_log_likelihood(logits, labels, 1.0)
    after = negative_log_likelihood(logits, labels, candidate)
    return candidate if after < before - 1e-12 else 1.0


def reliability_bins(probs, labels):
    '''Use the same right-closed intervals and sample weights as src.utils.ece.'''

    conf = probs.max(axis = 1)
    correct = probs.argmax(axis = 1) == labels
    edges = np.linspace(0, 1, BINS + 1)
    rows = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (conf > lower) & (conf <= upper)
        rows.append({
            'lower': lower, 'upper': upper, 'count': int(mask.sum()),
            'confidence': conf[mask].mean() if mask.any() else None,
            'accuracy': correct[mask].mean() if mask.any() else None,
        })
    return rows


def calibrate(evidence, frames):
    '''Fit each temperature independently and measure the change on validation.'''

    holdout, validation = frames['holdout'], frames['val']
    if not validation['split'].eq('val').all() or set(holdout.image_id) & set(validation.image_id):
        raise ValueError('Calibration and evaluation require disjoint development IDs.')

    labels = validation['label'].to_numpy()
    fit_labels = holdout['label'].to_numpy()
    rows, bins = [], []
    for (method, seed), pair in evidence.items():
        temperature = fit_temperature(pair['holdout'], holdout)
        logits = pair['val']
        key = {'method': method, 'seed': seed}
        row = {
            **key, 'temperature': temperature, 'fit_split': 'holdout',
            'fit_n': len(holdout), 'evaluation_n': len(labels),
        }
        for stage, value in [('before', 1.0), ('after', temperature)]:
            probs = probabilities(logits, value)
            if not np.array_equal(probs.argmax(1), logits.argmax(1)):
                raise ValueError('Positive temperature scaling changed a class decision.')
            row[f'ece_{stage}'] = ece(probs, labels, bins = BINS)
            row[f'nll_{stage}'] = negative_log_likelihood(logits, labels, value)
            row[f'fit_nll_{stage}'] = negative_log_likelihood(pair['holdout'], fit_labels, value)
            for point in reliability_bins(probs, labels):
                bins.append({**key, 'stage': stage, **point})
        row['ece_change'] = row['ece_after'] - row['ece_before']
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(bins)


def decisions(logits, temperature, weighted):
    '''Apply a fixed correction to the decision score, preserving calibrated probabilities.'''

    if not weighted:
        return logits.argmax(axis = 1)
    scores = logits / temperature
    scores[:, TEXTILE] += np.log(TEXTILE_WEIGHT)
    return scores.argmax(axis = 1)


def _audit(frame, predicted, key):
    labels = frame.label.to_numpy()
    low = frame.low_contrast.to_numpy(dtype = bool)
    report = classification_report(labels.tolist(), predicted.tolist(), CLASS_NAMES, low)
    rows = [{**key, **item} for item in report['audit_rows']]

    # Confirm the denominators independently against the frozen validation rows.
    for name, mask in [('all', np.ones(len(frame), dtype = bool)),
                       ('low_contrast', low), ('other_contrast', ~low)]:
        counts = np.bincount(labels[mask], minlength = len(CLASS_NAMES))
        for row in rows:
            if row['slice'] == name and (
                row['support'] != counts[row['class_id']]
                or row['negative_support'] != mask.sum() - counts[row['class_id']]
            ):
                raise ValueError(f'Invalid material support in {name}.')
    rare = next(r for r in rows if r['class_id'] == TEXTILE and r['slice'] == 'all')
    correct = predicted == labels
    metrics = {
        **key, 'accuracy': report['accuracy'], 'macro_f1': report['macro_f1'],
        'textile_hits': rare['tp'], 'textile_support': rare['support'],
        'textile_recall': rare['recall'], 'ci_low': rare['recall_ci95_low'],
        'ci_high': rare['recall_ci95_high'], 'false_textiles': rare['fp'],
        'non_textiles': rare['negative_support'], 'textile_fpr': rare['false_positive_rate'],
        'low_accuracy': correct[low].mean() if low.any() else None,
        'other_accuracy': correct[~low].mean() if (~low).any() else None,
    }
    return metrics, rows


def evaluate_decisions(evidence, calibration, validation, corruptions):
    '''Score clean predictions for every method and stress the two operational models.'''

    if not validation['split'].eq('val').all():
        raise ValueError('Only validation records can be scored here.')
    temperatures = calibration.set_index(['method', 'seed'])['temperature']
    metrics, audits, predictions = [], [], []
    for key, pair in evidence.items():
        method, seed = key
        temperature = temperatures.loc[key]
        inputs = {'clean': pair['val']}
        if method in IMAGE_METHODS:
            inputs.update(corruptions[key])

        for condition, logits in inputs.items():
            if logits.shape != (len(validation), len(CLASS_NAMES)) or not np.isfinite(logits).all():
                raise ValueError(f'Invalid scores for {key} under {condition}.')
            run = {'method': method, 'seed': seed, 'condition': condition}
            policies = ['argmax', 'weighted'] if method in IMAGE_METHODS else ['argmax']
            for policy in policies:
                predicted = decisions(logits, temperature, policy == 'weighted')
                row, slices = _audit(validation, predicted, {**run, 'policy': policy})
                metrics.append(row)
                audits.extend(slices)

            # Save the exact paired decisions and their unmodified calibrated scores.
            if method in IMAGE_METHODS:
                probs = probabilities(logits, temperature)
                predictions.append(pd.DataFrame({
                    **run, 'image_id': validation.image_id.to_numpy(), 'split': 'val',
                    'label': validation.label.to_numpy(), 'low_contrast': validation.low_contrast.to_numpy(),
                    'argmax': logits.argmax(1), 'weighted': predicted,
                    'confidence': probs.max(1), 'textile_probability': probs[:, TEXTILE],
                }))
    return pd.DataFrame(metrics), pd.DataFrame(audits), pd.concat(predictions, ignore_index = True)


SCORES = ['accuracy', 'macro_f1', 'textile_recall', 'textile_fpr', 'low_accuracy', 'other_accuracy']


def paired_changes(metrics):
    '''Positive changes mean increases. Compare the same seed on the same images.'''

    data = metrics[metrics.method.isin(IMAGE_METHODS)]
    index = ['method', 'seed', 'condition']
    original = data[data.policy == 'argmax'].set_index(index)
    weighted = data[data.policy == 'weighted'].set_index(index)
    columns = SCORES + ['textile_hits', 'false_textiles']
    mitigation = weighted[columns].subtract(original[columns]).add_suffix('_change').reset_index()
    clean = data[data.condition == 'clean'].drop(columns = 'condition')
    keys = ['method', 'seed', 'policy']
    shifted = data[data.condition != 'clean'].merge(
        clean[keys + SCORES], on = keys, suffixes = ('', '_clean'), validate = 'many_to_one',
    )
    for metric in SCORES:
        shifted[f'{metric}_change'] = shifted[metric] - shifted[f'{metric}_clean']
    return mitigation, shifted[keys + ['condition'] + [f'{name}_change' for name in SCORES]]


def seed_summary(table, keys, columns):
    '''Keep seed-level results separate from sample SD across repeated training runs.'''

    groups = table.groupby(keys, sort = False)
    for _, group in groups:
        if sorted(group.seed) != [0, 1, 2]:
            raise ValueError('Each comparison requires exactly one observation per seed.')
    result = groups[columns].agg(['mean', 'std'])
    result.columns = [f'{name}_{stat}' for name, stat in result.columns]
    return result.reset_index()
