'''Reconcile Notebook 06 with the reproduced deployment logits, without fitting models or accessing test images.'''
import argparse
import hashlib
from pathlib import Path

import numpy as np

from reference_cpu_benchmark import read_csv, read_json, write_csv, write_json, file_sha256

RUN = Path('results/compression_cost/run_repro_d4a13f913378')
TRUST = Path('results/trust/study_018c41c15ce356ff')
OUT = Path('results/trust/compression_reconciliation_d4a13f913378')
METHODS = ('full_depth_dependent', 'labels_only_student', 'distilled_student',
           'dynamic_int8', 'static_int8_per_tensor', 'static_int8_per_channel')
TEXTILE = 7
WEIGHT = 5 / 3


def probs(logits, temperature):
    values = np.exp((logits - logits.max(axis = 1, keepdims = True)) / temperature)
    return values / values.sum(axis = 1, keepdims = True)


def nll(logits, labels, temperature):
    scaled = logits / temperature
    return float(np.mean(np.logaddexp.reduce(scaled, axis = 1) - scaled[np.arange(len(labels)), labels]))


def fit_temperature(logits, labels):
    lower, upper = 0.05, 20.0
    observed = logits[np.arange(len(labels)), labels]
    for _ in range(50):
        middle = (lower + upper) / 2
        if ((probs(logits, 1 / middle) * logits).sum(axis = 1) - observed).mean() > 0:
            upper = middle
        else:
            lower = middle
    candidate = 2 / (lower + upper)
    return candidate if nll(logits, labels, candidate) < nll(logits, labels, 1) - 1e-12 else 1.0


def ece(logits, labels, temperature):
    p = probs(logits, temperature)
    conf, correct = p.max(1), p.argmax(1) == labels
    edges = np.linspace(0, 1, 16)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        mask = (conf > a) & (conf <= b)
        if mask.any():
            total += abs(conf[mask].mean() - correct[mask].mean()) * mask.mean()
    return float(total)


def decide(logits, temperature, weighted = False):
    if not weighted:
        return logits.argmax(1)
    scores = logits / temperature
    scores[:, TEXTILE] += np.log(WEIGHT)
    return scores.argmax(1)


def metrics(labels, predictions):
    cm = np.zeros((9, 9), dtype = int)
    np.add.at(cm, (labels, predictions), 1)
    tp = cm.diagonal(); support = cm.sum(1); predicted = cm.sum(0)
    f1 = np.divide(2 * tp, support + predicted, out = np.zeros(9, dtype = float), where = support + predicted > 0)
    return {'accuracy': float(np.mean(labels == predictions)), 'macro_f1': float(f1.mean()),
            'textile_hits': int(tp[TEXTILE]), 'textile_support': int(support[TEXTILE]),
            'textile_recall': float(tp[TEXTILE] / support[TEXTILE]),
            'false_textiles': int(predicted[TEXTILE] - tp[TEXTILE]),
            'textile_fpr': float((predicted[TEXTILE] - tp[TEXTILE]) / (len(labels) - support[TEXTILE]))}


def load_predictions(root, entry, split, expected):
    method, seed = entry['method'], entry['seed']
    path = root / RUN / f'{method}_{seed}_{split}_predictions.csv'
    rows = read_csv(path)
    ids = [r['image_id'].replace('\\', '/') for r in rows]
    assert len(ids) == len(set(ids)) and set(ids) == set(expected)
    for row, image_id in zip(rows, ids):
        assert row['split'] == split and row['method'] == method and row['seed'] == seed
        assert row['artifact_sha256'] == entry['artifact_sha256'] and row['protocol_sha256'] == entry['protocol_sha256']
        assert row['manifest_file_sha256'] == entry['manifest_file_sha256'] and row['run_id'] == RUN.name
        assert int(row['label']) == int(expected[image_id]['label'])
    x = np.array([[float(r[f'logit_{i}']) for i in range(9)] for r in rows])
    y = np.array([int(r['label']) for r in rows])
    assert np.isfinite(x).all() and np.array_equal(x.argmax(1), [int(r['prediction']) for r in rows])
    return x, y, ids, file_sha256(path)


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('--root', type = Path, default = Path.cwd())
    args = parser.parse_args(); root = args.root.resolve()
    manifest_path = root / 'data/processed/realwaste/manifest.csv'
    protocol_path = root / RUN / 'protocol.json'; protocol = read_json(protocol_path)
    manifest_hash = file_sha256(manifest_path)
    assert manifest_hash == protocol['data']['manifest_file_sha256']
    manifest = read_csv(manifest_path)
    frames = {s: {r['image_id'].replace('\\', '/'): r for r in manifest if r['split'] == s} for s in ('holdout', 'val')}
    assert len(frames['holdout']) == 473 and len(frames['val']) == 710 and not set(frames['holdout']) & set(frames['val'])
    old = {(r['method'], r['seed']): r for r in read_csv(root / TRUST / 'calibration.csv')}
    registry = read_csv(root / RUN / 'deployment_registry.csv')
    rows, policies, comparisons = [], [], []
    selected = [r for r in registry if r['method'] in METHODS]
    assert {(r['method'], r['seed']) for r in selected} == {(m, str(s)) for m in METHODS for s in range(3)} and len(selected) == 18
    for entry in selected:
        method, seed = entry['method'], entry['seed']
        assert entry['manifest_file_sha256'] == manifest_hash and entry['protocol_sha256'] == file_sha256(protocol_path)
        h, hy, _, hh = load_predictions(root, entry, 'holdout', frames['holdout'])
        v, vy, ids, vh = load_predictions(root, entry, 'val', frames['val'])
        t = fit_temperature(h, hy); original = old[(method, seed)]
        row = {'method': method, 'seed': int(seed), 'temperature': t, 'original_temperature': float(original['temperature']),
               'temperature_change': t - float(original['temperature']), 'ece_before': ece(v, vy, 1),
               'ece_after': ece(v, vy, t), 'original_ece_after': float(original['ece_after']),
               'nll_before': nll(v, vy, 1), 'nll_after': nll(v, vy, t),
               'holdout_nll_before': nll(h, hy, 1), 'holdout_nll_after': nll(h, hy, t),
               'artifact_sha256': entry['artifact_sha256'], 'holdout_export_sha256': hh, 'val_export_sha256': vh}
        rows.append(row)
        # Preserve the original trust scope: weighting is confirmed only for full fine-tuning here.
        for policy in (('argmax', 'weighted') if method == 'full_depth_dependent' else ('argmax',)):
            p = decide(v, t, policy == 'weighted')
            comparisons.append({'method': method, 'seed': int(seed), 'policy': policy, **metrics(vy, p)})
        if method == 'full_depth_dependent':
            policies.append({'method': method, 'seed': int(seed), 'temperature': t, 'weight': WEIGHT,
                             'artifact_sha256': entry['artifact_sha256'], 'state_sha256': entry['state_sha256'],
                             'holdout_export_sha256': hh, 'val_export_sha256': vh})
    out = root / OUT; out.mkdir(parents = True, exist_ok = False)
    write_csv(out / 'calibration_comparison.csv', rows); write_csv(out / 'validation_metrics.csv', comparisons)
    write_json(out / 'policy.json', {'source_run': RUN.as_posix(), 'source_protocol_sha256': file_sha256(protocol_path),
        'manifest_sha256': manifest_hash, 'fit_split': 'holdout', 'evaluation_split': 'val', 'test_evaluated': False,
        'selection_frozen': False, 'policy': 'weighted', 'candidates': policies})
    for r in comparisons:
        if r['method'] == 'full_depth_dependent':
            print(r['seed'], r['policy'], f"textile {r['textile_hits']}/{r['textile_support']}", f"macro F1 {r['macro_f1']:.5f}")
    print(f'Completed: {OUT}; 18 calibrations; no training or test inference.')


if __name__ == '__main__':
    main()
