"""Evaluate the frozen weighted ResNet-18 family in one held-out campaign.

Run only after the validation-based candidate freeze is committed.
No training, calibration fitting, threshold changes or candidate selection.
"""
import argparse
import hashlib
import os
import platform
import re
import sys
from pathlib import Path

import numpy as np

from reference_cpu_benchmark import (
    ENGINE, cpu_name, file_sha256, read_csv, read_json, relative_path,
    write_csv, write_json,
)
from reconcile_compression_trust import decide, ece, metrics, nll, WEIGHT
from validate_weighted_reference import decode, audit_groups, wilson, require

FREEZE = Path('results/trust/final_candidate_freeze.json')
OUT = Path('results/final_test/frozen_weighted_d4a13f913378')
IMAGE_ROOT = Path('data/raw/realwaste-main/RealWaste')


def preflight(root):
    import psutil
    import torch

    freeze = read_json(root / FREEZE)
    for name, digest in freeze['test_implementation_sha256'].items():
        require(file_sha256(root / relative_path(name)) == digest, f'Test implementation mismatch: {name}')
    require(freeze['selection_frozen'] is True and freeze['test_evaluated'] is False,
            'Missing pre-test freeze.')
    require(freeze['method'] == 'full_depth_dependent' and freeze['policy'] == 'weighted',
            'Unexpected candidate.')
    require(sys.platform == 'win32' and '155u' in cpu_name().lower()
            and 'ultra' in cpu_name().lower(), 'Use the approved reference laptop.')
    require(platform.win32_edition() == 'Professional'
            and psutil.virtual_memory().total / 2**30 >= 30, 'Reference hardware mismatch.')
    require(torch.__version__ == '2.9.1+cpu' and ENGINE in torch.backends.quantized.supported_engines,
            'Reference runtime mismatch.')
    manifest = root / 'data/processed/realwaste/manifest.csv'
    require(file_sha256(manifest) == freeze['manifest_sha256'], 'Manifest mismatch.')
    run = root / relative_path(freeze['source_run'])
    require(file_sha256(run / 'protocol.json') == freeze['source_protocol_sha256'],
            'Source protocol mismatch.')
    require(file_sha256(root / relative_path(freeze['policy_path'])) == freeze['policy_sha256'],
            'Policy file mismatch.')
    reference = root / relative_path(freeze['reference_run'])
    for name, digest in freeze['reference_evidence_sha256'].items():
        require(file_sha256(reference / relative_path(name)) == digest, f'Reference evidence mismatch: {name}')
    policy = read_json(root / relative_path(freeze['policy_path']))
    reference_protocol = read_json(reference / 'protocol.json')
    entries = freeze['entries']
    require(entries == reference_protocol['entries'] and len(entries) == 3
            and {e['seed'] for e in entries} == {0, 1, 2}, 'Frozen entries differ from validation.')
    require(all(r['validation_budget_pass'].lower() == 'true' for r in read_csv(reference / 'budget.csv')),
            'Development budget did not pass.')
    for entry in entries:
        seed = entry['seed']
        p = next(p for p in policy['candidates'] if p['seed'] == seed)
        require(entry['method'] == freeze['method'] and entry['weight'] == p['weight'] == WEIGHT
                and entry['temperature'] == p['temperature'], 'Frozen policy mismatch.')
        for key in ('artifact', 'state'):
            path = root / relative_path(entry[f'{key}_path'])
            require(file_sha256(path) == entry[f'{key}_sha256'] == p[f'{key}_sha256'],
                    f'Binary mismatch: {path}')
    rows = read_csv(manifest)
    records = [r for r in rows if r['split'] == 'test']
    ids = [r['image_id'].replace('\\', '/') for r in records]
    development = {r['image_id'].replace('\\', '/') for r in rows if r['split'] in ('train', 'holdout', 'val')}
    require(len(ids) == len(set(ids)) == freeze['expected_test_images']
            and not set(ids) & development, 'Unexpected held-out IDs.')
    for row, image_id in zip(records, ids):
        pixels = np.asarray(decode(root / IMAGE_ROOT, image_id))
        digest = hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest()
        require(digest == row['pixel_sha256'], f'Changed test pixels: {image_id}')
    return freeze, read_json(run / 'protocol.json')['data'], entries, records, ids


def infer(root, entry, data, ids):
    import torch
    from PIL import Image

    mean = torch.tensor(data['normalization']['mean']).view(3, 1, 1)
    std = torch.tensor(data['normalization']['std']).view(3, 1, 1)
    model = torch.jit.load(str(root / relative_path(entry['artifact_path'])), map_location = 'cpu').eval()
    outputs = []
    with torch.inference_mode():
        for image_id in ids:
            image = decode(root / IMAGE_ROOT, image_id)
            image = image.resize((data['image_size'], data['image_size']), Image.Resampling.BILINEAR)
            x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
            logits = model(((x - mean) / std).unsqueeze(0))
            outputs.append(logits.detach().numpy().astype(np.float64)[0])
    result = np.stack(outputs)
    require(result.shape == (len(ids), 9) and np.isfinite(result).all(), 'Invalid test logits.')
    return result


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('--root', type = Path, default = Path.cwd())
    parser.add_argument('--freeze-commit', required = True, help = 'Git commit recording the freeze on MSI')
    parser.add_argument('--check-only', action = 'store_true')
    args = parser.parse_args()
    require(re.fullmatch('[0-9a-fA-F]{40}', args.freeze_commit) is not None,
            'Supply the full 40-character freeze commit hash.')
    root = args.root.resolve()
    out = root / OUT
    require(not out.exists(), 'Campaign directory already exists; preserve and inspect it, do not rerun.')
    freeze, data, entries, records, ids = preflight(root)
    print(f'Frozen candidate and all six binary hashes verified; {len(ids)} held-out pixel hashes verified.')
    if args.check_only:
        print('Check-only complete. No test inference performed.')
        return

    import torch
    import psutil

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.quantized.engine = ENGINE
    out.mkdir(parents = True, exist_ok = False)
    write_json(out / 'protocol.json', {
        'freeze_path': FREEZE.as_posix(), 'freeze_sha256': file_sha256(root / FREEZE),
        'freeze_commit_reported_by_operator': args.freeze_commit,
        'script_sha256': file_sha256(Path(__file__)), 'manifest_sha256': freeze['manifest_sha256'],
        'source_run': freeze['source_run'], 'reference_run': freeze['reference_run'],
        'policy': 'weighted', 'entries': entries, 'split': 'test', 'n': len(ids),
        'cpu': cpu_name(), 'platform': platform.platform(), 'ram_bytes': psutil.virtual_memory().total,
        'python': sys.version, 'torch': torch.__version__, 'threads': 1, 'interop_threads': 1,
        'batch_size': 1, 'engine': ENGINE, 'test_evaluated': True,
        'timing': 'No additional timing; deployment budget measured on frozen validation subset.',
    })
    labels = np.array([int(r['label']) for r in records])
    low = np.array([r['low_contrast'].lower() == 'true' for r in records])
    summaries, predictions, audits, confusion = [], [], [], []
    for entry in entries:
        seed, temperature = entry['seed'], entry['temperature']
        logits = infer(root, entry, data, ids)
        pred = decide(logits, temperature, True)
        report = metrics(labels, pred)
        a, b = wilson(report['textile_hits'], report['textile_support'])
        summaries.append({
            'seed': seed, 'policy': 'weighted', **report, 'ci_low': a, 'ci_high': b,
            'temperature': temperature, 'textile_weight': entry['weight'],
            'ece_before': ece(logits, labels, 1.0), 'ece_after': ece(logits, labels, temperature),
            'nll_before': nll(logits, labels, 1.0), 'nll_after': nll(logits, labels, temperature),
            'test_recall_target_met': bool(report['textile_recall'] >= freeze['fixed_budget']['rare_recall']),
        })
        audits.extend(audit_groups(labels, pred, low, seed, 'weighted'))
        for index, image_id in enumerate(ids):
            predictions.append({
                'seed': seed, 'image_id': image_id, 'split': 'test', 'label': int(labels[index]),
                'low_contrast': bool(low[index]), 'prediction': int(pred[index]),
                'artifact_sha256': entry['artifact_sha256'],
                **{f'logit_{k}': float(logits[index, k]) for k in range(9)},
            })
        cm = np.zeros((9, 9), dtype = int)
        np.add.at(cm, (labels, pred), 1)
        confusion.extend({'seed': seed, 'true_class': i, 'predicted_class': j, 'count': int(cm[i, j])}
                         for i in range(9) for j in range(9))
        for name, table in [('per_seed_metrics', summaries), ('test_predictions', predictions),
                            ('material_audits', audits), ('confusion_matrices', confusion)]:
            write_csv(out / f'{name}.csv', table)
        print(f'Seed {seed}: textile {report["textile_hits"]}/{report["textile_support"]}, '
              f'macro F1 {report["macro_f1"]:.5f}', flush = True)
    columns = ['accuracy', 'macro_f1', 'textile_recall', 'textile_fpr', 'ece_before',
               'ece_after', 'nll_before', 'nll_after']
    write_csv(out / 'seed_summary.csv', [
        {'metric': k, 'mean': float(np.mean([r[k] for r in summaries])),
         'sample_sd': float(np.std([r[k] for r in summaries], ddof = 1))}
        for k in columns
    ])
    write_json(out / 'completion.json', {
        'complete': True, 'selection_frozen': True, 'test_evaluated': True,
        'prediction_rows': len(predictions), 'material_audit_rows': len(audits),
        'seeds': [r['seed'] for r in summaries],
        'test_recall_target_pass_count': int(sum(r['test_recall_target_met'] for r in summaries)),
        'no_retraining_or_retuning': True,
    })
    print(f'Completed: {out.relative_to(root)}')


if __name__ == '__main__':
    main()
