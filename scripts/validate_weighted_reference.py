'''Validate the fixed Notebook 06 weighted ResNet-18 policy on the reference CPU.

Development only: no fitting, no test inference, no change to the original studies.
Run from the repository root. The original benchmark timing boundary is preserved.
'''
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from reference_cpu_benchmark import (
    ENGINE, EXPECTED_MANIFEST, WARMUPS, TIMED, REPEATS, cpu_name,
    file_sha256, read_csv, read_json, relative_path, write_csv, write_json,
)
from reconcile_compression_trust import decide, ece, metrics, nll, WEIGHT

RUN = Path('results/compression_cost/run_repro_d4a13f913378')
POLICY = Path('results/trust/compression_reconciliation_d4a13f913378/policy.json')
METHOD = 'full_depth_dependent'
IMAGE_ROOT = Path('data/raw/realwaste-main/RealWaste')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def decode(image_root, image_id):
    from PIL import Image, ImageOps
    with Image.open(image_root / relative_path(image_id)) as image:
        return ImageOps.exif_transpose(image).convert('RGB')


def preflight(root):
    manifest = root / 'data/processed/realwaste/manifest.csv'
    require(file_sha256(manifest) == EXPECTED_MANIFEST, 'Frozen manifest mismatch.')
    records = [r for r in read_csv(manifest) if r['split'] == 'val']
    ids = [r['image_id'].replace('\\', '/') for r in records]
    require(len(ids) == len(set(ids)) == 710, 'Expected 710 unique validation IDs.')
    require(sum(int(r['label']) == 7 for r in records) == 47, 'Textile support mismatch.')
    by_id = dict(zip(ids, records))
    benchmark_ids = [i.replace('\\', '/') for i in read_json(root / RUN / 'benchmark_inputs.json')]
    require(len(benchmark_ids) == len(set(benchmark_ids)) == WARMUPS + TIMED and set(benchmark_ids) <= set(ids), 'Invalid benchmark IDs.')
    protocol_path = root / RUN / 'protocol.json'
    protocol = read_json(protocol_path)
    protocol_hash = file_sha256(protocol_path)
    policy = read_json(root / POLICY)
    require(policy['source_run'] == RUN.as_posix() and policy['source_protocol_sha256'] == protocol_hash and policy['manifest_sha256'] == EXPECTED_MANIFEST, 'Policy provenance mismatch.')
    require(policy['fit_split'] == 'holdout' and policy['evaluation_split'] == 'val' and policy['test_evaluated'] is False and policy['selection_frozen'] is False and policy['policy'] == 'weighted', 'Unexpected policy state.')
    require(len(policy['candidates']) == 3 and {p['seed'] for p in policy['candidates']} == {0, 1, 2}, 'Expected all three seeds.')
    registry = {(r['method'], int(r['seed'])): r for r in read_csv(root / RUN / 'deployment_registry.csv')}
    entries, expected = [], {}
    for p in sorted(policy['candidates'], key = lambda r: r['seed']):
        seed = p['seed']
        require(p['method'] == METHOD and p['weight'] == WEIGHT and math.isfinite(p['temperature']) and p['temperature'] > 0, 'Unexpected weighted policy.')
        row = registry[(METHOD, seed)]
        require(row['protocol_sha256'] == protocol_hash and row['manifest_file_sha256'] == EXPECTED_MANIFEST, 'Registry mismatch.')
        for path_key, hash_key in [('artifact_path', 'artifact_sha256'), ('state_path', 'state_sha256')]:
            path = root / relative_path(row[path_key])
            require(path.is_file() and file_sha256(path) == row[hash_key] == p[hash_key], f'Artifact missing or changed: {path}')
        for split in ('holdout', 'val'):
            path = root / RUN / f'{METHOD}_{seed}_{split}_predictions.csv'
            require(file_sha256(path) == p[f'{split}_export_sha256'], f'Prediction export changed: {path}')
        table = read_csv(root / RUN / f'{METHOD}_{seed}_val_predictions.csv')
        indexed = {r['image_id'].replace('\\', '/'): r for r in table}
        require(len(table) == len(indexed) == 710 and set(indexed) == set(ids), 'Prediction IDs mismatch.')
        ordered = [indexed[i] for i in ids]
        require(all(r['split'] == 'val' and r['method'] == METHOD and int(r['seed']) == seed and r['artifact_sha256'] == row['artifact_sha256'] and r['manifest_file_sha256'] == EXPECTED_MANIFEST and r['protocol_sha256'] == protocol_hash and int(r['label']) == int(by_id[i]['label']) for i, r in zip(ids, ordered)), 'Prediction lineage mismatch.')
        x = np.array([[float(r[f'logit_{k}']) for k in range(9)] for r in ordered])
        require(np.isfinite(x).all() and np.array_equal(x.argmax(1), [int(r['prediction']) for r in ordered]), 'Invalid MSI logits.')
        expected[seed] = x
        entries.append({**row, 'seed': seed, 'temperature': p['temperature'], 'weight': p['weight']})
    missing = [i for i in ids if not (root / IMAGE_ROOT / relative_path(i)).is_file()]
    require(not missing, f'{len(missing)} validation images missing. First: {missing[:5]}')
    for i in ids:
        pixels = np.asarray(decode(root / IMAGE_ROOT, i))
        digest = hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest()
        require(digest == by_id[i]['pixel_sha256'], f'Changed image pixels: {i}')
    return records, ids, benchmark_ids, protocol, entries, expected


def worker(payload):
    import torch
    import psutil
    from PIL import Image
    import threading

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    require(ENGINE in torch.backends.quantized.supported_engines, 'oneDNN unavailable.')
    torch.backends.quantized.engine = ENGINE
    root = Path(payload['root'])
    entry = payload['entry']
    temperature = entry['temperature']
    weight = entry['weight']
    data = payload['data']
    mean = torch.tensor(data['normalization']['mean']).view(3, 1, 1)
    std = torch.tensor(data['normalization']['std']).view(3, 1, 1)
    process = psutil.Process()
    baseline = process.memory_info().rss
    peak = [baseline]
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            peak[0] = max(peak[0], process.memory_info().rss)
            stop.wait(0.001)

    def forward(image):
        image = image.resize((data['image_size'], data['image_size']), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        logits = model(((x - mean) / std).unsqueeze(0))
        return logits.detach().numpy().astype(np.float64)

    def weighted(logits):
        scores = logits / temperature
        scores[:, 7] += np.log(weight)
        return int(scores.argmax(1)[0])

    thread = threading.Thread(target = monitor)
    thread.start()
    trace = []
    try:
        with torch.inference_mode():
            model = torch.jit.load(str(root / relative_path(entry['artifact_path'])), map_location = 'cpu').eval()
            for index, image_id in enumerate(payload['benchmark_ids']):
                image = decode(root / IMAGE_ROOT, image_id)
                start = time.perf_counter()
                prediction = weighted(forward(image))
                elapsed = (time.perf_counter() - start) * 1000
                trace.append({'image_id': image_id, 'warmup': index < WARMUPS, 'prediction': prediction,
                              'latency_ms': None if index < WARMUPS else elapsed})
            peak[0] = max(peak[0], process.memory_info().rss)
    finally:
        stop.set()
        thread.join()
    os_peak = getattr(process.memory_info(), 'peak_wset', peak[0])
    times = [r['latency_ms'] for r in trace if not r['warmup']]
    cost = {'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)),
            'peak_process_rss_mb': os_peak / 1e6, 'peak_memory_growth_mb': (peak[0] - baseline) / 1e6,
            'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
            'batch_size': 1, 'engine': ENGINE, 'pytorch': torch.__version__, 'cpu': cpu_name()}
    # Full validation follows timing, so the extra predictions cannot warm the benchmark.
    full = []
    if payload['full_validation']:
        with torch.inference_mode():
            for image_id in payload['ids']:
                logits = forward(decode(root / IMAGE_ROOT, image_id))
                full.append({'image_id': image_id, 'logits': logits[0].tolist(), 'weighted': weighted(logits)})
    return {'cost': cost, 'trace': trace, 'validation': full}


def wilson(hits, total):
    if not total:
        return None, None
    z = 1.959963984540054
    p = hits / total
    center = (p + z*z/(2*total)) / (1 + z*z/total)
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1 + z*z/total)
    return max(0., center-half), min(1., center+half)


def audit_groups(labels, preds, low, seed, policy):
    rows = []
    for group, mask in [('all', np.ones(len(labels), dtype = bool)), ('low_contrast', low), ('other_contrast', ~low)]:
        for k in range(9):
            y, p = labels[mask], preds[mask]
            support, negatives = int((y == k).sum()), int((y != k).sum())
            tp, fp = int(((y == k) & (p == k)).sum()), int(((y != k) & (p == k)).sum())
            a, b = wilson(tp, support)
            rows.append({'seed': seed, 'policy': policy, 'slice': group, 'class_id': k, 'n': len(y),
                         'support': support, 'negative_support': negatives, 'tp': tp, 'fp': fp,
                         'recall': tp / support if support else None, 'fpr': fp / negatives if negatives else None,
                         'recall_ci95_low': a, 'recall_ci95_high': b})
    return rows


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('--root', type = Path, default = Path.cwd())
    parser.add_argument('--check-only', action = 'store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    records, ids, benchmark_ids, protocol, entries, expected = preflight(root)
    print('CPU:', cpu_name())
    print('Verified 3 weighted policies, 6 binary hashes, 710 validation pixel hashes and 330 benchmark IDs.')
    if args.check_only:
        print('Check-only complete. No models executed.')
        return
    require(sys.platform == 'win32' and '155u' in cpu_name().lower() and 'ultra' in cpu_name().lower(), 'Use the approved reference laptop.')
    import psutil
    out = root / 'results/trust' / ('reference_weighted_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir(parents = True, exist_ok = False)
    write_json(out / 'protocol.json', {'source_run': RUN.as_posix(), 'policy_path': POLICY.as_posix(),
        'policy_sha256': file_sha256(root / POLICY), 'source_protocol_sha256': file_sha256(root / RUN / 'protocol.json'),
        'manifest_sha256': EXPECTED_MANIFEST, 'script_sha256': file_sha256(Path(__file__)), 'platform': platform.platform(),
        'cpu': cpu_name(), 'ram_bytes': psutil.virtual_memory().total, 'python': sys.version,
        'timing_scope': 'decoded RGB through preprocessing, inference, float64 temperature scaling, textile weighting and argmax; disk and decode excluded',
        'input_ids': benchmark_ids, 'validation_n': len(ids), 'warmups': WARMUPS, 'timed_inputs': TIMED,
        'repeats': REPEATS, 'entries': entries, 'test_evaluated': False, 'selection_frozen': False})
    labels = np.array([int(r['label']) for r in records])
    low = np.array([r['low_contrast'].lower() == 'true' for r in records])
    costs, traces, metrics_rows, predictions, audits = [], [], [], [], []
    for entry in entries:
        seed, t = entry['seed'], entry['temperature']
        old = expected[seed]
        old_weighted = dict(zip(ids, decide(old, t, True)))
        for repeat in range(REPEATS):
            payload = {'root': str(root), 'entry': entry, 'data': protocol['data'], 'ids': ids,
                       'benchmark_ids': benchmark_ids, 'full_validation': repeat == 0}
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker'], input = json.dumps(payload),
                text = True, capture_output = True, check = True,
                env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
            result = json.loads(result.stdout.strip().splitlines()[-1])
            trace = result['trace']
            require([r['image_id'] for r in trace] == benchmark_ids, 'Benchmark ID order mismatch.')
            mismatch = int(sum(r['prediction'] != old_weighted[r['image_id']] for r in trace))
            costs.append({'method': METHOD, 'seed': seed, 'repeat': repeat, **result['cost'],
                          'artifact_sha256': entry['artifact_sha256'], 'state_mb': (root / relative_path(entry['state_path'])).stat().st_size / 1e6,
                          'artifact_mb': (root / relative_path(entry['artifact_path'])).stat().st_size / 1e6,
                          'parity_mismatches': mismatch, 'timed_inputs': TIMED, 'warmups': WARMUPS})
            traces.extend({'seed': seed, 'repeat': repeat, **r, 'msi_weighted': int(old_weighted[r['image_id']])} for r in trace)
            if repeat == 0:
                full = result['validation']
                require([r['image_id'] for r in full] == ids, 'Full validation ID order mismatch.')
                logits = np.array([r['logits'] for r in full])
                require(logits.shape == (710, 9) and np.isfinite(logits).all(), 'Invalid reference logits.')
                for name in ('argmax', 'weighted'):
                    p = decide(logits, t, name == 'weighted')
                    prior = decide(old, t, name == 'weighted')
                    if name == 'weighted':
                        require(np.array_equal(p, [r['weighted'] for r in full]), 'Weighted replay mismatch.')
                    m = metrics(labels, p)
                    a, b = wilson(m['textile_hits'], m['textile_support'])
                    metrics_rows.append({'seed': seed, 'policy': name, **m, 'ci_low': a, 'ci_high': b,
                        'ece_before': ece(logits, labels, 1), 'ece_after': ece(logits, labels, t),
                        'nll_before': nll(logits, labels, 1), 'nll_after': nll(logits, labels, t),
                        'msi_label_mismatches': int((p != prior).sum()), 'max_abs_logit_difference': float(np.abs(logits-old).max())})
                    audits.extend(audit_groups(labels, p, low, seed, name))
                for index, image_id in enumerate(ids):
                    predictions.append({'seed': seed, 'image_id': image_id, 'split': 'val', 'label': int(labels[index]),
                        'low_contrast': bool(low[index]), 'argmax': int(logits[index].argmax()), 'weighted': int(full[index]['weighted']),
                        'msi_argmax': int(old[index].argmax()), 'msi_weighted': int(old_weighted[image_id]),
                        **{f'logit_{k}': float(logits[index, k]) for k in range(9)}})
            for name, table in [('benchmark_repeats', costs), ('timing_trace', traces), ('validation_metrics', metrics_rows),
                                ('validation_predictions', predictions), ('material_audits', audits)]:
                write_csv(out / f'{name}.csv', table)
            print(f'Seed {seed}, repeat {repeat}: median {costs[-1]["median_ms"]:.3f} ms, p95 {costs[-1]["p95_ms"]:.3f} ms, weighted parity mismatches {mismatch}', flush = True)
    budget = []
    for m in metrics_rows:
        if m['policy'] != 'weighted':
            continue
        runs = [r for r in costs if r['seed'] == m['seed']]
        timing = all(r['median_ms'] <= 25 and r['p95_ms'] <= 50 for r in runs)
        size = all(r['state_mb'] <= 50 for r in runs)
        recall = m['textile_recall'] >= 0.7
        budget.append({'seed': m['seed'], 'timing_ok': timing, 'size_ok': size, 'recall_ok': recall,
                       'validation_budget_pass': timing and size and recall})
        print(f'Seed {m["seed"]}: textile {m["textile_hits"]}/{m["textile_support"]}, macro F1 {m["macro_f1"]:.5f}, validation budget pass {timing and size and recall}')
    write_csv(out / 'budget.csv', budget)
    write_json(out / 'completion.json', {'complete': True, 'repeat_rows': len(costs), 'timed_rows': sum(not r['warmup'] for r in traces),
        'warmup_rows': sum(r['warmup'] for r in traces), 'validation_rows': len(predictions),
        'benchmark_parity_mismatches': sum(r['parity_mismatches'] for r in costs),
        'validation_budget_pass_count': sum(r['validation_budget_pass'] for r in budget), 'test_evaluated': False, 'selection_frozen': False})
    print(f'Completed: {out.relative_to(root)}')


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        print(json.dumps(worker(json.load(sys.stdin)), allow_nan = False))
    else:
        main()
