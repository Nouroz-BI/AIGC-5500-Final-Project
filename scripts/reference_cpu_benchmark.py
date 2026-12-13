"""Benchmark original or reproduced Notebook 05 artifacts without retraining or accessing test data.

Run from the repository root. First use --check-only; then run on the approved CPU.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RUN_PATH = Path('results/compression_cost/run_c1483d986a13')
EXPECTED_MANIFEST = 'ad533ed0c4e54cd31789b13ce265cbe0db9ca4b95600198397e30331c9cf3213'
EXPECTED_PROTOCOL = '152786f9609b97195cce2459bd418e22a499aa549c20bd52201d9d15a97381a7'
EXPECTED_CPU = '155u'
ENGINE = 'onednn'
WARMUPS = 30
TIMED = 300
REPEATS = 2


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with path.open(encoding = 'utf-8-sig', newline = '') as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding = 'utf-8', newline = '') as handle:
        writer = csv.DictWriter(handle, fieldnames = list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding = 'utf-8'))


def write_json(path, data):
    path.write_text(json.dumps(data, indent = 2, allow_nan = False) + '\n', encoding = 'utf-8')


def cpu_name():
    if sys.platform == 'win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
    if Path('/proc/cpuinfo').is_file():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    return platform.processor() or platform.machine()


def relative_path(value):
    path = Path(value.replace('\\', '/'))
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Expected a project-relative path: {value}')
    return path


def preflight(root, run_path):
    protocol_hash = file_sha256(root / run_path / 'protocol.json')
    if run_path == RUN_PATH and protocol_hash != EXPECTED_PROTOCOL:
        raise ValueError('Original protocol hash mismatch.')
    if run_path != RUN_PATH:
        completion = read_json(root / run_path / 'completion.json')
        if not completion.get('complete') or completion.get('registered_candidates') != 36 or completion.get('test_evaluated') is not False:
            raise ValueError('Reproduction is incomplete or not development-only.')
    registry = read_csv(root / run_path / 'deployment_registry.csv')
    if len(registry) != 36 or len({(r['method'], r['seed']) for r in registry}) != 36:
        raise ValueError('Expected 36 unique deployment artifacts.')
    problems = []
    for row in registry:
        if row['manifest_file_sha256'] != EXPECTED_MANIFEST or row['protocol_sha256'] != protocol_hash:
            raise ValueError('Registry identity differs from the audited Notebook 05 run.')
        for path_key, hash_key in [('artifact_path', 'artifact_sha256'), ('state_path', 'state_sha256')]:
            path = root / relative_path(row[path_key])
            if not path.is_file():
                problems.append(f'MISSING: {row[path_key]}')
            elif file_sha256(path) != row[hash_key]:
                problems.append(f'HASH MISMATCH: {row[path_key]}')
    return registry, problems


def validate_data(root, image_root, run_path):
    manifest_path = root / 'data/processed/realwaste/manifest.csv'
    if file_sha256(manifest_path) != EXPECTED_MANIFEST:
        raise ValueError('Frozen manifest hash mismatch.')
    # Read only development rows for validation; do not load any test images.
    manifest = {r['image_id'].replace('\\', '/'): r for r in read_csv(manifest_path)
                if r['split'] == 'val'}
    ids = [i.replace('\\', '/') for i in read_json(root / run_path / 'benchmark_inputs.json')]
    if len(ids) != WARMUPS + TIMED or len(set(ids)) != len(ids):
        raise ValueError('Expected the original 330 unique validation benchmark IDs.')
    for image_id in ids:
        if image_id not in manifest or not (image_root / relative_path(image_id)).is_file():
            raise ValueError(f'Invalid or missing validation input: {image_id}')
    return ids


def worker(payload):
    import threading

    import numpy as np
    import psutil
    import torch
    from PIL import Image, ImageOps

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if ENGINE not in torch.backends.quantized.supported_engines:
        raise RuntimeError(f'{ENGINE} quantization engine unavailable.')
    torch.backends.quantized.engine = ENGINE
    root = Path(payload['root'])
    image_root = Path(payload['image_root'])
    row = payload['row']
    ids = payload['ids']
    metadata = payload['data']
    mean = torch.tensor(metadata['normalization']['mean']).view(3, 1, 1)
    std = torch.tensor(metadata['normalization']['std']).view(3, 1, 1)
    size = metadata['image_size']

    def decode(image_id):
        with Image.open(image_root / relative_path(image_id)) as image:
            return ImageOps.exif_transpose(image).convert('RGB')

    def predict(image):
        image = image.resize((size, size), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
        x = ((x - mean) / std).unsqueeze(0)
        return model(x).argmax(dim = 1).item()

    process = psutil.Process()
    baseline = process.memory_info().rss
    peak = [baseline]
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            peak[0] = max(peak[0], process.memory_info().rss)
            stop.wait(0.001)

    thread = threading.Thread(target = monitor)
    thread.start()
    trace = []
    try:
        with torch.inference_mode():
            model = torch.jit.load(str(root / relative_path(row['artifact_path'])), map_location = 'cpu').eval()
            for index, image_id in enumerate(ids):
                image = decode(image_id)
                if index < WARMUPS:
                    prediction = predict(image)
                    elapsed = None
                else:
                    start = time.perf_counter()
                    prediction = predict(image)
                    elapsed = (time.perf_counter() - start) * 1000
                trace.append({'image_id': image_id, 'warmup': index < WARMUPS,
                              'prediction': prediction, 'latency_ms': elapsed})
            peak[0] = max(peak[0], process.memory_info().rss)
    finally:
        stop.set()
        thread.join()
    os_peak = getattr(process.memory_info(), 'peak_wset', peak[0])
    times = [r['latency_ms'] for r in trace if not r['warmup']]
    return {'median_ms': float(np.median(times)), 'p95_ms': float(np.percentile(times, 95)),
            'baseline_rss_mb': baseline / 1e6, 'peak_process_rss_mb': os_peak / 1e6,
            'peak_memory_growth_mb': (peak[0] - baseline) / 1e6,
            'pytorch': torch.__version__, 'cpu': cpu_name(), 'engine': ENGINE,
            'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
            'batch_size': 1, 'trace': trace}


def main():
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument('--root', type = Path, default = Path.cwd())
    parser.add_argument('--run', type = str, default = RUN_PATH.as_posix())
    parser.add_argument('--image-root', type = Path)
    parser.add_argument('--check-only', action = 'store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    run_path = relative_path(args.run)
    if run_path.parent != RUN_PATH.parent:
        raise ValueError('Select a run under results/compression_cost/.')
    image_root = (args.image_root or root / 'data/raw/realwaste-main/RealWaste').resolve()
    cpu = cpu_name()
    print(f'CPU: {cpu}')
    registry, problems = preflight(root, run_path)
    print(f'Registered candidates: {len(registry)}; expected files: {2 * len(registry)}')
    if problems:
        print('\n'.join(problems))
        raise SystemExit(f'Preflight failed: {len(problems)} missing or mismatched files.')
    print('All 72 registered artifact and state hashes match.')
    ids = validate_data(root, image_root, run_path)
    print(f'Frozen manifest and {len(ids)} validation inputs verified.')
    if args.check_only:
        print('Check-only complete. No models executed.')
        return
    if EXPECTED_CPU not in cpu.lower() or 'ultra' not in cpu.lower() or sys.platform != 'win32':
        raise SystemExit('Run the benchmark on the approved Windows Core Ultra 7 155U reference laptop.')
    import psutil
    protocol = read_json(root / run_path / 'protocol.json')
    out = root / 'results/compression_cost' / ('reference_cpu_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir(parents = True, exist_ok = False)
    write_json(out / 'protocol.json', {'source_run': run_path.as_posix(), 'manifest_sha256': EXPECTED_MANIFEST,
        'source_protocol_sha256': file_sha256(root / run_path / 'protocol.json'), 'cpu': cpu, 'platform': platform.platform(),
        'ram_bytes': psutil.virtual_memory().total, 'python': sys.version, 'engine': ENGINE,
        'threads': 1, 'batch_size': 1, 'warmups': WARMUPS, 'timed_inputs': TIMED, 'repeats': REPEATS,
        'timing_scope': 'decoded RGB through preprocessing, inference and argmax; disk and decode excluded',
        'input_ids': ids, 'test_evaluated': False, 'script_sha256': file_sha256(Path(__file__).resolve())})
    rows, traces = [], []
    for row in registry:
        method, seed = row['method'], int(row['seed'])
        val_path = root / run_path / f'{method}_{seed}_val_predictions.csv'
        val_rows = read_csv(val_path)
        original = {r['image_id'].replace('\\', '/'): int(r['prediction']) for r in val_rows}
        if len(original) != 710 or not set(ids) <= original.keys():
            raise ValueError(f'Invalid validation export for {method}, seed {seed}')
        for repeat in range(REPEATS):
            payload = {'root': str(root), 'image_root': str(image_root), 'row': row,
                       'ids': ids, 'data': protocol['data']}
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker'],
                input = json.dumps(payload), text = True, capture_output = True, check = True,
                env = {**os.environ, 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
            cost = json.loads(result.stdout.strip().splitlines()[-1])
            trace = cost.pop('trace')
            mismatches = sum(r['prediction'] != original[r['image_id']] for r in trace)
            size = (root / relative_path(row['state_path'])).stat().st_size / 1e6
            artifact_size = (root / relative_path(row['artifact_path'])).stat().st_size / 1e6
            rows.append({'method': method, 'seed': seed, 'repeat': repeat, **cost,
                         'state_mb': size, 'artifact_mb': artifact_size,
                         'artifact_sha256': row['artifact_sha256'], 'validation_parity_mismatches': mismatches,
                         'timed_inputs': TIMED, 'warmups': WARMUPS})
            traces.extend({'method': method, 'seed': seed, 'repeat': repeat, **r} for r in trace)
            write_csv(out / 'benchmark_repeats.csv', rows)
            write_csv(out / 'timing_trace.csv', traces)
            print(f'{method}, seed {seed}, repeat {repeat}: {cost["median_ms"]:.3f} ms, '
                  f'p95 {cost["p95_ms"]:.3f} ms, parity mismatches {mismatches}', flush = True)
    write_json(out / 'completion.json', {'complete': True, 'repeat_rows': len(rows),
        'expected_repeat_rows': len(registry) * REPEATS, 'test_evaluated': False,
        'parity_mismatches': sum(r['validation_parity_mismatches'] for r in rows)})
    print(f'Completed: {out.relative_to(root)}')


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        print(json.dumps(worker(json.load(sys.stdin)), allow_nan = False))
    else:
        main()
