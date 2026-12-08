'''
Shared final-project helpers, adapted from the instructor's starter.

Provide seeds, the original split helper, calibration summaries, forward-pass
timing, peak-memory sampling and table exports. Project-specific RealWaste
partitions use src.data.assign_splits instead of the original split helper.

Formatting and explanatory comments were updated for the team's conventions.
Helper behavior is preserved; document functional changes in the README.
'''

# Import required libraries
import json
import os
import random
import subprocess
import sys
import time

import numpy as np


def set_seed(seed: int) -> None:
    '''
    Seed Python, NumPy and PyTorch when available, using the current run's seed.

    This seeds random generators; it does not configure every backend's
    deterministic algorithms or seed separate DataLoader worker generators.
    '''

    # Align the standard-library and NumPy random streams
    random.seed(seed)
    np.random.seed(seed)

    # Keep nontraining utilities usable in environments without PyTorch
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def four_way_split(y, sizes, seed = 2026, train_cap = None):
    '''
    Return stratified index arrays using the instructor's original split helper.

    sizes specifies an example count per class for each partition, rather than
    a proportion. train_cap optionally limits class training counts. This helper
    advances offsets after capping; use src.data.assign_splits for the approved
    RealWaste protocol, which preserves evaluation IDs when training is capped.
    '''

    # Keep data-partition randomness separate from individual training runs
    y = np.asarray(y)
    rng = np.random.RandomState(seed)
    out = {k: [] for k in ('train', 'holdout', 'val', 'test')}

    for c in np.unique(y):
        pool = rng.permutation(np.where(y == c)[0])
        start = 0

        # Allocate the requested per-class counts in the original partition order
        for name in ('train', 'holdout', 'val', 'test'):
            n = sizes[name]

            if name == 'train' and train_cap and c in train_cap:
                n = train_cap[c]

            if start + n > len(pool):
                raise ValueError(
                    f"class {c}: not enough examples for split '{name}' "
                    f'({start + n} > {len(pool)})'
                )

            out[name] += pool[start:start + n].tolist()
            start += n

    # Shuffle within each output partition and verify no indices overlap
    out = {k: rng.permutation(np.array(v)) for k, v in out.items()}
    assert_disjoint(out)

    return out


def assert_disjoint(splits):
    '''
    Raise an assertion error if any example index appears in two partitions.
    '''

    # Compare each unordered partition pair exactly once
    names = list(splits)

    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = (
                set(np.asarray(splits[a]).tolist())
                & set(np.asarray(splits[b]).tolist())
            )

            if both:
                raise AssertionError(
                    f"splits '{a}' and '{b}' share {len(both)} examples"
                )


def ece(probs, y, bins: int = 15) -> float:
    '''
    Return expected calibration error from equal-width confidence bins.

    probs has shape (N, K). Each populated bin contributes its fraction of
    examples multiplied by the gap between mean confidence and accuracy.
    '''

    # Extract the confidence and correctness of each highest-probability label
    probs = np.asarray(probs)
    y = np.asarray(y)
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0

    # Preserve the starter's left-open, right-closed bin boundaries
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)

        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())

    return float(total)


def reliability_points(probs, y, bins: int = 10, min_count: int = 5):
    '''
    Return (mean confidence, accuracy) pairs for a reliability diagram.

    Omit bins containing fewer than min_count examples. The plotting function
    can consume these points without refitting or modifying model predictions.
    '''

    # Reuse the same confidence and bin-boundary definitions as the ECE helper
    probs = np.asarray(probs)
    y = np.asarray(y)
    conf, correct = probs.max(1), (probs.argmax(1) == y)
    edges = np.linspace(0, 1, bins + 1)
    pts = []

    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)

        if m.sum() >= min_count:
            pts.append((float(conf[m].mean()), float(correct[m].mean())))

    return pts


def time_model(model, x, n_warm: int = 30, n_rep: int = 300, threads: int = 1):
    '''
    Measure forward-pass latency in milliseconds using the starter helper.

    Use this helper for supplemental CPU measurements. It excludes decoded-image
    preprocessing and decision logic, so it does not implement the official
    end-to-end project benchmark. Report hardware, batch size and thread count.
    '''

    # Configure the thread count and evaluation mode before warming up
    import torch

    old = torch.get_num_threads()
    torch.set_num_threads(threads)
    model.eval()
    ts = []

    with torch.no_grad():
        # Exclude initialization and warm-up calls from the timed sample
        for _ in range(n_warm):
            model(x)

        for _ in range(n_rep):
            t0 = time.perf_counter()
            model(x)
            ts.append((time.perf_counter() - t0) * 1000.0)

    # Restore the prior thread count after a successful timing run
    torch.set_num_threads(old)

    return {
        'median_ms': float(np.median(ts)),
        'p95_ms': float(np.percentile(ts, 95)),
        'n_rep': n_rep,
        'threads': threads,
        'batch': int(x.shape[0]),
    }


# Run peak-memory sampling in a fresh process so loaded weights are included
_PEAK_SCRIPT = '''
# Import the sampling and inference dependencies in the child process
import sys
import threading
import time

import torch
import psutil

# Initialize the runtime before establishing the process-memory baseline
torch.set_num_threads(1)
torch.nn.functional.conv2d(torch.zeros(1, 1, 8, 8), torch.zeros(1, 1, 3, 3))
proc = psutil.Process()
base = proc.memory_info().rss
peak = [base]
stop = [False]


def sample():
    # Sample RSS while the model loads and runs; short-lived peaks may be missed
    while not stop[0]:
        peak[0] = max(peak[0], proc.memory_info().rss)
        time.sleep(0.0005)


# Start sampling before loading the serialized model and creating its input
th = threading.Thread(target = sample)
th.start()
m = torch.load(sys.argv[1], weights_only = False)
m.eval()
x = torch.randn(*[int(v) for v in sys.argv[2].split(',')])

with torch.no_grad():
    for _ in range(30):
        m(x)

# Stop the sampler and print growth above baseline in decimal megabytes
stop[0] = True
th.join()
print((peak[0] - base) / 1e6)
'''


def peak_memory_mb(model, input_shape, path: str = '_tmp_model.pt') -> float:
    '''
    Return sampled peak RSS growth in decimal MB from a fresh inference process.

    The measurement includes loading the model weights and creating the input.
    Define model classes in importable modules so torch.save(model) can be loaded
    by the child process. input_shape includes the batch dimension. The temporary
    model file is removed after the child-process call, including on failure.
    '''

    # Serialize the complete model for the independent measurement process
    import torch

    torch.save(model, path)

    try:
        out = subprocess.check_output([
            sys.executable,
            '-c',
            _PEAK_SCRIPT,
            path,
            ','.join(str(v) for v in input_shape),
        ])
    finally:
        # Remove the temporary file without hiding child-process errors
        if os.path.exists(path):
            os.remove(path)

    return float(out.decode().strip())


def mean_sd(values):
    '''
    Return the mean and sample standard deviation of per-seed measurements.

    Report individual seed results alongside this summary. The starter returns
    zero standard deviation when fewer than two measurements are provided.
    '''

    v = np.asarray(values, dtype = float)

    return float(v.mean()), float(v.std(ddof = 1)) if len(v) > 1 else 0.0


def save_table(rows, name: str, folder: str = 'results') -> str:
    '''
    Save row dictionaries to matching CSV and JSON files; return the CSV path.

    Existing files with the same folder and name are overwritten by the starter
    helper. Callers must choose distinct run-specific names to preserve evidence.
    '''

    # Create the output folder and a stable union of row keys for the CSV header
    import csv

    os.makedirs(folder, exist_ok = True)
    keys = sorted({k for r in rows for k in r})
    csv_path = os.path.join(folder, f'{name}.csv')

    # Write the tabular view with platform-appropriate CSV newline handling
    with open(csv_path, 'w', newline = '') as f:
        w = csv.DictWriter(f, fieldnames = keys)
        w.writeheader()
        w.writerows(rows)

    # Preserve the same row values in a companion machine-readable JSON file
    with open(os.path.join(folder, f'{name}.json'), 'w') as f:
        json.dump(rows, f, indent = 2)

    return csv_path
