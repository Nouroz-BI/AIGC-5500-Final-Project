'''Measure the complete decision path on the same validation images for every rule.'''

from time import perf_counter_ns

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import psutil
import torch

from src.artifacts import serialized_state_mb
from src.config import TRAINING_SEEDS
from src.decision_layer import ACTIONS, POLICIES, reward
from src.trust_images import hardware_profile, load_candidate
from src.trust_inputs import IMAGE_METHODS


def decide(image, dataset, small, large, router, threshold, policy):
    if policy == 'always_review':
        return 2, -1

    size = dataset.image_size
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype = np.float32) / 255.0
    tensor = torch.from_numpy(rgb.transpose(2, 0, 1).copy())
    inputs = ((tensor - dataset.mean) / dataset.std).unsqueeze(0)
    if policy == 'always_expensive':
        return 1, int(large(inputs).argmax())

    logits = small(inputs)
    if policy == 'always_cheap':
        return 0, int(logits.argmax())

    # Only the cheap output is available when selecting the action.
    confidence = torch.softmax(logits.double(), dim = 1).max()
    if policy == 'confidence':
        action = int(confidence.item() < threshold)
    elif policy == 'gradient':
        action = int(router(confidence.float().reshape(1, 1)).argmax())
    else:
        raise ValueError('Unknown or non-deployable policy.')
    if action == 1:
        return 1, int(large(inputs).argmax())
    return (0, int(logits.argmax())) if action == 0 else (2, -1)


def measure(root, registry, identity, dataset, models, threshold, decisions):
    if not decisions.split.eq('val').all() or len(decisions) != 18 * 710:
        raise ValueError('Expected the complete validation policy table.')
    hardware = hardware_profile()
    process = psutil.Process()
    rows, traces = [], []
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for seed in TRAINING_SEEDS:
            subset = registry[registry.seed == seed].set_index('method', drop = False)
            small, large = [
                load_candidate(root, row, identity, 'cpu')
                for row in subset.loc[list(IMAGE_METHODS)].itertuples(index = False)
            ]
            router = models[seed].eval()
            bundles = [(small,), (large,), (), (small, large), (small, large, router)]
            for policy, bundle in zip(POLICIES[:-1], bundles):
                frame = decisions[(decisions.seed == seed) & (decisions.policy == policy)]
                if len(frame) != 710 or not frame.image_id.is_unique:
                    raise ValueError('Incomplete or repeated validation inputs.')
                frame = frame.sample(frac = 1, random_state = 2026)
                state = {str(i): model.state_dict() for i, model in enumerate(bundle)}
                durations, peak = [], 0
                # Decoding and memory sampling are deliberately outside the timed interval.
                with torch.inference_mode():
                    for i, row in enumerate(pd.concat([frame.head(30), frame]).itertuples()):
                        with Image.open(dataset.image_root / row.image_id) as source:
                            image = ImageOps.exif_transpose(source).convert('RGB')
                        start = perf_counter_ns()
                        action, prediction = decide(image, dataset, small, large, router, threshold, policy)
                        ms = (perf_counter_ns() - start) / 1e6
                        if ACTIONS[action] != row.action or prediction != row.prediction:
                            raise ValueError(f'CPU replay differs for {row.image_id}, {policy}, {seed}.')
                        if i >= 30:
                            durations.append(ms)
                            peak = max(peak, process.memory_info().rss)
                            traces.append(dict(seed = seed, policy = policy, image_id = row.image_id,
                                               ms = ms, reward = float(reward(row.label, prediction, ms))))
                rows.append({
                    **hardware, 'seed': seed, 'policy': policy, 'n': len(frame), 'warmups': 30,
                    'threads': torch.get_num_threads(), 'batch_size': 1,
                    'median_ms': np.median(durations), 'p95_ms': np.percentile(durations, 95),
                    'peak_sampled_process_mb': peak / 1e6,
                    'parameters': sum(p.numel() for m in bundle for p in m.parameters()),
                    'state_mb': serialized_state_mb(state) if bundle else 0.0,
                    'measured_reward': reward(frame.label.to_numpy(), frame.prediction.to_numpy(),
                                              np.asarray(durations)).mean(),
                })
    finally:
        torch.set_num_threads(previous)
    return pd.DataFrame(rows), pd.DataFrame(traces)
