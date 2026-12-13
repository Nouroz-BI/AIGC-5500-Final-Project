'''Controlled validation shifts, fixed-target gradients and inference timing.'''

from copy import deepcopy
import hashlib
import platform
from time import perf_counter_ns

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import psutil
import torch
from torch import nn
from torchvision.transforms.functional import gaussian_blur

from src.adaptation import load_adaptation_checkpoint
from src.artifacts import serialized_state_mb
from src.config import CLASS_NAMES, FIXED_BUDGET
from src.experiment_data import configure_seed
from src.foundations import load_foundations_checkpoint
from src.preparation import object_sha256
from src.trust import TEXTILE, TEXTILE_WEIGHT, decisions


SHIFTS = {
    'dim': {'brightness_factor': 0.60},
    'blur': {'kernel': 7, 'sigma': 1.5},
    'noise': {'sigma': 0.08, 'seed': 2026},
}


def validation_pixels(dataset, frame):
    '''Check each original validation image before building the shared CPU tensor.'''

    if not frame['split'].eq('val').all() or not frame.image_id.is_unique:
        raise ValueError('Expected unique validation records.')
    images = []
    for row in frame.itertuples():
        with Image.open(dataset.image_root / row.image_id) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
            pixels = np.asarray(image)
            digest = hashlib.sha256(str(pixels.shape).encode() + pixels.tobytes()).hexdigest()
            if digest != row.pixel_sha256:
                raise ValueError(f'Changed validation image: {row.image_id}')
            resized = image.resize((dataset.image_size, dataset.image_size), Image.Resampling.BILINEAR)
            images.append(np.asarray(resized, dtype = np.uint8))
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().float() / 255


def corrupt(rgb, condition):
    '''Apply one shift in unit RGB space. Share noise across all models and seeds.'''

    settings = SHIFTS[condition]
    if condition == 'dim':
        return rgb * settings['brightness_factor']
    if condition == 'blur':
        return gaussian_blur(rgb, settings['kernel'], settings['sigma'])
    generator = torch.Generator().manual_seed(settings['seed'])
    noise = torch.randn(rgb.shape, generator = generator)
    return (rgb + settings['sigma'] * noise).clamp(0, 1)


def load_candidate(root, row, identity, device):
    '''Match the weights to the exact run, data identity and training configuration.'''

    configure_seed(row.seed)
    loader = {
        'scratch_cnn': load_foundations_checkpoint,
        'full_depth_dependent': load_adaptation_checkpoint,
    }[row.method]
    model, payload = loader(root / row.checkpoint_path, row.checkpoint_sha256, device = device)
    data = payload['data_identity']
    if (payload['run_signature'] != row.run_signature
            or object_sha256(payload['config']) != row.config_sha256
            or data['manifest_file_sha256'] != identity['manifest_file_sha256']
            or data['normalization'] != identity['normalization']
            or data['image_size'] != identity['image_size']
            or data['class_names'] != list(CLASS_NAMES)):
        raise ValueError(f'Checkpoint identity mismatch for {row.method}, seed {row.seed}.')
    return model.eval()


@torch.inference_mode()
def _predict(model, rgb, dataset, device, batch_size):
    outputs = []
    for batch in rgb.split(batch_size):
        inputs = (batch - dataset.mean) / dataset.std
        outputs.append(model(inputs.to(device)).cpu())
    return torch.cat(outputs).numpy()


def _saliency(model, inputs, targets):
    # Differentiate each chosen logit with respect to the normalized input.
    batch = inputs.detach().clone().requires_grad_(True)
    selected = model(batch).gather(1, targets[:, None]).sum()
    gradient, = torch.autograd.grad(selected, batch)
    return gradient.abs().amax(dim = 1).detach().cpu().numpy()


def explanation_check(model, inputs, targets, seed):
    '''Randomize a private copy, including BatchNorm state, and keep the targets fixed.'''

    trained = _saliency(model, inputs, targets)
    randomized = deepcopy(model).cpu()
    with torch.random.fork_rng(devices = []):
        torch.random.default_generator.manual_seed(9000 + seed)
        for layer in randomized.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
                layer.reset_parameters()
    control = _saliency(randomized.to(inputs.device).eval(), inputs, targets)

    # A constant map has undefined correlation. Preserve that distinction in exports.
    correlations = []
    for left, right in zip(trained, control):
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError('Non-finite explanation map.')
        value = None
        if left.std() > 0 and right.std() > 0:
            value = float(np.corrcoef(left.ravel(), right.ravel())[0, 1])
        correlations.append(value)
    return trained, control, correlations


def example_indices(frame):
    '''Take the first stable image ID from each nonempty textile-by-contrast group.'''

    ordered = frame.reset_index(drop = True).sort_values('image_id')
    return ordered.drop_duplicates(['is_rare', 'low_contrast']).index.tolist()


def image_audit(root, selected, identity, dataset, validation, evidence, device, batch_size):
    '''Verify clean replay, then apply identical shifts and explain the same examples.'''

    rgb = validation_pixels(dataset, validation)
    indices = example_indices(validation)
    examples = (rgb[indices] - dataset.mean) / dataset.std
    conditions = {name: corrupt(rgb, name) for name in SHIFTS}
    replays, explanations, maps, shifted = [], [], {}, {}

    for row in selected.itertuples():
        key = row.method, row.seed
        model = load_candidate(root, row, identity, device)
        clean = _predict(model, rgb, dataset, device, batch_size)
        saved = evidence[key]['val']
        error = float(np.max(np.abs(clean - saved)))
        if (not np.allclose(clean, saved, atol = 1e-3, rtol = 1e-4)
                or not np.array_equal(clean.argmax(1), saved.argmax(1))):
            raise ValueError(f'Clean validation replay differs for {key}. Max logit error {error}.')

        run = {'method': row.method, 'seed': row.seed}
        replays.append({
            **run, 'matched': len(validation), 'max_logit_error': error,
            'state_mb': serialized_state_mb(model.state_dict()),
        })
        shifted[key] = {
            name: _predict(model, pixels, dataset, device, batch_size)
            for name, pixels in conditions.items()
        }

        targets = torch.as_tensor(saved[indices].argmax(1), device = device)
        trained, random, similarities = explanation_check(model, examples.to(device), targets, row.seed)
        maps[key] = (trained, random)
        for index, target, similarity in zip(indices, targets.tolist(), similarities):
            item = validation.iloc[index]
            explanations.append({
                **run, 'image_id': item.image_id, 'target': CLASS_NAMES[target],
                'material': CLASS_NAMES[item.label], 'low_contrast': item.low_contrast,
                'correlation': similarity, 'random_seed': 9000 + row.seed,
            })
        del model

    samples = rgb[indices].permute(0, 2, 3, 1).numpy()
    return shifted, pd.DataFrame(replays), pd.DataFrame(explanations), samples, maps


def hardware_profile():
    '''Identify the approved laptop using the CPU name, installed memory and Windows edition.'''

    cpu, edition = platform.processor(), platform.platform()
    if platform.system() == 'Windows':
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        edition = platform.win32_edition()
    ram = round(psutil.virtual_memory().total / 2 ** 30, 2)
    reference = (
        '155U' in cpu.upper() and 'ULTRA' in cpu.upper() and 30 <= ram <= 33
        and platform.system() == 'Windows' and int(platform.version().split('.')[-1]) >= 22000
        and edition == 'Professional'
    )
    return {'cpu': cpu, 'ram_gib': ram, 'edition': edition, 'reference_machine': reference}


@torch.inference_mode()
def _time_policy(model, images, dataset, temperature, weighted):
    # Decoding happens before the clock starts. Include resizing through the final decision.
    size = dataset.image_size
    samples, labels = [], []
    for index in list(range(30)) + list(range(len(images))):
        start = perf_counter_ns()
        image = images[index].resize((size, size), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype = np.float32) / 255.0
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy())
        inputs = (tensor - dataset.mean) / dataset.std
        logits = model(inputs.unsqueeze(0)).numpy().astype(float)
        label = int(decisions(logits, temperature, weighted)[0])
        samples.append((perf_counter_ns() - start) / 1e6)
        labels.append(label)
    return np.asarray(samples[30:]), np.asarray(labels[30:])


def benchmark(root, selected, identity, dataset, validation, calibration, predictions, hardware):
    '''Measure both endpoints on 300 fixed validation images using one PyTorch CPU thread.'''

    indices = np.random.default_rng(2026).choice(len(validation), 300, replace = False)
    ids = validation.iloc[indices].image_id.tolist()
    images = []
    for image_id in ids:
        with Image.open(dataset.image_root / image_id) as source:
            images.append(ImageOps.exif_transpose(source).convert('RGB'))

    rows = []
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(FIXED_BUDGET['cpu_threads'])
        for row in selected.itertuples():
            model = load_candidate(root, row, identity, 'cpu')
            temperature = calibration.set_index(['method', 'seed']).loc[(row.method, row.seed), 'temperature']
            clean = predictions[
                (predictions.method == row.method) & (predictions.seed == row.seed)
                & (predictions.condition == 'clean')
            ].set_index('image_id').loc[ids]
            for policy in ('argmax', 'weighted'):
                durations, labels = _time_policy(model, images, dataset, temperature, policy == 'weighted')
                if not np.array_equal(labels, clean[policy]):
                    raise ValueError(f'CPU replay differs for {row.method}, seed {row.seed}, {policy}.')
                rows.append({
                    **hardware, 'method': row.method, 'seed': row.seed, 'policy': policy,
                    'n': len(ids), 'sample_sha256': object_sha256(ids), 'warmups': 30,
                    'threads': torch.get_num_threads(), 'batch_size': 1,
                    'median_ms': np.median(durations), 'p95_ms': np.percentile(durations, 95),
                })
    finally:
        torch.set_num_threads(previous)
    return pd.DataFrame(rows)


def budget_table(metrics, replay, timings):
    '''Separate observed latency from official eligibility on the reference machine.'''

    clean = metrics[(metrics.condition == 'clean') & metrics.method.isin(replay.method)]
    keys = ['method', 'seed']
    table = clean[keys + ['policy', 'macro_f1', 'textile_recall']].merge(
        replay[keys + ['state_mb']], on = keys, validate = 'many_to_one',
    ).merge(timings, on = keys + ['policy'], validate = 'one_to_one')
    table['recall_ok'] = table.textile_recall >= FIXED_BUDGET['rare_recall']
    table['size_ok'] = table.state_mb <= FIXED_BUDGET['serialized_mb']
    table['timing_ok'] = (
        (table.median_ms <= FIXED_BUDGET['median_ms']) & (table.p95_ms <= FIXED_BUDGET['p95_ms'])
    )
    table['eligible'] = table.reference_machine & table.recall_ok & table.size_ok & table.timing_ok
    return table
