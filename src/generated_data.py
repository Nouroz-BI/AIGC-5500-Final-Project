'''
Conditional VAE textiles and matched real-data controls for component 3.

The generator learns from retained train images only. Three downstream conditions
then share the frozen Section 1 scratch-CNN recipe: no additions, an equal count of
repeated real textiles and an equal count of generated textiles. Added examples
enter train only; holdout and validation remain the frozen real images.

The VAE objective, label conditioning and prior sampling follow the course's
Module 07 code (vae.py and latent.py), adapted from 8 x 8 digits to 64 x 64 RGB
with strided convolutions. Classifier training reuses src.training unchanged.
'''

# Import required libraries
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from src.artifacts import (
    artifact_hashes, finish_record, serialized_state_mb, state_sha256,
    verify_record, write_json, write_table,
)
from src.config import CLASS_NAMES, RARE_CLASS, TRAINING_SEEDS
from src.experiment_data import configure_seed, make_loaders
from src.foundations import _environment, _git_identity, default_protocol
from src.foundations_models import build_foundations_model
from src.image_data import read_rgb
from src.preparation import file_sha256, object_sha256
from src.training import predict_classifier, train_classifier


CONDITIONS = ('no_additions', 'equal_count_real_repeat', 'conditional_vae_generated')
TEXTILE_ID = CLASS_NAMES.index(RARE_CLASS)
SPLITS = ('train', 'holdout', 'val')

# Offsets keep shuffling, latent noise, sampling and monitoring streams apart per seed
ORDER_STREAM, NOISE_STREAM, SAMPLE_STREAM, MONITOR_STREAM = 0, 10_000, 20_000, 30_000

# Source files whose bytes define a fit; reporting and plotting modules are excluded
TRAINING_SOURCES = (
    'config.py', 'experiment_data.py', 'image_data.py', 'prepared_data.py', 'models.py',
    'foundations_models.py', 'training.py', 'evaluation.py', 'artifacts.py',
    'preparation.py', 'utils.py', 'generated_data.py',
)


def generation_protocol():
    '''Return a fresh copy of the component protocol, frozen before any fit.'''

    classifier = default_protocol()
    classifier.update(version = 'generated_data_v1', purpose = 'generated_data_downstream')

    return {
        'version': 'generated_data_v1', 'purpose': 'official_generated_data',
        'conditions': list(CONDITIONS),
        'added_textiles': 120,
        'added_rule': (
            'train only; the real repeat copies each of the 120 retained training textiles '
            'once; the generated condition adds 120 prior samples conditioned on Textile Trash'
        ),
        'generator': {
            'model': 'conditional_vae', 'latent_dim': 64, 'channels': [32, 64, 128, 256],
            'conditioning': 'one-hot material concatenated to encoder features and to z',
            'likelihood': 'bernoulli_on_intensity',
            'target': 'shared [0, 1] RGB before the frozen standardization',
            'training_images': 'all retained train images of the nine materials',
            'optimizer': 'Adam', 'learning_rate': 0.001, 'batch_size': 64, 'epochs': 40,
            'beta': 1.0, 'kl_warmup_epochs': 10,
            'selection': 'final epoch; validation ELBO monitored only',
            'sampling': 'z ~ N(0, I), sigmoid decoder mean, rounded to 8-bit',
            'seed_rule': 'generator seed equals classifier seed',
        },
        'classifier': classifier,
        'tuning': (
            'per condition, both learning rates with seed 0; select validation macro F1, '
            'then lower loss, earlier epoch, lower learning rate'
        ),
        'cpu_threads': 4,
    }


def validate_generation_protocol(protocol):
    '''Keep the classifier budget identical to Section 1 and the official settings fixed.'''

    expected_classifier = default_protocol()
    expected_classifier.update(version = 'generated_data_v1', purpose = 'generated_data_downstream')

    if protocol.get('purpose') == 'official_generated_data':
        if protocol != generation_protocol():
            raise ValueError('Official generated-data settings differ from the frozen protocol.')
    elif protocol.get('purpose') != 'constructed_smoke_only':
        raise ValueError('Declare official_generated_data or constructed_smoke_only explicitly.')

    classifier = protocol['classifier']
    matched = {key: value for key, value in classifier.items() if key != 'epochs'}
    reference = {key: value for key, value in expected_classifier.items() if key != 'epochs'}

    if matched != reference or tuple(protocol['conditions']) != CONDITIONS:
        raise ValueError('The classifier recipe or conditions differ from Section 1.')

    if protocol['added_textiles'] < 1 or protocol['generator']['epochs'] < 1:
        raise ValueError('Added count and generator epochs must be positive.')


@dataclass
class ImageCache:
    '''Decoded 8-bit RGB images of one frozen split, in manifest order.'''

    split: str
    images: torch.Tensor
    labels: torch.Tensor
    image_ids: list

    def unit(self, indices = None):
        '''Return [0, 1] float32 images, the generator's reconstruction target.'''

        selected = self.images if indices is None else self.images[indices]
        return selected.to(torch.float32) / 255.0


def cache_split(dataset, split):
    '''Decode each image once with the shared read_rgb definition and keep 8-bit values.'''

    size = dataset.image_size
    images = np.empty((len(dataset.records), 3, size, size), dtype = np.uint8)

    for index, row in enumerate(dataset.records):
        unit = read_rgb(dataset.image_root, row['image_id'], size)
        pixels = np.rint(unit * 255.0).astype(np.uint8)

        # The shared adapter divides 8-bit pixels by 255, so this copy must be lossless
        if not np.array_equal(pixels.astype(np.float32) / 255.0, unit):
            raise ValueError(f'The 8-bit cache is not lossless for {row["image_id"]}.')

        images[index] = pixels.transpose(2, 0, 1)

    labels = torch.tensor([int(row['label']) for row in dataset.records], dtype = torch.long)
    return ImageCache(split, torch.from_numpy(images), labels,
                      [row['image_id'] for row in dataset.records])


class CachedImageDataset(Dataset):
    '''Serve 8-bit images through the shared [0, 1] scaling and frozen standardization.'''

    def __init__(self, images, labels, image_ids, normalization):
        labels, image_ids = [int(label) for label in labels], list(image_ids)

        if images.dtype != torch.uint8 or images.ndim != 4 or images.shape[1] != 3:
            raise ValueError('Cached images must be 8-bit RGB tensors.')

        if not len(images) == len(labels) == len(image_ids) == len(set(image_ids)):
            raise ValueError('Images, labels and unique IDs must align.')

        self.images, self.labels, self.image_ids = images, labels, image_ids
        self.mean = torch.tensor(normalization['mean'], dtype = torch.float32)[:, None, None]
        self.std = torch.tensor(normalization['std'], dtype = torch.float32)[:, None, None]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        # Apply the frozen standardization exactly once, as the shared adapter does
        tensor = self.images[index].to(torch.float32) / 255.0
        return (tensor - self.mean) / self.std, self.labels[index], self.image_ids[index]


def cached_dataset(cache, normalization):
    return CachedImageDataset(cache.images, cache.labels.tolist(), cache.image_ids,
                              normalization)


def verify_cache(study, shared_datasets):
    '''Compare every cached tensor with the shared adapter's output, bit for bit.'''

    rows = []
    mean = torch.tensor(study.prepared.metadata['normalization']['mean'])[:, None, None]
    std = torch.tensor(study.prepared.metadata['normalization']['std'])[:, None, None]

    for split in SPLITS:
        cached, shared = study.datasets[split], shared_datasets[split]
        equal, inversion_error = 0, 0.0

        for index in range(len(shared)):
            reference, label, image_id = shared[index]
            tensor, cached_label, cached_id = cached[index]

            if label != cached_label or image_id != cached_id:
                raise ValueError(f'Cached {split} row {index} is misaligned.')

            equal += int(torch.equal(reference, tensor))

            # Inverting the frozen standardization must recover the [0, 1] target
            recovered = reference * std + mean
            target = study.caches[split].unit([index])[0]
            inversion_error = max(inversion_error, float((recovered - target).abs().max()))

        rows.append({
            'split': split, 'images': len(shared), 'bitwise_equal': equal,
            'all_equal': equal == len(shared), 'max_inversion_error': inversion_error,
        })

    if not all(row['all_equal'] for row in rows):
        raise ValueError('Cached tensors differ from the shared adapter.')
    return rows


@dataclass
class GenerationStudy:
    project_root: Path
    prepared: object
    caches: dict
    datasets: dict
    protocol: dict
    device: object
    context: dict
    folder: Path
    checkpoint_root: Path


def cache_sha256(caches):
    '''Hash IDs, labels and decoded pixels of the three development splits.'''

    digest = hashlib.sha256()

    for split in SPLITS:
        cache = caches[split]
        digest.update(split.encode())
        digest.update(json.dumps(cache.image_ids).encode())
        digest.update(cache.labels.numpy().tobytes())
        digest.update(cache.images.numpy().tobytes())

    return digest.hexdigest()


def split_overlap_checks(prepared):
    '''Confirm no image ID or decoded-pixel hash is shared between development splits.'''

    rows = []
    frames = {split: prepared.split(split) for split in SPLITS}

    for first, second in (('train', 'holdout'), ('train', 'val'), ('holdout', 'val')):
        ids = set(frames[first]['image_id']) & set(frames[second]['image_id'])
        pixels = set(frames[first]['pixel_sha256']) & set(frames[second]['pixel_sha256'])
        rows.append({'splits': f'{first} vs {second}', 'shared_ids': len(ids),
                     'shared_pixel_hashes': len(pixels)})

    if any(row['shared_ids'] or row['shared_pixel_hashes'] for row in rows):
        raise ValueError('Development splits share images; generated data would leak.')
    return rows


def create_generation_study(project_root, prepared, shared_datasets, device,
                            protocol = None, results_root = None, checkpoint_root = None):
    '''Bind fits to frozen pixels, source bytes, settings and hardware.'''

    root, device = Path(project_root).resolve(), torch.device(device)
    protocol = generation_protocol() if protocol is None else dict(protocol)
    validate_generation_protocol(protocol)

    if set(prepared.splits) != set(SPLITS):
        raise ValueError('The generated-data study must not receive a test split.')

    if device.type == 'cpu' and torch.get_num_threads() != protocol['cpu_threads']:
        raise ValueError(f'Set torch.set_num_threads({protocol["cpu_threads"]}) first.')

    split_overlap_checks(prepared)

    # Decode once; every later fit reads these exact 8-bit pixels
    caches = {split: cache_split(shared_datasets[split], split) for split in SPLITS}
    normalization = prepared.metadata['normalization']
    datasets = {split: cached_dataset(caches[split], normalization) for split in SPLITS}

    for split in SPLITS:
        if caches[split].image_ids != prepared.split(split)['image_id'].tolist():
            raise ValueError(f'The {split} cache differs from the frozen manifest order.')

    metadata = prepared.metadata
    identity = {
        key: metadata[key] for key in (
            'manifest_file_sha256', 'image_size', 'class_names', 'normalization',
            'split_seed', 'config_sha256', 'source',
        )
    }
    signature_data = {
        'protocol': protocol, 'data_identity': identity,
        'decoded_pixels_sha256': cache_sha256(caches),
        'source_sha256': {f'src/{name}': file_sha256(root / 'src' / name)
                          for name in TRAINING_SOURCES},
        'environment': _environment(device),
    }
    signature = object_sha256(signature_data)

    results_root = root / 'results' / 'generated_data' if results_root is None else Path(results_root)
    checkpoint_root = (root / 'checkpoints' / 'generated_data' if checkpoint_root is None
                       else Path(checkpoint_root))
    folder = results_root / f'study_{signature[:16]}'
    context_path = folder / 'study.json'

    if context_path.exists():
        context = json.loads(context_path.read_text(encoding = 'utf-8'))
        if context['signature_data'] != signature_data or context['signature'] != signature:
            raise ValueError('Existing study identity differs from the requested study.')
    else:
        context = {
            'signature': signature, 'signature_data': signature_data,
            'created_utc': datetime.now(timezone.utc).isoformat(), 'git': _git_identity(root),
        }
        write_json(context_path, context, immutable = True)

    return GenerationStudy(root, prepared, caches, datasets, protocol, device, context,
                           folder, checkpoint_root)


class ConditionalVAE(nn.Module):
    '''
    Gaussian q(z | x, y) and Bernoulli-on-intensity p(x | z, y) for square RGB images.

    As in the Module 07 VAE, the one-hot material is concatenated to the encoder
    features and to z. Strided convolutions replace its linear layers.
    '''

    def __init__(self, num_classes = len(CLASS_NAMES), latent_dim = 64,
                 channels = (32, 64, 128, 256), image_size = 64):
        super().__init__()
        grid = image_size // 2 ** len(channels)

        if grid < 1 or grid * 2 ** len(channels) != image_size:
            raise ValueError('Image size must halve exactly through every encoder stage.')

        self.num_classes, self.latent_dim, self.image_size = num_classes, latent_dim, image_size

        # Encoder: 64 -> 32 -> 16 -> 8 -> 4 pixels, then the latent mean and log-variance
        layers, incoming = [], 3
        for outgoing in channels:
            layers += [nn.Conv2d(incoming, outgoing, 4, stride = 2, padding = 1), nn.ReLU()]
            incoming = outgoing

        flat = channels[-1] * grid * grid
        self.enc = nn.Sequential(*layers, nn.Flatten())
        self.mu = nn.Linear(flat + num_classes, latent_dim)
        self.logvar = nn.Linear(flat + num_classes, latent_dim)

        # Decoder mirrors the encoder and returns logits for every RGB intensity
        layers = [nn.Linear(latent_dim + num_classes, flat), nn.ReLU(),
                  nn.Unflatten(1, (channels[-1], grid, grid))]
        widths = list(channels[::-1]) + [3]

        for index, (incoming, outgoing) in enumerate(zip(widths[:-1], widths[1:])):
            layers.append(nn.ConvTranspose2d(incoming, outgoing, 4, stride = 2, padding = 1))
            if index < len(widths) - 2:
                layers.append(nn.ReLU())

        self.dec = nn.Sequential(*layers)

    def one_hot(self, labels):
        return nn.functional.one_hot(labels, self.num_classes).float()

    def encode(self, images, condition):
        hidden = torch.cat([self.enc(images), condition], 1)
        return self.mu(hidden), self.logvar(hidden)

    def decode(self, latent, condition):
        '''Return logits; a sigmoid gives [0, 1] pixel intensities.'''

        return self.dec(torch.cat([latent, condition], 1))

    def forward(self, images, condition, generator = None):
        mu, logvar = self.encode(images, condition)
        noise = torch.randn(mu.shape, generator = generator, dtype = mu.dtype).to(mu.device)
        latent = mu + torch.exp(0.5 * logvar) * noise
        return self.decode(latent, condition), mu, logvar


def kl_to_standard_normal(mu, logvar):
    '''KL(N(mu, sigma^2) || N(0, 1)) summed over latent dimensions, per example (M07).'''

    return 0.5 * (mu ** 2 + torch.exp(logvar) - 1.0 - logvar).sum(1)


def reconstruction_nll(logits, images):
    '''Bernoulli negative log-likelihood of intensities summed over pixels, per example (M07).'''

    return nn.functional.binary_cross_entropy_with_logits(
        logits, images, reduction = 'none',
    ).flatten(1).sum(1)


@torch.inference_mode()
def evaluate_cvae(model, cache, device, seed, batch_size = 256):
    '''Average negative-ELBO terms with a fixed noise stream; textiles also separately.'''

    model.eval()
    noise = torch.Generator().manual_seed(MONITOR_STREAM + seed)
    reconstruction, kl = [], []

    for start in range(0, len(cache.labels), batch_size):
        images = cache.unit(slice(start, start + batch_size)).to(device)
        condition = model.one_hot(cache.labels[start:start + batch_size].to(device))
        logits, mu, logvar = model(images, condition, generator = noise)
        reconstruction.append(reconstruction_nll(logits, images).cpu())
        kl.append(kl_to_standard_normal(mu, logvar).cpu())

    reconstruction, kl = torch.cat(reconstruction), torch.cat(kl)
    textile = cache.labels.eq(TEXTILE_ID)

    return {
        'reconstruction': float(reconstruction.mean()), 'kl': float(kl.mean()),
        'negative_elbo': float((reconstruction + kl).mean()),
        'textile_negative_elbo': float((reconstruction + kl)[textile].mean()),
    }


def train_cvae(model, train_cache, val_cache, config, seed, device):
    '''Minimize reconstruction + beta * KL with M07's linear KL warm-up; keep the final epoch.'''

    if train_cache.split != 'train':
        raise ValueError('The generator may learn from retained train images only.')

    optimizer = torch.optim.Adam(model.parameters(), lr = config['learning_rate'])
    order = torch.Generator().manual_seed(ORDER_STREAM + seed)
    noise = torch.Generator().manual_seed(NOISE_STREAM + seed)
    count, history = len(train_cache.labels), []
    started = time.perf_counter()

    for epoch in range(config['epochs']):
        warmup = config['kl_warmup_epochs']
        beta = config['beta'] * min(1.0, epoch / warmup) if warmup > 0 else config['beta']
        permutation = torch.randperm(count, generator = order)
        sums = {'reconstruction': 0.0, 'kl': 0.0}
        model.train()

        for start in range(0, count, config['batch_size']):
            batch = permutation[start:start + config['batch_size']]
            images = train_cache.unit(batch).to(device)
            condition = model.one_hot(train_cache.labels[batch].to(device))
            logits, mu, logvar = model(images, condition, generator = noise)
            reconstruction = reconstruction_nll(logits, images).mean()
            kl = kl_to_standard_normal(mu, logvar).mean()
            loss = reconstruction + beta * kl

            if not torch.isfinite(loss):
                raise ValueError('Nonfinite generator loss.')

            optimizer.zero_grad(set_to_none = True)
            loss.backward()
            optimizer.step()
            sums['reconstruction'] += reconstruction.item() * len(batch)
            sums['kl'] += kl.item() * len(batch)

        monitored = evaluate_cvae(model, val_cache, device, seed)
        row = {
            'epoch': epoch + 1, 'beta': beta,
            'train_reconstruction': sums['reconstruction'] / count,
            'train_kl': sums['kl'] / count,
            'train_negative_elbo': (sums['reconstruction'] + sums['kl']) / count,
            'val_reconstruction': monitored['reconstruction'], 'val_kl': monitored['kl'],
            'val_negative_elbo': monitored['negative_elbo'],
            'val_textile_negative_elbo': monitored['textile_negative_elbo'],
            'elapsed_seconds': time.perf_counter() - started,
        }
        history.append(row)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f'generator seed {seed}: {epoch + 1}/{config["epochs"]} | '
                f'train -ELBO {row["train_negative_elbo"]:.1f} | '
                f'val -ELBO {row["val_negative_elbo"]:.1f} | KL {row["train_kl"]:.1f}',
                flush = True,
            )

    return history, time.perf_counter() - started


@torch.inference_mode()
def sample_material(model, label, count, seed, device = 'cpu'):
    '''M07 sample_conditional: prior z, one material label, decoder mean, then 8-bit.'''

    model.eval()
    generator = torch.Generator().manual_seed(seed)
    latent = torch.randn(count, model.latent_dim, generator = generator).to(device)
    labels = torch.full((count,), label, dtype = torch.long, device = device)
    unit = torch.sigmoid(model.decode(latent, model.one_hot(labels))).cpu()
    size = model.image_size

    if tuple(unit.shape) != (count, 3, size, size) or not torch.isfinite(unit).all():
        raise ValueError('Generated images have the wrong shape or nonfinite values.')

    if unit.min() < 0 or unit.max() > 1:
        raise ValueError('Generated intensities fall outside [0, 1].')

    return torch.round(unit * 255.0).to(torch.uint8)


def cvae_overfit_check(train_cache, device, seed = 0, steps = 300, image_size = 64):
    '''Reconstruct one retained training image per material; a capacity and gradient check.'''

    configure_seed(seed)
    first = {}
    for index, label in enumerate(train_cache.labels.tolist()):
        first.setdefault(label, index)

    if set(first) != set(range(len(CLASS_NAMES))):
        raise ValueError('The overfit check requires every material in retained train.')

    indices = torch.tensor([first[label] for label in sorted(first)])
    images = train_cache.unit(indices).to(device)
    condition = nn.functional.one_hot(train_cache.labels[indices], len(CLASS_NAMES)).float()
    condition = condition.to(device)
    model = ConditionalVAE(image_size = image_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)
    noise = torch.Generator().manual_seed(NOISE_STREAM + seed)
    initial = state_sha256(model.state_dict())

    def mean_reconstruction_mse():
        with torch.inference_mode():
            mu, _ = model.encode(images, condition)
            return float((torch.sigmoid(model.decode(mu, condition)) - images).pow(2).mean())

    start_mse, history = mean_reconstruction_mse(), []

    # Beta 0 isolates reconstruction capacity; the full objective is checked in real fits
    for step in range(steps):
        model.train()
        logits, mu, logvar = model(images, condition, generator = noise)
        loss = reconstruction_nll(logits, images).mean()
        optimizer.zero_grad(set_to_none = True)
        loss.backward()

        if any(parameter.grad is None or not torch.isfinite(parameter.grad).all()
               for parameter in model.parameters()):
            raise ValueError('Missing or nonfinite generator gradients.')

        optimizer.step()
        history.append({'step': step + 1, 'reconstruction_nll': float(loss.item())})

    final_mse = mean_reconstruction_mse()
    changed = state_sha256(model.state_dict()) != initial
    passed = changed and final_mse <= 0.01 and final_mse <= start_mse / 5

    summary = {
        'images': len(indices), 'steps': steps, 'initial_mse': start_mse,
        'final_mse': final_mse, 'parameters_updated': changed, 'passed': passed,
        'image_ids': [train_cache.image_ids[index] for index in indices.tolist()],
        'scope': 'diagnostic_train_only_not_a_generator_run',
    }
    return summary, history


def model_shape_check(device, seed = 0, image_size = 64):
    '''Check output dimensions, sample range and that the label changes the decoder output.'''

    configure_seed(seed)
    model = ConditionalVAE(image_size = image_size).to(device).eval()
    images = torch.rand(len(CLASS_NAMES), 3, image_size, image_size,
                        generator = torch.Generator().manual_seed(seed)).to(device)
    labels = torch.arange(len(CLASS_NAMES), device = device)

    with torch.inference_mode():
        logits, mu, logvar = model(images, model.one_hot(labels),
                                   generator = torch.Generator().manual_seed(seed))
        latent = torch.zeros(len(CLASS_NAMES), model.latent_dim, device = device)
        per_label = torch.sigmoid(model.decode(latent, model.one_hot(labels)))

    samples = sample_material(model, TEXTILE_ID, 4, seed, device)
    label_effect = float((per_label - per_label[TEXTILE_ID]).abs().flatten(1).max(1).values
                         .sort().values[1])

    return {
        'logits_shape': list(logits.shape), 'latent_shape': list(mu.shape),
        'logvar_shape': list(logvar.shape), 'sample_dtype': str(samples.dtype),
        'sample_shape': list(samples.shape), 'sample_min': int(samples.min()),
        'sample_max': int(samples.max()),
        'min_label_effect_same_z': label_effect,
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'passed': (
            list(logits.shape) == [len(CLASS_NAMES), 3, image_size, image_size]
            and list(mu.shape) == [len(CLASS_NAMES), model.latent_dim]
            and samples.dtype == torch.uint8 and label_effect > 0
        ),
    }


@dataclass
class SavedRun:
    folder: Path
    record: dict
    reused: bool


def _clear_incomplete(folder, store):
    '''A fit stopped early (e.g. low memory) has no completion marker; remove and refit.'''

    for path in (folder, store):
        if path.exists():
            print(f'Removing incomplete evidence without a completion marker: {path.name}')
            shutil.rmtree(path)


def _generator_config(study, seed):
    if seed not in TRAINING_SEEDS:
        raise ValueError(f'Use one of the agreed seeds: {TRAINING_SEEDS}.')

    return dict(study.protocol['generator'], seed = int(seed),
                added_textiles = study.protocol['added_textiles'],
                image_size = study.prepared.metadata['image_size'])


def run_generator(study, seed):
    '''Fit one conditional VAE on retained train, then draw the frozen textile count.'''

    config = _generator_config(study, seed)
    signature = object_sha256({'study': study.context['signature'], 'generator': config})
    folder = study.folder / 'generators' / signature[:16]
    store = study.checkpoint_root / f'cvae_{signature[:16]}'
    marker = folder / 'generator.json'

    if marker.exists():
        record = verify_record(marker, study.project_root, signature)
        print(f'Reusing verified generator for seed {seed} (fitted earlier).', flush = True)
        return SavedRun(folder, record, True)

    _clear_incomplete(folder, store)
    folder.mkdir(parents = True)
    write_json(folder / 'started.json', {'signature': signature, 'config': config}, True)
    started = time.perf_counter()

    # Seed before creating weights, as for every classifier run
    configure_seed(seed)
    model = ConditionalVAE(latent_dim = config['latent_dim'], channels = tuple(config['channels']),
                           image_size = config['image_size']).to(study.device)
    initial = state_sha256(model.state_dict())
    history, loop_seconds = train_cvae(model, study.caches['train'], study.caches['val'],
                                       config, seed, study.device)

    samples = sample_material(model, TEXTILE_ID, config['added_textiles'],
                              SAMPLE_STREAM + seed, study.device)
    sample_ids = [f'generated/cvae_seed{seed}/textile_{index:03d}'
                  for index in range(len(samples))]

    store.mkdir(parents = True)
    checkpoint, sample_path = store / 'final.pt', store / 'textile_samples.pt'
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save({
        'state_dict': state, 'config': config, 'signature': signature,
        'data_identity': study.context['signature_data']['data_identity'],
    }, checkpoint)
    torch.save({'images': samples, 'image_ids': sample_ids, 'label': TEXTILE_ID,
                'signature': signature}, sample_path)

    provenance = [{
        'image_id': image_id, 'label': TEXTILE_ID, 'class_name': RARE_CLASS,
        'generator_run': signature[:16], 'generator_seed': seed, 'sample_index': index,
        'pixel_sha256': hashlib.sha256(samples[index].numpy().tobytes()).hexdigest(),
    } for index, image_id in enumerate(sample_ids)]

    paths = [checkpoint, sample_path]
    paths += write_table(history, 'history', folder)
    paths += write_table(provenance, 'textile_samples', folder)
    record = {
        'signature': signature, 'study_signature': study.context['signature'],
        'config': config, 'initial_state_sha256': initial,
        'final_state_sha256': state_sha256(state), 'final_epoch': history[-1],
        'training_loop_seconds': loop_seconds,
        'run_wall_seconds': time.perf_counter() - started,
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'serialized_state_mb': serialized_state_mb(state),
        'trained_on': 'train', 'train_images': len(study.caches['train'].labels),
        'checkpoint_path': checkpoint.relative_to(study.project_root).as_posix(),
        'checkpoint_sha256': file_sha256(checkpoint),
        'samples_path': sample_path.relative_to(study.project_root).as_posix(),
        'samples_sha256': file_sha256(sample_path),
        'artifact_sha256': artifact_hashes(paths, study.project_root),
    }
    return SavedRun(folder, finish_record(marker, record), False)


def load_generator(study, run):
    '''Load a verified generator checkpoint without fitting.'''

    record = verify_record(run.folder / 'generator.json', study.project_root,
                           run.record['signature'])
    payload = torch.load(study.project_root / record['checkpoint_path'],
                         map_location = 'cpu', weights_only = True)

    if payload['signature'] != record['signature']:
        raise ValueError('Generator checkpoint belongs to a different run.')

    config = record['config']
    model = ConditionalVAE(latent_dim = config['latent_dim'], channels = tuple(config['channels']),
                           image_size = config['image_size'])
    model.load_state_dict(payload['state_dict'], strict = True)
    return model.to(study.device).eval()


def load_generated_samples(study, run):
    '''Return the verified generated textiles exactly as saved after the fit.'''

    path = study.project_root / run.record['samples_path']

    if file_sha256(path) != run.record['samples_sha256']:
        raise ValueError('Saved generated samples changed after the generator fit.')

    payload = torch.load(path, map_location = 'cpu', weights_only = True)

    if payload['signature'] != run.record['signature'] or payload['label'] != TEXTILE_ID:
        raise ValueError('Saved samples belong to a different generator or material.')

    return payload['images'], list(payload['image_ids'])


def _guard_additions(study, images, image_ids):
    '''Added rows are train-only textiles with new IDs and exactly the frozen count.'''

    count = study.protocol['added_textiles']
    train = study.caches['train']
    known = set(train.image_ids) | set(study.caches['holdout'].image_ids)
    known |= set(study.caches['val'].image_ids)

    if len(images) != count or len(image_ids) != count or len(set(image_ids)) != count:
        raise ValueError('Every addition condition must add exactly the frozen count.')

    if set(image_ids) & known:
        raise ValueError('Added IDs collide with frozen train, holdout or validation IDs.')

    if images.dtype != torch.uint8 or images.shape[1:] != train.images.shape[1:]:
        raise ValueError('Added images must match the frozen 8-bit RGB shape.')


def condition_training_set(study, condition, seed, generator_run = None):
    '''Return one condition's train Dataset and the provenance of every added row.'''

    train = study.caches['train']
    count = study.protocol['added_textiles']

    if condition == 'no_additions':
        if generator_run is not None:
            raise ValueError('No-addition runs do not use a generator.')
        return study.datasets['train'], []

    if condition == 'equal_count_real_repeat':
        if generator_run is not None:
            raise ValueError('Real-repeat runs do not use a generator.')

        # Cycle through a seeded order, so 120 additions copy each real textile once
        textiles = torch.nonzero(train.labels.eq(TEXTILE_ID)).flatten()
        order = np.resize(np.random.RandomState(seed).permutation(len(textiles)), count)
        picks = textiles[torch.from_numpy(order)].tolist()
        images = train.images[picks]
        seen, image_ids, provenance = Counter(), [], []

        for index in picks:
            source = train.image_ids[index]
            seen[source] += 1
            image_id = f'repeat/{source}' + ('' if seen[source] == 1 else f'#{seen[source]}')
            image_ids.append(image_id)
            provenance.append({'image_id': image_id, 'label': TEXTILE_ID,
                               'source': source, 'copy': seen[source]})

    elif condition == 'conditional_vae_generated':
        if generator_run is None or generator_run.record['config']['seed'] != seed:
            raise ValueError('Generated runs need the generator fitted with the same seed.')

        images, image_ids = load_generated_samples(study, generator_run)
        provenance = [{'image_id': image_id, 'label': TEXTILE_ID,
                       'source': f'cvae {generator_run.record["signature"][:16]}', 'copy': 1}
                      for image_id in image_ids]
    else:
        raise ValueError(f'Unknown condition: {condition}')

    _guard_additions(study, images, image_ids)
    dataset = CachedImageDataset(
        torch.cat([train.images, images]), train.labels.tolist() + [TEXTILE_ID] * count,
        train.image_ids + image_ids, study.prepared.metadata['normalization'],
    )
    return dataset, provenance


def _classifier_config(study, condition, seed, learning_rate, generator_run):
    protocol = study.protocol['classifier']

    if condition not in CONDITIONS or seed not in TRAINING_SEEDS:
        raise ValueError('Unknown condition or experiment seed.')

    if learning_rate not in protocol['learning_rates']:
        raise ValueError('Learning rate is outside the frozen two-trial search.')

    generated = condition == 'conditional_vae_generated'
    return {
        'method': condition, 'architecture': 'scratch_cnn', 'seed': int(seed),
        'learning_rate': float(learning_rate), 'epochs': protocol['epochs'],
        'batch_size': protocol['batch_size'], 'weight_decay': protocol['weight_decay'],
        'gradient_clip': protocol['gradient_clip'], 'warmup': True,
        'added_textiles': 0 if condition == 'no_additions' else study.protocol['added_textiles'],
        'generator_signature': generator_run.record['signature'] if generated else None,
    }


def run_condition(study, condition, seed, learning_rate, generator_run = None):
    '''Fit one downstream classifier with the Section 1 recipe, or reuse a verified fit.'''

    config = _classifier_config(study, condition, seed, learning_rate, generator_run)
    signature = object_sha256({'study': study.context['signature'], 'config': config})
    folder = study.folder / 'runs' / signature[:16]
    store = study.checkpoint_root / signature[:16]
    marker = folder / 'run.json'

    if marker.exists():
        record = verify_record(marker, study.project_root, signature)
        print(f'Reusing verified {condition}, seed {seed}, lr {learning_rate} '
              '(fitted earlier).', flush = True)
        return SavedRun(folder, record, True)

    _clear_incomplete(folder, store)
    folder.mkdir(parents = True)
    write_json(folder / 'started.json', {'signature': signature, 'config': config}, True)
    started = time.perf_counter()

    # Same order as Section 1: seed, loaders, then fresh weights
    configure_seed(seed)
    train_dataset, provenance = condition_training_set(study, condition, seed, generator_run)
    loaders = make_loaders(
        {'train': train_dataset, 'holdout': study.datasets['holdout'],
         'val': study.datasets['val']},
        seed = seed, batch_size = config['batch_size'],
    )
    model = build_foundations_model('scratch_cnn').to(study.device)
    val_frame = study.prepared.split('val')
    trained = train_classifier(model, loaders['train'], loaders['val'], val_frame,
                               study.device, config)

    store.mkdir(parents = True)
    checkpoint = store / 'best.pt'
    torch.save({
        'state_dict': trained['state_dict'], 'config': config,
        'data_identity': study.context['signature_data']['data_identity'],
        'study_signature': study.context['signature'], 'run_signature': signature,
        'best_epoch': trained['best']['epoch'],
    }, checkpoint)
    predictions, report = predict_classifier(model, loaders['val'], study.device, val_frame,
                                             condition, seed)

    paths = [checkpoint]
    paths += write_table(trained['history'], 'history', folder)
    paths += write_table(predictions, 'val_predictions', folder)
    paths += write_table(report['audit_rows'], 'val_audits', folder)
    paths.append(write_json(folder / 'val_metrics.json', report, immutable = True))
    if provenance:
        paths += write_table(provenance, 'added_examples', folder)

    record = {
        'signature': signature, 'study_signature': study.context['signature'],
        'config': config, 'best': trained['best'], 'val_report': report,
        'train_images': len(train_dataset),
        'added_ids_sha256': object_sha256([row['image_id'] for row in provenance]),
        'initial_state_sha256': trained['initial_state_sha256'],
        'epoch_order_sha256': trained['epoch_order_sha256'],
        'training_loop_seconds': trained['training_loop_seconds'],
        'run_wall_seconds': time.perf_counter() - started,
        'parameters': sum(parameter.numel() for parameter in model.parameters()),
        'serialized_state_mb': serialized_state_mb(trained['state_dict']),
        'checkpoint_path': checkpoint.relative_to(study.project_root).as_posix(),
        'checkpoint_sha256': file_sha256(checkpoint),
        'artifact_sha256': artifact_hashes(paths, study.project_root),
    }
    return SavedRun(folder, finish_record(marker, record), False)


def run_generators(study):
    return {seed: run_generator(study, seed) for seed in TRAINING_SEEDS}


def run_tuning(study, generators):
    '''Give every condition the identical two-learning-rate, seed-0 search.'''

    return [
        run_condition(study, condition, 0, learning_rate,
                      generators[0] if condition == 'conditional_vae_generated' else None)
        for condition in CONDITIONS
        for learning_rate in study.protocol['classifier']['learning_rates']
    ]


def select_learning_rates(trials):
    '''Select per condition from validation only, with the Section 1 tie-breaks.'''

    selected = {}

    for condition in CONDITIONS:
        candidates = [run for run in trials if run.record['config']['method'] == condition]
        if len(candidates) != 2:
            raise ValueError('Selection requires both learning-rate trials per condition.')
        selected[condition] = max(candidates, key = lambda run: (
            run.record['val_report']['macro_f1'], -run.record['val_report']['loss'],
            -run.record['best']['epoch'], -run.record['config']['learning_rate'],
        ))

    return selected


def run_comparisons(study, selected, generators):
    '''Reuse the selected seed-0 trials, then fit seeds 1 and 2 for every condition.'''

    runs = []

    for condition in CONDITIONS:
        learning_rate = selected[condition].record['config']['learning_rate']
        for seed in TRAINING_SEEDS:
            generator = generators[seed] if condition == 'conditional_vae_generated' else None
            runs.append(run_condition(study, condition, seed, learning_rate, generator))

    return runs


def load_condition_model(study, run):
    '''Load a verified downstream checkpoint without calling any fitting function.'''

    record = verify_record(run.folder / 'run.json', study.project_root, run.record['signature'])
    payload = torch.load(study.project_root / record['checkpoint_path'],
                         map_location = 'cpu', weights_only = True)

    if payload['run_signature'] != record['signature']:
        raise ValueError('Checkpoint belongs to a different run.')

    model = build_foundations_model(record['config']['architecture'])
    model.load_state_dict(payload['state_dict'], strict = True)
    return model.to(study.device).eval()


def export_holdout(study, run):
    '''After selection, write holdout predictions once; reuse only verified exports.'''

    marker = run.folder / 'holdout_export.json'
    signature = object_sha256({'run_signature': run.record['signature'], 'split': 'holdout',
                               'pixels': study.context['signature_data']['decoded_pixels_sha256']})

    if marker.exists():
        return verify_record(marker, study.project_root, signature)

    if any((run.folder / f'{name}.{suffix}').exists()
           for name in ('holdout_predictions', 'holdout_audits') for suffix in ('csv', 'json')):
        raise ValueError('Incomplete holdout export exists; inspect before replacing it.')

    config = run.record['config']
    loader = make_loaders(
        {split: study.datasets[split] for split in SPLITS},
        seed = config['seed'], batch_size = config['batch_size'],
    )['holdout']
    table, report = predict_classifier(load_condition_model(study, run), loader, study.device,
                                       study.prepared.split('holdout'), config['method'],
                                       config['seed'])
    paths = write_table(table, 'holdout_predictions', run.folder)
    paths += write_table(report['audit_rows'], 'holdout_audits', run.folder)
    return finish_record(marker, {
        'signature': signature, 'report': report,
        'artifact_sha256': artifact_hashes(paths, study.project_root),
    })
