'''
Load and check the team's frozen data without changing its preparation policy.

All component notebooks share these seed settings, image datasets and loaders.
The readiness check samples raw pixel hashes; it is not a second full image audit.
'''

# Import required libraries
import hashlib
import json
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, __version__ as pillow_version
import torch
from torch.utils.data import DataLoader

# Import the existing shared preparation interfaces
from src.config import CLASS_NAMES, SPLIT_SEED, TRAINING_SEEDS
from src.image_data import RealWasteDataset
from src.prepared_data import load_prepared_data
from src.utils import set_seed


# Pin the reviewed notebook-00 freeze rather than accepting a different valid manifest
TEAM_MANIFEST_SHA256 = 'ad533ed0c4e54cd31789b13ce265cbe0db9ca4b95600198397e30331c9cf3213'
TEAM_NORMALIZATION_SHA256 = '740aba499898f24f40d8df36cc7a77c57420d2eafe7738672d0b4407e8be83f8'
TEAM_ARCHIVE_SHA256 = '1ede08b32358ee62065bcc1c8cb47a2ece04e8dff5b1fb53342bb8750895b2f3'
DEVELOPMENT_SPLITS = ('train', 'holdout', 'val')


def configure_seed(seed):
    '''Reset a run before creating its model, optimizer and independent data loaders.'''

    if seed not in TRAINING_SEEDS:
        raise ValueError(f'Use one of the agreed training seeds: {TRAINING_SEEDS}.')

    # Set CUDA workspace policy before the first CUDA operation in a fresh kernel
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    set_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Match the deterministic backend settings used in the preparation pilots
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def load_experiment_data(prepared_dir, image_root):
    '''Require the reviewed handoff and create datasets for the three development splits.'''

    prepared_dir, image_root = Path(prepared_dir), Path(image_root)

    if tuple(TRAINING_SEEDS) != (0, 1, 2):
        raise ValueError('The reviewed team comparison seeds are 0, 1 and 2.')

    if not all((prepared_dir / name).is_file() for name in ('manifest.csv', 'metadata.json')):
        raise FileNotFoundError(
            'Copy Daniel\'s frozen manifest.csv and metadata.json into '
            f'{prepared_dir}. These ignored files are distributed outside Git.'
        )

    prepared = load_prepared_data(prepared_dir, allow_test = False)

    if prepared.metadata['manifest_file_sha256'] != TEAM_MANIFEST_SHA256:
        raise ValueError('This is a different data freeze; obtain the reviewed team handoff.')

    # Pin full-precision training statistics to the selected pilot's recorded values
    normalization_sha256 = hashlib.sha256(json.dumps(
        prepared.metadata['normalization'], sort_keys = True, allow_nan = False,
    ).encode()).hexdigest()

    if normalization_sha256 != TEAM_NORMALIZATION_SHA256:
        raise ValueError('Normalization differs from the reviewed team training statistics.')

    if prepared.metadata.get('source', {}).get('archive_sha256') != TEAM_ARCHIVE_SHA256:
        raise ValueError('Source archive identity differs from the reviewed team handoff.')

    if set(prepared.splits) != set(DEVELOPMENT_SPLITS):
        raise ValueError('Component notebooks require only train, holdout and validation.')

    if not image_root.is_dir():
        raise FileNotFoundError(f'Set IMAGE_ROOT to the nine material folders: {image_root}')

    # Check every development path without decoding or exposing test/excluded images
    missing = []

    for split in DEVELOPMENT_SPLITS:
        for image_id in prepared.split(split)['image_id']:
            if not (image_root / image_id).is_file():
                missing.append(image_id)

    if missing:
        raise FileNotFoundError(
            f'{len(missing)} development image files are missing under IMAGE_ROOT. '
            f'Examples: {missing[:3]}'
        )

    metadata = prepared.metadata
    datasets = {
        split: RealWasteDataset(
            prepared.split(split), image_root,
            metadata['image_size'], metadata['normalization'],
        )
        for split in DEVELOPMENT_SPLITS
    }

    return prepared, datasets


def make_loaders(datasets, seed, batch_size = 64):
    '''Use independent seeded generators; shuffle train only and retain every image.'''

    if seed not in TRAINING_SEEDS:
        raise ValueError(f'Use one of the agreed training seeds: {TRAINING_SEEDS}.')

    if batch_size <= 0 or set(datasets) != set(DEVELOPMENT_SPLITS):
        raise ValueError('Require a positive batch size and all three development datasets.')

    # Zero workers works in Windows notebooks and avoids unseeded worker processes
    return {
        split: DataLoader(
            datasets[split], batch_size = batch_size, shuffle = split == 'train',
            num_workers = 0, drop_last = False,
            generator = torch.Generator().manual_seed(seed),
        )
        for split in DEVELOPMENT_SPLITS
    }


def validate_shared_data(prepared, datasets):
    '''Check one original image per material per development split and its shared tensor.'''

    checks = []
    image_size = prepared.metadata['image_size']

    for split in DEVELOPMENT_SPLITS:
        frame = prepared.split(split).reset_index(drop = True)
        representatives = frame.groupby('label', sort = True).head(1)

        if set(representatives['label']) != set(range(len(CLASS_NAMES))):
            raise ValueError(f'{split} does not contain every expected material.')

        samples = []
        identities = []

        for index, row in representatives.iterrows():
            path = (datasets[split].image_root / row['image_id']).resolve()

            if not path.is_relative_to(datasets[split].image_root.resolve()):
                raise ValueError('A sampled image resolves outside IMAGE_ROOT.')

            # Reproduce the original-resolution hash definition from notebook 00
            with Image.open(path) as image:
                original = np.asarray(ImageOps.exif_transpose(image).convert('RGB'))

            digest = hashlib.sha256(
                str(original.shape).encode() + original.tobytes()
            ).hexdigest()

            if digest != row['pixel_sha256']:
                raise ValueError(f'Raw image pixels differ from the freeze: {row["image_id"]}')

            tensor, label, image_id = datasets[split][index]

            if label != row['label'] or image_id != row['image_id']:
                raise ValueError('Dataset output is misaligned with the frozen manifest.')

            samples.append(tensor)
            identities.append(image_id)

        batch = torch.stack(samples)
        expected_shape = (len(CLASS_NAMES), 3, image_size, image_size)

        if (
            tuple(batch.shape) != expected_shape or batch.dtype != torch.float32
            or not torch.isfinite(batch).all()
        ):
            raise ValueError(f'Invalid normalized RGB tensors in {split}.')

        # Equal versions and raw inputs should yield equal sample tensor fingerprints
        fingerprint = hashlib.sha256(batch.numpy().tobytes()).hexdigest()
        checks.append({
            'split': split, 'images': len(frame), 'textiles': int(frame['is_rare'].sum()),
            'low_contrast': int(frame['low_contrast'].sum()),
            'sampled_images': len(identities), 'tensor_shape': list(batch.shape),
            'tensor_dtype': str(batch.dtype), 'sample_tensor_sha256': fingerprint,
            'raw_hashes_match': True, 'finite_tensors': True,
        })

    return pd.DataFrame(checks)


def readiness_record(prepared, checks, component, owner, device, seed, batch_size):
    '''Describe data readiness separately from unimplemented model experiments.'''

    metadata = prepared.metadata

    return {
        'component': component, 'owner': owner,
        'status': 'shared_data_checked_method_experiments_pending',
        'manifest_file_sha256': metadata['manifest_file_sha256'],
        'normalization_sha256': TEAM_NORMALIZATION_SHA256,
        'archive_sha256': metadata['source']['archive_sha256'],
        'image_size': metadata['image_size'], 'class_names': metadata['class_names'],
        'normalization': metadata['normalization'], 'split_seed': SPLIT_SEED,
        'training_seeds': list(TRAINING_SEEDS), 'readiness_seed': seed,
        'batch_size': batch_size, 'num_workers': 0, 'shuffle_train_only': True,
        'test_available': False,
        'raw_content_check': 'one image per material per development split',
        'checks': checks.to_dict(orient = 'records'),
        'environment': {
            'python': platform.python_version(), 'torch': str(torch.__version__),
            'numpy': np.__version__, 'pillow': pillow_version, 'platform': platform.platform(),
            'selected_device': str(device), 'cpu_threads': torch.get_num_threads(),
        },
        'loader_source_sha256': {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('experiment_data.py', 'image_data.py', 'prepared_data.py', 'config.py')
        },
    }
