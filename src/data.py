'''
Inventory RealWaste images and prepare reproducible partition records.

Allocate class-proportional partitions before capping textile training data.
The inventory and duplicate checks do not fit models or evaluate predictions.
'''

# Import required libraries
import hashlib
import json
from pathlib import Path

import numpy as np

# Import shared project configuration
from src.config import CLASS_NAMES, RARE_CLASS, RARE_TRAIN_CAP, SPLIT_SEED


def assign_splits(records, seed = SPLIT_SEED, rare_train_cap = RARE_TRAIN_CAP):
    '''
    Assign fixed partitions while keeping excluded training images traceable.

    Input records require unique image_id and pixel_sha256 values, plus labels
    from the shared class mapping. Resolve exact decoded-pixel duplicates before
    calling this function. With the planned data, 70 textile training images
    become excluded; evaluation identities remain unchanged by the cap.
    '''

    # Sort stable IDs so the input record order cannot change the partitions
    rows = [dict(r) for r in sorted(records, key = lambda r: r['image_id'])]

    # Reject ambiguous identities, unresolved exact duplicates and invalid labels
    if len({r['image_id'] for r in rows}) != len(rows):
        raise ValueError('Image IDs must be unique.')

    if len({r['pixel_sha256'] for r in rows}) != len(rows):
        raise ValueError(
            'Resolve exact decoded-pixel duplicates before splitting; '
            'record count changes.'
        )

    if any(r['label'] not in range(len(CLASS_NAMES)) for r in rows):
        raise ValueError('Labels must use the fixed material mapping.')

    # Use one split generator across classes, independently of training seeds
    rng = np.random.RandomState(seed)

    for label, class_name in enumerate(CLASS_NAMES):
        indices = [i for i, r in enumerate(rows) if r['label'] == label]
        indices = rng.permutation(indices).tolist()

        # Round the first three class proportions down; test receives the rest
        n = len(indices)
        sizes = [int(n * 0.60), int(n * 0.10), int(n * 0.15)]
        sizes.append(n - sum(sizes))

        # Allocate every partition before excluding surplus textile train rows
        start = 0

        for split, size in zip(('train', 'holdout', 'val', 'test'), sizes):
            for offset, i in enumerate(indices[start:start + size]):
                rows[i]['split'] = 'excluded' if (
                    split == 'train'
                    and class_name == RARE_CLASS
                    and offset >= rare_train_cap
                ) else split

                rows[i]['is_rare'] = class_name == RARE_CLASS

            start += size

    return rows


def add_contrast_groups(records):
    '''
    Flag the lowest-contrast floor(20% * N) images within each active split.

    Break contrast ties by image ID. Excluded records remain unflagged, and no
    labels or model predictions are used to choose the low-contrast images.
    '''

    # Copy the records so group assignment does not mutate the input inventory
    rows = [dict(r, low_contrast = False) for r in records]

    for split in ('train', 'holdout', 'val', 'test'):
        indices = [i for i, r in enumerate(rows) if r['split'] == split]

        # Fix group membership deterministically, including equal-contrast cases
        ordered = sorted(
            indices,
            key = lambda i: (rows[i]['contrast'], rows[i]['image_id']),
        )

        for i in ordered[:int(len(ordered) * 0.20)]:
            rows[i]['low_contrast'] = True

    return rows


def audit_images(image_root, image_size):
    '''
    Return image identity, dimensions, contrast and difference-hash records.

    Exact hashes use oriented, original-resolution RGB pixels and array shape.
    Contrast uses bilinearly resized RGB images at image_size. Difference hashes
    use an independent 9-by-8 grayscale representation to flag review candidates.
    Images are read in memory; the source files are not modified.
    '''

    # Load Pillow only when an image audit is requested
    from PIL import Image, ImageOps

    root = Path(image_root)
    rows = []

    # Traverse each material folder in the shared class order
    for label, class_name in enumerate(CLASS_NAMES):
        folder = root / class_name

        if not folder.is_dir():
            raise FileNotFoundError(f'Missing material directory: {folder}')

        for path in sorted(folder.rglob('*')):
            if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                continue

            with Image.open(path) as im:
                # Normalize orientation and color mode before hashing pixel data
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                original = np.asarray(rgb)
                pixel_hash = hashlib.sha256(
                    str(original.shape).encode() + original.tobytes()
                ).hexdigest()

                # Measure grayscale contrast at the current audit resolution
                resized = np.asarray(
                    rgb.resize(
                        (image_size, image_size),
                        Image.Resampling.BILINEAR,
                    ),
                    dtype = float,
                )
                gray = resized @ np.array([0.299, 0.587, 0.114])

                # Encode 64 horizontal intensity comparisons as a difference hash
                tiny = np.asarray(
                    rgb.convert('L').resize((9, 8), Image.Resampling.BILINEAR)
                )
                bits = (tiny[:, 1:] > tiny[:, :-1]).reshape(-1)
                dhash = sum(int(bit) << j for j, bit in enumerate(bits))

                # Store relative IDs so records can move between team machines
                rows.append({
                    'image_id': path.relative_to(root).as_posix(),
                    'label': label,
                    'class_name': class_name,
                    'pixel_sha256': pixel_hash,
                    'contrast': float(gray.std()),
                    'dhash': f'{dhash:016x}',
                    'original_width': rgb.width,
                    'original_height': rgb.height,
                    'contrast_resolution': image_size,
                })

    return rows


def near_duplicate_candidates(records, max_distance = 4):
    '''
    Return image pairs whose 64-bit difference hashes are sufficiently close.

    Hamming distance counts differing hash bits. Review candidates visually
    before freezing partitions; a similar hash is not proof of duplication.
    Each unordered pair is considered once, in the input inventory order.
    '''

    # Decode stored hexadecimal hashes before the pairwise comparisons
    hashes = [int(r['dhash'], 16) for r in records]

    # XOR identifies differing bits; bit_count gives their Hamming distance
    return [
        {
            'left_id': records[i]['image_id'],
            'right_id': records[j]['image_id'],
            'hamming_distance': (hashes[i] ^ hashes[j]).bit_count(),
        }
        for i in range(len(records))
        for j in range(i + 1, len(records))
        if (hashes[i] ^ hashes[j]).bit_count() <= max_distance
    ]


def manifest_sha256(records):
    '''
    Hash a canonical JSON representation of the sorted inventory records.

    This record digest differs from the checksum of exported manifest.csv bytes
    required by the frozen-data loader. Keep the two hashes clearly identified.
    '''

    # Fix record and dictionary-key order, and reject nonfinite JSON values
    payload = json.dumps(
        sorted(records, key = lambda r: r['image_id']),
        sort_keys = True,
        allow_nan = False,
    )

    return hashlib.sha256(payload.encode()).hexdigest()
