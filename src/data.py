'''Deterministic, class-proportional partitions with a train-only textile cap.'''
import hashlib
import json
from pathlib import Path

import numpy as np

from src.config import CLASS_NAMES, RARE_CLASS, RARE_TRAIN_CAP, SPLIT_SEED


def assign_splits(records, seed=SPLIT_SEED, rare_train_cap=RARE_TRAIN_CAP):
    '''Preserve natural evaluation counts; never move discarded training images to evaluation.

    Input records require stable image_id, label and pixel_sha256. Exact decoded
    pixel duplicates must be resolved BEFORE this function. Output includes excluded
    rows so the 70 discarded textile training images remain traceable.
    '''
    rows = [dict(r) for r in sorted(records, key=lambda r: r['image_id'])]
    if len({r['image_id'] for r in rows}) != len(rows):
        raise ValueError('Image IDs must be unique.')
    if len({r['pixel_sha256'] for r in rows}) != len(rows):
        raise ValueError('Resolve exact decoded-pixel duplicates before splitting; record count changes.')
    if any(r['label'] not in range(len(CLASS_NAMES)) for r in rows):
        raise ValueError('Labels must use the fixed material mapping.')
    rng = np.random.RandomState(seed)
    for label, class_name in enumerate(CLASS_NAMES):
        indices = [i for i, r in enumerate(rows) if r['label'] == label]
        indices = rng.permutation(indices).tolist()
        n = len(indices)
        sizes = [int(n * 0.60), int(n * 0.10), int(n * 0.15)]
        sizes.append(n - sum(sizes))
        start = 0
        for split, size in zip(('train', 'holdout', 'val', 'test'), sizes):
            for offset, i in enumerate(indices[start:start + size]):
                rows[i]['split'] = 'excluded' if (
                    split == 'train' and class_name == RARE_CLASS and offset >= rare_train_cap
                ) else split
                rows[i]['is_rare'] = class_name == RARE_CLASS
            start += size
    return rows


def add_contrast_groups(records):
    '''Lowest floor(20% * N) contrast within EACH split, ties resolved by image ID.'''
    rows = [dict(r, low_contrast=False) for r in records]
    for split in ('train', 'holdout', 'val', 'test'):
        indices = [i for i, r in enumerate(rows) if r['split'] == split]
        ordered = sorted(indices, key=lambda i: (rows[i]['contrast'], rows[i]['image_id']))
        for i in ordered[:int(len(ordered) * 0.20)]:
            rows[i]['low_contrast'] = True
    return rows


def audit_images(image_root, image_size):
    '''Inventory only; does not fit a model or inspect test predictions.

    Returns decoded-pixel hashes, contrast and dHashes. Review small-Hamming-distance
    dHash pairs as near-duplicate candidates before freezing the manifest; dHash
    similarity is not proof that two waste images are duplicates.
    '''
    from PIL import Image, ImageOps
    root = Path(image_root)
    rows = []
    for label, class_name in enumerate(CLASS_NAMES):
        folder = root / class_name
        if not folder.is_dir():
            raise FileNotFoundError(f'Missing material directory: {folder}')
        for path in sorted(folder.rglob('*')):
            if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
                continue
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                original = np.asarray(rgb)
                pixel_hash = hashlib.sha256(
                    str(original.shape).encode() + original.tobytes()
                ).hexdigest()
                resized = np.asarray(rgb.resize((image_size, image_size), Image.Resampling.BILINEAR), dtype=float)
                gray = resized @ np.array([0.299, 0.587, 0.114])
                tiny = np.asarray(rgb.convert('L').resize((9, 8), Image.Resampling.BILINEAR))
                bits = (tiny[:, 1:] > tiny[:, :-1]).reshape(-1)
                dhash = sum(int(bit) << j for j, bit in enumerate(bits))
                rows.append({
                    'image_id': path.relative_to(root).as_posix(), 'label': label,
                    'class_name': class_name, 'pixel_sha256': pixel_hash,
                    'contrast': float(gray.std()), 'dhash': f'{dhash:016x}',
                    'original_width': rgb.width, 'original_height': rgb.height,
                    'contrast_resolution': image_size,
                })
    return rows


def near_duplicate_candidates(records, max_distance=4):
    '''Review candidates across the inventory BEFORE any partition is frozen.'''
    hashes = [int(r['dhash'], 16) for r in records]
    return [
        {'left_id': records[i]['image_id'], 'right_id': records[j]['image_id'],
         'hamming_distance': (hashes[i] ^ hashes[j]).bit_count()}
        for i in range(len(records)) for j in range(i + 1, len(records))
        if (hashes[i] ^ hashes[j]).bit_count() <= max_distance
    ]


def manifest_sha256(records):
    payload = json.dumps(sorted(records, key=lambda r: r['image_id']), sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()
