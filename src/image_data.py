'''
Shared RGB preprocessing for preparation pilots and classifier experiments.

All images use EXIF orientation, bilinear square resizing and float32 tensors.
Normalization statistics are fitted on retained training images only.
'''

# Import required libraries
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset


def read_rgb(image_root, image_id, image_size):
    '''Read one relative image ID using the shared preprocessing definition.'''

    root = Path(image_root).resolve()
    path = (root / image_id).resolve()

    if not path.is_relative_to(root):
        raise ValueError('Image IDs must stay inside the raw image root.')

    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        resized = rgb.resize((image_size, image_size), Image.Resampling.BILINEAR)

    return np.asarray(resized, dtype = np.float32) / 255.0


def fit_normalization(records, image_root, image_size):
    '''Estimate population RGB mean/SD over retained train pixels, never other splits.'''

    rows = records.to_dict(orient = 'records') if hasattr(records, 'columns') else records
    train = sorted(
        [row for row in rows if row['split'] == 'train'],
        key = lambda row: row['image_id'],
    )

    if not train:
        raise ValueError('Retained training records are required for normalization.')

    # Accumulate in float64 without holding the complete image dataset in memory
    total = np.zeros(3, dtype = np.float64)
    squared = np.zeros(3, dtype = np.float64)
    pixels = 0

    for row in train:
        image = read_rgb(image_root, row['image_id'], image_size).astype(np.float64)
        total += image.sum(axis = (0, 1))
        squared += (image * image).sum(axis = (0, 1))
        pixels += image_size * image_size

    mean = total / pixels
    std = np.sqrt(np.maximum(squared / pixels - mean * mean, 0.0))

    if np.any(std <= 0):
        raise ValueError('A training RGB channel has zero standard deviation.')

    return {
        'mean': mean.tolist(),
        'std': std.tolist(),
        'fitted_on': 'train',
        'image_size': image_size,
        'image_count': len(train),
        'pixel_count_per_channel': pixels,
    }


class RealWasteDataset(Dataset):
    '''Return normalized tensors, labels and stable IDs from one manifest split.'''

    def __init__(self, records, image_root, image_size, normalization):
        self.records = (
            records.to_dict(orient = 'records') if hasattr(records, 'columns') else records
        )
        self.image_root = Path(image_root)
        self.image_size = image_size
        self.mean = torch.tensor(normalization['mean'], dtype = torch.float32)[:, None, None]
        self.std = torch.tensor(normalization['std'], dtype = torch.float32)[:, None, None]

        if any(row['split'] == 'excluded' for row in self.records):
            raise ValueError('Excluded training images cannot enter a Dataset.')

        if torch.any(self.std <= 0):
            raise ValueError('Normalization standard deviations must be positive.')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        image = read_rgb(self.image_root, row['image_id'], self.image_size)
        tensor = torch.from_numpy(image.transpose(2, 0, 1).copy())

        return (tensor - self.mean) / self.std, int(row['label']), row['image_id']
