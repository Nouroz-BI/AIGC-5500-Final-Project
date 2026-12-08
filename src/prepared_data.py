'''Load Daniel's frozen artifacts; never re-split, fit statistics or train on import.'''
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath

import pandas as pd

from src.config import CLASS_NAMES, SPLIT_SEED


@dataclass
class PreparedData:
    metadata: dict
    splits: dict

    def split(self, name):
        '''Return a copy so a notebook cannot mutate another notebook's split view.'''
        if name not in self.splits:
            raise ValueError(f'Split {name!r} is unavailable. Test access requires the final freeze stage.')
        return self.splits[name].copy()


def load_prepared_data(folder, allow_test=False):
    '''Load manifest.csv + metadata.json after audit and resolution freeze.

    Metadata's manifest_file_sha256 is the SHA-256 of the actual CSV BYTES, not
    src.data.manifest_sha256's canonical-record digest. Test is not returned by
    default. This access guard does not replace the team's once-only test log.
    '''
    folder = Path(folder)
    manifest_path, metadata_path = folder / 'manifest.csv', folder / 'metadata.json'
    if not manifest_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            'Frozen prepared data is not available. Complete 00_data_preparation, '
            'duplicate review and the resolution pilots first. Do not load the provisional manifest.'
        )
    meta = json.loads(metadata_path.read_text(encoding='utf-8'))
    if meta.get('schema_version') != 1 or meta.get('frozen') is not True:
        raise ValueError('Require schema_version 1 and an explicitly frozen artifact.')
    if meta.get('class_names') != list(CLASS_NAMES) or meta.get('split_seed') != SPLIT_SEED:
        raise ValueError('Artifact class order or split seed differs from the shared protocol.')
    if meta.get('image_size') not in (64, 128):
        raise ValueError('A selected image size of 64 or 128 is required.')
    if meta.get('duplicate_review_complete') is not True:
        raise ValueError('Duplicate review must be completed before loading frozen data.')
    decision = meta.get('resolution_decision', {})
    if decision.get('selected_size') != meta['image_size'] or not decision.get('evidence_path'):
        raise ValueError('The selected resolution and pilot evidence locator are required.')
    norm = meta.get('normalization', {})
    if norm.get('fitted_on') != 'train':
        raise ValueError('Normalization statistics must come from training only.')
    for key in ('mean', 'std'):
        values = norm.get(key, [])
        if len(values) != 3 or not all(isinstance(v, (int, float)) and pd.notna(v) and abs(v) != float('inf') for v in values):
            raise ValueError('Require three finite RGB normalization values.')
    if any(v <= 0 for v in norm['std']):
        raise ValueError('Normalization standard deviations must be positive.')
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if digest != meta.get('manifest_file_sha256'):
        raise ValueError('Manifest checksum mismatch; do not mix different data preparations.')
    frame = pd.read_csv(manifest_path, dtype={'image_id': str, 'label': int, 'pixel_sha256': str, 'split': str, 'is_rare': bool, 'low_contrast': bool, 'contrast_resolution': int})
    required = {'image_id', 'label', 'pixel_sha256', 'split', 'is_rare', 'low_contrast', 'contrast_resolution'}
    if not required <= set(frame.columns) or frame.empty or frame[list(required)].isna().any().any():
        raise ValueError('Manifest schema is incomplete, empty or contains missing required values.')
    if frame['image_id'].duplicated().any() or frame['pixel_sha256'].duplicated().any():
        raise ValueError('Frozen manifests require unique image IDs and decoded-pixel hashes.')
    for value in frame['image_id'].astype(str):
        path = PurePosixPath(value)
        if path.is_absolute() or '..' in path.parts or '\\' in value or ':' in value:
            raise ValueError('Image IDs must be safe relative POSIX paths.')
    if not frame['label'].isin(range(len(CLASS_NAMES))).all():
        raise ValueError('Manifest labels differ from the fixed class mapping.')
    if not frame['contrast_resolution'].eq(meta['image_size']).all():
        raise ValueError('Group contrast was computed at a different resolution.')
    allowed = {'train', 'holdout', 'val', 'test', 'excluded'}
    if not set(frame['split']) <= allowed:
        raise ValueError('Unknown split in manifest.')
    for column in ('is_rare', 'low_contrast'):
        values = frame[column].astype(str).str.lower()
        if not values.isin(['true', 'false']).all():
            raise ValueError('Group flags must be booleans.')
        frame[column] = values.eq('true')
    if not frame['is_rare'].eq(frame['label'].eq(CLASS_NAMES.index('Textile Trash'))).all():
        raise ValueError('Rare-group flags do not match the Textile Trash label.')
    sizes = frame['split'].value_counts().to_dict()
    expected = meta.get('split_sizes', {})
    if set(expected) != {'train', 'holdout', 'val', 'test'}:
        raise ValueError('Metadata must declare all four evaluation/training split sizes.')
    for name in ('train', 'holdout', 'val', 'test'):
        if sizes.get(name, 0) <= 0 or sizes.get(name) != expected[name]:
            raise ValueError(f'Split count mismatch: {name}.')
        part = frame[frame['split'].eq(name)]
        if int(part['low_contrast'].sum()) != int(len(part) * 0.20):
            raise ValueError(f'Low-contrast count mismatch: {name}.')
    names = ('train', 'holdout', 'val', 'test') if allow_test else ('train', 'holdout', 'val')
    return PreparedData(meta, {name: frame[frame['split'].eq(name)].reset_index(drop=True) for name in names})
