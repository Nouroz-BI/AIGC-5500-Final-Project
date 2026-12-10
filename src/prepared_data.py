'''
Load the shared frozen artifacts without recreating partitions or fitting data.

The loader checks the handoff contract and hides test records by default.
Importing this module does not read datasets or run experiments.
'''

# Import required libraries
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath

import pandas as pd

# Import shared project configuration
from src.config import CLASS_NAMES, SPLIT_SEED


@dataclass
class PreparedData:
    '''
    Store validated metadata and the split tables exposed to a consumer.

    This container retrieves existing partitions; it does not split the dataset.
    Use split() to obtain a separate DataFrame copy for notebook work.
    '''

    # Preserve the common metadata and the available partition views
    metadata: dict
    splits: dict

    def split(self, name):
        '''
        Return a copy of an available partition without changing its stored table.

        Test is available only when the loader was called with allow_test = True.
        '''

        # Fail explicitly rather than silently exposing a missing or gated split
        if name not in self.splits:
            raise ValueError(
                f'Split {name!r} is unavailable. '
                'Test access requires the final freeze stage.'
            )

        return self.splits[name].copy()


def load_prepared_data(folder, allow_test = False):
    '''
    Load manifest.csv and metadata.json after the audit and resolution freeze.

    manifest_file_sha256 hashes the actual CSV bytes. It is different from the
    canonical-record digest returned by src.data.manifest_sha256. Test is hidden
    by default; this access guard does not replace the team's final-test log or
    independently verify that the referenced pilot evidence is genuine.
    '''

    # Resolve the two handoff files and reject an incomplete preparation
    folder = Path(folder)
    manifest_path, metadata_path = folder / 'manifest.csv', folder / 'metadata.json'

    if not manifest_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(
            'Frozen prepared data is not available. Complete 00_data_preparation, '
            'duplicate review and the resolution pilots first. '
            'Do not load the provisional manifest.'
        )

    # Check the declared freeze, fixed class mapping and partition seed
    meta = json.loads(metadata_path.read_text(encoding = 'utf-8'))

    if meta.get('schema_version') not in (1, 2) or meta.get('frozen') is not True:
        raise ValueError('Require schema_version 1 or 2 and an explicitly frozen artifact.')

    if (
        meta.get('class_names') != list(CLASS_NAMES)
        or meta.get('split_seed') != SPLIT_SEED
    ):
        raise ValueError('Artifact class order or split seed differs from the shared protocol.')

    # Require an audited resolution and the corresponding pilot-evidence locator
    if meta.get('image_size') not in (64, 128):
        raise ValueError('A selected image size of 64 or 128 is required.')

    if meta['schema_version'] == 1 and meta.get('duplicate_review_complete') is not True:
        raise ValueError('Duplicate review must be completed before loading frozen data.')

    # Schema 2 distinguishes an applied policy from an exhaustive visual audit
    if meta['schema_version'] == 2:
        audit = meta.get('duplicate_audit', {})

        if (
            audit.get('policy') != 'exact_pixels_and_confirmed_visual_v1'
            or audit.get('policy_applied') is not True
            or audit.get('exhaustive_visual_review') is not False
            or not isinstance(audit.get('reviewed_pairs'), int)
            or not isinstance(audit.get('candidate_pairs'), int)
            or not 0 <= audit['reviewed_pairs'] <= audit['candidate_pairs']
        ):
            raise ValueError('Require an explicit duplicate policy and honest review coverage.')

    decision = meta.get('resolution_decision', {})

    if (
        decision.get('selected_size') != meta['image_size']
        or not decision.get('evidence_path')
    ):
        raise ValueError('The selected resolution and pilot evidence locator are required.')

    # Validate the declared training-only RGB normalization statistics
    norm = meta.get('normalization', {})

    if norm.get('fitted_on') != 'train':
        raise ValueError('Normalization statistics must come from training only.')

    for key in ('mean', 'std'):
        values = norm.get(key, [])

        if len(values) != 3 or not all(
            isinstance(v, (int, float))
            and pd.notna(v)
            and abs(v) != float('inf')
            for v in values
        ):
            raise ValueError('Require three finite RGB normalization values.')

    if any(v <= 0 for v in norm['std']):
        raise ValueError('Normalization standard deviations must be positive.')

    # Verify CSV bytes before interpreting their contents
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()

    if digest != meta.get('manifest_file_sha256'):
        raise ValueError('Manifest checksum mismatch; do not mix different data preparations.')

    # Read shared identifiers, labels and flags with their existing data types
    frame = pd.read_csv(
        manifest_path,
        dtype = {
            'image_id': str,
            'label': int,
            'pixel_sha256': str,
            'split': str,
            'is_rare': bool,
            'low_contrast': bool,
            'contrast_resolution': int,
        },
    )

    required = {
        'image_id',
        'label',
        'pixel_sha256',
        'split',
        'is_rare',
        'low_contrast',
        'contrast_resolution',
    }

    if (
        not required <= set(frame.columns)
        or frame.empty
        or frame[list(required)].isna().any().any()
    ):
        raise ValueError(
            'Manifest schema is incomplete, empty or contains missing required values.'
        )

    # Validate unique image identities and the recorded relative-path convention
    if frame['image_id'].duplicated().any() or frame['pixel_sha256'].duplicated().any():
        raise ValueError('Frozen manifests require unique image IDs and decoded-pixel hashes.')

    for value in frame['image_id'].astype(str):
        path = PurePosixPath(value)

        if path.is_absolute() or '..' in path.parts or '\\' in value or ':' in value:
            raise ValueError('Image IDs must be safe relative POSIX paths.')

    # Confirm labels and contrast measurements match the metadata
    if not frame['label'].isin(range(len(CLASS_NAMES))).all():
        raise ValueError('Manifest labels differ from the fixed class mapping.')

    if not frame['contrast_resolution'].eq(meta['image_size']).all():
        raise ValueError('Group contrast was computed at a different resolution.')

    # Keep excluded rows traceable while rejecting unknown partition names
    allowed = {'train', 'holdout', 'val', 'test', 'excluded'}

    if not set(frame['split']) <= allowed:
        raise ValueError('Unknown split in manifest.')

    # Normalize parsed boolean flags and verify textile membership against labels
    for column in ('is_rare', 'low_contrast'):
        values = frame[column].astype(str).str.lower()

        if not values.isin(['true', 'false']).all():
            raise ValueError('Group flags must be booleans.')

        frame[column] = values.eq('true')

    if not frame['is_rare'].eq(frame['label'].eq(CLASS_NAMES.index('Textile Trash'))).all():
        raise ValueError('Rare-group flags do not match the Textile Trash label.')

    # Check all four declared partition sizes and their low-contrast counts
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

    # Expose development partitions by default; test requires an explicit opt-in
    names = (
        ('train', 'holdout', 'val', 'test')
        if allow_test
        else ('train', 'holdout', 'val')
    )

    if meta['schema_version'] == 2:
        # Import at call time to avoid a module initialization cycle
        from src.preparation import validate_partitions

        validate_partitions(frame.to_dict(orient = 'records'))

        if (
            norm.get('image_count') != int(frame['split'].eq('train').sum())
            or norm.get('image_size') != meta['image_size']
        ):
            raise ValueError('Normalization fit does not match the retained training records.')

    return PreparedData(
        meta,
        {
            name: frame[frame['split'].eq(name)].reset_index(drop = True)
            for name in names
        },
    )
